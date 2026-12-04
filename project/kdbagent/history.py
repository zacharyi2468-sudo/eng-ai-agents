"""The question history (SQLite next to the kDB), --show and --save.

history.sqlite records each question, the answer, its citations, the kDB git commit and the lake
snapshot it was answered from, the model, its token use, and the IRI of the Analysis row when the
answer was saved.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pdfplumber
from kdb_tools.actions import Context
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools

from . import registry as R
from . import terms as T

SCHEMA = """CREATE TABLE IF NOT EXISTS history(
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, question TEXT, answerable INTEGER, answer TEXT,
  citations TEXT, kdb_commit TEXT, lake_snapshot INTEGER, model TEXT, input_tokens INTEGER,
  output_tokens INTEGER, saved_iri TEXT)"""


def db(project: Path) -> sqlite3.Connection:
    con = sqlite3.connect(Path(project) / "history.sqlite")
    con.execute(SCHEMA)
    return con


def git_commit(root: Path) -> str | None:
    for where in (root, root.parent):
        try:
            out = subprocess.run(["git", "-C", str(where), "rev-parse", "HEAD"], capture_output=True, text=True,
                                 timeout=10)
            if out.returncode == 0:
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def record(project: Path, ctx: Context, question: str, answer, cites: list[dict], model: str, usage,
           saved_iri: str | None = None) -> int:
    con = db(project)
    try:
        cur = con.execute(
            "INSERT INTO history(at, question, answerable, answer, citations, kdb_commit, lake_snapshot, model, "
            "input_tokens, output_tokens, saved_iri) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), question, int(answer.answerable),
             answer.model_dump_json(), json.dumps(cites, default=str), git_commit(Path(ctx.root)),
             ctx.lake.snapshot(), model, getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
             saved_iri))
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def list_history(project: Path, entry: int | None = None, limit: int = 20) -> str:
    con = db(project)
    try:
        if entry is not None:
            r = con.execute("SELECT * FROM history WHERE id = ?", [entry]).fetchone()
            if r is None:
                return f"there is no history entry {entry}"
            names = [d[0] for d in con.execute("SELECT * FROM history LIMIT 0").description]
            row = dict(zip(names, r))
            ans = json.loads(row["answer"])
            out = [f"#{row['id']}  {row['at']}  model {row['model']}",
                   f"kDB commit {row['kdb_commit'] or '-'}, lake snapshot {row['lake_snapshot']}, "
                   f"tokens in/out {row['input_tokens']}/{row['output_tokens']}",
                   f"Q: {row['question']}"]
            if ans["answerable"]:
                out += [f"A: {c['text']}  ({c['object']} evidence {c['evidence']})" for c in ans["claims"]]
            else:
                out.append(f"A: not answerable from the kDB. {ans.get('note', '')}")
            if row["saved_iri"]:
                out.append(f"saved as {row['saved_iri']}")
            return "\n".join(out)
        rows = con.execute("SELECT id, at, answerable, saved_iri, question FROM history ORDER BY id DESC LIMIT ?",
                           [limit]).fetchall()
        if not rows:
            return "no questions yet"
        return "\n".join(f"#{i:<4} {at}  {'answered' if a else 'refused '}  {'saved ' if s else '      '} {q}"
                         for i, at, a, s, q in rows)
    finally:
        con.close()


# --- --save ---

def save(ctx: Context, question: str, answer, cites: list[dict]) -> tuple[str, list[str]]:
    """File the answer as an Analysis row whose evidence is the cited entries. Returns its iri and the
    errors okf-validate and okf-ground report on it."""
    if not answer.answerable or not answer.claims:
        raise ValueError("only an answered question can be saved; this one was refused")
    digest = hashlib.sha1(question.encode()).hexdigest()[:8]
    iri = f"{ctx.iri_base}analyses/{T.slugify(question)[:60].strip('-')}-{digest}"
    evidence, seen = [], set()
    for c in cites:
        ref = {k: c[k] for k in ("sha256", "page", "bbox", "quote", "value") if c.get(k) is not None}
        k = json.dumps(ref, sort_keys=True)
        if k not in seen:
            seen.add(k)
            evidence.append(ref)
    row = {"iri": iri, "title": f"Analysis: {question[:150]}", "question": question,
           "answer": " ".join(c.text for c in answer.claims),
           "drew_on": list(dict.fromkeys(c.object for c in answer.claims)), "evidence": evidence}
    params = {"class_iri": R.CLASS["analyses"], "rows": [row]}
    plan = UpsertObjects().dry_run(ctx, params)
    UpsertObjects().submit(ctx, params, plan)
    checked = KdbTools(ctx.root, ctx=ctx).check_pages([f"analyses/{iri}"])
    return iri, [f"{p.rule}: {p.message}" for p in checked.errors]


# --- --show ---

def show(ctx: Context, cites: list[dict], out_dir: Path, open_files: bool = True) -> list[Path]:
    """Render each cited region of the annotated copy, with the cited box outlined, to a PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(ctx.root)
    made, seen = [], set()
    for n, c in enumerate(cites, 1):
        key = (c["sha256"], c.get("page"), tuple(c.get("bbox") or []))
        if key in seen or not c.get("bbox"):
            continue
        seen.add(key)
        name = c["paper"] if str(c["paper"]).endswith(".pdf") else f"{c['paper']}.pdf"
        pdf = root / "annotated" / name
        if not pdf.exists():
            pdf = root / "papers" / name
        if not pdf.exists():
            continue
        with pdfplumber.open(pdf) as doc:
            page = doc.pages[c["page"] - 1]
            x0, y0, x1, y1 = c["bbox"]
            top, bottom = page.height - y1, page.height - y0
            region = (max(0, x0 - 60), max(0, top - 70), min(page.width, x1 + 60), min(page.height, bottom + 70))
            img = page.crop(region).to_image(resolution=160)
            img.draw_rect((x0 - 1.5, top - 1.5, x1 + 1.5, bottom + 1.5), fill=(255, 224, 102, 90),
                          stroke=(220, 40, 40), stroke_width=2)
            path = out_dir / f"{len(made) + 1:02d}-{Path(name).stem}-p{c['page']}.png"
            img.save(path)
        made.append(path)
    if open_files and made:
        opener = "open" if sys.platform == "darwin" else "xdg-open" if sys.platform.startswith("linux") else None
        for p in made:
            try:
                if opener:
                    subprocess.Popen([opener, str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                elif os.name == "nt":
                    os.startfile(str(p))  # type: ignore[attr-defined]
            except OSError:
                pass
    return made
