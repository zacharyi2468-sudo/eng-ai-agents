"""Fix table-value evidence written before the bbox fix, without calling the model.

Early ingests stored the box of the whole printed word as a value's bbox (all of "84.7±1.2" for
the value 84.7) while the highlight covers only the value, so okf-ground reported
"no highlight ... matches the bbox". This script sets each value's bbox to the value's own box,
highlights it in the annotated copy, registers the copy and patches the rows' evidence.

    uv run python scripts/repair_highlights.py

Safe to run more than once; rows that are already right are left alone.
"""

import json
import sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects  # noqa: E402
from kdb_tools.annotate import highlight  # noqa: E402
from kdb_tools.ground import iou  # noqa: E402
from kdb_tools.locate import find_quote  # noqa: E402
from kdb_tools.media import sha256_of  # noqa: E402
from kdb_tools.seed import already_highlighted  # noqa: E402

from kdbagent import lake as KL  # noqa: E402
from kdbagent import registry as R  # noqa: E402

TABLES = ("models", "datasets", "trained_on", "results", "contested", "analyses")


def inside(span, bbox, slack=2.0):
    return (span[0] >= bbox[0] - slack and span[1] >= bbox[1] - slack
            and span[2] <= bbox[2] + slack and span[3] <= bbox[3] + slack)


def main() -> int:
    ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb")
    try:
        con = ctx.lake.con
        names = {sha: name for sha, name in con.execute("SELECT sha256, name FROM kdb.media").fetchall()}
        docs: dict[str, pdfplumber.PDF] = {}
        marks: dict[str, list] = {}  # paper file name -> marks
        fixed_rows: dict[str, list[dict]] = {t: [] for t in TABLES}
        for table in TABLES:
            for row in R.rows(ctx, table):
                ev = row.get("evidence") or []
                changed = False
                for e in ev:
                    if "value" not in e or not e.get("bbox"):
                        continue
                    name = names.get(e["sha256"])
                    if not name or not (ROOT / "kdb" / "papers" / name).exists():
                        continue
                    if name not in docs:
                        docs[name] = pdfplumber.open(ROOT / "kdb" / "papers" / name)
                    page = docs[name].pages[e["page"] - 1]
                    spans = find_quote(page, str(e["value"]), allow_gaps=True)
                    span = next((s for s in spans if inside(s, e["bbox"])), None)
                    if span is None:
                        continue
                    span = [round(v, 2) for v in span]
                    if iou(span, e["bbox"]) < 0.99:
                        e["bbox"] = span
                        changed = True
                    marks.setdefault(name, []).append((e["page"], str(e["value"]), f"{table}", e["bbox"]))
                if changed:
                    fixed_rows[table].append({"iri": row["iri"], "evidence": ev})
        for d in docs.values():
            d.close()
        for name, ms in marks.items():
            dst = ROOT / "kdb" / "annotated" / name
            todo, seen = [], set()
            for page, text, comment, bbox in ms:
                k = (page, tuple(bbox))
                if k in seen or already_highlighted(dst, page, bbox):
                    continue
                seen.add(k)
                todo.append((page, text, comment, bbox))
            if todo:
                highlight(ROOT / "kdb" / "papers" / name, dst, todo)
                sha = sha256_of((ROOT / "kdb" / "papers" / name).read_bytes())
                RegisterMedia().submit(ctx, {"path": f"annotated/{name}", "origin": "highlights by repair_highlights",
                                             "annotates": sha})
                print(f"{name}: {len(todo)} highlights added")
        for table, rows in fixed_rows.items():
            if rows:
                params = {"class_iri": R.CLASS[table], "rows": rows}
                plan = UpsertObjects().dry_run(ctx, params)
                UpsertObjects().submit(ctx, params, plan)
                print(f"{table}: {len(rows)} rows fixed")
    finally:
        ctx.lake.close()
    print("now run: uv run okf-validate kdb && uv run okf-ground kdb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
