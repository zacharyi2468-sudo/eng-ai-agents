"""Fix name-cell evidence (a model or dataset named only in a table) that okf-ground cannot find.

A few names were located with gaps allowed ("Prefix CA" printed with odd spacing), but okf-ground
looks a value up without gaps, so it reported ground.bbox and ground.highlight errors. For each such
entry this script finds the name on the same page the way okf-ground does (else its longest word),
moves the bbox there, highlights it and patches the row. No model calls.

    uv run python scripts/fix_name_evidence.py
"""

import sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects  # noqa: E402
from kdb_tools.annotate import highlight  # noqa: E402
from kdb_tools.locate import find_quote  # noqa: E402
from kdb_tools.media import sha256_of  # noqa: E402
from kdb_tools.seed import already_highlighted  # noqa: E402

from kdbagent import lake as KL  # noqa: E402
from kdbagent import registry as R  # noqa: E402


def inside(span, bbox, slack=2.0):
    return (span[0] >= bbox[0] - slack and span[1] >= bbox[1] - slack
            and span[2] <= bbox[2] + slack and span[3] <= bbox[3] + slack)


def main() -> int:
    ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb")
    try:
        names = {sha: n for sha, n in ctx.lake.con.execute("SELECT sha256, name FROM kdb.media").fetchall()}
        marks: dict[str, list] = {}
        for table in ("models", "datasets"):
            fixed = []
            for row in R.rows(ctx, table):
                ev, changed = row.get("evidence") or [], False
                for e in ev:
                    if "value" not in e or not e.get("bbox") or not names.get(e["sha256"]):
                        continue
                    pdf = ROOT / "kdb" / "papers" / names[e["sha256"]]
                    if not pdf.exists():
                        continue
                    with pdfplumber.open(pdf) as doc:
                        page = doc.pages[e["page"] - 1]
                        spans = find_quote(page, str(e["value"]))
                        if any(inside(s, e["bbox"]) for s in spans):
                            continue  # okf-ground finds it already
                        value, span = str(e["value"]), (spans[0] if spans else None)
                        if span is None:  # the longest word of the name, near where it was found
                            for word in sorted(str(e["value"]).split(), key=len, reverse=True):
                                ws = find_quote(page, word)
                                near = [s for s in ws if inside(s, e["bbox"], slack=4)] or ws
                                if near:
                                    value, span = word, near[0]
                                    break
                    if span is None:
                        print(f"could not fix {row['iri']}: {e['value']!r} is not on page {e['page']}")
                        continue
                    e["value"], e["bbox"] = value, [round(v, 2) for v in span]
                    marks.setdefault(names[e["sha256"]], []).append((e["page"], value, table, e["bbox"]))
                    changed = True
                if changed:
                    fixed.append({"iri": row["iri"], "evidence": ev})
            if fixed:
                params = {"class_iri": R.CLASS[table], "rows": fixed}
                UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
                print(f"{table}: fixed {len(fixed)} rows: " + ", ".join(r["iri"].rsplit("/", 1)[1] for r in fixed))
        for name, ms in marks.items():
            dst = ROOT / "kdb" / "annotated" / name
            todo = [m for m in ms if not already_highlighted(dst, m[0], m[3])]
            if todo:
                highlight(ROOT / "kdb" / "papers" / name, dst, todo)
            RegisterMedia().submit(ctx, {"path": f"annotated/{name}", "origin": "highlights by fix_name_evidence",
                                         "annotates": sha256_of((ROOT / "kdb" / "papers" / name).read_bytes())})
    finally:
        ctx.lake.close()
    print("now run: uv run okf-validate kdb && uv run okf-ground kdb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
