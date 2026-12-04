"""Draft the Submission 2 findings report from the lake diff.

    uv run python scripts/findings.py <snapshot before> [<snapshot after>] [--git <rev before>]

<snapshot before> is the lake snapshot of Submission 1 (uv run kdb status prints the current one;
write it down before you ingest LIBERO-Plus). The draft goes to findings_draft.md: every row added,
changed or removed with the action that did it, every contested row with both sources, and the
kDB pages that changed. Read it, cut it to two pages, and add a sentence of "why" where it helps.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdbagent import lake as KL  # noqa: E402
from kdbagent import terms as T  # noqa: E402


def main(argv: list[str]) -> int:
    git = None
    if "--git" in argv:
        i = argv.index("--git")
        git = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        print(__doc__)
        return 2
    before = int(argv[0])
    if len(argv) > 1:
        after = int(argv[1])
    else:
        ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb")
        after = ctx.lake.snapshot()
        ctx.lake.close()
    diff = subprocess.run(["uv", "run", "okf-diff", "kdb", "--lake-config", "kdb.toml", "--snapshots", str(before),
                           str(after), "--json"], cwd=ROOT, capture_output=True, text=True)
    pages = None
    if git:
        pages = subprocess.run(["uv", "run", "okf-diff", "kdb", "--git", git, "HEAD"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
    ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb")
    try:
        con = ctx.lake.con
        terms = T.Terms.load(ctx.root)

        def label(iri):
            t = terms.by_iri.get(iri) if iri else None
            return t.label if t else (iri or "-")

        def row(table, iri):
            cur = con.execute(f'SELECT * FROM "{table}" WHERE iri = ?', [iri])
            names = [d[0] for d in cur.description]
            r = cur.fetchone()
            return dict(zip(names, r)) if r else None

        def source(ev):
            ev = json.loads(ev) if isinstance(ev, str) else (ev or [])
            out = []
            for e in ev:
                name = con.execute("SELECT name FROM kdb.media WHERE sha256 = ?", [e["sha256"]]).fetchone()
                what = f'"{e["quote"]}"' if e.get("quote") else f'value {e.get("value")}'
                out.append(f"{name[0] if name else e['sha256'][:10]} p.{e.get('page')}: {what}")
            return out

        titles = {}
        for t in ("models", "datasets", "papers"):
            for iri, title in con.execute(f'SELECT iri, title FROM "{t}"').fetchall():
                titles[iri] = title
        return _write(before, after, diff, pages, con, titles, row, source, label)
    finally:
        ctx.lake.close()


def _write(before, after, diff, pages, con, titles, row, source, label) -> int:
    report = json.loads(diff.stdout[diff.stdout.index("{"):])
    lines = [f"# Findings: ingest of LIBERO-Plus (arXiv 2510.13626)", "",
             f"Lake snapshots {before} (Submission 1) to {after} (Submission 2).", ""]
    counts = {t: {k: len(v[k]) for k in ("added", "changed", "removed")} for t, v in report["tables"].items()}
    lines += ["## Summary", "", "| table | added | changed | removed |", "|---|---|---|---|"]
    lines += [f"| {t} | {c['added']} | {c['changed']} | {c['removed']} |" for t, c in counts.items() if any(c.values())]
    lines += ["", "## Changed rows", ""]
    for table, v in report["tables"].items():
        if table == "kdb.media":
            continue
        for kind in ("added", "changed", "removed"):
            for item in v[kind]:
                r = row(table, item["iri"]) if kind != "removed" else None
                desc = item["iri"].rsplit("/", 1)[-1]
                why = ""
                if r and table == "results":
                    desc = (f"{titles.get(r['model'], r['model'])}: {r['value']} {r['metric']} on {label(r['suite'])}"
                            f"{', ' + label(r['perturbation']) if r.get('perturbation') else ''}")
                    why = "; ".join(source(r.get("evidence"))[:1])
                elif r and table in ("models", "datasets", "papers"):
                    desc = r.get("title") or desc
                    why = "new entity" if kind == "added" else "evidence from the new paper appended"
                elif r and table == "trained_on":
                    desc = f"{titles.get(r['model'])} trained on {titles.get(r['dataset'])} ({label(r['role'])})"
                    why = "; ".join(source(r.get("evidence"))[-1:])
                lines.append(f"- **{table} {kind}**: {desc}. {why} (action {', '.join(item.get('actions', []))})")
    lines += ["", "## Contested claims", ""]
    if True:
        for iri, claim, disputed in con.execute('SELECT iri, claim, disputed_by FROM "contested"').fetchall():
            c_iri, c_idx = claim.split("#evidence/")
            old = row("results", c_iri) or {}
            lines.append(f"- {iri.rsplit('/', 1)[-1]}: {titles.get(old.get('model'), '')} on {label(old.get('suite'))}: "
                         f"{old.get('value')} ({'; '.join(source(old.get('evidence'))[int(c_idx):int(c_idx) + 1])})")
            for d in disputed:
                d_iri, d_idx = d.split("#evidence/")
                new = row("results", d_iri) or {}
                lines.append(f"  - disputed by {new.get('value')} "
                             f"({'; '.join(source(new.get('evidence'))[int(d_idx):int(d_idx) + 1])})")
    if pages is not None:
        lines += ["", "## Changed kDB pages", "", "```", pages, "```"]
    (ROOT / "findings_draft.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {ROOT / 'findings_draft.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
