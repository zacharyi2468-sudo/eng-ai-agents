"""Build the kDB from the 30 papers, one ingest at a time. Safe to stop and run again: papers
already in the lake are skipped.

    uv run python scripts/build_all.py            # all 30, in library order
    uv run python scripts/build_all.py 2406.09246 # just these

After each paper it commits kdb/ and ontology-ext/ in your course repository, runs okf-validate and okf-ground, and
appends everything to build.log. It never ingests LIBERO-Plus (2510.13626): that is Submission 2.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdbagent.library import HELD_OUT, ORDER, PAPERS  # noqa: E402

LOG = ROOT / "build.log"


def run(cmd, **kw):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)
    with LOG.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n{p.stdout}{p.stderr}")
    return p


def ingested() -> set[str]:
    import duckdb  # noqa: F401  (the kdb package opens the lake)
    from kdbagent import lake as KL
    ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb")
    try:
        return {a for (a,) in ctx.lake.con.execute("SELECT arxiv_id FROM papers").fetchall()}
    finally:
        ctx.lake.close()


def commit(message: str) -> None:
    """Commit the kDB and the ontology extensions in the git repository that holds this folder."""
    subprocess.run(["git", "add", "kdb", "ontology-ext"], cwd=ROOT, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", message, "--", "kdb", "ontology-ext"], cwd=ROOT, capture_output=True)


def main() -> int:
    wanted = sys.argv[1:] or ORDER
    if HELD_OUT in wanted:
        print("LIBERO-Plus (2510.13626) is ingested only for Submission 2: uv run kdb ingest "
              "kdb/papers/2510.13626.pdf --held-out")
        wanted = [a for a in wanted if a != HELD_OUT]
    done = ingested()
    for n, arxiv in enumerate(wanted, 1):
        if arxiv in done:
            print(f"[{n}/{len(wanted)}] {arxiv} {PAPERS[arxiv][0]}: already ingested")
            continue
        pdf = ROOT / "kdb" / "papers" / f"{arxiv}.pdf"
        if not pdf.exists():
            print(f"[{n}/{len(wanted)}] {arxiv}: missing {pdf}; run scripts/get_papers.py")
            continue
        start = time.time()
        print(f"[{n}/{len(wanted)}] {arxiv} {PAPERS[arxiv][0]}: ingesting...", flush=True)
        p = subprocess.run(["uv", "run", "kdb", "ingest", str(pdf)], cwd=ROOT, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(p.stdout)
        with LOG.open("a") as f:
            f.write(f"\n=== {arxiv} {PAPERS[arxiv][0]} (exit {p.returncode}, {time.time() - start:.0f}s)\n{p.stdout}")
        if "rows written" not in p.stdout:
            print(f"    ingest of {arxiv} failed (see build.log). Stopping so you can look; run again to resume.")
            return 1
        commit(f"ingest {arxiv} {PAPERS[arxiv][0]}")
        v = run(["uv", "run", "okf-validate", "kdb"])
        g = run(["uv", "run", "okf-ground", "kdb"])
        print(f"    {time.time() - start:.0f}s; okf-validate exit {v.returncode}, okf-ground exit {g.returncode}")
    print("done. Check: uv run kdb status ; uv run okf-validate kdb ; uv run okf-ground kdb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
