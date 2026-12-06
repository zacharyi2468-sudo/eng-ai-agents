"""The kdb command: lake init, ingest, ask, history, export, and helpers.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError, export
from pydantic_ai.exceptions import AgentRunError, UsageLimitExceeded
from pydantic_ai.usage import UsageLimits

from . import ask, history, ingest, library, llm
from . import lake as KL


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument("--pages-per-chunk", type=int, help="pages per model call (default: kdb.toml, else 3)")
    i.add_argument("--max-pages", type=int, help="read only the first N pages (for a quick test)")
    i.add_argument("--held-out", action="store_true", help="allow the ingest-last paper (Submission 2 only)")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    a.add_argument("--no-open", action="store_true", help="with --show, write the images without opening them")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    h = sub.add_parser("history", help="list earlier questions, answers and citations")
    h.add_argument("id", nargs="?", type=int, help="show one entry in full")
    h.add_argument("--limit", type=int, default=20)
    sub.add_parser("status", help="count the rows of each table and list the papers ingested")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        elif args.cmd == "history":
            print(history.list_history(toml.absolute().parent, args.id, args.limit))
        elif args.cmd == "status":
            return _status(toml, root)
        else:
            return _ask(toml, root, args)
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except UsageLimitExceeded as e:
        print(f"kdb {name}: the question used up its token budget: {e}", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {e}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong, llm.Truncated,
            duckdb.Error, ValueError) as e:
        msg = "; ".join(e.messages) if isinstance(e, Failed) else str(e)
        print(f"kdb {name}: {msg}", file=sys.stderr)
        return 1
    return 0


def _toml_int(toml: Path, key: str, default: int) -> int:
    import tomllib
    return int(tomllib.loads(toml.read_text()).get(key, default))


def _ingest(toml: Path, root: Path, args) -> int:
    pdf = Path(args.pdf)
    if pdf.stem == library.HELD_OUT and not args.held_out:
        print(f"kdb ingest: {pdf.stem} is the ingest-last paper (LIBERO-Plus). Ingest it only for Submission 2, "
              "with --held-out.", file=sys.stderr)
        return 1
    if not pdf.exists():
        print(f"kdb ingest: there is no {pdf}", file=sys.stderr)
        return 1
    server = llm.load(toml)
    agent = ingest.make_agent(llm.model_from(server), root, server.settings(), server=server)
    ctx = KL.open_context(toml, root, model=server.cfg.model)
    ppc = args.pages_per_chunk or _toml_int(toml, "pages_per_chunk", 3)
    try:
        done = ingest.ingest(ctx, pdf, agent, server.context, pages_per_chunk=ppc, origin=args.origin,
                             project=toml.absolute().parent, max_pages=args.max_pages)
    finally:
        ctx.lake.close()
    by_table: dict[str, int] = {}
    for r in done.rows:
        by_table[r.split("/", 1)[0]] = by_table.get(r.split("/", 1)[0], 0) + 1
    print(f"{pdf.stem}: rows written: " + (", ".join(f"{n} {t}" for t, n in sorted(by_table.items())) or "none"))
    for note in done.notes:
        print(f"  note: {note}")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    return 1 if done.checked.errors else 0


def _ask(toml: Path, root: Path, args) -> int:
    server = llm.load(toml)
    guard.check(args.question, server.context)
    budget = _toml_int(toml, "ask_token_budget", 0)
    limits = UsageLimits(request_limit=_toml_int(toml, "ask_request_limit", 12),
                         total_tokens_limit=budget or None)
    ctx = KL.open_context(toml, root, model=server.cfg.model)
    project = toml.absolute().parent
    try:
        agent = ask.make_agent(llm.model_from(server), server.settings(), server=server)
        try:
            out, result = ask.answer(agent, ctx, args.question, limits)
        except UsageLimitExceeded as e:
            # the agent searched until its budget ran out without finding an answer: a refusal
            out, result = ask.Answer(answerable=False, note=f"The searches found no answer within the "
                                     f"question's budget ({e})."), None
        cites = ask.citations(ctx, out) if out.answerable else []
        print(ask.render(out, cites))
        saved = None
        if args.save:
            if not out.answerable:
                print("\n--save: nothing saved, because the question was not answerable from the kDB.")
            else:
                saved, errors = history.save(ctx, args.question, out, cites)
                print(f"\nsaved as {saved}")
                print("okf-validate and okf-ground: " + ("pass" if not errors else "; ".join(errors)))
        if args.show and cites:
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            made = history.show(ctx, cites, project / "show" / stamp, open_files=not args.no_open)
            print("\nhighlights:")
            for n, path in enumerate(made, 1):
                print(f"  [{n}] {path}")
            print(f"  annotated PDFs: {root / 'annotated'}")
        usage = None if result is None else (result.usage() if callable(result.usage) else result.usage)
        entry = history.record(project, ctx, args.question, out, cites, server.cfg.model, usage, saved)
        tokens = f"; tokens in {usage.input_tokens}, out {usage.output_tokens}" if usage else ""
        print(f"\n(history #{entry}{tokens})")
    finally:
        ctx.lake.close()
    return 0


def _status(toml: Path, root: Path) -> int:
    ctx = KL.open_context(toml, root)
    try:
        con = ctx.lake.con
        for t in ("papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses"):
            print(f"{t:13} {con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]}")
        print(f"snapshot      {ctx.lake.snapshot()}")
        done = {a for (a,) in con.execute("SELECT arxiv_id FROM papers").fetchall()}
        todo = [a for a in library.ORDER if a not in done]
        print(f"ingested      {len(done)}: {' '.join(sorted(done))}")
        print(f"to do         {len(todo)}: {' '.join(todo)}")
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
