"""ask "<question>": answer from the lake alone, citing evidence for every sentence.

The ask agent has read-only tools: it searches entities by name, results by model and by ontology
term (a term includes its narrower terms), training links, contested claims, and can run a
read-only SQL query. Tool results are capped and say what they left out; quotes are returned only
when asked for. Every claim of the answer names a row and indexes into that row's evidence; the
output validator sends back a claim whose row or evidence entry does not exist. When the lake does
not hold the answer, the agent says so (answerable = false).
"""

from __future__ import annotations

import functools
import json
import re
import threading
from dataclasses import dataclass

from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools, ToolInputError
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.usage import UsageLimits

from . import llm
from . import registry as R
from . import terms as T

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot models using ONLY a knowledge base of
rows: papers, models, datasets, trained_on links (model, dataset, role), results (a number for a
model under conditions: task, benchmark, suite, embodiment, perturbation, trials, metric),
contested claims and saved analyses. Conditions are ontology terms; searching a term also finds its
narrower terms (LIBERO finds LIBERO-Long results).

How to work:
1. Find the rows with the search tools (find_entities, search_results, search_trained_on,
   contested_claims, sql). Prefer few, targeted calls.
2. For each row you will cite, call get_evidence to see its evidence entries.
3. Answer in short sentences. Each sentence is a claim naming ONE row iri and the indexes of that
   row's evidence entries that support it, and it states only what that row says. To compare two
   models, write one claim per model (each citing its own row), then a claim for the difference
   citing either row. Compare numbers only when their conditions match, and say what they are.
4. If the rows do not contain the answer, or only partly, set answerable to false and say in note
   what is missing. Never use outside knowledge, never guess numbers. If two or three searches
   find nothing relevant, stop searching and answer with answerable false.
"""


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing")


@dataclass
class AskDeps:
    ctx: Context
    tools: KdbTools
    terms: T.Terms
    _media: dict | None = None  # sha256 -> paper id, read once per question
    _titles: dict | None = None  # row iri -> title, read once per question

    @classmethod
    def of(cls, ctx: Context) -> AskDeps:
        return cls(ctx, KdbTools(ctx.root, ctx=ctx), T.Terms.load(ctx.root))

    def media(self) -> dict:
        if self._media is None:
            self._media = {sha: re.sub(r"\.pdf$", "", name or "") for sha, name in
                           self.ctx.lake.con.execute("SELECT sha256, name FROM kdb.media").fetchall()}
        return self._media


MAX_ROWS = 40


# Pydantic AI runs sync tools in worker threads, several at once when the model calls tools in
# parallel; the lake's DuckDB connection takes one call at a time, so tools take turns.
LAKE_LOCK = threading.RLock()


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with LAKE_LOCK:
            try:
                return fn(*args, **kwargs)
            except ToolInputError as e:
                raise ModelRetry(str(e)) from e
    return wrapped


def _capped(rows: list, limit: int) -> dict:
    out = {"rows": rows[:limit], "total": len(rows)}
    if len(rows) > limit:
        out["omitted"] = f"{len(rows) - limit} more rows; narrow the search or raise limit (max {MAX_ROWS * 2})"
    return out


def _con(deps: AskDeps):
    return deps.ctx.lake.con


def _query(deps: AskDeps, sql: str, args=()) -> list[dict]:
    cur = _con(deps).execute(sql, list(args))
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _label(deps: AskDeps, iri) -> str | None:
    t = deps.terms.by_iri.get(iri) if isinstance(iri, str) else None
    return t.label if t else iri


def _titles(deps: AskDeps) -> dict[str, str]:
    if deps._titles is None:
        out = {}
        for table in ("models", "datasets", "papers"):
            for r in _query(deps, f'SELECT iri, title FROM "{table}"'):
                out[r["iri"]] = r["title"]
        deps._titles = out
    return deps._titles


def _paper_of(deps: AskDeps, evidence) -> str | None:
    ev = json.loads(evidence) if isinstance(evidence, str) else (evidence or [])
    if not ev:
        return None
    return deps.media().get(ev[0].get("sha256"))


def resolve_model(deps: AskDeps, name: str) -> list[str]:
    """IRIs of models whose title or alias matches name (exactly, else by containment)."""
    if name.startswith(deps.ctx.iri_base):
        return [name]
    k = R.key(name)
    rows = _query(deps, 'SELECT iri, title, aliases FROM "models"')
    exact = [r["iri"] for r in rows if k in {R.key(n) for n in [r["title"], *(r["aliases"] or [])]}]
    if exact:
        return exact
    return [r["iri"] for r in rows if k and any(k in R.key(n) for n in [r["title"], *(r["aliases"] or [])])][:10]


def term_set(deps: AskDeps, label: str, kinds) -> set[str]:
    if label.startswith("https://"):
        return deps.terms.narrower(label)
    t = deps.terms.resolve(label, kinds)
    if t is None:
        raise ToolInputError(f"no term is called {label!r}; call list_terms to see the labels")
    return deps.terms.narrower(t.iri)


def make_agent(model, settings: dict | None = None, retries: int = 2, server: llm.Server | None = None):
    agent = Agent(model, deps_type=AskDeps, output_type=llm.output_spec(Answer, server), instructions=INSTRUCTIONS,
                  retries=retries, model_settings=settings or None)

    @agent.tool
    @_retry
    def find_entities(ctx: RunContext[AskDeps], name: str) -> dict:
        """Papers, models and datasets whose title or an alias contains name. Returns iri, table, title,
        aliases and description (no quotes)."""
        k = normalize_name(name)
        out = []
        for table in ("models", "datasets", "papers"):
            cols = "iri, title, aliases, description" if table != "papers" else "iri, title, arxiv_id"
            for r in _query(ctx.deps, f'SELECT {cols} FROM "{table}"'):
                names = [r.get("title") or "", *(r.get("aliases") or []), r.get("arxiv_id") or ""]
                if k and any(k in normalize_name(n) for n in names):
                    out.append({"table": table, **{c: v for c, v in r.items() if v not in (None, [], "")}})
        return _capped(out, 15)

    @agent.tool
    @_retry
    def search_results(ctx: RunContext[AskDeps], model: str | None = None, benchmark: str | None = None,
                       suite: str | None = None, task: str | None = None, embodiment: str | None = None,
                       perturbation: str | None = None, metric: str | None = None, paper: str | None = None,
                       limit: int = 30) -> dict:
        """Results rows filtered by model name and by term labels (each includes narrower terms). perturbation
        "none" keeps only unperturbed results. paper is an arXiv id. Returns the number, its metric and conditions."""
        d = ctx.deps
        rows = _query(d, 'SELECT iri, title, model, task, benchmark, suite, embodiment, perturbation, trials, '
                         'trials_reported, value, metric, evidence FROM "results"')
        if model:
            ms = set(resolve_model(d, model))
            if not ms:
                return {"rows": [], "total": 0, "note": f"no model matches {model!r}; try find_entities"}
            rows = [r for r in rows if r["model"] in ms]
        for col, label, kinds in (("benchmark", benchmark, ("benchmarks",)), ("suite", suite, ("benchmarks",)),
                                  ("task", task, ("tasks",)), ("embodiment", embodiment, ("embodiments",))):
            if label:
                allowed = term_set(d, label, kinds)
                rows = [r for r in rows if r[col] in allowed or (col == "benchmark" and r["suite"] in allowed)]
        if perturbation:
            if perturbation.lower() == "none":
                rows = [r for r in rows if not r["perturbation"]]
            else:
                allowed = term_set(d, perturbation, ("perturbations",))
                rows = [r for r in rows if r["perturbation"] in allowed]
        if metric:
            rows = [r for r in rows if metric.lower() in (r["metric"] or "").lower()]
        titles = _titles(d)
        out = []
        for r in rows:
            arxiv = _paper_of(d, r["evidence"])
            if paper and arxiv != paper:
                continue
            out.append({"iri": r["iri"], "model": titles.get(r["model"], r["model"]), "value": r["value"],
                        "metric": r["metric"], "task": _label(d, r["task"]), "benchmark": _label(d, r["benchmark"]),
                        "suite": _label(d, r["suite"]), "embodiment": _label(d, r["embodiment"]),
                        "perturbation": _label(d, r["perturbation"]),
                        "trials": r["trials"] if r["trials_reported"] else "not reported", "paper": arxiv})
        return _capped(out, max(1, min(limit, MAX_ROWS * 2)))

    @agent.tool
    @_retry
    def search_trained_on(ctx: RunContext[AskDeps], model: str | None = None, dataset: str | None = None,
                          role: str | None = None) -> dict:
        """Training links: which model was trained on which dataset, in which role (includes narrower roles)."""
        d = ctx.deps
        rows = _query(d, 'SELECT iri, model, dataset, role FROM "trained_on"')
        titles = _titles(d)
        if model:
            ms = set(resolve_model(d, model))
            rows = [r for r in rows if r["model"] in ms]
        if dataset:
            k = normalize_name(dataset)
            rows = [r for r in rows if k in normalize_name(titles.get(r["dataset"], ""))]
        if role:
            allowed = term_set(d, role, ("roles",))
            rows = [r for r in rows if r["role"] in allowed]
        return _capped([{"iri": r["iri"], "model": titles.get(r["model"]), "dataset": titles.get(r["dataset"]),
                         "role": _label(d, r["role"])} for r in rows], MAX_ROWS)

    @agent.tool
    @_retry
    def contested_claims(ctx: RunContext[AskDeps], about: str | None = None) -> dict:
        """Claims that other evidence disputes: each names the claim and the disputing evidence as
        <row iri>#evidence/<index>. about filters by text in the row iris."""
        rows = _query(ctx.deps, 'SELECT iri, claim, disputed_by FROM "contested"')
        if about:
            k = about.lower()
            rows = [r for r in rows if k in json.dumps(r).lower()]
        return _capped(rows, MAX_ROWS)

    @agent.tool
    @_retry
    def get_evidence(ctx: RunContext[AskDeps], iri: str) -> dict:
        """A row's columns and its evidence entries by index, with the quote or table value and the paper."""
        row = ctx.deps.tools.get_object(iri)
        if row is None:
            raise ToolInputError(f"there is no row {iri}")
        titles = _titles(ctx.deps)
        ev = row.pop("evidence", None) or []
        out = {k: (_label(ctx.deps, v) if isinstance(v, str) and v.startswith("https://kdb.aegean.ai/") else
                   titles.get(v, v) if isinstance(v, str) else v)
               for k, v in row.items() if v not in (None, [], "") and k not in ("team", "media")}
        out["evidence"] = [{"index": i, "paper": _paper_of(ctx.deps, [e]), "page": e.get("page"),
                            **({"quote": e["quote"]} if "quote" in e else {"value": e.get("value")})}
                           for i, e in enumerate(ev)][:12]
        if len(ev) > 12:
            out["omitted"] = f"{len(ev) - 12} more evidence entries"
        return out

    @agent.tool
    @_retry
    def list_terms(ctx: RunContext[AskDeps], kind: str) -> list[str]:
        """Labels of the ontology terms of one kind: tasks, benchmarks, embodiments, perturbations, models,
        collection or roles."""
        return ctx.deps.terms.labels(kind)[:120]

    @agent.tool
    @_retry
    def sql(ctx: RunContext[AskDeps], query: str) -> dict:
        """A read-only SELECT over the tables papers, models, datasets, trained_on, results, contested,
        computations and analyses. Condition columns hold term IRIs. At most 40 rows are returned."""
        q = query.strip().rstrip(";")
        if not re.match(r"(?is)^\s*(select|with)\b", q) or re.search(
                r"(?i)\b(insert|update|delete|drop|alter|create|attach|copy|pragma|install|load|call|set|export)\b", q):
            raise ToolInputError("only a single read-only SELECT query is allowed")
        try:
            rows = _query(ctx.deps, f"SELECT * FROM ({q}) AS q LIMIT {MAX_ROWS + 1}")
        except Exception as e:
            raise ToolInputError(f"the query failed: {e}")
        clean = [{k: (str(v)[:200] if v is not None else None) for k, v in r.items() if k != "evidence"} for r in rows]
        return _capped(clean, MAX_ROWS)

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[AskDeps], answer: Answer) -> Answer:
        with LAKE_LOCK:
            return _check_claims(ctx, answer)

    def _check_claims(ctx: RunContext[AskDeps], answer: Answer) -> Answer:
        if answer.answerable and not answer.claims:
            raise ModelRetry("answerable is true but there are no claims; cite rows, or set answerable to false")
        for c in answer.claims:
            row = ctx.deps.tools.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            entries = row.get("evidence") or []
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
        return answer

    return agent


def answer(agent, ctx: Context, question: str, usage_limits: UsageLimits | None = None):
    """The answer and the run result (for its usage)."""
    result = agent.run_sync(question, deps=AskDeps.of(ctx), usage_limits=usage_limits)
    return result.output, result


def citations(ctx: Context, ans: Answer) -> list[dict]:
    """Each cited evidence entry with its row, paper and page, in the order the claims cite them."""
    kt = KdbTools(ctx.root, ctx=ctx)
    out = []
    for n, c in enumerate(ans.claims):
        row = kt.get_object(c.object) or {}
        ev = row.get("evidence") or []
        for i in c.evidence:
            e = ev[i]
            media = ctx.lake.con.execute("SELECT name FROM kdb.media WHERE sha256 = ?", [e["sha256"]]).fetchone()
            out.append({"claim": n, "row": c.object, "title": row.get("title") or c.object.rsplit("/", 1)[1],
                        "index": i, "paper": media[0] if media else e["sha256"][:12], **e})
    return out


def render(ans: Answer, cites: list[dict]) -> str:
    if not ans.answerable:
        return "The knowledge base does not contain the answer." + (f"\n{ans.note}" if ans.note else "")
    lines, refs = [], {}
    for n, c in enumerate(ans.claims):
        nums = []
        for cite in [x for x in cites if x["claim"] == n]:
            k = (cite["row"], cite["index"])
            refs.setdefault(k, (len(refs) + 1, cite))
            nums.append(refs[k][0])
        lines.append(f"{c.text} " + "".join(f"[{x}]" for x in nums))
    out = [" ".join(lines), "", "Evidence:"]
    for num, cite in refs.values():
        what = f'"{cite["quote"]}"' if cite.get("quote") else f'table value {cite.get("value")}'
        out.append(f"[{num}] {cite['title']} - {cite['paper']} p.{cite['page']}: {what}")
    if ans.note:
        out += ["", ans.note]
    return "\n".join(out)
