"""ingest <pdf>: read one paper and add what it says to the lake.

1. Register the PDF with RegisterMedia.
2. Read it a few pages at a time as numbered segments with positions (paper.py). Two-column pages
   are read column by column, so side-by-side tables stay apart. Pages of references are skipped.
3. The extraction agent returns typed facts: models, datasets, trained_on links, results read
   from table rows, and new ontology terms. Every quote is looked up on its page with find_quote
   and every table value in its segment; failures go back to the model with the reason, and what
   still fails after the last retry is dropped. Nothing unverified is written.
4. write_rows resolves names ("Ours" becomes the model the paper presents; a name the lake knows
   links to its row), adds missing terms to the team's extension ontology, highlights every quote
   and value in annotated/<arxiv-id>.pdf, registers that copy, and writes rows with UpsertObjects
   after a dry run. A result that disagrees with one another paper reported under the same
   conditions gets a contested row; the older claim is kept.
5. okf-validate and okf-ground run on the rows just written.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pdfplumber
from kdb_tools import guard
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.agent import Quote
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote
from kdb_tools.media import sha256_of
from kdb_tools.seed import already_highlighted
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from . import library, llm
from . import paper as P
from . import registry as R
from . import terms as T

# --- what the model returns ---


class ModelFact(Quote):
    name: str = Field(description="the model's name as the paper writes it, such as OpenVLA or RT-2-X")
    aliases: list[str] = Field(default_factory=list, description="other names the paper uses for the SAME model, "
                               "not for variants or sizes")
    description: str = Field(description="one sentence in your own words about the model, supported by the quote")
    introduced_here: bool = Field(default=False, description="true only if this paper introduces this model")
    is_vla: bool = Field(default=False, description="true if it is a vision-language-action model")


class DatasetFact(Quote):
    name: str = Field(description="the dataset's name as the paper writes it")
    aliases: list[str] = Field(default_factory=list)
    description: str = Field(description="one sentence in your own words about the dataset, supported by the quote")
    collection: list[str] = Field(description="how its data was collected: labels from the COLLECTION list")
    introduced_here: bool = Field(default=False, description="true only if this paper introduces this dataset")


class TrainedOnFact(Quote):
    model: str = Field(description="the model that was trained")
    dataset: str = Field(description="the dataset it was trained on")
    role: str = Field(description="a label from the ROLE list: what the model used the dataset for")


class ResultFact(BaseModel):
    model: str = Field(description="the model exactly as its table row or sentence names it, such as 'Ours' or 'Octo'")
    segment: str = Field(description="the id of the segment that holds the value, such as 6.14")
    value: str = Field(description="the number exactly as printed in that segment, such as 76.5")
    occurrence: int = Field(default=1, description="which match in the segment, when the same number appears twice")
    metric: str = Field(description="what the number measures, such as success rate (%) or average length")
    task: str = Field(default="Robot manipulation", description="a TASK label")
    benchmark: str = Field(description="a BENCHMARK label, or the name of a new term you add to new_terms")
    suite: str = Field(default="", description="a BENCHMARK label for the suite, such as LIBERO-Long; leave "
                       "empty when the benchmark has no suites")
    embodiment: str = Field(description="an EMBODIMENT label: the robot the result was measured on")
    perturbation: str | None = Field(default=None, description="a PERTURBATION label, when the result was "
                                     "measured under one")
    trials: int | None = Field(default=None, description="number of evaluation trials, only if the paper states it")


class TermFact(Quote):
    kind: Literal["tasks", "benchmarks", "embodiments", "perturbations"]
    label: str = Field(description="the term's preferred name")
    alt_labels: list[str] = Field(default_factory=list)
    broader: str | None = Field(default=None, description="label of the broader term, such as the benchmark a "
                                "suite belongs to")
    scope: str = Field(description="one sentence in your own words defining the term, supported by the quote")


class ChunkFacts(BaseModel):
    models: list[ModelFact] = Field(default_factory=list)
    datasets: list[DatasetFact] = Field(default_factory=list)
    trained_on: list[TrainedOnFact] = Field(default_factory=list)
    results: list[ResultFact] = Field(default_factory=list)
    new_terms: list[TermFact] = Field(default_factory=list)


# kept for the starter's tests and for anyone extending the old shape
class Fact(Quote):
    entity: str
    kind: Literal["model", "dataset", "benchmark"]
    sentence: str


INSTRUCTIONS = """\
You read pages of a research paper about vision-language-action (VLA) robot models and extract
facts for a knowledge base. Each page is given as numbered segments: "[6.14] text" is segment 14 of
page 6. On two-column pages the left column comes before the right one. " | " separates table cells.

Return:
- models: each model the pages describe or evaluate, with one quote that says something about it.
- datasets: each dataset used or introduced, with a quote and how it was collected (COLLECTION labels).
- trained_on: each statement that a model was trained, pretrained, fine-tuned or co-trained on a
  dataset, with the quote that says so and a ROLE label.
- results: each number in a results table (and in result sentences) for a model under stated
  conditions. Give the segment id that holds the number and the number exactly as printed. Read the
  table's caption and column headers to fill in metric, benchmark, suite, task, embodiment,
  perturbation and trials. One entry per number. Skip numbers that are not results (hyperparameters,
  dataset sizes, years).
- new_terms: when a result's benchmark, suite, task, robot or perturbation is not in the lists
  below, add it here with a quote from these pages that defines or names it, and use its label in
  the result. Simulated benchmarks and real-robot evaluations both count as benchmarks; for a
  real-world evaluation name it after the paper's setup, such as "BridgeData V2 real-world evaluation".

Rules:
- Every quote is one sentence (or a clause of one) copied word for word from ONE segment run of the
  page you name, never spliced from two columns. Keep quotes short: 8 to 40 words.
- Name a model the paper presents as its own ("Ours", "our method") by that model's name when the
  pages give it; otherwise write "Ours".
- Use labels from the lists exactly. Do not invent numbers. Return empty lists when the pages have
  nothing (for example, related work only).
"""


def instructions(terms: T.Terms) -> str:
    def block(name, kinds):
        labels = sorted({t.label for t in terms.by_iri.values() if t.kind in kinds})
        return f"{name}: " + "; ".join(labels)
    return "\n".join([INSTRUCTIONS,
                      block("TASK", ("tasks",)), block("BENCHMARK", ("benchmarks",)),
                      block("EMBODIMENT", ("embodiments",)), block("PERTURBATION", ("perturbations",)),
                      block("COLLECTION", ("collection",)), block("ROLE", ("roles",))])


# --- the chunk agent ---


@dataclass
class ChunkDeps:
    pdf: Path
    pages: list[int]
    views: dict[int, P.PageView]
    terms: T.Terms
    pending_terms: set[str] = field(default_factory=set)  # normalized labels proposed in earlier chunks


COND_KINDS = {"task": ("tasks",), "benchmark": ("benchmarks",), "suite": ("benchmarks",),
              "embodiment": ("embodiments",), "perturbation": ("perturbations",)}


def problems(deps: ChunkDeps, out: ChunkFacts) -> tuple[list[str], ChunkFacts]:
    """What is wrong with the output, and the output with every wrong item dropped."""
    msgs: list[str] = []
    with pdfplumber.open(deps.pdf) as doc:
        def quote_ok(q: Quote, what: str) -> bool:
            if q.page not in deps.pages:
                msgs.append(f"{what}: page {q.page} is not one of the pages you were given ({deps.pages})")
                return False
            if not find_quote(doc.pages[q.page - 1], q.quote):
                msgs.append(f"{what}: {q.quote!r} is not on page {q.page} word for word (or it crosses columns)")
                return False
            return True

        new_keys = {T.normalize_name(t.label) for t in out.new_terms} | deps.pending_terms
        for t in out.new_terms:
            new_keys |= {T.normalize_name(a) for a in t.alt_labels}

        def label_ok(label: str | None, kinds) -> bool:
            if not label:
                return False
            return deps.terms.resolve(label, kinds) is not None or T.normalize_name(label) in new_keys

        keep = ChunkFacts()
        keep.new_terms = [t for t in out.new_terms if quote_ok(t, f"new term {t.label}")]
        keep.models = [m for m in out.models if m.name.strip() and quote_ok(m, f"model {m.name}")]
        datasets = []
        for d in out.datasets:
            bad = [c for c in d.collection if deps.terms.resolve(c, ("collection",)) is None]
            if not d.collection or bad:
                msgs.append(f"dataset {d.name}: collection {bad or '[]'} must be labels from the COLLECTION list")
                d = d.model_copy(update={"collection": [c for c in d.collection if c not in bad]})
                if not d.collection:
                    continue
            if quote_ok(d, f"dataset {d.name}"):
                datasets.append(d)
        keep.datasets = datasets
        for t in out.trained_on:
            if deps.terms.resolve(t.role, ("roles",)) is None:
                msgs.append(f"trained_on {t.model}/{t.dataset}: role {t.role!r} is not a label from the ROLE list")
            elif quote_ok(t, f"trained_on {t.model}/{t.dataset}"):
                keep.trained_on.append(t)
        for r in out.results:
            where = f"result {r.model} {r.value} in segment {r.segment}"
            page = int(r.segment.split(".")[0]) if re.fullmatch(r"\d+\.\d+", r.segment.strip()) else None
            if page not in deps.pages:
                msgs.append(f"{where}: segment {r.segment!r} is not on the pages you were given")
                continue
            if P.locate_value(deps.views[page], r.segment.strip(), r.value, r.occurrence) is None:
                msgs.append(f"{where}: the number {r.value!r} is not in segment {r.segment}")
                continue
            unknown = [f"{c} {getattr(r, c)!r}" for c in ("benchmark", "embodiment")
                       if not label_ok(getattr(r, c), COND_KINDS[c])]
            unknown += [f"{c} {getattr(r, c)!r}" for c in ("suite", "perturbation")
                        if getattr(r, c) and not label_ok(getattr(r, c), COND_KINDS[c])]
            if unknown:
                msgs.append(f"{where}: {', '.join(unknown)} is not a label from the lists; use a listed label or "
                            "add the term to new_terms with a quote that names it")
                continue
            keep.results.append(r)
    return msgs, keep


def make_agent(model, root: Path | None = None, settings: dict | None = None, retries: int = 2,
               server: llm.Server | None = None) -> Agent[ChunkDeps, ChunkFacts]:
    agent = Agent(model, deps_type=ChunkDeps, output_type=llm.output_spec(ChunkFacts, server), retries=retries, model_settings=settings or None)

    @agent.instructions
    def _instructions(ctx: RunContext[ChunkDeps]) -> str:
        return instructions(ctx.deps.terms)

    @agent.output_validator
    def evidence_is_where_it_says(ctx: RunContext[ChunkDeps], out: ChunkFacts) -> ChunkFacts:
        msgs, kept = problems(ctx.deps, out)
        if msgs and ctx.retry < ctx.max_retries:
            raise ModelRetry("Some items are wrong. Fix or drop them and return everything again:\n- " +
                             "\n- ".join(msgs[:25]))
        return kept  # after the last retry, what still fails is dropped

    return agent


# --- reading the paper ---

REF_LINE = re.compile(r"(arXiv|Proceedings|Conference|Journal|et al\.|In [A-Z][a-z]+ |pp\.|doi|\b(19|20)\d{2}[a-z]?\.)")


def is_references(view: P.PageView, previous_was: bool) -> bool:
    texts = [s.text for s in view.segments]
    if not texts:
        return True
    hits = sum(1 for t in texts if REF_LINE.search(t))
    heading = any(re.fullmatch(r"(\d+\s*)?(References|Bibliography|REFERENCES)", t.strip()) for t in texts)
    appendix = any(re.match(r"^(Appendix|APPENDIX|[A-H]\s+[A-Z][a-z]+)", t.strip()) for t in texts[:6])
    ratio = hits / len(texts)
    if heading and ratio > 0.25:
        return True
    return previous_was and ratio > 0.35 and not appendix


def chunks(views: list[P.PageView], pages_per_chunk: int, max_pages: int | None = None) -> list[list[int]]:
    keep, prev = [], False
    for v in views:
        prev = is_references(v, prev)
        if not prev and v.segments:
            keep.append(v.number)
    if max_pages:
        keep = keep[:max_pages]
    return [keep[i:i + pages_per_chunk] for i in range(0, len(keep), pages_per_chunk)]


@dataclass
class Paper:
    pdf: Path
    sha256: str

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem


@dataclass
class Ingested:
    paper: Paper
    facts: list  # (pages, ChunkFacts)
    rows: list[str]
    checked: Checked = field(default_factory=Checked)
    notes: list[str] = field(default_factory=list)


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    pdf = Path(pdf).absolute()
    arxiv = pdf.stem
    default = f"https://arxiv.org/abs/{arxiv}{library.PAPERS[arxiv][1]}" if arxiv in library.PAPERS else \
        f"https://arxiv.org/abs/{arxiv}"
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or default})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def prompt_for(paper: Paper, title: str, pages: list[int], views: dict[int, P.PageView], reg: R.Registry,
               presented: list[str]) -> str:
    known_m = ", ".join(reg.names("models", 120)) or "none yet"
    known_d = ", ".join(reg.names("datasets", 80)) or "none yet"
    head = [f"Paper: arXiv {paper.arxiv_id}, \"{title}\"."]
    if presented:
        head.append(f"This paper presents: {', '.join(presented)}.")
    head.append(f"Models already in the knowledge base (reuse these names when they match): {known_m}.")
    head.append(f"Datasets already in the knowledge base: {known_d}.")
    return "\n".join(head) + "\n\n" + "\n\n".join(views[n].render() for n in pages)


def extract(agent, deps: ChunkDeps, prompt: str, server_context: int, log=print) -> ChunkFacts:
    """One chunk; a chunk too large for the context, or one the server cut, is read a page at a time."""
    instr = instructions(deps.terms)
    try:
        return llm.guarded_run(agent, prompt, server_context, instr, deps=deps).output
    except (guard.PromptTooLong, llm.Truncated) as e:
        if len(deps.pages) == 1:
            log(f"  page {deps.pages[0]} skipped: {e}")
            return ChunkFacts()
        log(f"  pages {deps.pages}: {e}; reading one page at a time")
        out = ChunkFacts()
        head = prompt.split("\n\n=== page ")[0]
        for n in deps.pages:
            sub = ChunkDeps(deps.pdf, [n], deps.views, deps.terms, deps.pending_terms)
            got = extract(agent, sub, head + "\n\n" + deps.views[n].render(), server_context, log)
            for name in ChunkFacts.model_fields:
                getattr(out, name).extend(getattr(got, name))
        return out


def ingest(ctx: Context, pdf: Path, agent, context: int, pages_per_chunk: int = 3, origin: str | None = None,
           project: Path | None = None, max_pages: int | None = None, log=print) -> Ingested:
    paper = register(ctx, pdf, origin)
    project = Path(project) if project else Path(ctx.root).parent
    views_list = P.read_pdf(paper.pdf)
    views = {v.number: v for v in views_list}
    title = P.title_of(paper.pdf)
    reg = R.Registry(ctx)
    terms = T.Terms.load(ctx.root)
    pending: set[str] = set()
    presented: list[str] = []
    facts: list[tuple[list[int], ChunkFacts]] = []
    plan = chunks(views_list, pages_per_chunk, max_pages)
    log(f"{paper.arxiv_id}: {len(views_list)} pages, reading {sum(map(len, plan))} in {len(plan)} chunks")
    for pages in plan:
        deps = ChunkDeps(paper.pdf, pages, views, terms, pending)
        prompt = prompt_for(paper, title, pages, views, reg, presented)
        out = None
        for attempt in range(3):
            try:
                out = extract(agent, deps, prompt, context, log)
                break
            except Exception as e:  # one bad chunk must not lose the paper
                from pydantic_ai.exceptions import UnexpectedModelBehavior
                if not isinstance(e, UnexpectedModelBehavior):
                    raise
                first = str(e).splitlines()[0][:160]
                if attempt < 2:
                    log(f"  pages {pages}: the model gave no usable answer ({first}); trying again")
                    time.sleep(20 * (attempt + 1))
                else:
                    log(f"  pages {pages}: the model gave no usable answer ({first}); skipped")
        out = out or ChunkFacts()
        for t in out.new_terms:
            pending.add(T.normalize_name(t.label))
        for m in out.models + out.datasets:
            if m.introduced_here and m.name not in presented and not R.is_self_reference(m.name):
                presented.append(m.name)
        facts.append((pages, out))
        log(f"  pages {pages}: {len(out.models)} models, {len(out.datasets)} datasets, "
            f"{len(out.trained_on)} trained_on, {len(out.results)} results, {len(out.new_terms)} new terms")
    w = Writer(ctx, paper, title, views, project, log)
    rows = w.write(facts, presented)
    return Ingested(paper, facts, rows, check(ctx, rows), w.notes)


def check(ctx: Context, rows: list[str]) -> Checked:
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


def write_rows(ctx: Context, paper: Paper, facts) -> list[str]:
    """Write rows for facts (a list of (pages, ChunkFacts)). Kept as a function for scripts and tests."""
    views = {v.number: v for v in P.read_pdf(paper.pdf)}
    return Writer(ctx, paper, P.title_of(paper.pdf), views, Path(ctx.root).parent).write(facts, [])


# --- writing rows ---


def _bbox_union(boxes: list[list[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _short(h: str) -> str:
    return hashlib.sha1(h.encode()).hexdigest()[:10]


class Writer:
    def __init__(self, ctx: Context, paper: Paper, title: str, views: dict[int, P.PageView], project: Path, log=print):
        self.ctx, self.paper, self.title, self.views, self.project = ctx, paper, title, views, project
        self.log = log
        self.base = ctx.iri_base
        self.marks: list[tuple] = []  # (page, text, comment, bbox) to highlight
        self.notes: list[str] = []

    # evidence ------------------------------------------------------------
    def quote_ref(self, q: Quote, comment: str) -> dict | None:
        with pdfplumber.open(self.paper.pdf) as doc:
            if not 1 <= q.page <= len(doc.pages):
                return None
            boxes = find_quote(doc.pages[q.page - 1], q.quote)
        if not boxes:
            return None
        bbox = boxes[0]
        self.marks.append((q.page, q.quote, comment, bbox))
        return {"sha256": self.paper.sha256, "page": q.page, "bbox": bbox, "quote": q.quote}

    def value_ref(self, segment: str, value: str, occurrence: int, comment: str) -> dict | None:
        page = int(segment.split(".")[0])
        found = P.locate_value(self.views[page], segment, value, occurrence)
        if found is None:
            return None
        text, bbox = found
        with pdfplumber.open(self.paper.pdf) as doc:
            spans = find_quote(doc.pages[page - 1], text)
        span = next((s for s in spans if _inside(s, bbox)), None)
        if span is None:
            return None
        bbox = [round(v, 2) for v in span]  # the value's own box, not its word's ("84.7" in "84.7±1.2")
        if comment:
            self.marks.append((page, text, comment, bbox))
        return {"sha256": self.paper.sha256, "page": page, "bbox": bbox, "value": text}

    def name_ref(self, segment: str, name: str, comment: str) -> dict | None:
        page = int(segment.split(".")[0])
        found = P.locate_name(self.views[page], segment, name)
        if found is None:
            return None
        text, bbox = found
        with pdfplumber.open(self.paper.pdf) as doc:
            spans = find_quote(doc.pages[page - 1], text)  # as okf-ground looks it up
        span = next((s for s in spans if _inside(s, bbox)), None)
        if span is None:
            return None
        bbox = [round(v, 2) for v in span]
        self.marks.append((page, text, comment, bbox))
        return {"sha256": self.paper.sha256, "page": page, "bbox": bbox, "value": text}

    # names ---------------------------------------------------------------
    def write(self, facts: list[tuple[list[int], ChunkFacts]], presented: list[str]) -> list[str]:
        ctx = self.ctx
        all_ = ChunkFacts()
        for _, f in facts:
            for name in ChunkFacts.model_fields:
                getattr(all_, name).extend(getattr(f, name))

        # 1. new terms, seeded before anything cites them
        terms = T.Terms.load(ctx.root)
        # only terms a result actually uses (and the broader terms those need) go into the ontology
        used = {T.normalize_name(getattr(r, c) or "") for r in all_.results for c in COND_KINDS}
        wanted = [t for t in all_.new_terms
                  if {T.normalize_name(x) for x in [t.label, *t.alt_labels]} & used]
        parents = {T.normalize_name(t.broader or "") for t in wanted}
        wanted += [t for t in all_.new_terms if t not in wanted and T.normalize_name(t.label) in parents]
        new = [T.NewTerm(t.kind, t.label.strip(), t.alt_labels, t.broader, t.quote, t.page, t.scope)
               for t in wanted if t.label.strip()]
        if new:
            added = T.add_terms(ctx, self.project, terms, self.paper.arxiv_id, new)
            if added:
                self.log(f"  added terms: {', '.join(added)}")
            terms = T.Terms.load(ctx.root)
        self.terms = terms
        reg = R.Registry(ctx)
        self.reg = reg
        presented_model = next((m.name for m in all_.models if m.introduced_here and not R.is_self_reference(m.name)),
                               None)
        if presented_model is None and presented:
            presented_model = presented[0]

        def resolve_self(name: str) -> str:
            if R.is_self_reference(name) and presented_model:
                return presented_model
            return re.sub(r"\s*\((ours)\)\s*$", "", name.strip(), flags=re.I)

        model_rows: dict[str, dict] = {}  # iri -> row to upsert
        dataset_rows: dict[str, dict] = {}
        new_names: dict[str, str] = {}  # key -> iri for rows made in this ingest

        def model_iri(name: str, create_with: dict | None = None, description: str | None = None,
                      aliases=(), is_vla=False, introduced=False) -> str | None:
            name = resolve_self(name)
            if not name or R.is_self_reference(name):
                return None
            k = next((x for x in R.keys(name) if x in new_names), R.key(name))
            if k in new_names:
                iri = new_names[k]
                if iri in model_rows:
                    return iri
                return iri if iri.startswith(self.base + "models/") else None
            existing = reg.find(name)
            if existing:
                if not existing.startswith(self.base + "models/"):
                    return None  # the name belongs to a paper or dataset
                if introduced and create_with is not None:
                    old = reg.rows[existing]
                    ev = list(old.get("evidence") or [])
                    if not any(e.get("sha256") == self.paper.sha256 for e in ev):
                        row = {"iri": existing, "evidence": ev + [create_with]}
                        if description:
                            row["description"] = description
                        if is_vla:
                            row["model_class"] = self.vla_class()
                        model_rows[existing] = row
                new_names[k] = existing
                return existing
            if create_with is None:
                return None
            iri = self.base + "models/" + T.slugify(name)
            if iri in reg.rows or any(iri == v for v in new_names.values()):
                iri += "-" + _short(name)
            row = {"iri": iri, "title": name, "aliases": self.free_aliases(aliases, name, new_names),
                   "evidence": [create_with]}
            if description:
                row["description"] = description
            if is_vla:
                row["model_class"] = self.vla_class()
            model_rows[iri] = row
            new_names[k] = iri
            for a in row["aliases"]:
                new_names[R.key(a)] = iri
            return iri

        # 2. models with their own quotes
        for m in all_.models:
            ref = self.quote_ref(m, f"model:{T.slugify(resolve_self(m.name))}")
            if ref is None:
                continue
            model_iri(m.name, ref, m.description, m.aliases, m.is_vla, m.introduced_here)

        # 3. datasets
        def dataset_iri(name: str, create: DatasetFact | None = None) -> str | None:
            name = name.strip()
            k = R.key(name)
            if not k:
                return None
            if k in new_names:
                iri = new_names[k]
                return iri if iri.startswith(self.base + "datasets/") else None
            existing = reg.find(name)
            if existing:
                if not existing.startswith(self.base + "datasets/"):
                    return None
                new_names[k] = existing
                if create is not None and create.introduced_here:
                    old = reg.rows[existing]
                    ev = list(old.get("evidence") or [])
                    if not any(e.get("sha256") == self.paper.sha256 for e in ev):
                        ref = self.quote_ref(create, f"dataset:{T.slugify(name)}")
                        if ref:
                            dataset_rows[existing] = {"iri": existing, "evidence": ev + [ref]}
                return existing
            if create is None:
                return None
            collection = [t.iri for c in create.collection if (t := self.terms.resolve(c, ("collection",)))]
            if not collection:
                return None
            ref = self.quote_ref(create, f"dataset:{T.slugify(name)}")
            if ref is None:
                return None
            iri = self.base + "datasets/" + T.slugify(name)
            if iri in reg.rows:
                iri += "-" + _short(name)
            dataset_rows[iri] = {"iri": iri, "title": name, "aliases": self.free_aliases(create.aliases, name, new_names),
                                 "description": create.description, "collection": sorted(set(collection)),
                                 "evidence": [ref]}
            new_names[k] = iri
            for a in dataset_rows[iri]["aliases"]:
                new_names[R.key(a)] = iri
            return iri

        for d in all_.datasets:
            dataset_iri(d.name, d)

        # 4. trained_on
        trained_rows: dict[str, dict] = {}
        for t in all_.trained_on:
            role = self.terms.resolve(t.role, ("roles",))
            ref = self.quote_ref(t, f"trained-on:{T.slugify(t.model)}/{T.slugify(t.dataset)}")
            if role is None or ref is None:
                continue
            m = model_iri(t.model, ref)
            d = dataset_iri(t.dataset)
            if m is None or d is None:
                self.notes.append(f"trained_on {t.model} / {t.dataset}: "
                                  f"{'model' if m is None else 'dataset'} has no row; skipped")
                continue
            iri = f"{self.base}trained-on/{m.rsplit('/', 1)[1]}--{d.rsplit('/', 1)[1]}--{role.slug}"
            if iri in trained_rows:
                trained_rows[iri]["evidence"].append(ref)
                continue
            old = next(iter(R_rows(ctx, "trained_on", iri)), None)
            ev = list((old or {}).get("evidence") or [])
            if old is not None and any(e.get("sha256") == self.paper.sha256 for e in ev):
                ev = [e for e in ev if e.get("sha256") != self.paper.sha256]
            trained_rows[iri] = {"iri": iri, "model": m, "dataset": d, "role": role.iri, "evidence": ev + [ref]}

        # 5. results
        result_rows: dict[str, dict] = {}
        for r in all_.results:
            seg = r.segment.strip()
            name = resolve_self(r.model)
            vref = self.value_ref(seg, r.value, r.occurrence, "")
            if vref is None:
                continue
            m = model_iri(name)
            if m is None:
                nref = self.name_ref(seg, r.model, f"model:{T.slugify(name)}")
                if nref is None:  # the row label may sit in another segment; find it on the page
                    nref = self.find_name_on_page(int(seg.split(".")[0]), r.model, f"model:{T.slugify(name)}")
                m = model_iri(name, nref) if nref else None
            if m is None:
                self.notes.append(f"result {r.model} {r.value} ({seg}): no model row; skipped")
                continue
            cond = {}
            for c, kinds in COND_KINDS.items():
                label = getattr(r, c)
                if c == "task" and not label:
                    label = "Robot manipulation"
                term = self.terms.resolve(label, kinds) if label else None
                cond[c] = term.iri if term else None
            if cond["task"] is None:
                cond["task"] = self.terms.resolve("Robot manipulation", ("tasks",)).iri
            if cond["suite"] is None:
                cond["suite"] = cond["benchmark"]
            if r.perturbation and cond["perturbation"] is None:
                cond["benchmark"] = None  # an unknown perturbation: do not file it as unperturbed
            if not all(cond[c] for c in ("task", "benchmark", "suite", "embodiment")):
                self.notes.append(f"result {r.model} {r.value} ({seg}): conditions not in the ontology; skipped")
                continue
            try:
                value = float(vref["value"])
            except ValueError:
                continue
            page = vref["page"]
            x0, y0 = vref["bbox"][0], vref["bbox"][1]
            iri = f"{self.base}results/{self.paper.arxiv_id}-p{page}-x{int(round(x0))}-y{int(round(y0))}"
            self.marks.append((page, vref["value"], f"result:{iri.rsplit('/', 1)[1]}", vref["bbox"]))
            suite_label = self.terms.by_iri[cond["suite"]].label
            pert = f", {self.terms.by_iri[cond['perturbation']].label}" if cond["perturbation"] else ""
            row = {"iri": iri, "title": f"{name} on {suite_label}{pert}: {r.metric}", "model": m,
                   **{c: cond[c] for c in COND_KINDS}, "trials": r.trials if r.trials and r.trials > 0 else None,
                   "trials_reported": bool(r.trials and r.trials > 0), "value": value, "metric": r.metric.strip(),
                   "evidence": [vref]}
            result_rows[iri] = row

        # 6. contested results: the same conditions, another paper, a different number
        contested_rows = self.contested(result_rows)

        # 7. the paper row
        paper_iri = f"{self.base}papers/{self.paper.arxiv_id}"
        title = self.title
        if (owner := reg.taken(title)) and owner[1] != paper_iri or R.key(title) in new_names:
            title = f"{title} (arXiv {self.paper.arxiv_id})"
        version = library.PAPERS.get(self.paper.arxiv_id, ("", None))[1]
        paper_row = {"iri": paper_iri, "title": title, "arxiv_id": self.paper.arxiv_id, "media": self.paper.sha256}
        if version:
            paper_row["version"] = version

        # 8. highlight, register the annotated copy, then write
        self.annotate()
        written: list[str] = []
        written += self.upsert("papers", [paper_row])
        ok_models = self.upsert("models", list(model_rows.values()))
        ok_datasets = self.upsert("datasets", list(dataset_rows.values()))
        have = {w.split("/", 1)[1] for w in ok_models + ok_datasets} | set(reg.rows)
        trained = [r for r in trained_rows.values() if r["model"] in have and r["dataset"] in have]
        results = [r for r in result_rows.values() if r["model"] in have]
        written += ok_models + ok_datasets + self.upsert("trained_on", trained) + self.upsert("results", results)
        have_results = {w.split("/", 1)[1] for w in written if w.startswith("results/")}
        contested = [c for c in contested_rows if c["_new"] in have_results]
        for c in contested:
            c.pop("_new")
        written += self.upsert("contested", contested)
        return written

    def find_name_on_page(self, page: int, name: str, comment: str) -> dict | None:
        view = self.views[page]
        for seg in view.segments:
            if R.key(name) and R.key(name) in R.key(seg.text):
                ref = self.name_ref(seg.sid, name, comment)
                if ref:
                    return ref
        return None

    def vla_class(self) -> str | None:
        t = self.terms.resolve("Vision-language-action model", ("models",))
        return t.iri if t else None

    def free_aliases(self, aliases, title: str, new_names: dict | None = None) -> list[str]:
        out, seen = [], {R.key(title)}
        for a in aliases or []:
            k = R.key(a)
            if k and k not in seen and self.reg.taken(a) is None and k not in (new_names or {}):
                out.append(a)
                seen.add(k)
        return out

    def contested(self, new_rows: dict[str, dict]) -> list[dict]:
        out = []
        existing = R.rows(self.ctx, "results")
        old_contested = {r["iri"]: r for r in R.rows(self.ctx, "contested")}
        keys = ("model", "task", "benchmark", "suite", "embodiment", "perturbation")
        for new in new_rows.values():
            for old in existing:
                ev = old.get("evidence") or []
                if not ev or ev[0].get("sha256") == self.paper.sha256 or old["iri"] == new["iri"]:
                    continue
                if any(old.get(k) != new.get(k) for k in keys):
                    continue
                if _metric_key(old.get("metric")) != _metric_key(new.get("metric")):
                    continue
                if old.get("value") is None or abs(float(old["value"]) - new["value"]) <= 0.051:
                    continue
                claim = f"{old['iri']}#evidence/0"
                disputed = f"{new['iri']}#evidence/0"
                iri = f"{self.base}contested/{old['iri'].rsplit('/', 1)[1]}"
                prev = old_contested.get(iri)
                disputed_by = list(dict.fromkeys(list((prev or {}).get("disputed_by") or []) + [disputed]))
                out.append({"iri": iri, "claim": claim, "disputed_by": disputed_by,
                            "evidence": list((prev or {}).get("evidence") or []) + [new["evidence"][0]],
                            "_new": new["iri"]})
                self.notes.append(f"contested: {old['iri']} ({old['value']}) vs {new['iri']} ({new['value']})")
        merged: dict[str, dict] = {}
        for c in out:
            if c["iri"] in merged:
                m = merged[c["iri"]]
                m["disputed_by"] = list(dict.fromkeys(m["disputed_by"] + c["disputed_by"]))
                m["evidence"] = m["evidence"] + [e for e in c["evidence"] if e not in m["evidence"]]
            else:
                merged[c["iri"]] = c
        return list(merged.values())

    def annotate(self) -> None:
        root = Path(self.ctx.root)
        dst = root / "annotated" / self.paper.pdf.name
        todo, seen = [], set()
        for page, text, comment, bbox in self.marks:
            k = (page, tuple(bbox))
            if k in seen or already_highlighted(dst, page, bbox):
                continue
            seen.add(k)
            todo.append((page, text, comment or "kdb", bbox))
        if todo:
            found = highlight(self.paper.pdf, dst, todo)
            missed = [m for m, ok in zip(todo, found) if not ok]
            if missed:
                self.notes.append(f"{len(missed)} highlights could not be placed")
        if dst.exists():
            RegisterMedia().submit(self.ctx, {"path": str(dst.relative_to(root)), "origin": "highlights by kdb ingest",
                                              "annotates": self.paper.sha256})

    def upsert(self, table: str, rows: list[dict]) -> list[str]:
        """Dry run, drop the rows the action refuses (and say why), then submit."""
        if not rows:
            return []
        params = {"class_iri": R.CLASS[table], "rows": rows}
        for _ in range(len(rows) + 1):
            try:
                plan = UpsertObjects().dry_run(self.ctx, params)
            except Failed as e:
                bad = set()
                for msg in e.messages:
                    m = re.match(r"row (\S+): (.*)", msg)
                    if m:
                        bad.add(m.group(1))
                        self.notes.append(f"{table}: refused {m.group(1)}: {m.group(2)}")
                    else:
                        self.notes.append(f"{table}: {msg}")
                if not bad:
                    return []
                params["rows"] = [r for r in params["rows"] if r["iri"] not in bad]
                if not params["rows"]:
                    return []
                continue
            UpsertObjects().submit(self.ctx, params, plan)
            return [f"{table}/{r['iri']}" for r in params["rows"]]
        return []


def R_rows(ctx, table: str, iri: str) -> list[dict]:
    cur = ctx.lake.con.execute(f'SELECT * FROM "{table}" WHERE iri = ?', [iri])
    names = [d[0] for d in cur.description]
    out = []
    for r in cur.fetchall():
        row = dict(zip(names, r))
        if isinstance(row.get("evidence"), str):
            row["evidence"] = json.loads(row["evidence"])
        out.append(row)
    return out


def _inside(span, bbox, slack=2.0) -> bool:
    return (span[0] >= bbox[0] - slack and span[1] >= bbox[1] - slack
            and span[2] <= bbox[2] + slack and span[3] <= bbox[3] + slack)


def _metric_key(m: str | None) -> str:
    m = (m or "").lower()
    m = re.sub(r"\(.*?\)|%|percent", "", m)
    return re.sub(r"[^a-z]", "", m)
