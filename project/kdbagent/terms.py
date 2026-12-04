"""The ontology terms the agent links rows to, and the team's extensions of the seed ontology.

Conditions, collection methods, roles and model classes are Term IRIs. The agent names them by
label; this module maps a label to its Term through the pref_label and alt_labels of every Term
page, the way the papers word them.

When a paper reports results on a benchmark, suite, task, robot or perturbation the seed does not
have, the agent proposes a new term defined by a sentence quoted from that paper. New terms go
into two team ontologies kept as seed specs in ontology-ext/ next to kdb.toml:

    robotics-ext   extends robotics       tasks, benchmarks, embodiments, perturbations
    datasets-ext   extends vla-datasets   (kept for collection methods and roles)

and are written into the kDB with the SeedOntology action, like the course seed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from kdb_tools import bundle as B
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdb_tools.validate import normalize_name

ROBOTICS_KINDS = ("tasks", "benchmarks", "embodiments", "perturbations", "models")
DATASET_KINDS = ("collection", "roles")
EXT = {"robotics": "robotics-ext", "datasets": "datasets-ext"}
EXT_EXTENDS = {"robotics-ext": ["robotics"], "datasets-ext": ["vla-datasets"]}
EXT_TITLES = {"robotics-ext": "Robotics extensions", "datasets-ext": "Dataset extensions"}
DEFAULT_BROADER = {"tasks": "robotics/tasks/manipulation", "perturbations": "robotics/perturbations/perturbation"}


@dataclass
class Term:
    iri: str
    rel: str  # ontology/<domain>/<kind>/<slug>.md
    label: str
    alt_labels: list[str]
    broader: list[str]  # rels of broader terms

    @property
    def domain(self) -> str:
        return self.rel.split("/")[1]

    @property
    def kind(self) -> str:
        return self.rel.split("/")[2]

    @property
    def slug(self) -> str:
        return Path(self.rel).stem


@dataclass
class Terms:
    by_iri: dict[str, Term] = field(default_factory=dict)
    by_rel: dict[str, Term] = field(default_factory=dict)

    @classmethod
    def load(cls, root: Path) -> Terms:
        out = cls()
        b = B.load(Path(root))
        for page in b.concepts:
            fm = page.frontmatter or {}
            if fm.get("type") != "Term" or not isinstance(fm.get("iri"), str):
                continue
            parts = page.rel.split("/")
            if len(parts) < 4 or parts[0] != "ontology":
                continue
            broader = [_rel(v, b.root) for v in fm.get("broader") or [] if isinstance(v, str)]
            t = Term(fm["iri"], page.rel, fm.get("pref_label") or fm.get("title") or "",
                     [a for a in fm.get("alt_labels") or [] if isinstance(a, str)], broader)
            out.by_iri[t.iri] = t
            out.by_rel[t.rel] = t
        return out

    def family(self, kinds: tuple[str, ...]) -> list[Term]:
        return [t for t in self.by_iri.values() if t.kind in kinds]

    def labels(self, kind: str) -> list[str]:
        return sorted({t.label for t in self.by_iri.values() if t.kind == kind})

    def all_label_keys(self) -> set[str]:
        return {normalize_name(n) for t in self.by_iri.values() for n in [t.label, *t.alt_labels] if normalize_name(n)}

    def resolve(self, label: str | None, kinds: tuple[str, ...]) -> Term | None:
        """The term whose pref_label or an alt_label matches label, among terms of these kinds.

        A pref_label match wins over an alt_label match; among kinds, the earlier kind wins."""
        if not label or not isinstance(label, str):
            return None
        key = normalize_name(label)
        if not key:
            return None
        for kind in kinds:
            for t in self.by_iri.values():
                if t.kind == kind and normalize_name(t.label) == key:
                    return t
        for kind in kinds:
            for t in self.by_iri.values():
                if t.kind == kind and key in {normalize_name(a) for a in t.alt_labels}:
                    return t
        return None

    def narrower(self, iri: str) -> set[str]:
        """The term and every term below it through broader links."""
        start = self.by_iri.get(iri)
        if start is None:
            return {iri}
        out, frontier = {iri}, [start.rel]
        while frontier:
            rel = frontier.pop()
            for t in self.by_iri.values():
                if rel in t.broader and t.iri not in out:
                    out.add(t.iri)
                    frontier.append(t.rel)
        return out


def _rel(value: str, root: Path) -> str:
    """A broader value as a bundle-relative page path."""
    if isinstance(value, Path):
        try:
            return value.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            return str(value)
    v = str(value)
    return v[1:] if v.startswith("/") else v


def slugify(text: str) -> str:
    text = text.replace("π", "pi").replace("Π", "pi")
    text = re.sub(r"[^0-9a-zA-Z]+", "-", text).strip("-").lower()
    return text or "x"


# --- the team's extension ontologies ---

def ext_dir(project: Path) -> Path:
    return Path(project) / "ontology-ext"


def load_ext(project: Path, domain: str, team: str) -> dict:
    path = ext_dir(project) / f"{domain}.yaml"
    if path.exists():
        return yaml.safe_load(path.read_text()) or {}
    return {"domain": domain, "base_iri": f"https://kdb.aegean.ai/vla/{team}/{domain}/",
            "title": EXT_TITLES[domain],
            "description": f"Terms team {team} added to the seed ontology, each defined by a quote from a library paper.",
            "extends": EXT_EXTENDS[domain], "papers": {}, "terms": []}


def save_ext(project: Path, domain: str, spec: dict) -> None:
    ext_dir(project).mkdir(parents=True, exist_ok=True)
    (ext_dir(project) / f"{domain}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))


@dataclass
class NewTerm:
    kind: str
    label: str
    alt_labels: list[str]
    broader: str | None  # a label of a broader term, or None
    quote: str
    page: int
    scope: str


def add_terms(ctx, project: Path, terms: Terms, arxiv: str, new: list[NewTerm]) -> list[str]:
    """Add proposed terms to the extension specs and seed them. Returns the labels written.

    A term whose label (or alt label) already names a term anywhere is skipped, so no label clashes."""
    if not new:
        return []
    taken = terms.all_label_keys()
    changed: dict[str, dict] = {}
    written = []
    for nt in new:
        if nt.kind not in ("tasks", "benchmarks", "embodiments", "perturbations"):
            continue
        key = normalize_name(nt.label)
        if not key or key in taken:
            continue
        domain = EXT["robotics"]
        spec = changed.get(domain) or load_ext(project, domain, ctx.team)
        changed[domain] = spec
        slug = slugify(nt.label)
        if any(t["slug"] == slug and t["kind"] == nt.kind for t in spec["terms"]):
            continue
        alts = []
        for a in nt.alt_labels:
            k = normalize_name(a)
            if k and k not in taken and k != key:
                alts.append(a)
                taken.add(k)
        taken.add(key)
        broader = None
        if nt.broader:
            if (b := next((t for t in spec["terms"] if normalize_name(t["pref_label"]) == normalize_name(nt.broader)
                           and t["kind"] == nt.kind), None)) is not None:
                broader = b["slug"]
            elif (bt := terms.resolve(nt.broader, (nt.kind,))) is not None and bt.domain in ("robotics", domain):
                broader = bt.slug if bt.domain == domain else f"{bt.domain}/{bt.kind}/{bt.slug}"
        if broader is None and nt.kind in DEFAULT_BROADER:
            broader = DEFAULT_BROADER[nt.kind]
        alias = re.sub(r"[^0-9a-z]", "", arxiv.replace(".", "x"))
        spec["papers"][alias] = arxiv
        entry = {"slug": slug, "kind": nt.kind, "pref_label": nt.label, "alt_labels": alts,
                 "scope": [{"text": nt.scope.strip() or f"{nt.label} is named in arXiv {arxiv}.",
                            "quote": {"paper": alias, "page": nt.page, "text": nt.quote}}]}
        if broader:
            entry["broader"] = [broader]
        spec["terms"].append(entry)
        written.append(nt.label)
    for domain, spec in changed.items():
        report = Report("kdb ingest", extra={"written": [], "terms": 0, "types": 0})
        seed_action(ctx, domain, spec, report)
        if report.errors:
            # drop the terms that failed and try once more with the rest
            bad = {f.path for f in report.findings if f.level == "error"}
            spec["terms"] = [t for t in spec["terms"]
                             if f"ontology/{domain}/{t['kind']}/{t['slug']}.md" not in bad]
            written = [w for w in written if any(t["pref_label"] == w for t in spec["terms"])]
            report = Report("kdb ingest", extra={"written": [], "terms": 0, "types": 0})
            seed_action(ctx, domain, spec, report)
            if report.errors:
                raise RuntimeError("seeding the extension ontology failed: " +
                                   "; ".join(f"{f.rule} {f.path}: {f.message}" for f in report.findings))
        save_ext(project, domain, spec)
    return written
