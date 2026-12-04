"""What the lake already holds: the names of papers, models and datasets, and the rows of each table.

Used by ingest to link a name to the row that already exists instead of making a duplicate, and to
keep every title and alias unique across papers, models and datasets (rule project.entity).
"""

from __future__ import annotations

import json
import re

from kdb_tools.validate import normalize_name

VLA = "https://kdb.aegean.ai/vla/classes/"
CLASS = {t: VLA + c for t, c in (("papers", "paper"), ("models", "model"), ("datasets", "dataset"),
                                  ("trained_on", "trained-on"), ("results", "result"), ("contested", "contested"),
                                  ("computations", "computation"), ("analyses", "analysis"))}
SELF = re.compile(r"^\s*(ours|our (full )?(model|method|approach|policy|system|agent|framework))\b.*$", re.I)


def key(name: str) -> str:
    """A name compared the way project.entity compares it, ignoring a trailing '(ours)'."""
    name = re.sub(r"\((ours|our[s]? [a-z]+)\)", "", name or "", flags=re.I)
    return normalize_name(name)


def keys(name: str) -> list[str]:
    """The name's key, then its key without parenthesized parts: "OpenVLA (7B)" also tries "openvla"."""
    out = [key(name)]
    bare = re.sub(r"\([^)]*\)", "", name or "").strip()
    if bare and key(bare) not in out:
        out.append(key(bare))
    return [k for k in out if k]


def rows(ctx, table: str) -> list[dict]:
    cur = ctx.lake.con.execute(f'SELECT * FROM "{table}" ORDER BY iri')
    names = [d[0] for d in cur.description]
    out = []
    for r in cur.fetchall():
        row = dict(zip(names, r))
        for k, v in list(row.items()):
            if k == "evidence" and isinstance(v, str):
                row[k] = json.loads(v)
        out.append(row)
    return out


class Registry:
    """Names of the papers, models and datasets rows, mapped to (table, iri)."""

    def __init__(self, ctx):
        self.owner: dict[str, tuple[str, str]] = {}
        self.rows: dict[str, dict] = {}
        for table in ("papers", "models", "datasets"):
            for row in rows(ctx, table):
                self.add(table, row)

    def add(self, table: str, row: dict) -> None:
        self.rows[row["iri"]] = {**row, "_table": table}
        for name in [row.get("title")] + list(row.get("aliases") or []):
            if isinstance(name, str) and key(name):
                self.owner.setdefault(key(name), (table, row["iri"]))

    def find(self, name: str, table: str | None = None) -> str | None:
        for k in keys(name):
            hit = self.owner.get(k)
            if hit and (table is None or hit[0] == table):
                return hit[1]
        return None

    def taken(self, name: str) -> tuple[str, str] | None:
        return self.owner.get(key(name))

    def names(self, table: str, limit: int = 200) -> list[str]:
        return sorted(r["title"] for r in self.rows.values() if r["_table"] == table and r.get("title"))[:limit]


def is_self_reference(name: str) -> bool:
    return bool(SELF.match(name or ""))
