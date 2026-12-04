"""Reading a PDF page as numbered segments with positions.

A segment is a piece of one printed line. On a two-column page each line is cut at the gutter, so
the left and right columns (and two tables printed side by side) become separate segments and are
listed column by column. Wide gaps inside a segment, such as those between table cells, are shown
as " | " so the model can see the cells of a table row.

Every segment keeps its words with their boxes, so a table value the model names by segment id is
located exactly, even when the same number appears elsewhere on the page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

from kdb_tools.locate import norm

GUTTER_ZONE = 40.0  # points either side of the page middle where a column gutter may sit
MIN_GUTTER = 7.0  # a gap at least this wide in the gutter zone splits a line
CELL_GAP = 8.0  # a gap at least this wide (and 1.3 times the text height) is shown as a cell boundary
NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float


@dataclass
class Segment:
    sid: str  # "<page>.<n>", such as "3.12"
    page: int
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        out, prev = [], None
        for w in self.words:
            if prev is not None:
                size = max(w.bottom - w.top, prev.bottom - prev.top)
                out.append(" | " if w.x0 - prev.x1 >= max(CELL_GAP, 1.3 * size) else " ")
            out.append(w.text)
            prev = w
        return "".join(out)

    def bbox(self, height: float) -> list[float]:
        """[x0, y0, x1, y1] in PDF points from the bottom left."""
        return [round(min(w.x0 for w in self.words), 2), round(height - max(w.bottom for w in self.words), 2),
                round(max(w.x1 for w in self.words), 2), round(height - min(w.top for w in self.words), 2)]


@dataclass
class PageView:
    number: int
    width: float
    height: float
    segments: list[Segment]
    two_column: bool

    def render(self) -> str:
        return f"=== page {self.number} ===\n" + "\n".join(f"[{s.sid}] {s.text}" for s in self.segments)


def _lines(words: list[dict]) -> list[list[dict]]:
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["bottom"], 1), w["x0"])):
        if lines and abs(w["bottom"] - lines[-1][0]["bottom"]) <= 2.5:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: w["x0"])
    return lines


def _gutter_split(line: list[dict], mid: float) -> int | None:
    """The index where the line breaks at the column gutter, or None."""
    best, at = 0.0, None
    for i, (a, b) in enumerate(zip(line, line[1:]), 1):
        gap = b["x0"] - a["x1"]
        if gap >= MIN_GUTTER and a["x1"] <= mid + GUTTER_ZONE and b["x0"] >= mid - GUTTER_ZONE and gap > best:
            best, at = gap, i
    return at


def read_page(page, number: int) -> PageView:
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5)
    mid = page.width / 2
    lines = _lines(words)
    split = [_gutter_split(line, mid) for line in lines]
    # a page is two-column when many lines break at the gutter or lie wholly in one half
    halves = sum(1 for line, s in zip(lines, split) if s is not None
                 or line[-1]["x1"] <= mid + 5 or line[0]["x0"] >= mid - 5)
    two_column = len(lines) >= 8 and halves / len(lines) >= 0.6
    # lines that break at the gutter together with a neighbouring line are side-by-side text or tables
    paired = [s is not None and ((i > 0 and split[i - 1] is not None) or (i + 1 < len(split) and split[i + 1] is not None))
              for i, s in enumerate(split)]
    pieces: list[tuple[str, list[dict]]] = []  # (where, words): where is full, left or right
    for line, s, pair in zip(lines, split, paired):
        if s is not None and (two_column or pair):
            pieces += [("left", line[:s]), ("right", line[s:])]
        elif two_column and line[-1]["x1"] <= mid + 5:
            pieces.append(("left", line))
        elif two_column and line[0]["x0"] >= mid - 5:
            pieces.append(("right", line))
        else:
            pieces.append(("full", line))
    ordered: list[list[dict]] = []
    band: list[tuple[str, list[dict]]] = []

    def flush():
        ordered.extend(p for w, p in band if w == "left")
        ordered.extend(p for w, p in band if w == "right")
        band.clear()

    for where, p in pieces:  # pieces are already top to bottom
        if where == "full":
            flush()
            ordered.append(p)
        else:
            band.append((where, p))
    flush()
    segments = []
    for n, p in enumerate(ordered, 1):
        segments.append(Segment(f"{number}.{n}", number,
                                [Word(w["text"], w["x0"], w["x1"], w["top"], w["bottom"]) for w in p]))
    return PageView(number, page.width, page.height, segments, two_column)


def read_pdf(pdf: Path) -> list[PageView]:
    with pdfplumber.open(pdf) as doc:
        return [read_page(p, n) for n, p in enumerate(doc.pages, 1)]


def number_text(value: str) -> str | None:
    """The first number in a table value as printed, such as 76.5 from '76.5%' or '76.5±0.3'."""
    m = NUMBER.search(value.replace("−", "-"))
    return m.group(0).replace(",", ".") if m else None


def locate_value(view: PageView, sid: str, value: str, occurrence: int = 1) -> tuple[str, list[float]] | None:
    """The text of the word that holds the value in segment sid, and the word's bbox from the bottom left.

    The value matches a word when a number in the word equals the value's number exactly."""
    seg = next((s for s in view.segments if s.sid == sid), None)
    want = number_text(value)
    if seg is None or want is None:
        return None
    hits = []
    for w in seg.words:
        nums = [n.replace(",", ".") for n in NUMBER.findall(w.text.replace("−", "-"))]
        if want in nums or want.lstrip("+") in nums:
            hits.append(w)
    if len(hits) < occurrence or occurrence < 1:
        return None
    w = hits[occurrence - 1]
    num = want.lstrip("+")
    return num, [round(w.x0, 2), round(view.height - w.bottom, 2), round(w.x1, 2), round(view.height - w.top, 2)]


def locate_name(view: PageView, sid: str, name: str) -> tuple[str, list[float]] | None:
    """A run of words in segment sid that spells name (spacing ignored), with its bbox."""
    seg = next((s for s in view.segments if s.sid == sid), None)
    target = norm(name)
    if seg is None or not target:
        return None
    ws = seg.words
    for i in range(len(ws)):
        acc = ""
        for j in range(i, len(ws)):
            acc += norm(ws[j].text)
            if acc == target:
                run = ws[i:j + 1]
                text = " ".join(w.text for w in run)
                return text, [round(min(w.x0 for w in run), 2), round(view.height - max(w.bottom for w in run), 2),
                              round(max(w.x1 for w in run), 2), round(view.height - min(w.top for w in run), 2)]
            if not target.startswith(acc):
                break
    return None


def title_of(pdf: Path) -> str:
    """The paper's title: the largest text near the top of page 1, else the PDF's metadata title."""
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[0]
        chars = [c for c in page.chars if c["top"] < page.height * 0.35 and c["text"].strip()]
        meta = (doc.metadata or {}).get("Title") or ""
        if chars:
            size = max(round(c["size"], 1) for c in chars)
            big = [c for c in page.chars if abs(c["size"] - size) < 0.6 and c["top"] < page.height * 0.35]
            words = page.extract_words(x_tolerance=1.5)
            in_title = [w for w in words if any(abs(w["top"] - c["top"]) < 1 and w["x0"] - 1 <= c["x0"] <= w["x1"] + 1
                                                for c in big)]
            text = " ".join(w["text"] for w in sorted(in_title, key=lambda w: (round(w["top"]), w["x0"])))
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) >= 8:
                return text
        return meta.strip() or pdf.stem
