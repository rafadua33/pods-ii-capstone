"""Estimate how many pages a report section will take once build_report.js turns it into Word.

Usage:
    python tools/report/estimate_pages.py questions_5/report_q5_prose.md
    python tools/report/estimate_pages.py questions_5/report_q5_prose.md --lines

Why an estimate: nobody on the team can render Word from a script, and the page limit
("exactly two pages per question, including figures and tables") has to be managed while
writing, not after. The script measures every paragraph with Arial's real glyph widths,
breaks lines the way a word processor does (greedily, at the 6.5 in text width) and adds the
spacing build_report.js uses. Figures count at their printed size, from the optional
fourth field of the figure line.

How far to trust it: it tracked text well on Q5 but came out low once figures were involved.
One version it put at 4.9 pages was 6 pages in Word, mostly from white space where Word
pushed a figure to the next page. Treat 1.8 as "probably two pages" and check in Word.

--lines prints every paragraph's line count and how full its last line is. A paragraph whose
last line is under about 20% full loses a whole line if you cut three or four words from it,
which is the cheapest trim there is.

Pillow (installed with matplotlib) measures the text. Arial is looked up in the usual macOS,
Windows and Linux folders; pass --font-dir if yours is elsewhere.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

# Page geometry and type sizes, kept in step with build_report.js (US Letter, 1 in margins).
TEXT_W = 468.0       # pt: 6.5 in text width
PAGE_H = 648.0       # pt: 9 in of text height
TABLE_W_TOTAL = 9360  # table widths in the markdown are twentieths of a point
LINE = 1.149         # Arial's line height per point of font size (ascent + descent + gap)
BODY_PT, BODY_SPACING, BODY_AFTER = 11, 1.2, 8   # body text: 11 pt, 1.2 lines, 8 pt after
TITLE_PT, TITLE_AFTER = 17, 12
HEADING_PT, HEADING_BEFORE, HEADING_AFTER = 13, 15, 7
CAPTION_PT = 9.5
TABLE_PT, TABLE_ROW_PAD, TABLE_CELL_PAD = 8.5, 5, 8
FIGURE_BEFORE, CAPTION_AFTER = 6, 12
EQUATION_H = 37      # one-line display equation with its spacing

FONT_DIRS = [
    Path("/System/Library/Fonts/Supplemental"),      # macOS
    Path("/Library/Fonts"),                          # macOS, user-installed
    Path("C:/Windows/Fonts"),                        # Windows
    Path("/usr/share/fonts/truetype/msttcorefonts"),  # Linux, ttf-mscorefonts
]
FONT_FILES = {False: ("Arial.ttf", "arial.ttf"), True: ("Arial Bold.ttf", "arialbd.ttf")}

FIGURE_RE = re.compile(r"^!\[([^|\]]+)\|(\d+)\|(\d+)(?:\|([\d.]+))?\]\((.+)\)$")


def find_font(bold: bool, extra_dir: Path | None) -> Path:
    dirs = ([extra_dir] if extra_dir else []) + FONT_DIRS
    for d in dirs:
        for name in FONT_FILES[bold]:
            if (d / name).exists():
                return d / name
    raise FileNotFoundError(
        f"Arial{' Bold' if bold else ''} not found in {[str(d) for d in dirs]}; pass --font-dir")


class Measure:
    """Text widths in points, measured with Arial's own glyph widths."""

    def __init__(self, font_dir: Path | None):
        # Load at a large size once and scale: Pillow rounds widths at small sizes.
        self._fonts = {b: ImageFont.truetype(str(find_font(b, font_dir)), 200) for b in (False, True)}

    @lru_cache(maxsize=None)
    def width(self, text: str, size: float, bold: bool = False) -> float:
        return self._fonts[bold].getlength(text) * size / 200

    def wrap(self, text: str, size: float, avail: float, bold: bool = False) -> tuple[int, float]:
        """Greedy line breaking. Returns (number of lines, share of the last line filled)."""
        lines, cur = 1, ""
        for word in text.split():
            trial = f"{cur} {word}".strip()
            if self.width(trial, size, bold) <= avail or not cur:
                cur = trial
            else:
                lines, cur = lines + 1, word
        return lines, self.width(cur, size, bold) / avail


def plain(md: str) -> str:
    """Drop the markdown emphasis markers, which take no space once rendered."""
    return md.replace("**", "").replace("*", "")


@dataclass
class Estimate:
    parts: dict[str, float] = field(default_factory=lambda: {"text": 0.0, "tables": 0.0, "figures": 0.0, "fixed": 0.0})
    words: int = 0
    rows: list[str] = field(default_factory=list)

    @property
    def pages(self) -> float:
        return sum(self.parts.values()) / PAGE_H


def estimate(path: Path, m: Measure) -> Estimate:
    est = Estimate()
    lines = path.read_text(encoding="utf8").split("\n")
    widths: list[float] | None = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("# "):
            n, _ = m.wrap(plain(ln[2:]), TITLE_PT, TEXT_W, bold=True)
            est.parts["fixed"] += n * TITLE_PT * LINE + TITLE_AFTER
        elif ln.startswith("## "):
            est.parts["fixed"] += HEADING_BEFORE + HEADING_PT * LINE + HEADING_AFTER
        elif ln.startswith("<!-- widths:"):
            raw = [int(x) for x in re.findall(r"\d+", ln)]
            if sum(raw) != TABLE_W_TOTAL:
                raise ValueError(f"line {i + 1}: table widths sum to {sum(raw)}, expected {TABLE_W_TOTAL}")
            widths = [x / 20 for x in raw]
        elif ln.startswith("|"):
            if widths is None:
                raise ValueError(f"line {i + 1}: table without a widths comment")
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            i -= 1
            rows = [r.strip().strip("|").split("|") for r in block if not re.match(r"^\|\s*-", r)]
            row_lines = []
            for r, cells in enumerate(rows):
                if len(cells) != len(widths):
                    raise ValueError(f"table row has {len(cells)} cells, expected {len(widths)}: {cells}")
                tallest = max(m.wrap(plain(c.strip()), TABLE_PT, w - TABLE_CELL_PAD, bold=(r == 0))[0]
                              for c, w in zip(cells, widths))
                row_lines.append(tallest)
                est.parts["tables"] += tallest * TABLE_PT * LINE + TABLE_ROW_PAD
            est.rows.append(f"TABLE  lines per row {row_lines}")
            widths = None
        elif ln.startswith("!["):
            fig = FIGURE_RE.match(ln)
            if not fig:
                raise ValueError(f"line {i + 1}: bad figure line: {ln}")
            inches = float(fig.group(4)) if fig.group(4) else 6.5
            height = inches * 72 * int(fig.group(3)) / int(fig.group(2))
            cap_lines, _ = m.wrap(plain(fig.group(5)), CAPTION_PT, TEXT_W)
            est.parts["figures"] += FIGURE_BEFORE + height + cap_lines * CAPTION_PT * LINE + CAPTION_AFTER
            est.rows.append(f"FIGURE {fig.group(1)} at {inches} in, {height / 72:.2f} in tall, caption {cap_lines} line(s)")
        elif ln.startswith("@@"):
            est.parts["fixed"] += EQUATION_H
        elif ln.startswith("*Table"):
            n, _ = m.wrap(plain(ln), CAPTION_PT, TEXT_W)
            est.parts["tables"] += 4 + n * CAPTION_PT * LINE + CAPTION_AFTER
        elif re.match(r"^[-*] ", ln):
            raise ValueError(f"line {i + 1}: bullet found; the report is prose only")
        else:
            text = plain(ln)
            n, last = m.wrap(text, BODY_PT, TEXT_W)
            words = len(text.split())
            est.words += words
            est.parts["text"] += n * BODY_PT * LINE * BODY_SPACING + BODY_AFTER
            flag = "  <- trim 3-5 words to save a line" if last < 0.2 and n > 1 else ""
            est.rows.append(f"{n} lines, last {last:4.0%} full, {words:3d} words: {text[:50]}...{flag}")
        i += 1
    return est


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("markdown", type=Path, nargs="+")
    parser.add_argument("--lines", action="store_true", help="show each paragraph's lines and last-line fill")
    parser.add_argument("--font-dir", type=Path, default=None, help="folder holding Arial.ttf / arial.ttf")
    args = parser.parse_args()
    m = Measure(args.font_dir)
    for path in args.markdown:
        est = estimate(path, m)
        if args.lines:
            print("\n".join(est.rows))
        shares = ", ".join(f"{k} {v / PAGE_H:.2f}" for k, v in est.parts.items())
        print(f"{path}: {est.pages:.2f} pages ({shares}); {est.words} words of prose")
    return 0


if __name__ == "__main__":
    sys.exit(main())
