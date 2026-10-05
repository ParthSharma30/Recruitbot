"""Normalization (spec 6.1): NFKC, collapse whitespace, keep line structure, merge wrapped bullet lines."""

from __future__ import annotations

from collections.abc import Callable

from ..text_utils import collapse_ws, has_date, is_glyph_bullet, nfkc


def normalize_lines(raw_lines: list[str], is_header: Callable[[str], bool]) -> list[str]:
    """Merge a line into the previous one when all spec conditions hold: it does not start with a bullet
    glyph, the previous line does not end with '.', ':' or ';', and the previous line is a bullet.

    Additionally (B-Parser-1) a line is never merged if it is a section header or contains a date, because
    such lines start a new section or a new experience entry rather than continue a bullet.
    """
    out: list[str] = []
    prev_is_bullet = False
    for raw in raw_lines:
        line = collapse_ws(nfkc(raw))
        if not line:
            continue
        bullet = is_glyph_bullet(line)
        if (out and prev_is_bullet and not bullet and not out[-1].endswith((".", ":", ";"))
                and not is_header(line) and not has_date(line)):
            out[-1] = f"{out[-1]} {line}"
            continue  # the merged line is still a bullet
        out.append(line)
        prev_is_bullet = bullet
    return out
