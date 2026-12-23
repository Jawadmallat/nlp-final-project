"""Draw explanations as HTML and SVG, for the demo and for the report."""
from html import escape

import numpy as np

from src.inference import Result
from src.preprocessing import is_word

SUPPORT = (31, 95, 168)     # blue: raises the score
OPPOSE = (201, 84, 16)      # orange: lowers the score; this pair is safe for colour-blind readers
INK = "#1d2733"
MUTED = "#66717f"


def shade(value: float, largest: float) -> str:
    """Background colour of a word: hue for the sign, opacity for the size of its effect."""
    red, green, blue = SUPPORT if value >= 0 else OPPOSE
    strength = min(1.0, abs(value) / largest) if largest > 0 else 0.0
    return f"rgba({red},{green},{blue},{0.06 + 0.54 * strength:.2f})"


def highlighted_sentence(words: list[str], effects: np.ndarray, largest: float) -> str:
    """One sentence as HTML, each word shaded by its effect.

    Besides the colour, words that lower the score have a dashed underline, and the exact value
    is in the tooltip.
    """
    parts = []
    for word, value in zip(words, effects):
        if not is_word(word):
            parts.append(f"<span>{escape(word)}</span>")
            continue
        line = "dashed" if value < 0 else "solid"
        color = "rgb(%d,%d,%d)" % (SUPPORT if value >= 0 else OPPOSE)
        visible = color if abs(value) > 0.15 * largest else "transparent"
        parts.append(
            f'<span title="effect {value:+.3f}" style="background:{shade(value, largest)};'
            f'border-bottom:2px {line} {visible};border-radius:4px 4px 0 0;padding:3px 6px;'
            f'margin:0 1px">{escape(word)}</span>')
    return (f'<div style="font-size:1.2rem;line-height:2.3;color:{INK}">'
            + " ".join(parts) + "</div>")


def highlighted_pair(result: Result) -> str:
    """Both sentences on a shared colour scale."""
    largest = max(float(np.abs(values).max(initial=0)) for values in result.effects)
    return "".join(highlighted_sentence(result.pair[f"words_{side}"], values, largest)
                   for side, values in zip("ab", result.effects))


def layout_row(result: Result, side: str, char_width: float, gap: float
               ) -> tuple[list[tuple[list[int], float, float]], float]:
    """Place the phrases of a sentence from left to right.

    Returns:
        (phrase, x, width) for each phrase, and the total width of the row.
    """
    x, boxes = 0.0, []
    for group in result.pair[f"phrases_{side}"]:
        width = len(result.text(side, group)) * char_width + 22
        boxes.append((group, x, width))
        x += width + gap
    return boxes, max(0.0, x - gap)


def alignment_svg(result: Result) -> str:
    """Draw the phrases of both sentences and lines between the matching ones."""
    char_width, gap, box, distance = 8.4, 10.0, 34, 96
    rows = {side: layout_row(result, side, char_width, gap) for side in "ab"}
    width = max(rows["a"][1], rows["b"][1], 200) + 4
    height = 2 * box + distance + 4
    tops = {"a": 2, "b": 2 + box + distance}
    centers: dict[tuple[str, int], float] = {}
    shapes, matched = [], {("a", link.a[0]) for link in result.links}
    matched |= {("b", link.b[0]) for link in result.links}
    for side, (boxes, total) in rows.items():
        offset = (width - total) / 2
        for group, x, box_width in boxes:
            linked = (side, group[0]) in matched
            color = "rgb(%d,%d,%d)" % (SUPPORT if linked else OPPOSE)
            centers[side, group[0]] = offset + x + box_width / 2
            dash = "" if linked else ' stroke-dasharray="5 4"'
            shapes.append(
                f'<rect x="{offset + x:.1f}" y="{tops[side]}" width="{box_width:.1f}" '
                f'height="{box}" rx="7" fill="{color}" fill-opacity="0.09" stroke="{color}" '
                f'stroke-width="1.4"{dash}/>'
                f'<text x="{offset + x + box_width / 2:.1f}" y="{tops[side] + 22}" '
                f'text-anchor="middle" font-size="15" fill="{INK}">'
                f'{escape(result.text(side, group))}</text>')
    lines = []
    for link in result.links:
        x1, x2 = centers["a", link.a[0]], centers["b", link.b[0]]
        y1, y2 = tops["a"] + box, tops["b"]
        middle = (y1 + y2) / 2
        color = "rgb(%d,%d,%d)" % SUPPORT
        lines.append(
            f'<path d="M{x1:.1f} {y1} C{x1:.1f} {middle} {x2:.1f} {middle} {x2:.1f} {y2}" '
            f'fill="none" stroke="{color}" stroke-opacity="{0.25 + 0.6 * link.similarity:.2f}" '
            f'stroke-width="{1 + 4 * link.similarity:.1f}"/>'
            f'<rect x="{(x1 + x2) / 2 - 19:.1f}" y="{middle - 11}" width="38" height="21" '
            f'rx="10" fill="white"/><text x="{(x1 + x2) / 2:.1f}" y="{middle + 4.5}" '
            f'text-anchor="middle" font-size="12.5" fill="{MUTED}">{link.similarity:.2f}</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height}" '
            f'width="{width:.0f}" height="{height}" style="max-width:100%;height:auto" '
            f'font-family="Helvetica, Arial, sans-serif" role="img" '
            f'aria-label="Phrase alignment of the two sentences">{"".join(lines + shapes)}</svg>')
