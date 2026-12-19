"""Render the fixed-archive Shape sensitivity figure after shape_scale_audit.py."""

import json
from math import log2

from PIL import Image, ImageDraw

from figures import BLUE, GRID, INK, MUTED, label
from shape_scale_audit import OUT


def panel(draw, x, readings, field, title, axis, top_value, ticks, percent=False):
    label(draw, (x + 5, 140), title, 29, True)
    label(draw, (x + 78, 193), axis, 20, color=MUTED)
    left, right, top, bottom = x + 78, x + 728, 234, 490
    for value in ticks:
        y = bottom - (bottom - top) * value / top_value
        draw.line((left, y, right, y), fill=GRID, width=2)
        caption = f"{value:.0%}" if percent else str(value)
        label(draw, (left - 15, y), caption, 17, color=MUTED, anchor="rm")
    axis_x = lambda k: left + log2(k) / log2(77) * (right - left)
    axis_y = lambda v: bottom - (bottom - top) * v / top_value
    previous = None
    for k, data in readings.items():
        x = axis_x(int(k))
        v = data[field]
        y, low, high = (axis_y(v[key]) for key in ("median", "q1", "q3"))
        if previous is not None:
            draw.line((*previous, x, y), fill=BLUE, width=3)
        draw.line((x, high, x, low), fill=BLUE, width=4)
        draw.line((x - 5, high, x + 5, high), fill=BLUE, width=2)
        draw.line((x - 5, low, x + 5, low), fill=BLUE, width=2)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=BLUE)
        draw.line((x, bottom, x, bottom + 6), fill=INK, width=2)
        label(draw, (x, bottom + 11), k, 18, color=MUTED, anchor="mt")
        previous = (x, y)
    label(draw, ((left + right) / 2, bottom + 44), "Shapes used for offline scoring", 20, color=MUTED, anchor="mt")


def main():
    rows = json.loads((OUT / "shape_scale_audit.json").read_text(encoding="utf-8"))["offline_reweighting"]["subset_size"]
    fig = Image.new("RGB", (1600, 625), "white")
    draw = ImageDraw.Draw(fig)
    label(draw, (45, 24), "Shape count changes what an aggregate score reveals", 38, True)
    label(draw, (46, 80), "Fixed pool of 49 passing GDN candidates. Offline rescoring of the same trajectory.", 23, color=MUTED)
    panel(draw, 38, rows, "shape_fraction_with_crossover_above_margin", "A  Local advantages beyond the leader",
          "Share of Shapes with a >10% crossover", 1, (0, .25, .5, .75, 1), percent=True)
    panel(draw, 808, rows, "longest_distinct_passes_without_3pct", "B  Longest gap between score gains",
          "Passing versions without a >3% aggregate gain", 45, (0, 10, 20, 30, 40))
    label(draw, (46, 575), "Points are subset medians, bars are interquartile ranges. The 77-Shape point uses the full set once.", 19, color=MUTED)
    fig.save(OUT / "shape_scale_sensitivity.png")


if __name__ == "__main__":
    main()
