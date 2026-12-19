"""Draw local, exportable charts. Requires Pillow, with DejaVu or Arial fonts."""

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from analyze import INDEX, read, order_events, complete

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "05_综合"
INK, MUTED, BLUE, GRID, FAIL, GOLD = "#162942", "#506479", "#126a87", "#d8e2eb", "#a93c45", "#976304"


def font(size, bold=False):
    names = ("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def label(draw, position, value, size=23, bold=False, color=INK, anchor=None):
    draw.text(position, value, font=font(size, bold), fill=color, anchor=anchor)


def panel(draw, box, rows, title, subtitle, y_axis, active=False, flagged=()):
    x, y, w, h = box
    label(draw, (x + 4, y), title, 29, True)
    label(draw, (x + 4, y + 38), subtitle, 19, color=MUTED)
    left, top, right, bottom = x + 82, y + 111, x + w - 22, y + h - 77
    points = []
    for i, r in enumerate(rows, 1):
        t = r.get("active_s")
        if active and t is None:
            continue
        score = r["score"] if complete(r) else None
        if score is not None and r["score_kind"] == "log aggregate speedup":
            score = math.exp(score)
        points.append((t / 60 if active else i, score, r))
    if not points or not any(s is not None for _, s, _ in points):
        return
    maxima = max(t for t, _, _ in points)
    maximum = max(s for _, s, _ in points if s is not None)
    quantum = 10 ** math.floor(math.log10(maximum / 4))
    ymax = math.ceil(maximum / (4 * quantum)) * 4 * quantum
    fx = lambda u: left + (right - left) * u / maxima
    fy = lambda v: bottom - (bottom - top) * v / ymax
    for j in range(5):
        v = ymax * j / 4
        py = fy(v)
        draw.line((left, py, right, py), fill=GRID, width=2)
        label(draw, (left - 12, py), f"{v:g}", 18, color=MUTED, anchor="rm")
    ticks = sorted(set(round(j * maxima / 4) for j in range(5)))
    for v in ticks:
        if v >= maxima + 0.1:
            continue
        px = fx(v)
        draw.line((px, bottom, px, bottom + 5), fill=INK, width=2)
        label(draw, (px, bottom + 12), str(v), 17, color=MUTED, anchor="mt")
    label(draw, (left, top - 34), y_axis, 17, color=MUTED)
    label(draw, ((left + right) / 2, bottom + 43), "Active search time (min)" if active else "Full search evaluation number", 18, color=MUTED, anchor="mt")
    best, prev = None, None
    for t, score, r in points:
        px = fx(t)
        if score is None:
            draw.line((px - 5, bottom - 9, px + 5, bottom + 1), fill=FAIL, width=2)
            draw.line((px + 5, bottom - 9, px - 5, bottom + 1), fill=FAIL, width=2)
        elif r.get("event_id") in flagged:
            py = fy(score)
            draw.polygon([(px, py - 8), (px + 8, py), (px, py + 8), (px - 8, py)], outline=GOLD, width=3)
        else:
            py = fy(score)
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=BLUE)
            if best is None:
                best, prev = score, px
            elif score > best:
                draw.line((prev, fy(best), px, fy(best), px, py), fill=BLUE, width=3)
                best, prev = score, px
    if best is not None:
        draw.line((prev, fy(best), right, fy(best)), fill=BLUE, width=3)


def main():
    cases = [
        ("SH/prepared-gdn-six-hour-20261128/gdn_fwd-serial-r1", "A  GDN, six-hour serial", "77 shapes  |  time cap  |  three separate final repeats", "Search aggregate speedup", True, ()),
        ("JG/astra--gdn_fwd-single-t8192_n20-rep3", "B  GDN, JustGoal", "One shape  |  branch revisit and late improvement", "Speedup vs. fixed strong baseline", False, ()),
        ("A800/batch2--linear_sigmoid_mul--atrex_fast", "C  Linear sigmoid multiply, Atrex fast", "Nine shapes  |  gold diamonds mark F.linear contract issue", "Arithmetic mean shape speedup", False, ("2", "3")),
        ("A800/batch2--linear_sigmoid_mul--simple_loop", "D  Linear sigmoid multiply, simple loop", "Nine shapes  |  fused implementation progressively refined", "Arithmetic mean shape speedup", False, ()),
        ("KDA/dsa_decode_fwd/r1", "A  DSA, KDA", "Five shapes  |  driver failure after observed search", "Search aggregate speedup", True, ()),
        ("KDA/gdn_fwd/r1", "B  GDN, KDA", "77 shapes  |  driver failure after observed search", "Search aggregate speedup", True, ()),
    ]
    wanted = {x[0] for x in cases}
    records = {rid: [] for rid in wanted}
    for row in read(INDEX / "events.jsonl"):
        if row["run_id"] in wanted and row["kind"] == "measurement":
            records[row["run_id"]].append(row)
    for blocks, title, sub, file in (
        (cases[:4], "Historical kernel search trajectories", "Each panel has its own evaluator and scale. Points are search measurements.", "typical-trajectories.png"),
        (cases[4:], "KDA histories with driver failure", "Curves end at the archived observation. They use different tasks and scales.", "kda-observed-trajectories.png"),
    ):
        nrows = math.ceil(len(blocks) / 2)
        height = 165 + nrows * 455
        image = Image.new("RGB", (1720, height), "#ffffff")
        draw = ImageDraw.Draw(image)
        label(draw, (56, 27), title, 40, True)
        label(draw, (57, 83), sub, 22, color=MUTED)
        for i, (rid, name, caption, y_axis, active, flagged) in enumerate(blocks):
            panel(draw, (54 + i % 2 * 821, 139 + i // 2 * 455, 788, 429),
                  order_events(rid, records[rid]), name, caption, y_axis, active, flagged)
        label(draw, (56, height - 36), "Blue line: best observed passing, unflagged result. Red cross: no passing score. Gold: measured, with contract issue.", 19, color=MUTED)
        image.save(DEST / file)


if __name__ == "__main__":
    main()
