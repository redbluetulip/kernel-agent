"""Render Figure 3 from the run-level CSV. Requires Matplotlib."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter


HERE = Path(__file__).resolve().parent
COLORS = {"DSA": "#17638a", "GDN": "#9c481e"}
MARKERS = {"DSA": "o", "GDN": "D"}
INK = "#242a30"
MUTED = "#535f68"
GRID = "#dce3e7"
OFFSETS = {
    "DSA Goal": (-5, -12),
    "DSA Shape": (8, 1),
    "GDN Goal": (-9, 8),
    "GDN Shape": (8, 1),
    "GDN Shape 6 h": (-8, 9),
    "GDN Aggregate 6 h": (7, 1),
    "DSA KDA": (7, 1),
    "GDN KDA": (-8, 7),
    "DSA K-Search": (10, -6),
    "DSA Dynamic": (-6, 10),
    "DSA V1": (8, -1),
    "DSA V2": (7, 8),
    "GDN Dynamic": (-4, -8),
    "GDN V1": (-8, 8),
    "GDN V2": (8, 0),
}


def value(row, key):
    return float(row[key])


def mark(ax, x, y, row, filled, size):
    color = COLORS[row["operator"]]
    ax.scatter(x, y, s=size, marker=MARKERS[row["operator"]],
               edgecolors=color, facecolors=color if filled else "white",
               linewidths=1.15, zorder=4, clip_on=False)


def make_figure(rows):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10,
        "axes.edgecolor": "#a7b0b7", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.9, 5.25),
                                     gridspec_kw={"width_ratios": [0.83, 1.17]})
    fig.subplots_adjust(left=0.151, right=0.897, bottom=0.225, top=0.86, wspace=0.34)
    fig.text(0.151, 0.971, "Implementation-route concentration and search gain", fontsize=17,
             color=INK, weight="bold", va="top")
    for ax, title in [(left, "a   Early and late route shares"), (right, "b   Search gain after the baseline")]:
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=10)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    paired = [row for row in rows if row["paired"] == "True"]
    paired.sort(key=lambda row: (row["operator"], -value(row, "early_fine_share")))
    for y, row in enumerate(paired):
        early = 100 * value(row, "early_fine_share")
        late = 100 * value(row, "late_fine_share")
        color = COLORS[row["operator"]]
        left.plot([early, late], [y, y], color=color, alpha=0.58, linewidth=1.75)
        if abs(early - late) < 1e-8:
            mark(left, early, y, row, False, 81)
            mark(left, late, y, row, True, 26)
        else:
            mark(left, early, y, row, False, 36)
            mark(left, late, y, row, True, 36)
        left.text(104, y, f"{row['early_fine_n']} / {row['late_fine_n']}",
                  fontsize=8.1, color=MUTED, va="center")
    left.text(104, -0.7, "n", fontsize=8.1, color=MUTED, va="center")
    left.set_yticks(range(len(paired)), [row["label"] for row in paired])
    left.set_xlim(20, 116)
    left.set_ylim(len(paired) - 0.35, -1.0)
    left.set_xlabel("Share of most frequent route in each window")
    left.grid(axis="x", color=GRID, linewidth=0.7)
    left.spines["left"].set_visible(False)

    right.grid(color=GRID, linewidth=0.7)
    right.axhline(0, color="#a7b0b7", linewidth=0.8, zorder=1)
    for row in (r for r in rows if r["late_eligible"] == "True"):
        color = COLORS[row["operator"]]
        x = 100 * value(row, "late_fine_share")
        first = value(row, "late_new_gain_pct")
        all_scores = value(row, "late_receipt_gain_pct")
        if all_scores > first + 1e-8:
            right.plot([x, x], [first, all_scores], color=color, linewidth=1.2, alpha=0.64)
            mark(right, x, all_scores, row, False, 36)
        mark(right, x, first, row, True, 39)
        dx, dy = OFFSETS[row["label"]]
        right.annotate(row["label"], (x, first), xytext=(dx, dy), textcoords="offset points",
                       ha="right" if dx < 0 else "left", va="center", fontsize=8.2,
                       color=color, annotation_clip=False)
    right.set_xlim(20, 107)
    right.set_ylim(-5, 63)
    right.yaxis.set_major_locator(MultipleLocator(10))
    right.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    right.set_xlabel("Late share of most frequent route")
    right.set_ylabel("Change in best aggregate search score")

    handles = [Line2D([], [], linestyle="", marker=MARKERS[k], color=c, label=k)
               for k, c in COLORS.items()]
    styles = [
        Line2D([], [], linestyle="", marker="o", markerfacecolor="white", color=MUTED, label="Early"),
        Line2D([], [], linestyle="", marker="o", color=MUTED, label="Late"),
        Line2D([], [], linestyle="", marker="o", color=MUTED, label="First score per source"),
        Line2D([], [], linestyle="", marker="o", markerfacecolor="white", color=MUTED,
               label="All receipts, where higher"),
    ]
    fig.legend(handles=styles[:2], loc="lower left", bbox_to_anchor=(0.148, 0.07),
               frameon=False, ncol=2, handletextpad=0.4, columnspacing=1.25)
    fig.legend(handles=styles[2:], loc="lower left", bbox_to_anchor=(0.505, 0.07),
               frameon=False, ncol=2, handletextpad=0.4, columnspacing=1.25)
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.902, 0.969),
               frameon=False, ncol=2, handletextpad=0.4, columnspacing=1.0)
    return fig


def main():
    with (HERE / "run_metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["scheme"] == "primary"]
    fig = make_figure(rows)
    fig.savefig(HERE / "cross_run_search.png", dpi=300, facecolor="white")
    fig.savefig(HERE / "cross_run_search.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
