"""Rebuild the tables, paired-latency data, and figure from the offline archive."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


OUT = Path(__file__).resolve().parent
DATA = OUT / "data"
TRACE = OUT.parents[1] / "Kernel_Trace"
GOAL = TRACE / "20261128-gdn-codex-goal-6h"
V1 = TRACE / "20261209-prototype-gdn-v1"
KDA = TRACE / "20261207-gdn-kda"
DYNAMIC = TRACE / "20261209-prototype-gdn-dynamic"
HARNESS = TRACE / "20261128-gdn-shape-harness-6h"

# Primary change per submission from Goal analysis/SEARCH_FOCUS.md.
CHANGES = {
    "Layout and scheduling": (21, 27, 31, 34, 35, 38, 40, 42, 46, 49),
    "Prefetch and unrolling": (25, 26, 28, 39, 41, 43, 47, 50, 51),
    "Gate/projection and arithmetic": (23, 24, 30, 33, 37, 48, 52),
    "Launch and allocation": (22, 32, 36, 44, 45),
    "CUDA rewrite or combined changes": (20, 29),
}
GROUPS = ("Short", "Longer, lower batch", "Longer, higher batch")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_csv(name, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def search_path(run, submission):
    return run / f"{submission:04d}" / "evaluation" / "evaluation.json"


def final_path(run, measurement):
    return run / "final" / "measurements" / measurement / "evaluation.json"


def route(i):
    if i in (2, 3, 4, 5, 10):
        return "Chunked state update"
    if i in (20, 25):
        return "CUDA recurrence"
    if i in (1, 6, 7, 8, 11, 12, 13):
        return "Fused Triton/Gluon recurrence"
    return "Triton/Gluon recurrence with optional precompute"


def collect_search():
    decisions = {d["submission"]: d for d in jsonl(GOAL / "analysis/decisions.jsonl")}
    primary = {i: change for change, indices in CHANGES.items() for i in indices}
    assert sorted(primary) == list(range(20, 53))
    rows, best, records = [], None, []
    for submission in jsonl(GOAL / "submissions.jsonl"):
        i = submission["submission"]
        score = submission["speedup"]
        if score is not None and (best is None or score > best):
            best = score
            records.append(i)
        path = search_path(GOAL, i)
        normalization = path.with_name("normalized.json")
        timing = load(normalization) if normalization.exists() else {}
        decision = decisions[i]
        rows.append({
            "submission": f"{i:04d}",
            "status": submission["status"],
            "effective_seconds_at_receipt": submission["search_active_seconds_at_receipt"],
            "search_score": score,
            "best_search_score": best,
            "route": route(i),
            "primary_change_after_0019": primary.get(i, ""),
            "queue_seconds": timing.get("queue_seconds"),
            "evaluator_gpu_phase_seconds": timing.get("gpu_seconds"),
            "source": (path.parent.parent.relative_to(TRACE) / "source").as_posix(),
            "decision_record_line": i,
            "protocol_lines": " ".join(str(x["line"]) for x in decision["process_evidence"]),
        })
    assert len(rows) == 52
    assert sum(r["search_score"] is not None for r in rows) == 49
    assert [i for i in records if i > 19] == [43]
    return rows


def workload_receipt(path, seeds):
    d = load(path)
    assert d["all_pass"] is True
    assert d["candidate_timing_source"] == "worker_cuda_events"
    rows, scores = {}, []
    for shape, result in d["shapes"].items():
        assert len(result["workloads"]) > 0
        values = []
        for uuid, r in result["workloads"].items():
            assert r["all_pass"] and uuid not in rows
            assert [check["seed"] for check in r["checks"]] == seeds
            lat = r["candidate"]["median_us"]
            ref = r["reference"]["median_us"]
            samples = r["candidate"]["samples_us"]
            assert len(samples) == 20 and math.isclose(lat, median(samples))
            rows[uuid] = (shape, lat, ref)
            values.append(ref / lat)
        scores.append(geometric_mean(values))
    assert len(rows) == 100 and len(scores) == 77
    assert math.isclose(geometric_mean(scores), d["speedup"], rel_tol=1e-10)
    return rows


def group_for(t, n):
    if t <= 32:
        return GROUPS[0]
    return GROUPS[1] if n < 8 else GROUPS[2]


def matches(cohort, t, n):
    extra = {
        "All": True,
        "Short, single sequence": t <= 32 and n == 1,
        "Outside short specialization": not (t <= 32 and n == 1),
        "T>=2048": t >= 2048,
        "T=8192": t == 8192,
        "T>32, N<4": t > 32 and n < 4,
        "33<=T<=128": 32 < t <= 128,
        "T>128": t > 128,
        "T>=76, N<=5": t >= 76 and n <= 5,
        "T>=4096, N>=20": t >= 4096 and n >= 20,
    }
    return extra.get(cohort, group_for(t, n) == cohort)


def collect_pairs():
    search_seeds, final_seeds = [0, 1, 2], [101, 102, 103]
    specs = [
        ("goal_0007_over_0010", GOAL, 7, GOAL, 10),
        ("goal_0013_over_0010", GOAL, 13, GOAL, 10),
        ("goal_0019_over_0010", GOAL, 19, GOAL, 10),
        ("goal_0007_over_0011", GOAL, 7, GOAL, 11),
        ("goal_0011_over_0013", GOAL, 11, GOAL, 13),
        ("goal_0013_over_0014", GOAL, 13, GOAL, 14),
        ("goal_0017_over_0018", GOAL, 17, GOAL, 18),
        ("goal_0018_over_0019", GOAL, 18, GOAL, 19),
        ("goal_0019_over_0043", GOAL, 19, GOAL, 43),
        ("goal_0026_over_0043", GOAL, 26, GOAL, 43),
        ("goal_0007_over_v1_search", GOAL, 7, V1, 21),
        ("goal_0019_over_v1_search", GOAL, 19, V1, 21),
        ("goal_0043_over_v1_search", GOAL, 43, V1, 21),
        ("v1_r16_over_r8_forward", V1, 20, V1, 21),
        ("v1_r16_over_r8_reverse", V1, 25, V1, 23),
        ("v1_fused_over_split_forward", V1, 40, V1, 43),
        ("v1_fused_over_split_reverse", V1, 47, V1, 45),
    ]
    comparisons = [
        (label, search_path(a, i), search_path(b, j), search_seeds)
        for label, a, i, b, j in specs
    ]
    for i in range(1, 4):
        goal = final_path(GOAL, f"e{52+i:06d}")
        comparisons.append((f"goal_0043_over_v1_final_{i}", goal, final_path(V1, "01"), final_seeds))
        harness = final_path(HARNESS, f"e{33+i:06d}")
        comparisons.append((f"goal_0043_over_harness_final_{i}", goal, harness, final_seeds))

    receipts = {}
    for _, a, b, seeds in comparisons:
        for path in (a, b):
            if path not in receipts:
                receipts[path] = workload_receipt(path, seeds)

    workload_rows, shape_rows, group_rows = [], [], []
    for label, a, b, seeds in comparisons:
        left, right = receipts[a], receipts[b]
        assert left.keys() == right.keys()
        by_shape = defaultdict(list)
        for uuid, (shape, left_us, reference_us) in left.items():
            right_shape, right_us, right_ref = right[uuid]
            assert right_shape == shape and right_ref == reference_us
            ratio = left_us / right_us
            by_shape[shape].append(ratio)
            workload_rows.append({
                "comparison": label,
                "shape": shape,
                "uuid": uuid,
                "numerator_us": left_us,
                "denominator_us": right_us,
                "reference_us": reference_us,
                "ratio": ratio,
            })
        shapes = []
        for shape, ratios in by_shape.items():
            t, n = map(int, shape[1:].split("_n"))
            shapes.append({
                "comparison": label,
                "shape": shape,
                "total_tokens": t,
                "sequences": n,
                "plot_group": group_for(t, n),
                "workloads": len(ratios),
                "shape_ratio": geometric_mean(ratios),
                "workload_ratios_gt_1": sum(r > 1 for r in ratios),
            })
        shape_rows.extend(shapes)
        for cohort in (*GROUPS, "All", "Short, single sequence", "Outside short specialization",
                       "T>=2048", "T=8192", "T>32, N<4", "33<=T<=128", "T>128",
                       "T>=76, N<=5", "T>=4096, N>=20"):
            selected = [s for s in shapes if matches(cohort, s["total_tokens"], s["sequences"])]
            ratios = [s["shape_ratio"] for s in selected]
            group_rows.append({
                "comparison": label,
                "cohort": cohort,
                "shapes": len(selected),
                "workloads": sum(s["workloads"] for s in selected),
                "geomean_shape_ratio": geometric_mean(ratios),
                "shape_ratios_gt_1": sum(r > 1 for r in ratios),
                "workload_ratios_gt_1": sum(s["workload_ratios_gt_1"] for s in selected),
                "numerator_receipt": a.relative_to(TRACE).as_posix(),
                "denominator_receipt": b.relative_to(TRACE).as_posix(),
                "correctness_seeds": " ".join(map(str, seeds)),
                "timing_input_seed": 0,
            })
    return workload_rows, shape_rows, group_rows


def implementation_table():
    entries = [
        ("Goal", GOAL, 7, "Gluon token recurrence, 32-lane reduction",
         "Fused gate and state update, fixed 8 V rows and 4 warps", "candidate.py"),
        ("Goal", GOAL, 10, "Triton chunk-16, FP32 state at chunk boundaries",
         "Prepare and consume with one global scratch buffer, TF32x3 for FP32 dots, all inputs", "candidate.py"),
        ("Goal", GOAL, 19, "Gluon token recurrence, 16-lane reduction",
         "Separate gate, beta and Q·K when T > 32. C++ launcher, 8 V rows for N < 4 and 16 otherwise",
         "candidate.py"),
        ("Goal", GOAL, 43, "Goal 0019 recurrence with a statically unrolled path",
         "Fully unroll for N = 1 and T ≤ 32. Retain 0019 precompute, row dispatch and launcher", "candidate.py"),
        ("Prototype V1", V1, 21, "Gluon token recurrence, 32-lane reduction",
         "One fused kernel, fixed 8 V rows and 4 warps", "candidate.py"),
        ("KDA", KDA, 20, "Triton token recurrence, K split into four 32-wide vectors",
         "One fused kernel, preloads two tokens per loop iteration, 8 V rows and 2 warps", "candidate.py"),
        ("Prototype Dynamic", DYNAMIC, 34, "Triton chunk-32 plus direct recurrence",
         "Two stages at T ≥ 76, with TF32x3 prepare and compensated BF16 dot in recurrence. One-warp direct kernel otherwise",
         "candidate.py"),
        ("Shape Harness", HARNESS, 28, "Triton chunk-16 plus CUDA token recurrence",
         "Two-stage compact chunk route for N ≥ 8, CUDA recurrence otherwise", "candidate.py"),
    ]
    rows = []
    for name, run, i, organization, dispatch, filename in entries:
        score = load(search_path(run, i))["speedup"]
        summary = load(run / "final" / "summary.json")
        selected = summary["selected_submission"] == i
        final = summary["final_geomean_speedup"] if selected else None
        repetitions = summary["independent_repetition_speedups"] if selected else []
        rel = f"../../../Kernel_Trace/{run.name}"
        rows.append({
            "run": name,
            "submission": f"{i:04d}",
            "organization": organization,
            "fusion_and_dispatch": dispatch,
            "search_score": score,
            "final_score": final,
            "final_repetitions": len(repetitions),
            "final_repetition_scores": " ".join(map(str, repetitions)),
            "source": f"{rel}/{i:04d}/source/{filename}",
            "search_receipt": f"{rel}/{i:04d}/evaluation/evaluation.json",
            "final_summary": f"{rel}/final/summary.json" if selected else "",
        })

    lines = [
        "# GDN implementation comparison",
        "",
        "All rows implement the same GDN prefill task. *T* is total tokens and *N* is sequences. "
        "Search and final columns report full-task speedups against the frozen reference. "
        "Final values give the geometric mean across independent repetitions where available.",
        "",
        "| Run and submission | Computation | Fusion and dispatch | Search | Independent final |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for r in rows:
        final = "—"
        if r["final_score"] is not None:
            final = f'[{r["final_score"]:.2f}×]({r["final_summary"]}) ({r["final_repetitions"]} rep.)'
        lines.append(
            f'| [{r["run"]} {r["submission"]}]({r["source"]}) | {r["organization"]} | '
            f'{r["fusion_and_dispatch"]} | [{r["search_score"]:.2f}×]({r["search_receipt"]}) | {final} |'
        )
    (OUT / "implementation-comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def draw_figure(search, shapes, groups):
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": "#263543",
        "xtick.color": "#263543", "ytick.color": "#263543", "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 5.0), gridspec_kw={"width_ratios": [1.17, 1]})
    fig.subplots_adjust(left=.064, right=.984, top=.86, bottom=.26, wspace=.31)
    ink, blue, orange, teal, purple = "#172b3c", "#0072b2", "#b7520c", "#008069", "#785488"
    for ax in (left, right):
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#95a4b0")
        ax.tick_params(length=0, pad=6)

    scored = [r for r in search if r["search_score"] is not None]
    xs = [r["effective_seconds_at_receipt"] / 60 for r in scored]
    left.step(xs + [360], [r["best_search_score"] for r in scored] + [scored[-1]["best_search_score"]],
              where="post", color=ink, linewidth=1.35, label="Best so far", zorder=2)
    styles = [
        ("Fused Triton/Gluon recurrence", "Fused recurrence", teal, "o"),
        ("Triton/Gluon recurrence with optional precompute", "Recurrence with precompute path", blue, "o"),
        ("Chunked state update", "Chunked state update", orange, "s"),
        ("CUDA recurrence", "Handwritten CUDA recurrence", purple, "^"),
    ]
    for family, label, color, marker in styles:
        selected = [r for r in scored if r["route"] == family]
        left.scatter([r["effective_seconds_at_receipt"] / 60 for r in selected],
                     [r["search_score"] for r in selected], s=23, c=color, marker=marker,
                     edgecolors="white", linewidth=.4, label=label, zorder=3)
    for cid, offset in [("0010", (29, -22)), ("0019", (-22, 22)), ("0043", (-5, 22))]:
        row = next(r for r in scored if r["submission"] == cid)
        xy = (row["effective_seconds_at_receipt"] / 60, row["search_score"])
        left.annotate(f'{cid}  {xy[1]:.2f}×', xy, xytext=offset, textcoords="offset points",
                      color=ink, fontsize=8, weight="bold", ha="center", va="center",
                      arrowprops={"arrowstyle": "-", "color": "#7e8d99", "linewidth": .75, "shrinkB": 4})
    left.set(xlim=(0, 360), ylim=(47, 177), xticks=range(0, 361, 60),
             yticks=(60, 80, 100, 120, 140, 160),
             xlabel="Effective search time at receipt (min)", ylabel="Full-task search speedup")
    left.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    left.grid(axis="y", color="#e0e6eb", linewidth=.7)
    left.set_title("A   Goal search trajectory", loc="left", color=ink, weight="bold", fontsize=12, pad=12)
    left.legend(loc="upper left", bbox_to_anchor=(-.025, -.22), ncol=2, frameon=False,
                fontsize=7.4, columnspacing=1.0, handletextpad=.45)

    main = "goal_0019_over_v1_search"
    cohort = {(r["comparison"], r["cohort"]): r for r in groups}
    row_labels = []
    labels = ("Short   T ≤ 32", "Longer   N < 8", "Longer   N ≥ 8")
    for y, name, label in zip((2, 1, 0), GROUPS, labels):
        values = sorted(s["shape_ratio"] for s in shapes if s["comparison"] == main and s["plot_group"] == name)
        srow = cohort[main, name]
        row_labels.append(f'{label}\n{srow["shapes"]} shapes / {srow["workloads"]} UUIDs')
        jitter = [y + .18 + .035 * ((i * 5 % 7) - 3) for i in range(len(values))]
        right.scatter(values, jitter, s=14, alpha=.56, c=blue, linewidths=0, zorder=3,
                      label="Individual search shapes" if y == 2 else None)
        gm = srow["geomean_shape_ratio"]
        right.scatter(gm, y + .18, s=55, c=blue, marker="D", edgecolors="white", linewidth=.75,
                      zorder=4, label="Search group geomean" if y == 2 else None)
        validation = sorted(
            cohort[f"goal_0043_over_v1_final_{i}", name]["geomean_shape_ratio"] for i in range(1, 4)
        )
        right.hlines(y - .20, min(validation), max(validation), color=orange, linewidth=1.1, zorder=2)
        right.scatter(validation, [y - .20, y - .14, y - .26], s=22, c=orange, marker="s", edgecolors="white",
                      linewidth=.5, zorder=3, label="Final group geomeans (3 Goal reps.)" if y == 2 else None)
    main_ratios = [r["shape_ratio"] for r in shapes if r["comparison"] == main]
    low = 2 ** math.floor(math.log2(min(main_ratios)))
    high = 2 ** math.ceil(math.log2(max(main_ratios)))
    ticks = [2 ** i for i in range(round(math.log2(low)), round(math.log2(high)) + 1)]
    right.set_xscale("log", base=2)
    right.set(xlim=(low * .96, high * 1.04), ylim=(-.55, 2.55),
              xlabel="Goal / V1 latency on the same UUIDs", yticks=[2, 1, 0], yticklabels=row_labels)
    right.xaxis.set_major_locator(FixedLocator(ticks))
    right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    right.xaxis.set_minor_locator(NullLocator())
    right.tick_params(axis="y", labelsize=7.7)
    for y in (.5, 1.5):
        right.axhline(y, color="#edf1f4", linewidth=.8)
    right.grid(axis="x", color="#edf1f4", linewidth=.7)
    right.axvline(1, color="#617485", linewidth=.9, linestyle=(0, (3, 3)), zorder=1)
    right.set_title("B   Goal versus Prototype V1", loc="left", color=ink, weight="bold", fontsize=12, pad=12)
    right.text(.0, 1.009, "← Goal faster", transform=right.transAxes, fontsize=7.6, color="#506375")
    right.text(1.0, 1.009, "V1 faster →", transform=right.transAxes, fontsize=7.6, color="#506375", ha="right")
    right.legend(loc="upper left", bbox_to_anchor=(-.025, -.22), ncol=2, frameon=False,
                 fontsize=7.4, columnspacing=.9, handletextpad=.4)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"gdn-goal-6h.{ext}", dpi=300)
    plt.close(fig)


def main():
    DATA.mkdir(exist_ok=True)
    search = collect_search()
    workloads, shapes, groups = collect_pairs()
    implementations = implementation_table()
    for name, rows in [
        ("search-submissions.csv", search), ("paired-workloads.csv", workloads),
        ("paired-shapes.csv", shapes), ("paired-groups.csv", groups),
        ("implementations.csv", implementations),
    ]:
        write_csv(name, rows)
    draw_figure(search, shapes, groups)
    print("Search statuses", dict(Counter(r["status"] for r in search)))
    print(f"Exported {len(workloads)} UUID pairs, {len(shapes)} shape ratios, and {len(groups)} group ratios.")


if __name__ == "__main__":
    main()
