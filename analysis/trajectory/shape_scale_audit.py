"""Analyze shape scope from frozen archives. Run from the workspace root."""

import json
import math
import random
import re
from pathlib import Path
from statistics import geometric_mean, median, quantiles

OUT = Path(__file__).resolve().parents[1] / "06_Shape数量"
EARLY = Path("experiments/local-justgoal-fixed-eval-20261103")
LATE = Path("experiments/shape-harness-vs-serial")
SHAPES = ("t30_n1", "t5709_n2", "t8192_n20")
CAMPAIGNS = {
    "astra": "strong-multishape-astra-medium-20261104",
    "luna": "strong-multishape-v1",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def latency(record, shape):
    result = (record.get("shapes") or {}).get(shape) or {}
    value = (result.get("candidate") or {}).get("median_us")
    return value if result.get("all_pass") is True and value is not None and value > 0 else None


def trajectory(folder, fixed):
    final = load(folder / "final.json")
    manifest = load(folder / "manifest.json")
    history = []
    for f in sorted((folder / "evaluations").glob("*/record.json")):
        r = load(f)
        if r.get("mode") != "evaluate":
            continue
        shape_status = {s: x.get("all_pass") for s, x in (r.get("shapes") or {}).items()}
        ls = {s: v for s in manifest["shape_ids"] if (v := latency(r, s)) is not None}
        history.append(dict(id=f.parent.name, source_sha=r.get("source_sha256"),
                            all_pass=r.get("all_pass"), latencies=ls, shape_status=shape_status,
                            official_score=r.get("speedup"), evaluator_s=r.get("elapsed_s"),
                            record=f.as_posix()))
    final_result = final["validation"]
    final_seconds = {s: latency(final_result, s) for s in manifest["shape_ids"]}
    final_fixed = {s: fixed[s] / v for s, v in final_seconds.items()}
    first = next((i for i, r in enumerate(history, 1) if r["all_pass"] is True), None)
    partial = [r for r in history if r["all_pass"] is False and True in r["shape_status"].values()]
    correct_timed = [r for r in history if r["all_pass"] is True and set(r["latencies"]) == set(manifest["shape_ids"])]
    evaluator_s = [r["evaluator_s"] for r in correct_timed if r["evaluator_s"] is not None]
    return dict(folder=folder.as_posix(), shape_ids=manifest["shape_ids"], stop=final["stop_reason"],
                target_reached=final_result["goal_reached"], correct=final_result["all_pass"],
                active_s=final["active_elapsed_s"], token_budget_used=final["budget_tokens"],
                final_latency_us=final_seconds, final_fixed_speedup=final_fixed,
                final_measured_speedup={s: r.get("speedup") for s, r in final_result["shapes"].items()},
                search_calls=len(history), first_all_pass_call=first,
                full_correct_timed=len(correct_timed), search_median_eval_s=median(evaluator_s) if evaluator_s else None,
                partial_correct_calls=[r["id"] for r in partial],
                partial_correct_with_times=[r["id"] for r in partial if r["latencies"]],
                history=history)


def early_comparison():
    fixed = {s: r["qualification_median_us"] for s, r in load(EARLY / "baseline-selection.json")["tasks"]["gdn_fwd"].items()}
    pairs = []
    for model, campaign in CAMPAIGNS.items():
        root = EARLY / "campaigns" / campaign / "runs"
        for rep in range(1, 4):
            multi = trajectory(root / f"gdn_fwd-multi-all3-rep{rep}", fixed)
            single = {s: trajectory(root / f"gdn_fwd-single-{s}-rep{rep}", fixed) for s in SHAPES}
            single_lats = {s: single[s]["final_latency_us"][s] for s in SHAPES}
            v = multi["final_latency_us"]
            ratios = {s: single_lats[s] / v[s] for s in SHAPES}
            early_rows = [r for r in multi["history"] if r["all_pass"] is True and set(r["latencies"]) == set(SHAPES)]
            pairs.append(dict(model=model, repeat=rep, multi=multi, single=single,
                              multi_to_single_final_by_shape=ratios, multi_to_single_final=geometric_mean(ratios.values()),
                              multi_to_single_own_final_ref=geometric_mean(
                                  multi["final_measured_speedup"][s] / single[s]["final_measured_speedup"][s] for s in SHAPES),
                              multi_final_fixed_aggregate=geometric_mean(multi["final_fixed_speedup"].values()),
                              single_final_fixed_aggregate=geometric_mean(single[s]["final_fixed_speedup"][s] for s in SHAPES),
                              multi_to_single_active=multi["active_s"] / sum(r["active_s"] for r in single.values()),
                              multi_to_single_tokens=multi["token_budget_used"] / sum(r["token_budget_used"] for r in single.values()),
                              three_shape_search_pool=evaluate_pool(early_rows, SHAPES) if early_rows else None))
    return dict(fixed_qualification_us=fixed, pairs=pairs)


def late_condition(folder):
    state = load(folder / "state.json")
    cfg = load(folder / "config.json")
    final = load(folder / "final.json")
    search, verification = [], []
    for l in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r.get("type") != "evaluation":
            continue
        if r.get("phase") == "final":
            verification.append(r)
        elif r.get("phase") == "search":
            search.append(r)
    shape_ids = cfg["task"]["shape_ids"]
    rows, seen = [], set()
    for r in search:
        latencies = r.get("latencies_us") or {}
        sha = r.get("source_sha256")
        if r["all_pass"] is not True or set(latencies) != set(shape_ids) or not sha or sha in seen:
            continue
        if not all(v > 0 and math.isfinite(v) for v in latencies.values()):
            continue
        seen.add(sha)
        rows.append(dict(id=r["id"], latencies=latencies, source_sha=sha))
    gpu = sum(r.get("gpu_seconds") or 0 for r in search)
    repeat_sha = {r.get("source_sha256") for r in verification}
    if len(repeat_sha) != 1 or repeat_sha != {final["source_sha256"]}:
        raise ValueError("Final stability estimates require a single verified source identity")
    spreads = {s: max(v) / min(v) for s in shape_ids if (v := [r["latencies_us"][s] for r in verification])}
    return dict(folder=folder.as_posix(), shape_ids=shape_ids, total_workloads=cfg["task"]["workload_count"],
                workflow=cfg["search"]["workflow"], policy=cfg["search"]["policy"], final=final["final_geomean_speedup"],
                final_repeats=[math.exp(x) for x in final["final_log_scores"]],
                search_calls=len(search), passing=sum(r["all_pass"] is True for r in search),
                distinct_passing=len(rows), six_hour_effort_s=state["search_active_seconds"],
                gpu_evaluator_s=gpu, gpu_evaluator_median_pass_s=median(r["gpu_seconds"] for r in search if r["all_pass"] is True),
                queue_s=state["search_queue_seconds"], tokens=state["used"]["budget_tokens"],
                final_same_source_max_over_min=spreads, final_same_source_median_spread=median(spreads.values()),
                pool=evaluate_pool(rows, shape_ids), rows=rows)


def longest_drought(log_scores, margin=0.03):
    best, longest, since = log_scores[0], 0, 0
    for score in log_scores[1:]:
        if best - score > math.log1p(margin):
            best, since = score, 0
        else:
            since += 1
            longest = max(longest, since)
    return longest


def evaluate_pool(rows, shapes, margin=0.10):
    # Same shape identities, same score geometry, fixed already-generated candidate pool.
    values = [tuple(math.log(row["latencies"][s]) for s in shapes) for row in rows]
    n = len(shapes)
    scores = [sum(v) / n for v in values]
    lead = min(range(len(rows)), key=scores.__getitem__)
    incumbent = values[lead]
    limit = math.log1p(margin)
    minimum = [min(shape) for shape in zip(*values)]
    covered = 0
    alternatives = []
    best_one = 0.0
    for idx, v in enumerate(values):
        d = [a - b for a, b in zip(incumbent, v)]
        if idx == lead:
            continue
        best_one = max(best_one, sum(max(0.0, x) for x in d) / n)
        won = [s for s, x in zip(shapes, d) if x > limit]
        lost = [s for s, x in zip(shapes, d) if x < -limit]
        if won and lost:
            alternatives.append(dict(id=rows[idx]["id"], won=won, lost=lost))
    both_covered = set()
    for row in alternatives:
        both_covered.update(row["won"])
    for a, m in zip(incumbent, minimum):
        covered += int(a - m > limit)
    result = dict(leader=rows[lead]["id"], measured_envelope_gain=math.expm1((sum(incumbent) - sum(minimum)) / n),
                  best_one_backup_gain=math.expm1(best_one), shape_fraction_with_alt_above_margin=covered / n,
                  shape_fraction_with_crossover_above_margin=len(both_covered) / n,
                  has_crossover=bool(alternatives), candidates_with_crossover=len(alternatives),
                  longest_distinct_passes_without_3pct=longest_drought(scores))
    return result


def summarize(rows):
    output = dict(samples=len(rows), crossover_fraction=sum(x["has_crossover"] for x in rows) / len(rows))
    for k in ("measured_envelope_gain", "best_one_backup_gain", "shape_fraction_with_alt_above_margin",
              "shape_fraction_with_crossover_above_margin", "longest_distinct_passes_without_3pct"):
        series = [x[k] for x in rows]
        if len(series) == 1:
            lo = hi = series[0]
        else:
            lo, _, hi = quantiles(series, n=4, method="inclusive")
        output[k] = dict(median=median(series), q1=lo, q3=hi)
    return output


def subsample(serial, repetitions=400, seed=20261208):
    rng = random.Random(seed)
    archive = serial["rows"]
    shapes = serial["shape_ids"]
    orderings = [rng.sample(shapes, len(shapes)) for _ in range(repetitions)]
    blocks = {}
    for k in (1, 2, 3, 5, 10, 20, 40, 77):
        subsets = [shapes] if k == len(shapes) else [x[:k] for x in orderings]
        blocks[str(k)] = summarize([evaluate_pool(archive, s) for s in subsets])
    tokens = {s: int(re.fullmatch(r"t(\d+)_n\d+", s)[1]) for s in shapes}
    short = [s for s in shapes if tokens[s] <= 64]
    long = [s for s in shapes if tokens[s] == 8192]
    contrasts = {}
    for k in (3, 5, 10):
        groups = {
            "short_only": [rng.sample(short, k) for _ in range(repetitions)],
            "t8192_only": [rng.sample(long, k) for _ in range(repetitions)],
            "mixed_short_t8192": [rng.sample(short, k // 2) + rng.sample(long, k - k // 2) for _ in range(repetitions)],
        }
        contrasts[str(k)] = {label: summarize([evaluate_pool(archive, s) for s in cases]) for label, cases in groups.items()}
    stable = [s for s in shapes if serial["final_same_source_max_over_min"][s] <= 1.2]
    stable_orders = [rng.sample(stable, len(stable)) for _ in range(repetitions)]
    stable_by_k = {}
    for k in (1, 2, 3, 5, 10, len(stable)):
        subsets = [stable] if k == len(stable) else [x[:k] for x in stable_orders]
        stable_by_k[str(k)] = summarize([evaluate_pool(archive, s, margin=0.25) for s in subsets])
    a, b = (next(x["latencies"] for x in archive if x["id"] == i) for i in ("e000013", "e000014"))
    shared_three = {s: a[s] / b[s] for s in SHAPES}
    example = dict(before="e000013", after="e000014", shared_three=shared_three,
                   shared_three_geomean=geometric_mean(shared_three.values()),
                   all77_geomean=geometric_mean(a[s] / b[s] for s in shapes))
    return dict(repetitions=repetitions, seed=seed, distinct_candidates=len(archive),
                shape_groups={"short_T_le_64": short, "T_eq_8192": long}, subset_size=blocks, fixed_size_composition=contrasts,
                rank_reversal_example=example,
                full_77_at_25pct_margin=evaluate_pool(archive, shapes, margin=0.25),
                filter_by_selected_source_final_spread=dict(max_allowed_spread=1.2, crossover_margin=0.25,
                                                            shapes=stable, subset_size=stable_by_k))


def main():
    early = early_comparison()
    folders = [
        LATE / "prepared-gdn-six-hour-20261128/runs/gdn_fwd-serial-r1",
        LATE / "prepared-gdn-six-hour-20261128/runs/gdn_fwd-shape-r1",
        LATE / "prepared-gdn-six-hour-c-20261129/runs/gdn_fwd-aggregate-r1",
    ]
    late = [late_condition(folder) for folder in folders]
    assert all(x["shape_ids"] == late[0]["shape_ids"] for x in late)
    result = dict(early=early, late=late, offline_reweighting=subsample(late[0]))
    (OUT / "shape_scale_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for row in early["pairs"]:
        print(row["model"], row["repeat"], "multi/single", round(row["multi_to_single_final"], 4),
              "relative active", round(row["multi_to_single_active"], 4))
    for k, row in result["offline_reweighting"]["subset_size"].items():
        print(k, round(row["measured_envelope_gain"]["median"], 4), round(row["crossover_fraction"], 4),
              row["longest_distinct_passes_without_3pct"]["median"])


if __name__ == "__main__":
    main()
