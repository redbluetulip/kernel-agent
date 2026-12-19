"""Read-only descriptive audit of archived timing JSON; never runs GPU code."""
from pathlib import Path
from itertools import combinations
from statistics import median
import hashlib
import json

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
TARGETS = [
    ("local-episode-trials-20261028", "silu_and_mul"),
    ("local-episode-trials-20261028", "fused_add_rms_norm"),
    ("local-episode-trials-20261028", "linear_sigmoid_mul"),
    ("local-episode-trials-remaining-20261029", "rms_norm"),
]

def read(path):
    data = path.read_bytes()
    return json.loads(data.decode("utf-8-sig")), {
        "path": str(path), "sha256": hashlib.sha256(data).hexdigest()
    }

blocks = []
for experiment, operator in TARGETS:
    for rep in range(1, 4):
        folder = WORKSPACE / "experiments" / experiment / "post-validation" / operator / f"rep{rep}"
        summary_path = folder / "summary.json"
        if not summary_path.exists():
            blocks.append({"operator": operator, "rep": rep, "status": "summary_missing"})
            continue
        summary, source = read(summary_path)
        shapes, shape_source = read(folder / "workspace" / "shapes.json")
        shape_ids = sorted(shapes, key=int)
        rows, excluded, sources = [], [], [source, shape_source]
        for candidate in summary["candidates"]:
            trial = candidate["trial"]
            if candidate.get("correctness_pass") is not True:
                excluded.append({"trial": trial, "reason": "archived_correctness_not_pass"})
                continue
            times = []
            for number in range(1, 4):
                path = folder / f"t{trial:03d}" / f"timing-{number}.json"
                if not path.exists():
                    break
                item, provenance = read(path)
                sources.append(provenance)
                result = item.get("result", {})
                timing = result.get("latency_us_by_shape", {})
                if (item.get("exit_code") != 0 or result.get("all_pass") is not True
                    or set(timing) != set(shape_ids)
                    or not all(isinstance(timing[s], (int, float)) and timing[s] > 0 for s in shape_ids)):
                    break
                times.append([timing[s] for s in shape_ids])
            if len(times) != 3:
                excluded.append({"trial": trial, "reason": "three_complete_positive_timing_vectors_unavailable"})
                continue
            rows.append({"trial": trial, "latency_us": [median(t[i] for t in times) for i in range(len(shape_ids))]})
        block = {"operator": operator, "rep": rep, "hardware_from_plan": "RTX 4060 Laptop 8GB sm_89",
                 "shape_ids": shape_ids, "eligible_candidates": rows, "excluded": excluded,
                 "sources": sources, "status": "descriptive_only"}
        if rows:
            means = [sum(r["latency_us"])/len(shape_ids) for r in rows]
            best = min(range(len(rows)), key=lambda i: means[i])
            oracle = sum(min(r["latency_us"][i] for r in rows) for i in range(len(shape_ids)))/len(shape_ids)
            block.update({"best_single_trial": rows[best]["trial"], "best_single_mean_us": means[best],
                          "row_min_mean_us": oracle, "row_min_latency_reduction_percent": 100*(1-oracle/means[best])})
            selected = {}
            for k in range(1, min(3, len(rows))+1):
                scored = ((sum(min(rows[j]["latency_us"][i] for j in indices) for i in range(len(shape_ids)))/len(shape_ids), indices)
                          for indices in combinations(range(len(rows)), k))
                value, indices = min(scored)
                selected[str(k)] = {"mean_us": value, "trials": [rows[j]["trial"] for j in indices],
                                    "latency_reduction_percent": 100*(1-value/means[best])}
            block["exact_observed_pool_portfolio"] = selected
        blocks.append(block)

payload = {
    "date": "2026-11-03", "new_gpu_or_model_calls": 0,
    "interpretation": "Descriptive observed-pool lower latency envelope, using uniform shape weights and within-cell median of three archived timings. Same values select and score the portfolio; no independent evaluation; not evidence of deployment gain, H1 prediction, H2 adaptation, H3 scheduling, or 3090 performance.",
    "counting": "K counts archived candidate program versions here; it is not a verified physical kernel/schedule count. Programs can contain dispatch. No dispatch overhead is included.",
    "blocks": blocks,
}
(ROOT / "LOCAL_MATRIX_AUDIT.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
for b in blocks:
    print(b["operator"], b["rep"], len(b.get("eligible_candidates", [])), b.get("row_min_latency_reduction_percent"))
