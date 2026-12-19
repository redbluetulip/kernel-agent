import math
import random
import statistics
from pathlib import Path

from .checkpoint_manager import load_prepared
from .environment import gpu_environment, mock_environment
from .evaluator import evaluate
from .experiment_logger import digest, file_hash, lock, now, read_json, write_json


def kendall_tau_b(x, y):
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i):
            a, b = x[i]-x[j], y[i]-y[j]
            if a == 0 and b == 0:
                continue
            if a == 0:
                ties_x += 1
            elif b == 0:
                ties_y += 1
            elif a*b > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant+discordant+ties_x)*(concordant+discordant+ties_y))
    return (concordant-discordant)/denominator if denominator else None


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values)-1)*q
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi]-values[lo])*(position-lo)


def rank_metrics(full, cheap):
    ft = {i for i, v in enumerate(full) if v == min(full)}
    ct = {i for i, v in enumerate(cheap) if v == min(cheap)}
    return {"tau_b": kendall_tau_b(full, cheap), "top1_agreement": len(ft) == len(ct) == 1 and ft == ct,
            "top1_ties": len(ft) != 1 or len(ct) != 1,
            "full_regret_of_cheap_top1": max(full[i]/min(full)-1 for i in ct)}


def pool_metrics(results, task, settings):
    full = [r["full"]["candidate_objective_ms"] for r in results]
    cheap = [r["cheap"]["candidate_objective_ms"] for r in results]
    metrics = rank_metrics(full, cheap)
    rng = random.Random(settings["bootstrap_seed"])
    taus, agreements = [], []
    def resampled_objective(result):
        value = weight = 0
        for shape in task["shapes"]:
            if shape["id"] not in result["per_shape"]:
                continue
            blocks = result["per_shape"][shape["id"]]["candidate_block_medians_ms"]
            med = statistics.median(rng.choices(blocks, k=len(blocks)))
            value += shape["weight"]*med
            weight += shape["weight"]
        return value/weight
    for _ in range(settings["bootstrap_replicates"]):
        bm = rank_metrics([resampled_objective(r["full"]) for r in results],
                          [resampled_objective(r["cheap"]) for r in results])
        if bm["tau_b"] is not None:
            taus.append(bm["tau_b"])
        agreements.append(int(bm["top1_agreement"]))
    metrics.update(tau_ci95=[quantile(taus, .025), quantile(taus, .975)],
                   top1_bootstrap_agreement=statistics.mean(agreements),
                   bootstrap_valid_tau_fraction=len(taus)/settings["bootstrap_replicates"],
                   uncertainty_unit="resampled timing-block medians; conditional on fixed candidate pool")
    lo = metrics["tau_ci95"][0]
    metrics["passed"] = bool(metrics["tau_b"] is not None and metrics["tau_b"] >= settings["min_tau"] and
                             lo is not None and lo >= settings["min_tau_ci_low"] and metrics["top1_agreement"] and
                             metrics["top1_bootstrap_agreement"] >= settings["min_top1_bootstrap_agreement"] and
                             metrics["full_regret_of_cheap_top1"] <= settings["max_full_regret"] and
                             metrics["bootstrap_valid_tau_fraction"] == 1)
    return metrics


def bind_output(output, binding):
    output = Path(output)
    path = output / "binding.json"
    if path.exists():
        if read_json(path) != binding:
            raise ValueError("Output binding differs; use a new output directory")
    else:
        write_json(path, binding)


def cached_eval(cfg, task_id, code, parent, directory, mock, env, subset=None, seed=0):
    directory = Path(directory)
    identity = {"candidate_sha256": file_hash(code), "parent_sha256": file_hash(parent),
                "task": digest(cfg["tasks"][task_id]), "protocol": digest(cfg["experiment"]["evaluation"]),
                "environment": env["fingerprint"], "synthetic": mock, "subset": subset, "seed": seed}
    bind_output(directory, identity)
    path = directory / "evaluation.json"
    if path.exists():
        old = read_json(path)
        if old["status"] != "infrastructure_failure":
            return old
        count = len(list(directory.glob("previous_evaluation_*.json")))
        write_json(directory / f"previous_evaluation_{count}.json", old)
    result = evaluate(cfg, task_id, code, parent, directory, mock, subset, seed)
    if result.get("environment") and result["environment"]["fingerprint"] != env["fingerprint"]:
        result = dict(result, status="infrastructure_failure", failure="environment_drift")
        write_json(path, result)
    return result


def measure_parents(cfg, prepared, mock):
    prepared = Path(prepared)
    manifest = load_prepared(cfg, prepared)
    env = mock_environment() if mock else gpu_environment()
    directory = prepared / ("mock_parents" if mock else "real_parents")
    with lock(directory / ".lock"):
        bind_output(directory, {"manifest": manifest["manifest_hash"], "environment": env["fingerprint"], "synthetic": mock})
        records = {}
        for task_id, record in manifest["tasks"].items():
            for cp, parent in record["checkpoints"].items():
                code = prepared / parent["path"]
                result = cached_eval(cfg, task_id, code, code, directory / task_id / cp, mock, env, seed=772)
                records[task_id + "/" + cp] = result
        report = {"manifest": manifest["manifest_hash"], "synthetic": mock, "environment": env,
                  "passed": all(r["status"] == "success" for r in records.values()), "parents": records}
        write_json(directory / "parents.json", report)
        return report


def run_selection(cfg, prepared, output, mock):
    prepared, output = Path(prepared), Path(output)
    manifest = load_prepared(cfg, prepared)
    env = mock_environment() if mock else gpu_environment()
    with lock(output / ".lock"):
        bind_output(output, {"manifest": manifest["manifest_hash"], "environment": env["fingerprint"], "synthetic": mock})
        if (output / "selection_report.json").exists():
            existing = read_json(output / "selection_report.json")
            if existing["passed"]:
                return existing  # Freeze an accepted report; do not change its timestamp on resume.
        report = {"created_at": now(), "manifest": manifest["manifest_hash"], "synthetic": mock,
                  "environment": env, "thresholds": cfg["experiment"]["selection"], "tasks": {}}
        # Shuffle pool order, and alternate independently measured cheap/full order.
        jobs = [(task, pid, candidate) for task, rec in manifest["tasks"].items() for pid, candidate in rec["pool"].items()]
        rng = random.Random(cfg["experiment"]["schedule_seed"])
        rng.shuffle(jobs)
        results = {t: [] for t in cfg["tasks"]}
        for task_id, pid, candidate in jobs:
            code = prepared / candidate["path"]
            modes = ["full", "cheap"]
            rng.shuffle(modes)
            entry = {"id": pid, "sha256": candidate["sha256"]}
            for mode in modes:
                subset = cfg["tasks"][task_id]["cheap_shapes"] if mode == "cheap" else None
                entry[mode] = cached_eval(cfg, task_id, code, code, output / "pool" / task_id / pid / mode,
                                          mock, env, subset, seed=991 if mode == "full" else 1993)
            results[task_id].append(entry)
        for task_id, entries in results.items():
            valid = all(r[m]["status"] == "success" for r in entries for m in ("full", "cheap"))
            metrics = pool_metrics(entries, cfg["tasks"][task_id], cfg["experiment"]["selection"]) if valid else {
                "passed": False, "reason": "Pool contains invalid/unmeasurable candidates; prerequisite indeterminate, no filtering"}
            report["tasks"][task_id] = {"pool_size": len(entries), "pool_results": entries, "metrics": metrics}
        report["passed"] = all(t["metrics"]["passed"] for t in report["tasks"].values())
        report["interpretation"] = "SYNTHETIC SOFTWARE TEST ONLY" if mock else (
            "Operational selection prerequisite met on this fixed pool only" if report["passed"] else "R3 prerequisite NOT MET; do not claim selection-generation separation")
        write_json(output / "selection_report.json", report)
        return report
