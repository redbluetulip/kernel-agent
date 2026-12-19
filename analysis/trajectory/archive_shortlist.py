"""Replay equal-size candidate shortlists using frozen Kernel_Trace timing samples."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parents[1] / "07_候选检索" / "shortlist_replay.json"
AGGREGATION = "equal-weight geometric mean within each shape, then across shapes"
MODES = {
    "all_samples": ("all", "all"),
    "first_to_second": ("first", "second"),
    "second_to_first": ("second", "first"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values):
    values = tuple(values)
    return math.fsum(values) / len(values)


def measurement(path, digest):
    data = path.read_bytes()
    digest.update(f"{path.parent.parent.name}:{hashlib.sha256(data).hexdigest()}\n".encode("ascii"))
    raw = json.loads(data)
    if raw["mode"] != "evaluate" or raw["all_pass"] is not True or raw["aggregation"] != AGGREGATION:
        raise ValueError(f"Incompatible evaluation: {path}")
    references, coverage = {}, {}
    latencies = {key: {} for key in ("all", "first", "second")}
    for shape, group in sorted(raw["shapes"].items()):
        if group["all_pass"] is not True:
            raise ValueError(f"Incorrect shape {shape}: {path}")
        group_times = {key: [] for key in latencies}
        coverage[shape] = tuple(sorted(group["workloads"]))
        if not coverage[shape]:
            raise ValueError(f"Empty workload list for {shape}: {path}")
        for uuid in coverage[shape]:
            work = group["workloads"][uuid]
            samples = work["candidate"]["samples_us"]
            if (work["all_pass"] is not True or len(samples) != 20
                    or any(not math.isfinite(x) or x <= 0 for x in samples)):
                raise ValueError(f"Invalid samples for {shape}/{uuid}: {path}")
            ref = work["reference"]["median_us"]
            if not math.isfinite(ref) or ref <= 0:
                raise ValueError(f"Invalid reference for {shape}/{uuid}: {path}")
            references[uuid] = ref
            for key, times in (("all", samples), ("first", samples[:10]), ("second", samples[10:])):
                group_times[key].append(math.log(median(times)))
        for key in latencies:
            latencies[key][shape] = mean(group_times[key])
    if len(references) != sum(map(len, coverage.values())):
        raise ValueError(f"Repeated workload UUID across shapes: {path}")
    return coverage, references, latencies, raw["speedup"]


def envelope(rows, field):
    return tuple(map(min, zip(*(r[field] for r in rows))))


def comparison(rows, shapes, selection, evaluation, size):
    # Stable sorting preserves completion order for ties.
    ranked = sorted(rows, key=lambda r: mean(r[selection]))
    aggregate = ranked[:size]
    coverage = [ranked[0]]
    remaining = ranked[1:]
    while remaining and len(coverage) < size:
        current = envelope(coverage, selection)
        candidate = min(remaining, key=lambda r: mean(map(min, zip(current, r[selection]))))
        coverage.append(candidate)
        remaining.remove(candidate)

    incumbent = ranked[0][evaluation]
    full = envelope(rows, evaluation)
    full_gain = mean(a - b for a, b in zip(incumbent, full))
    return {
        "incumbent": ranked[0]["id"],
        "full_archive_gain_ratio": math.exp(full_gain),
        "aggregate_top_k": summarize(aggregate, evaluation, shapes, incumbent, full, full_gain),
        "shape_coverage": summarize(coverage, evaluation, shapes, incumbent, full, full_gain),
    }


def summarize(selected, evaluation, shapes, incumbent, full, full_gain):
    best = envelope(selected, evaluation)
    gains = [a - b for a, b in zip(incumbent, best)]
    gaps = [a - b for a, b in zip(best, full)]
    return {
        "submissions": [r["id"] for r in selected],
        "gain_ratio": math.exp(mean(gains)),
        "remaining_archive_gap_ratio": math.exp(mean(gaps)),
        "fraction_of_archive_log_gain": mean(gains) / full_gain if full_gain > 1e-12 else None,
        "shapes_faster_than_incumbent_by_10pct": [
            shape for shape, gain in zip(shapes, gains) if gain > math.log1p(0.10)
        ],
        "shapes_missing_archive_best_by_10pct": [
            shape for shape, gap in zip(shapes, gaps) if gap > math.log1p(0.10)
        ],
        "shapes_missing_archive_best_by_25pct": [
            shape for shape, gap in zip(shapes, gaps) if gap > math.log1p(0.25)
        ],
    }


def absolute_spread(rows, shapes):
    return {
        shape: math.exp(max(values) - min(values))
        for shape, values in zip(shapes, zip(*rows))
    }


def analyze_run(run):
    config = read(run / "run.json")
    archive = run / "submissions.jsonl"
    submissions = [json.loads(line) for line in archive.read_text(encoding="utf-8").splitlines()]
    if len(submissions) != config["submissions"]:
        raise ValueError(f"Submission count mismatch in {run}")
    scored = [r for r in submissions if r["speedup"] is not None]
    if len(scored) != config["scored_submissions"]:
        raise ValueError(f"Scored submission count mismatch in {run}")
    for row in scored:
        row["completion"] = datetime.fromisoformat(row["finished_at_utc"])
        if row["completion"] < datetime.fromisoformat(row["submitted_at_utc"]):
            raise ValueError(f"Result precedes submission: {run}/{row['directory']}")
    scored.sort(key=lambda r: (r["completion"], r["submission"]))
    sources = defaultdict(list)
    digest = hashlib.sha256()
    frozen_coverage = frozen_refs = None
    excluded = []
    for row in scored:
        if (row["status"] != "ok" or row["raw_full_workload_correct"] is not True
                or row["eligible"] is not True or row.get("within_budget") is False):
            excluded.append(row["directory"])
            continue
        path = run / row["raw_evaluation"]
        coverage, references, latencies, speedup = measurement(path, digest)
        if frozen_coverage is None:
            frozen_coverage, frozen_refs = coverage, references
        if (coverage != frozen_coverage or references != frozen_refs
                or len(coverage) != config["shape_count"] or len(references) != config["workload_count"]):
            raise ValueError(f"Coverage or reference mismatch: {path}")
        shapes = tuple(coverage)
        ref = mean(mean(math.log(references[uuid]) for uuid in coverage[s]) for s in shapes)
        recomputed = math.exp(ref - mean(latencies["all"].values()))
        if not math.isclose(recomputed, speedup, rel_tol=1e-9) or not math.isclose(
            recomputed, row["speedup"], rel_tol=1e-9
        ):
            raise ValueError(f"Aggregate score mismatch: {path}")
        sha = row["source_sha256"]
        if not sha or not row["source_files_sha256"]:
            raise ValueError(f"Source identity unavailable: {path}")
        sources[sha].append({
            "id": row["directory"],
            "completion": row["completion"].isoformat(),
            **{key: tuple(values[s] for s in shapes) for key, values in latencies.items()},
        })
    if not sources:
        raise ValueError(f"No comparably scored sources in {run}")

    unique = [repeats[0] for repeats in sources.values()]
    checkpoints = sorted({n for n in (5, 10, 20, len(unique)) if n <= len(unique)})
    reports = []
    for n in checkpoints:
        prefix = unique[:n]
        reports.append({
            "distinct_sources": n,
            "last_first_measurement": prefix[-1]["id"],
            "result_timestamp": prefix[-1]["completion"],
            "shortlist_sizes": {
                str(size): {
                    mode: comparison(prefix, shapes, selection, evaluation, size)
                    for mode, (selection, evaluation) in MODES.items()
                }
                for size in (2, 3, 5)
                if size < n
            },
        })
    search_repeat = [
        {"submissions": [r["id"] for r in repeats],
         "shape_max_min_ratio": absolute_spread([r["all"] for r in repeats], shapes)}
        for repeats in sources.values()
        if len(repeats) > 1
    ]
    return {
        "run": run.name,
        "task": config["task"],
        "status": config["status"],
        "shapes": list(shapes),
        "workloads": len(frozen_refs),
        "submissions": len(submissions),
        "scored_submissions": len(scored),
        "excluded_scored_submissions": excluded,
        "submissions_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "included_raw_evaluations_sha256": digest.hexdigest(),
        "search_repeat_spreads": search_repeat,
        "checkpoints": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=ROOT / "Kernel_Trace")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    runs = [analyze_run(path.parent) for path in sorted(args.trace.glob("*/run.json"))]
    if not runs:
        parser.error(f"no run.json found below {args.trace}")
    result = {"schema_version": 1, "sample_splits": MODES, "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
