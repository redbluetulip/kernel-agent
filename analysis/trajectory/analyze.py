"""Compute per-run descriptive trajectories and within-run shape crossovers."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "01_盘点"
OUT = ROOT / "04_标注"


def read(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(name, rows, directory=OUT):
    with (directory / name).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def gain(score, earlier, kind):
    if kind == "log aggregate speedup":
        return math.expm1(score - earlier)
    return score / earlier - 1 if earlier > 0 else None


def shape_latencies(event):
    values = event.get("workloads")
    if isinstance(values, list):
        values = {r.get("shape_id", str(n)): r for n, r in enumerate(values) if isinstance(r, dict)}
    if not isinstance(values, dict):
        return {}
    result = {}
    for shape, value in values.items():
        if isinstance(value, dict):
            v = value.get("candidate")
            value = (v or {}).get("median_us") if isinstance(v, dict) else value.get("candidate_us")
        if type(value) in (float, int) and math.isfinite(value) and value > 0:
            result[str(shape)] = value
    return result


def complete(row):
    return row.get("phase") == "search" and row.get("all_pass") is True and row.get("score") is not None


def eligible(es, distinct=False):
    seen = set()
    for i, row in enumerate(es, 1):
        if not complete(row):
            continue
        sha = row.get("source_sha")
        if distinct and sha and sha in seen:
            continue
        if sha:
            seen.add(sha)
        yield i, row


def order_events(run_id, events):
    search = [x for x in events if x.get("phase") == "search"]
    if search and all(type(x.get("order")) in (int, float) for x in search):
        return sorted(search, key=lambda x: (x["order"], x["index_id"]))
    if run_id.startswith("JG/"):
        return sorted(search, key=lambda x: (str(x.get("event_id")), x["index_id"]))
    return search


def windows(run_id, es, threshold, minimum):
    items = list(eligible(es, distinct=True))
    kinds = {row.get("score_kind") for _, row in items}
    if len(kinds) != 1 or None in kinds:
        return
    kind = next(iter(kinds))
    anchor = None
    pending = []
    for i, row in items:
        if anchor is None:
            anchor = (i, row)
            continue
        change = gain(row["score"], anchor[1]["score"], kind)
        if change is not None and change > threshold:
            if len(pending) >= minimum:
                yield window(run_id, threshold, anchor, pending, (i, row))
            anchor, pending = (i, row), []
        else:
            pending.append((i, row))
    if anchor is not None and len(pending) >= minimum:
        yield window(run_id, threshold, anchor, pending, None)


def window(run_id, threshold, anchor, pending, escape):
    start, first = anchor
    stop, last = pending[-1]
    a, b = first.get("active_s"), last.get("active_s")
    escape_score = escape[1]["score"] if escape else None
    return dict(run_id=run_id, threshold=threshold, baseline=first["event_id"],
                start_event=first["index_id"], end=last["event_id"], end_event=last["index_id"],
                later_passing_attempts=len(pending), all_search_evaluations_in_interval=stop - start,
                active_s=(b - a) if a is not None and b is not None and b >= a else None,
                escape=escape[1]["event_id"] if escape else None, ongoing_at_archive_end=escape is None,
                escape_gain=gain(escape_score, first["score"], first["score_kind"]) if escape else None)


def crossovers(run_id, es, threshold):
    unique = {}
    for _, row in eligible(es):
        sha = row.get("source_sha")
        latencies = shape_latencies(row)
        if sha and len(latencies) >= 2:
            unique.setdefault(sha, (row, latencies))
    groups = defaultdict(list)
    for row, lats in unique.values():
        groups[tuple(sorted(lats))].append((row, lats))
    for shapes, candidates in groups.items():
        if len(candidates) < 2:
            continue
        # Sorting by same-coverage geometric latency ranking avoids mixing stored score types.
        leader, baseline = min(candidates, key=lambda item: geometric_mean(item[1].values()))
        others = []
        for row, latencies in candidates:
            if row is leader:
                continue
            won = [shape for shape in shapes if baseline[shape] / latencies[shape] > 1 + threshold]
            lost = [shape for shape in shapes if latencies[shape] / baseline[shape] > 1 + threshold]
            if won and lost:
                others.append(dict(event_id=row["event_id"], index_id=row["index_id"],
                                   wins=won, losses=lost, max_gain=max(baseline[k] / latencies[k] - 1 for k in won)))
        yield dict(run_id=run_id, threshold=threshold, shapes=len(shapes), candidates=len(candidates),
                   leader=leader["event_id"], leader_index_id=leader["index_id"], numerical_crossovers=others)


def compare_single_shape(run_id, es):
    previous = None
    for _, row in eligible(es):
        latencies = shape_latencies(row)
        if len(latencies) != 1:
            previous = None
            continue
        shape, latency = next(iter(latencies.items()))
        if previous and previous[0] == shape:
            _, old_latency, old = previous
            change = gain(row["score"], old["score"], row["score_kind"])
            if change is not None:
                yield dict(run_id=run_id, shape=shape, before=old["event_id"], after=row["event_id"],
                           before_index=old["index_id"], after_index=row["index_id"],
                           score_gain=change, candidate_latency_increase=latency / old_latency - 1,
                           same_source=old.get("source_sha") == row.get("source_sha") if old.get("source_sha") and row.get("source_sha") else None)
        previous = shape, latency, row


def main():
    runs = read(INDEX / "runs.jsonl")
    byrun = defaultdict(list)
    for row in read(INDEX / "events.jsonl"):
        if row["kind"] == "measurement":
            byrun[row["run_id"]].append(row)
    summaries, intervals, crossings, decisions, score_latency = [], [], [], [], []
    for r in runs:
        rid = r["run_id"]
        all_events = byrun[rid]
        es = order_events(rid, all_events)
        good = list(eligible(es))
        unique = list(eligible(es, distinct=True))
        known_hashes = sum(bool(x.get("source_sha")) for _, x in good)
        kinds = {x.get("score_kind") for _, x in good}
        best = max((x for _, x in good), key=lambda x: x["score"], default=None) if len(kinds) == 1 else None
        end = [x for x in all_events if x.get("phase") == "final"]
        stratum = {key: r.get(key) for key in (
            "campaign", "task", "harness", "model", "effort", "hardware", "shape_ids", "limits", "protocol")}
        status = r.get("status")
        censored = r.get("snapshot_right_censored") or status in {"paused_snapshot", "running", "driver_failed",
                    "failed", "search_error", "stopped", "interrupted", "partial_or_empty", "archived_snapshot"}
        by_gpu_scope = defaultdict(float)
        for item in all_events:
            if item.get("gpu_s") is not None:
                by_gpu_scope[item.get("gpu_scope") or "evaluator reported held/execution seconds"] += item["gpu_s"]
        summaries.append(dict(run_id=rid, tier=r["tier"], status=status, right_censored=bool(censored), **stratum,
                              search_measurements=len(es), passing_scored=len(good),
                              distinct_passing_upper_bound=len(unique), passing_with_source_identity=known_hashes,
                              failed_measurements=sum(x.get("all_pass") is False for x in es),
                              unknown_correctness=sum(x.get("all_pass") is None for x in es),
                              first_passing=good[0][1].get("event_id") if good else None,
                              best_search=best.get("score") if best else None, best_id=best.get("event_id") if best else None,
                              score_kind=best.get("score_kind") if best else None, contract_flag=r.get("contract_flag"),
                              final_measurements=len(end), final_scores=[x.get("score") for x in end],
                              final_passing=sum(x.get("all_pass") is True for x in end),
                              stop=r.get("stop"), budget_tokens=r.get("budget_tokens"), active_s=r.get("active_s"),
                              indexed_gpu_events=sum(x.get("gpu_s") is not None for x in all_events),
                              indexed_gpu_s_by_scope=dict(by_gpu_scope)))
        if r["tier"] != "formal":
            continue
        for threshold in (0, 0.01, 0.03, 0.05):
            intervals.extend(windows(rid, es, threshold, 5))
        for threshold in (0.02, 0.05, 0.10):
            crossings.extend(crossovers(rid, es, threshold))
        if rid.startswith("JG/") and len(kinds) == 1:
            score_latency.extend(compare_single_shape(rid, es))
        # All eligible runs receive machine-readable coverage regardless of semantic sampling.
        best_so_far = None
        seen = set()
        for position, x in enumerate(es, 1):
            label = "scored_pass" if complete(x) else "failed" if x.get("all_pass") is False else "unscored_or_unknown"
            sha = x.get("source_sha")
            record = None
            if complete(x) and len(kinds) == 1:
                record = best_so_far is None or x["score"] > best_so_far
                if record:
                    best_so_far = x["score"]
            decisions.append(dict(run_id=rid, search_index=position, index_id=x["index_id"], event_id=x.get("event_id"),
                                  score=x.get("score"), score_kind=x.get("score_kind"), outcome=label,
                                  strict_record=record, seen_source=sha in seen if sha else None, source_sha=sha,
                                  active_s=x.get("active_s"), gpu_s=x.get("gpu_s"), queue_s=x.get("queue_s"),
                                  eval_status=x.get("status"), phase=x.get("phase"), evidence=x["evidence"],
                                  semantic_status="see window_annotations.jsonl; undecided for unindexed decisions"))
            if sha:
                seen.add(sha)
    dump("run_metrics.jsonl", summaries)
    dump("objective_decisions.jsonl", decisions)
    dump("plateau_windows.jsonl", intervals)
    dump("shape_crossovers.jsonl", crossings)
    dump("justgoal_score_vs_latency.jsonl", score_latency)
    with (OUT / "coverage_by_campaign.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["campaign", "tier", "records", "with_search_eval", "with_passing_score", "with_final_record"])
        groups = defaultdict(list)
        for row in summaries:
            groups[(row["campaign"], row["tier"])].append(row)
        for key, group in sorted(groups.items()):
            writer.writerow([*key, len(group), sum(r["search_measurements"] > 0 for r in group),
                             sum(r["passing_scored"] > 0 for r in group), sum(r["final_measurements"] > 0 for r in group)])
    print("Index coverage", Counter(x["tier"] for x in summaries))
    print("Detected windows by threshold", Counter(x["threshold"] for x in intervals))
    print("Shape coverage units", len(crossings), "search decisions", len(decisions))


if __name__ == "__main__":
    main()
