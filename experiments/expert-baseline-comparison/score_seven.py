"""Compute final expert speedups from independent workload timings, using the pinned public table."""
import csv
import json
import math
from collections import defaultdict
from statistics import geometric_mean as gm, median
from pathlib import Path
import sys

from prepare import HERE, REPO, LIVE, GDN, DSA, MOE, FINAL, GPU_LOCK, read, digest

sys.path.insert(0, str(REPO / "experiment-tools"))
from shape_harness.storage import atomic_json, bundle_hash

PUBLIC = REPO / "Kernel_Trace/shared/public-baselines"
PAIR = HERE.parent / "gdn-0019-guidance/runs"
BATCH = Path(LIVE) / "batch"
OUT = HERE / "seven-final"
AB_NAMES = {"A":"Goal GDN A", "B":"Goal GDN B", "0019":"GDN 0019", "0043":"GDN 0043"}
JOBS = {"kda-gdn_fwd":"KDA GDN", "goal-dsa_decode_fwd":"Goal DSA", "kda-dsa_decode_fwd":"KDA DSA",
        "goal-moe_fp8_fwd":"Goal MoE", "kda-moe_fp8_fwd":"KDA MoE"}


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def experts():
    rel = HERE / "recovery-v1/release.json"
    check(digest(rel) == "2c6c072e3c94fd4e3a5f73b0a30c5f87ce916c9c0383c7028c8edbdec1d1abd9", "release")
    pin = read(rel)["report_denominator"]
    table = PUBLIC / "workloads.csv"
    spec = PUBLIC / "selection.json"
    check(digest(spec) == pin["sha256"] and digest(table) == pin["workload_csv_sha256"], "denominator drift")
    selected = read(spec)
    base = defaultdict(dict)
    with table.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            task, shape, uid = [row[k] for k in ("task", "shape", "workload_uuid")]
            frozen = selected[task]["shapes"][shape]
            timing = float(row["public_median_us"])
            check(frozen["implementation"] == row["implementation"] and timing > 0 and
                  frozen["workloads"][uid]["median_us"] == timing and (shape,uid) not in base[task], row)
            base[task][shape,uid] = (timing, row["implementation"])
    for task, n in [(GDN,100), (DSA,23)]:
        check(len(base[task]) == n and set(base[task]) == {(s,u) for s, uuids in
              selected[task]["frozen_workloads"].items() for u in uuids}, task)
    check(not selected[MOE]["shapes"] and not base[MOE], "Unexpected qualified MoE baseline")
    return base


def score(directory, task, base, source_hash):
    cmd = read(directory / "invocation.json")
    check(cmd["global_gpu_lock"] == GPU_LOCK and cmd["seeds"] == FINAL and cmd["phase"] == "final", directory)
    norm = read(directory / "normalized.json")
    check(norm["status"] == "ok" and norm["all_pass"] is True, directory)
    path = directory / "evaluation.json"
    data = read(path)
    check(data["task"] == task and data["mode"] == "evaluate" and data["all_pass"] is True, path)
    groups = data["shapes"]
    check(set(cmd["shape_ids"]) == set(groups) and
          {(s,u) for s,g in groups.items() for u in g["workloads"]} == set(base), path)
    values = {}
    measurements = []
    for shape, group in groups.items():
        check(group["all_pass"] and [c["seed"] for c in group["checks"]] == FINAL and
              all(c["all_pass"] and c["inputs_unchanged"] for c in group["checks"]), shape)
        ratios = []
        for uid, w in group["workloads"].items():
            check(w["all_pass"] and [c["seed"] for c in w["checks"]] == FINAL and
                  all(c["all_pass"] and c["inputs_unchanged"] for c in w["checks"]), uid)
            us = w["candidate"]["median_us"]
            check(us > 0 and math.isfinite(us) and math.isclose(median(w["candidate"]["samples_us"]), us), uid)
            exp, impl = base[shape,uid]
            ratios.append(exp/us)
            measurements.append(dict(shape=shape, workload=uid, expert=impl, expert_us=exp, candidate_us=us, speedup=exp/us))
        values[shape] = gm(ratios)
    # Independent check using the workload weights implied by equal weight per shape.
    alt = math.exp(math.fsum(math.log(r["speedup"])/len(groups[r["shape"]]["workloads"]) for r in measurements)/len(groups))
    x = gm(values.values())
    check(math.isclose(alt,x,rel_tol=1e-12), "aggregation discrepancy")
    return dict(speedup=x, shapes=values, measurements=measurements, source_sha256=source_hash,
                evaluation_sha256=digest(path), path=str(path), gpu_seconds=norm["gpu_seconds"],
                queue_seconds=norm["queue_seconds"])


def fyp_runs(view):
    for key, name in JOBS.items():
        row = view["jobs"][key]
        root = Path(row["run_dir"])
        state = read(root/"state.json")
        check(state["status"] == row["run_status"], key)
        if "moe" in key:
            check(state["status"] == "no_valid_candidate" and not (root/"selection.json").exists(), key)
            if key.startswith("kda"):
                n = read(BATCH/"goal-kda/closeout-repair.json")["full_rejections"]
            else:
                check(not state["candidates"] and read(root/"final.json")["selected_id"] is None, key)
                n = len([r for r in state["evaluations"] if r["phase"] == "search"])
            yield name, MOE, None, [], n
            continue
        final = read(root/"final.json")
        sel = read(root/"selection.json")
        sel = sel.get("candidate", sel)
        sha = sel["source_sha256"]
        check(final["source_sha256"] == sha, key)
        runs = []
        if key.startswith("kda"):
            check(bundle_hash(root/"measurements"/sel["evaluation_id"]/"source") == sha, key)
            for i, r in enumerate(final["results"], 1):
                directory = root/"validation"/str(i)/r["record"]
                check(r == read(directory.parent/"verdict.json") and
                      sha == r["source_sha256"] == read(directory/"source.json")["source_sha256"], key)
                runs.append((directory,r))
        else:
            check(bundle_hash(root/"selected/source") == sha, key)
            for r in state["validation"]:
                directory = root/r["record"]
                check(r["source_sha256"] == sha == read(directory/"outcome.json")["source_sha256"], key)
                runs.append((directory,r))
        check(len(runs) == 3 and final["all_final_repetitions_pass"] == all(r["all_pass"] for _,r in runs), key)
        yield name, key.split("-",1)[1], sel, runs, None


def pair_runs():
    summary = read(PAIR/"validation/summary.json")
    order = read(PAIR/"campaign.json")["validation_order"]
    check(len(order) == len(summary["blocks"]) == 3, "GDN blocks")
    paths = defaultdict(list)
    for i, (labels, rows) in enumerate(zip(order,summary["blocks"]), 1):
        root = PAIR/"validation"/f"block-{i:02d}"
        if (root/"retry").exists():
            root = root/"retry"
        check([r["label"] for r in rows] == labels and rows == read(root/"block-result.json"), root)
        for j, r in enumerate(rows, 1):
            label = r["label"]
            directory = PAIR/"validation"/read(root/f"{j:02d}-{label}.json")["record"]
            check(read(directory/"receipt.json") == r and bundle_hash(directory/"source") == r["source_sha256"], directory)
            paths[label].append((directory,r))
    for label, name in AB_NAMES.items():
        if label in ("A","B"):
            sel = read(PAIR/label/"selection.json")["candidate"]
        else:
            ref = REPO/"Kernel_Trace/20261128-gdn-codex-goal-6h"/label
            sel = dict(evaluation_id=label, source_sha256=read(ref/"submission.json")["source_sha256"])
        check(len(paths[label]) == 3 and all(r["source_sha256"] == sel["source_sha256"] for _, r in paths[label]), label)
        yield name, GDN, sel, paths[label], None


def main():
    view = read(BATCH/"goal-kda/status.json")
    check(view["status"] == "complete" and not view["operational_errors"] and set(view["jobs"]) == set(JOBS),
          "FYP final barrier")
    base = experts()
    results, details, lines = {}, {}, []
    for name, task, sel, runs, failed_count in [*fyp_runs(view), *pair_runs()]:
        item = results[name] = {"task":task, "speedup":None, "rounds":[], "selected":None}
        if sel is None:
            item.update(status="no_valid_candidate", full_evaluations=failed_count)
            continue
        item.update(selected=sel["evaluation_id"], source_sha256=sel["source_sha256"])
        details[name] = []
        for i, (directory,r) in enumerate(runs,1):
            if r["status"] != "ok" or not r.get("all_pass",r.get("log_score") is not None):
                item["rounds"].append(None)
                details[name].append({"status":r["status"], "path":str(directory)})
                continue
            detail = score(directory, task, base[task], sel["source_sha256"])
            item["rounds"].append(detail["speedup"])
            for w in detail.pop("measurements"):
                lines.append(dict(group=name, repetition=i, **w))
            details[name].append(detail)
        if None in item["rounds"]:
            item.update(status="validation_failed")
        else:
            shapes = {s:gm(d["shapes"][s] for d in details[name]) for s in details[name][0]["shapes"]}
            overall = gm(item["rounds"])
            check(math.isclose(gm(shapes.values()),overall,rel_tol=1e-12), name)
            item.update(status="complete", speedup=overall, shapes_won=sum(x>1 for x in shapes.values()),
                        shapes=len(shapes), workloads=len(base[task]))
    OUT.mkdir(exist_ok=True)
    atomic_json(OUT/"scores.json",results)
    atomic_json(OUT/"receipts.json",details)
    with (OUT/"workloads.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
