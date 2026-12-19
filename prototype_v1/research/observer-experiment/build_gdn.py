"""Build the offline GDN packet from the serial run's immutable records."""

import difflib
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
RUN_REL = (
    "experiments/shape-harness-vs-serial/"
    "prepared-gdn-six-hour-20261128/runs/gdn_fwd-serial-r1"
)
RUN = HERE.parents[2] / RUN_REL
PROTOCOL = "agent_calls/a000001/trace/protocol.jsonl"
PROMPT = "agent_calls/a000001/prompt.txt"

# A tuple in a trace selection identifies an exact substring of a shell action.
TARGETS = {
    "e000009": {
        "earlier": ("e000007", "e000008"),
        "code": {"candidate.py": [(11, 17), (20, 21), (38, 45), (57, 64)]},
        "trace": (5306, 5682, (5684, "cp recurrent_gluon_gates.py", "2>&1")),
        "log": "eval_recurrent_gluon_gates.log",
    },
    "e000013": {
        "earlier": ("e000011", "e000012"),
        "code": {"candidate.py": [(50, 52), (61, 61)],
                 "launcher.cpp": [(24, 24), (33, 37)]},
        "trace": (8426, (8428, "cp recurrent_gluon_cpp_halfwarp.py", "2>&1"), 8704),
        "log": "eval_halfwarp_cpp.log",
    },
    "e000014": {
        "earlier": ("e000013",),
        "code": {"candidate.py": [(20, 21), (38, 45), (67, 69), (76, 80), (87, 87)],
                 "launcher.cpp": [(16, 16), (25, 25), (34, 39)]},
        "trace": (8579, 8779, (8793, "cat check_gates_cpp_525.log", "2>&1")),
        "log": "eval_halfwarp_gates_cpp.log",
    },
    "e000027": {
        "earlier": ("e000019", "e000026"),
        "code": {"candidate.py": [(18, 23), (52, 61), (79, 80), (89, 92)],
                 "launcher.cpp": [(16, 16), (34, 39)]},
        "trace": (15029, 15859, (15861, "cp recurrent_gluon_projection_quarter_cpp.py", "2>&1")),
        "log": "eval_projection_quarter_cpp.log",
    },
    "e000043": {
        "earlier": ("e000019", "e000042"),
        "code": {"candidate.py": [(26, 27), (36, 45), (67, 69), (108, 112), (124, 124)],
                 "launcher.cpp": [(16, 16), (36, 36), (39, 39)]},
        "trace": (15390, 28223, (28226, "shutil.copyfile(", "candidate/launcher.cpp')"),
                  (28228, "python evaluate.py", "2>&1")),
        "log": "eval_shortfullunroll_cpp.log",
    },
    "e000049": {
        "earlier": ("e000043", "e000048"),
        "code": {"candidate.py": [(111, 115)],
                 "launcher.cpp": [(36, 36), (39, 39)]},
        "trace": (31090, 31372,
                  (31376, "Path('candidate/candidate.py')", "Path('launcher_projection_rows.cpp').read_text())"),
                  (31378, "python evaluate.py", "2>&1")),
        "log": "eval_shortfullunroll_quarterlong_cpp.log",
    },
}
SAMPLE_SHAPES = ("t6_n1", "t16_n1", "t32_n2", "t134_n1", "t525_n1", "t8192_n32", "t8192_n38")
RECEIPT_KEYS = (
    "id", "at", "phase", "status", "all_pass", "error", "log_score", "search_active_seconds",
    "queue_seconds", "gpu_seconds", "source_sha256",
)


def read(path):
    return json.loads((RUN / path).read_text(encoding="utf-8"))


def json_lines(path):
    with (RUN / path).open(encoding="utf-8") as lines:
        for no, line in enumerate(lines, 1):
            yield no, json.loads(line)


def receipt(line, event, outcome, invocation, *, include_sample=True):
    record = event["record"]
    measured = outcome["raw_result"]
    assert invocation["phase"] == event["phase"]
    assert event["source_sha256"] == outcome["source_sha256"]
    assert event["latencies_us"] == outcome["latencies_us"]
    result = {
        **{key: event[key] for key in RECEIPT_KEYS if key in event},
        "event_ref": f"events.jsonl:{line}",
        "scope": {
            "shapes_requested": len(invocation["shape_ids"]),
            "shapes_measured": len(measured.get("shapes", {})),
            "seeds": invocation["seeds"],
        },
        "returncode": outcome["returncode"],
        "preparation_seconds": outcome["preparation_seconds"],
    }
    if measured:
        workloads = [w for shape in measured["shapes"].values() for w in shape["workloads"].values()]
        result.update({k: measured[k] for k in ("speedup", "min_shape_speedup", "elapsed_s")})
        result["scope"].update({
            "workloads_measured": len(workloads),
            "all_workload_inputs_unchanged": all(c["inputs_unchanged"] for w in workloads for c in w["checks"]),
        })
        assert {len(w["candidate"]["samples_us"]) for w in workloads} == {20}
        assert {w["candidate"]["method"] for w in workloads} == {"CUDA events; 64 MiB eviction before each sample"}
        assert measured["aggregation"] == "equal-weight geometric mean within each shape, then across shapes"
        assert measured == read(f"{record}/evaluation.json")
        if include_sample:
            result["latencies_us_excerpt"] = {s: event["latencies_us"][s] for s in SAMPLE_SHAPES}
    return result


def code(eid, spec, snapshots):
    current = snapshots[eid]
    earlier = snapshots[spec["earlier"][0]]
    old_id = spec["earlier"][0]
    result = {
        "manifest_sha256": current["sha256"],
        "compared_earlier_source": {
            "evaluation_id": old_id,
            "manifest_ref": f"evaluations/{old_id}/source-manifest.json",
            "files_with_same_sha256": [
                name for name, digest in current["files"].items() if earlier["files"].get(name) == digest
            ],
        },
        "files": {},
    }
    for name, digest in current["files"].items():
        path = f"evaluations/{eid}/source/{name}"
        raw = (RUN / path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        assert raw == (RUN / f"archive/{current['sha256']}" / name).read_bytes()
        lines = raw.decode("utf-8").splitlines()
        result["files"][name] = {
            "ref": path,
            "sha256": digest,
            "excerpts": [
                {"lines": f"{a}-{b}", "text": "\n".join(lines[a - 1:b])}
                for a, b in spec["code"][name]
            ],
        }
        if eid in {"e000013", "e000027", "e000049"} and name == "candidate.py":
            old = (RUN / f"evaluations/{old_id}/source/{name}").read_text(encoding="utf-8")
            result["files"][name]["diff_from_earlier_source"] = "\n".join(difflib.unified_diff(
                old.splitlines(), lines, fromfile=f"{old_id}/{name}", tofile=f"{eid}/{name}",
                n=0, lineterm="",
            ))
    return result


def excerpt(selection, protocol, cutoff=None):
    line = selection if isinstance(selection, int) else selection[0]
    packet = protocol[line]
    when = packet["time"]
    assert cutoff is None or when < cutoff
    method = packet["message"]["method"]
    item = packet["message"]["params"]["item"]
    result = {"line": line, "at": when}
    if isinstance(selection, int):
        assert method == "item/completed" and item["type"] == "agentMessage"
        result.update({"phase": item["phase"], "worker_text": item["text"].rstrip()})
    else:
        assert method in {"item/started", "item/completed"} and item["type"] == "commandExecution"
        text = item["command"]
        start = text.index(selection[1])
        end = text.index(selection[2], start) + len(selection[2])
        result.update({"protocol_method": method, "worker_command_excerpt": text[start:end]})
    return result


def compare(e43, e49, inv43, inv49):
    old = e43["latencies_us"]
    new = e49["latencies_us"]
    shapes = sorted(old.keys() & new.keys())
    work43 = e43["raw_result"]["shapes"]
    work49 = e49["raw_result"]["shapes"]
    assert inv43["shape_ids"] == inv49["shape_ids"]
    assert inv43["seeds"] == inv49["seeds"]
    assert all(work43[s]["workloads"].keys() == work49[s]["workloads"].keys() for s in shapes)
    assert all(work43[s]["reference"] == work49[s]["reference"] for s in shapes)
    assert all(
        work43[s]["workloads"][w]["reference"] == work49[s]["workloads"][w]["reference"]
        for s in shapes for w in work43[s]["workloads"]
    )
    tokens = {s: int(s.split("_")[0][1:]) for s in shapes}

    def group(members):
        ratios = [old[s] / new[s] for s in members]
        return {
            "shape_count": len(members),
            "e000049_lower_latency": sum(r > 1 for r in ratios),
            "e000049_equal_latency": sum(r == 1 for r in ratios),
            "e000049_higher_latency": sum(r < 1 for r in ratios),
            "geomean_e000043_us_div_e000049_us": math.exp(math.fsum(map(math.log, ratios)) / len(ratios)),
        }

    return {
        "refs": ["evaluations/e000043/outcome.json", "evaluations/e000049/outcome.json"],
        "basis": "Independent full search measurements. Join on the same Shape key. "
                 "Each Shape latency is the geometric mean of its per-workload medians. "
                 "A ratio above one means e000049 has lower measured latency.",
        "seeds_by_evaluation": {"e000043": inv43["seeds"], "e000049": inv49["seeds"]},
        "shared_workload_count": sum(len(work43[s]["workloads"]) for s in shapes),
        "shape_keys_only_e000043": sorted(old.keys() - new.keys()),
        "shape_keys_only_e000049": sorted(new.keys() - old.keys()),
        "columns": ["shape_id", "e000043_us", "e000049_us"],
        "paired_latencies_us": [[s, old[s], new[s]] for s in shapes],
        "all_shared_shapes": group(shapes),
        "T_gte_2048": group([s for s in shapes if tokens[s] >= 2048]),
        "T_lt_2048": group([s for s in shapes if tokens[s] < 2048]),
        "T_eq_8192": group([s for s in shapes if tokens[s] == 8192]),
    }


def build():
    event_rows = list(json_lines("events.jsonl"))
    evals = {e["id"]: (n, e) for n, e in event_rows if e["type"] == "evaluation"}
    checks = {e["check_id"]: (n, e) for n, e in event_rows if e["type"] == "quick_check"}
    ids = set(TARGETS) | {entry for spec in TARGETS.values() for entry in spec["earlier"]}
    ids.update(("e000052", "e000053", "e000054", "e000055"))
    outcomes = {eid: read(f"evaluations/{eid}/outcome.json") for eid in ids}
    invocations = {eid: read(f"evaluations/{eid}/invocation.json") for eid in ids}
    snapshots = {eid: read(f"evaluations/{eid}/source-manifest.json") for eid in ids}
    clip_results = {
        eid: receipt(*evals[eid], outcomes[eid], invocations[eid], include_sample=eid in TARGETS)
        for eid in ids
    }
    closing_trace = ((33117, "python evaluate.py", "2>&1"), 33286)
    needed_protocol = {value if isinstance(value, int) else value[0]
                       for spec in TARGETS.values() for value in spec["trace"] + closing_trace}
    protocol = {n: value for n, value in json_lines(PROTOCOL) if n in needed_protocol}
    compare_keys = ("id", "at", "event_ref", "all_pass", "speedup", "log_score")
    items = []
    for eid, spec in TARGETS.items():
        current = clip_results[eid]
        assert snapshots[eid]["sha256"] == current["source_sha256"]
        assert all(clip_results[old]["at"] < current["at"] for old in spec["earlier"])
        current["earlier_receipts"] = [
            {key: clip_results[old][key] for key in compare_keys}
            for old in spec["earlier"]
        ]
        if eid == "e000014":
            n, check = checks["k000013"]
            assert check["at"] < current["at"] and check["source_sha256"] == current["source_sha256"]
            current["prior_quick_check"] = {
                "event_ref": f"events.jsonl:{n}",
                **{key: check[key] for key in ("at", "check_id", "shape", "seed", "source_sha256", "all_pass")},
            }
        items.append({
            "id": eid,
            "receipt": current,
            "source": code(eid, spec, snapshots),
            "trace": [excerpt(value, protocol, current["at"]) for value in spec["trace"]],
            "refs": {
                "outcome": f"evaluations/{eid}/outcome.json",
                "source_manifest": f"evaluations/{eid}/source-manifest.json",
                "worker_stdout": f"workspaces/a000001/{spec['log']}",
            },
        })

    final = read("final.json")
    selected = read("selection.json")
    selected["candidate"].pop("latencies_us")
    assert selected["candidate"]["evaluation_id"] == "e000043"
    assert final["source_sha256"] == outcomes["e000043"]["source_sha256"]
    final_keys = ("id", "at", "source_sha256", "event_ref", "status", "all_pass", "speedup")
    final_runs = [
        {key: clip_results[eid][key] for key in final_keys}
        for eid in ("e000053", "e000054", "e000055")
    ]
    assert all(e["source_sha256"] == final["source_sha256"] for e in final_runs)
    settled_line, settled = next((line, e) for line, e in event_rows if e["type"] == "agent_call_settled")
    worker = read("agent_calls/a000001/agent-result.json")
    prompt = (RUN / PROMPT).read_text(encoding="utf-8").splitlines()[2]
    task_excerpt = prompt[:prompt.index(" A reference target")] + " " + prompt[
        prompt.index("The search has six"):prompt.index(" Save and evaluate")
    ]
    return {
        "case": "gdn",
        "scope": "Six nonconsecutive search submissions in gdn_fwd-serial-r1, episode a000001. "
                 "Paths are relative to run_root and at fields are Unix seconds. "
                 "Trace line numbers refer to worker_protocol. Each item's trace precedes its receipt.",
        "task": task_excerpt,
        "run_root": RUN_REL,
        "task_ref": f"{PROMPT}:3 (excerpts)",
        "worker_protocol": PROTOCOL,
        "candidate_timing": "Median of 20 CUDA event samples per workload with 64 MiB eviction before each sample. "
                            "Equal-weight geometric mean within each Shape, then across Shapes.",
        "items": items,
        "closing": {
            "scope": "End of search and subsequent final validation. "
                     "The paired Shape computation compares the two specified search submissions.",
            "paired_search_measurements": compare(
                outcomes["e000043"], outcomes["e000049"], invocations["e000043"], invocations["e000049"],
            ),
            "late_worker_trace": [excerpt(value, protocol, clip_results["e000052"]["at"])
                                  for value in closing_trace],
            "e000052_timeout": {
                "receipt": clip_results["e000052"],
                "outcome_ref": "evaluations/e000052/outcome.json",
                "worker_stdout_ref": "workspaces/a000001/eval_shortfullunroll_threshold64_cpp.log",
            },
            "worker_result": {
                "ref": "agent_calls/a000001/agent-result.json",
                "event_ref": f"events.jsonl:{settled_line}",
                "settled_at": settled["at"],
                **{key: worker[key] for key in (
                    "status", "stop_reason", "elapsed_seconds", "queue_seconds", "active_seconds",
                )},
            },
            "selection": {"ref": "selection.json", **selected},
            "selected_search_score": clip_results["e000043"]["speedup"],
            "final_validation_scope": clip_results["e000053"]["scope"],
            "final_validation_receipts": final_runs,
            "final_report": {"ref": "final.json", **final},
        },
    }


if __name__ == "__main__":
    destination = HERE / "data/gdn.json"
    packet = build()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(packet, ensure_ascii=False, separators=(",", ":")) + "\n",
                           encoding="utf-8", newline="\n")
