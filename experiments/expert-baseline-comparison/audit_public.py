"""Recheck frozen public references from local source and existing receipts only."""
from collections import Counter
import csv
import hashlib
import importlib.util
import io
import math
from pathlib import Path
import statistics
import subprocess
import tarfile

from prepare import DSA, GDN, GPU_LOCK, HERE, LAB, MOE, OLD, REPO, digest, encode, read

PUBLIC = REPO / "Kernel_Trace/shared/public-baselines"
VENDOR = Path(LAB / "experiments/local-justgoal-fixed-eval-20261103")
FLA = "cf9f520fcfef873534132e65e61e12d36b77ab62"
DOGACEL = "db02153a64f0edf9d428f91a241d5cca2ddef9dd"


def compare_replay(actual, expected, location=()):
    if isinstance(expected, dict) and isinstance(actual, dict):
        assert actual.keys() == expected.keys(), location
        for key in expected:
            compare_replay(actual[key], expected[key], (*location, key))
    elif isinstance(expected, float) and "workloads" not in location:
        assert math.isclose(actual, expected, rel_tol=1e-12), (location, actual, expected)
    else:
        assert actual == expected, (location, actual, expected)


def local_source():
    gdn = VENDOR / "vendor/fla"
    def git(*argv):
        return subprocess.check_output(["git", "-C", str(gdn), *argv])

    assert git("rev-parse", "HEAD").decode().strip() == FLA
    gdn_sources = {}
    bundle = hashlib.sha256()
    newline_only = 0
    with tarfile.open(fileobj=io.BytesIO(git("archive", "HEAD", "fla"))) as archive:
        for item in sorted(archive.getmembers(), key=lambda record: record.name):
            if not item.isfile():
                continue
            file = item.name
            worktree = (gdn / file).read_bytes()
            committed = archive.extractfile(item).read()
            if worktree != committed:
                assert worktree.replace(b"\r\n", b"\n") == committed, f"Local FLA code differs: {file}"
                newline_only += 1
            sha = hashlib.sha256(worktree).hexdigest()
            bundle.update(f"{file}\0{sha}\n".encode())
            if file.startswith("fla/ops/gated_delta_rule/"):
                gdn_sources[file] = sha
    dsa = VENDOR / "vendor/dsa_public"
    assert DOGACEL in (dsa / "PROVENANCE.md").read_text()
    moe = next((OLD / "k-search/upstream/results/moe").glob("moe_fp8_block*"))
    vllm = PUBLIC / "sources"
    groups = {
        "fla": {"commit": FLA, "package_tree_sha256": bundle.hexdigest(), "operator_files": gdn_sources,
                "tracked_files_with_crlf_only": newline_only,
                "adapter": {str(VENDOR / "baselines_gdn.py"): digest(VENDOR / "baselines_gdn.py")}},
        "dogacel": {"commit": DOGACEL, "files": {str(dsa / name): digest(dsa / name) for name in ("final.py", "exp8.py")},
                    "adapter": {str(VENDOR / "baselines_dsa.py"): digest(VENDOR / "baselines_dsa.py")}},
        "vllm_dsa": {"pr": 68633, "files": {"sources/triton_mla_sparse.py": digest(vllm / "triton_mla_sparse.py")}},
        "vllm_moe": {"role": "expert_candidate", "commit": "81444e56e051fa540c533d01841c09a9f826c3c0",
                     "files": {f"sources/{path.name}": digest(path) for path in sorted(vllm.glob("vllm-*.py"))},
                     "adapter": {"vllm_moe.py": digest(PUBLIC / "vllm_moe.py")}},
        "ksearch_moe": {"role": "public_agent_comparison", "commit": "53c8fab9a5e8fab2c86610d24fbec5067f90e115",
                       "files": {path.relative_to(REPO).as_posix(): digest(path)
                                 for path in sorted(moe.glob("ksearch_best_moe.*"))}},
    }
    return groups


def audit():
    loader = importlib.util.spec_from_file_location("frozen_public_rebase", PUBLIC / "rebase.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    selected = read(PUBLIC / "selection.json")
    compare_replay(module.select(), selected)
    with (PUBLIC / "workloads.csv").open(encoding="utf-8", newline="") as stream:
        csv_rows = {(row["task"], row["shape"], row["workload_uuid"]): row for row in csv.DictReader(stream)}
    data = {"sources": local_source(), "tasks": {}, "current_measure_adapter_sha256": digest(PUBLIC / "measure.py")}
    by_workload = []
    matched = set()
    for task in (DSA, GDN, MOE):
        config = read(OLD / "kda/task_inputs" / f"{task}.json")
        selection = selected[task]
        mapping = selection["frozen_workloads"]
        assert {shape: set(uuids) for shape, uuids in mapping.items()} == {
            shape: set(uuids) for shape, uuids in config["workloads"].items()}
        measurements = {}
        raw = {}
        for file, evidence in selection["measurements"].items():
            receipt = read(PUBLIC / file)
            meta = receipt["metadata"]
            assert meta["lock"] == GPU_LOCK and meta["seeds"] == [0, 101, 102, 103] and meta["timing_seed"] == 0
            hashes = {"receipt_sha256": evidence["sha256"], "recorded_measure_sha256": meta["script_sha256"],
                      "gpu": meta["gpu_name"], "sample_blocks": meta["blocks"], "samples_per_block": meta["samples_per_block"]}
            measurements[file] = hashes
            raw[file] = receipt["rows"]
        counts = Counter()
        for shape, uuids in mapping.items():
            choice = selection["shapes"].get(shape)
            for uuid in uuids:
                row = {"task": task, "shape": shape, "workload_uuid": uuid, "implementation": "",
                       "denominator_us": None, "receipt": "", "vllm_dsa_complete_us": None, "dogacel_exp8_us": None,
                       "vllm_moe_status": None, "ksearch_moe_status": None}
                if choice:
                    name = choice["implementation"]
                    item = choice["workloads"][uuid]
                    case = raw[item["receipt"]][uuid]["results"][name]
                    assert all(len(block) == 20 for block in case["samples_us"]) and len(case["samples_us"]) == 2
                    for check in case["checks"]:
                        assert [output["output"] for output in check["outputs"]] == list(config["outputs"])
                        for output in check["outputs"]:
                            dtype = config["outputs"][output["output"]]["dtype"]
                            expected = (0.0002, 0.002) if dtype == "float32" else (0.01, 0.02)
                            assert output["pass"] and (output["atol"], output["rtol"]) == expected
                    key = (task, shape, uuid)
                    existing = csv_rows[key]
                    assert (existing["implementation"], float(existing["public_median_us"]), existing["receipt"]) == (
                        name, item["median_us"], item["receipt"])
                    matched.add(key)
                    counts[name] += 1
                    row.update(implementation=name, denominator_us=item["median_us"], receipt=item["receipt"])
                if task == DSA:
                    assert shape.endswith("_p8462")
                    assert row["implementation"] == ("dogacel_final" if int(shape.split("_")[0][1:]) <= 2 else "dogacel_exp8")
                    candidates = raw["dsa_decode_fwd.json"][uuid]["results"]
                    row.update(vllm_dsa_complete_us=candidates["vllm_triton_mla"]["median_us"],
                               dogacel_exp8_us=candidates["dogacel_exp8"]["median_us"])
                if task == MOE:
                    assert choice is None
                    row["vllm_moe_status"] = raw["moe-vllm-ordered.json"][uuid]["results"]["vllm_triton_moe_fp32_ordered"]["status"]
                    row["ksearch_moe_status"] = raw["moe-ksearch.json"][uuid]["results"]["ksearch_moe"]["status"]
                    row["receipt"] = "moe-vllm-ordered.json;moe-ksearch.json"
                by_workload.append(row)
        data["tasks"][task] = {"shape_count": len(mapping), "workload_count": sum(map(len, mapping.values())),
                               "selected_shapes": dict(Counter(x["implementation"] for x in selection["shapes"].values())),
                               "selected_workloads": dict(counts), "raw_receipts": measurements,
                               "coverage_by_implementation": selection["implementation_status_counts"]}
    assert matched == csv_rows.keys()
    assert len(by_workload) == 140
    with (HERE / "public-workloads.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(by_workload[0]))
        writer.writeheader()
        writer.writerows(by_workload)
    (HERE / "public-reference-audit.json").write_bytes(encode(data))
    print("Replayed frozen public denominators: 123 timed workloads and 17 MoE workloads with blank denominators")


if __name__ == "__main__":
    audit()
