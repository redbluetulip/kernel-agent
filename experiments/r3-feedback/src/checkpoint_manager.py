import ast
import re
from pathlib import Path

from .config import ROOT, check_upstream, preparation_hash, scientific_config, software_hash
from .experiment_logger import atomic_text, digest, file_hash, lock, now, read_json, write_json


def transform(source, task_id, parameters):
    recipe = []
    for key, value in parameters.items():
        if key == "id":
            continue
        pattern = rf"(?m)^([ \t]*){key}[ \t]*=[ \t]*\d+"
        source, count = re.subn(pattern, rf"\g<1>{key} = {int(value)}", source)
        if count != 1:
            raise ValueError(f"Expected one numeric assignment for {key}, found {count}")
        recipe.append({"parameter": key, "value": value})
    if task_id == "rmsnorm":
        source, count = re.subn(r"def kernel_function\(", "def _upstream_kernel_function(", source)
        if count != 1:
            raise ValueError("RMSNorm wrapper changed upstream")
        source += "\n\n# R3 contract: no input mutation; include allocation in every invocation.\ndef kernel_function(x):\n    return _upstream_kernel_function(x, eps=1e-5, out=torch.empty_like(x))\n"
        recipe.append({"wrapper": "out_of_place_rmsnorm_eps_1e-5"})
    ast.parse(source)
    return source, recipe


def prepare(cfg, directory):
    directory = Path(directory).resolve()
    with lock(directory / ".prepare.lock"):
        if (directory / "manifest.json").exists():
            return load_prepared(cfg, directory)
        upstream = check_upstream(cfg)
        manifest = {"schema": 1, "created_at": now(), "preparation_hash": preparation_hash(cfg),
                    "software_hash": software_hash(), "config": scientific_config(cfg), "upstream": upstream,
                    "reference_sha256": file_hash(ROOT / "src" / "references.py"),
                    "checkpoint_kind": "a_priori_static_parameter_variants_not_agent_trajectories", "tasks": {}}
        for task_id, task in cfg["tasks"].items():
            source_path = Path(cfg["experiment"]["harness_root"]) / task["source"]
            bench_path = Path(cfg["experiment"]["kernelbench_root"]) / task["benchmark_source"]
            source = source_path.read_text(encoding="utf-8")
            record = {"source_path": task["source"], "source_sha256": file_hash(source_path),
                      "benchmark_source": task["benchmark_source"], "benchmark_source_sha256": file_hash(bench_path),
                      "pool": {}, "checkpoints": {}}
            for params in task["pool"]:
                code, recipe = transform(source, task_id, params)
                relative = f"{task_id}/pool/{params['id']}.py"
                atomic_text(directory / relative, code)
                record["pool"][params["id"]] = {"path": relative, "sha256": file_hash(directory / relative), "recipe": recipe}
            for cp, pool_id in task["checkpoints"].items():
                record["checkpoints"][cp] = dict(record["pool"][pool_id], pool_id=pool_id)
            manifest["tasks"][task_id] = record
        manifest["manifest_hash"] = digest(manifest)
        write_json(directory / "manifest.json", manifest)
        return manifest


def load_prepared(cfg, directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if digest({k: v for k, v in manifest.items() if k != "manifest_hash"}) != manifest["manifest_hash"]:
        raise ValueError("Prepared manifest hash mismatch")
    if manifest["preparation_hash"] != preparation_hash(cfg) or manifest["software_hash"] != software_hash():
        raise ValueError("Configuration/code changed after preparation; create a NEW study directory")
    check_upstream(cfg)
    for record in manifest["tasks"].values():
        for candidate in record["pool"].values():
            if file_hash(directory / candidate["path"]) != candidate["sha256"]:
                raise ValueError("Prepared code was modified")
    return manifest
