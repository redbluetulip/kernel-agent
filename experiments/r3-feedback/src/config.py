import math
import os
import random
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .experiment_logger import digest, file_hash, read_json

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["full", "cheap_shape", "no_performance"]


def load_config(config_dir=None):
    directory = Path(config_dir or ROOT / "configs").resolve()
    values = {}
    for name in ("experiment", "tasks", "model"):
        values[name] = yaml.safe_load((directory / f"{name}.yaml").read_text(encoding="utf-8"))
    exp, tasks, model = values["experiment"], values["tasks"]["tasks"], values["model"]
    for field in ("harness_root", "kernelbench_root"):
        exp[field] = str((directory / exp[field]).resolve())
    for field in ("base_url", "model"):
        model[field] = os.environ.get(model.get(field + "_env", "")) or model[field]
    if any(key.lower() in ("api_key", "key", "token") for key in model):
        raise ValueError("Store API keys only in the configured environment variable")
    url = urlsplit(model["base_url"])
    if url.username or url.password or url.query or not url.hostname or url.scheme not in ("https", "http"):
        raise ValueError("API base URL must be an http(s) URL without credentials or query")
    if set(tasks) != {"rmsnorm", "matvec"} or exp["conditions"] != CONDITIONS:
        raise ValueError("This pilot requires rmsnorm, matvec and the three fixed conditions")
    seeds = exp["generation_seeds"]
    if len(seeds) != 4 or len(set(seeds)) != 4 or not all(isinstance(x, int) for x in seeds):
        raise ValueError("Exactly four distinct integer generation seeds are required")
    for task_id, task in tasks.items():
        if task["dtype"] != "bfloat16" or task["layout"] != "contiguous":
            raise ValueError("This implementation supports contiguous BF16 contracts")
        shapes = task["shapes"]
        ids = [s["id"] for s in shapes]
        pool_ids = [p["id"] for p in task["pool"]]
        identifiers = ids + pool_ids + list(task["checkpoints"])
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", x) for x in identifiers):
            raise ValueError("IDs must be safe path components")
        if len(set(ids)) != len(ids) or len(set(pool_ids)) != len(pool_ids) or len(pool_ids) < 3:
            raise ValueError("Duplicate IDs or insufficient pool")
        if len(task["checkpoints"]) != 2 or not set(task["checkpoints"].values()) <= set(pool_ids):
            raise ValueError("Two checkpoints from the fixed pool are required")
        if not task["cheap_shapes"] or not set(task["cheap_shapes"]) < set(ids):
            raise ValueError("Cheap shapes must be a nonempty proper subset")
        if not math.isclose(sum(s["weight"] for s in shapes), 1.0):
            raise ValueError("Full workload probabilities must sum to one")
        for s in shapes:
            if s["weight"] <= 0 or len(s["dims"]) != (4 if task_id == "rmsnorm" else 2):
                raise ValueError("Invalid shape or probability")
            if not all(isinstance(d, int) and d > 0 for d in s["dims"]):
                raise ValueError("Dimensions must be positive integers")
        if task["atol"] < 0 or task["rtol"] < 0:
            raise ValueError("Negative tolerance")
    ev = exp["evaluation"]
    for key in ("blocks", "trials_per_block", "timeout_seconds", "warmup"):
        if ev[key] < 1:
            raise ValueError(f"Invalid evaluation.{key}")
    if ev["blocks"] < 3 or not ev["correctness_seeds"] or not ev["correctness_patterns"]:
        raise ValueError("Need >=3 timing blocks and correctness inputs")
    if not set(ev["correctness_patterns"]) <= {"normal", "uniform", "zero", "alternating"}:
        raise ValueError("Unsupported input pattern")
    if model["token_parameter"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("Unsupported token parameter")
    if model["max_output_tokens"] < 1 or model["timeout_seconds"] <= 0 or model["retry_limit"] < 0:
        raise ValueError("Invalid model budget")
    sel = exp["selection"]
    if sel["bootstrap_replicates"] < 100 or not (-1 <= sel["min_tau"] <= 1 and -1 <= sel["min_tau_ci_low"] <= 1):
        raise ValueError("Invalid selection bootstrap/rank threshold")
    if not 0 <= sel["min_top1_bootstrap_agreement"] <= 1 or sel["max_full_regret"] < 0:
        raise ValueError("Invalid top1/regret threshold")
    if exp["max_api_calls"] < 0 or exp["analysis"]["effective_improvement"] < 0:
        raise ValueError("Invalid call cap or effect threshold")
    values["tasks"] = tasks
    values["upstream_lock"] = read_json(directory / "upstream_lock.json")
    return values


def scientific_config(cfg):
    """Relocation of checkouts is not a scientific intervention."""
    exp = {k: v for k, v in cfg["experiment"].items() if k not in ("harness_root", "kernelbench_root")}
    return {"experiment": exp, "tasks": cfg["tasks"], "upstream_lock": cfg["upstream_lock"]}


def preparation_hash(cfg):
    return digest(scientific_config(cfg))


def software_hash():
    paths = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    return digest({p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths})


def check_upstream(cfg):
    records = {}
    for name, key in (("KernelAgent", "harness_root"), ("KernelBench", "kernelbench_root")):
        root = Path(cfg["experiment"][key])
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if head != cfg["upstream_lock"][name]:
            raise ValueError(f"{name} revision mismatch: {head}")
        diff = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
        if diff.strip():
            raise ValueError(f"{name} has tracked modifications; use a clean pinned checkout")
        records[name] = {"commit": head}
    return records


def matrix(cfg):
    units = []
    for task, spec in cfg["tasks"].items():
        for checkpoint in spec["checkpoints"]:
            for condition in CONDITIONS:
                for seed in cfg["experiment"]["generation_seeds"]:
                    uid = f"{task}__{checkpoint}__{condition}__s{seed}"
                    units.append(dict(id=uid, task=task, checkpoint=checkpoint, condition=condition, seed=seed))
    random.Random(cfg["experiment"]["schedule_seed"]).shuffle(units)
    return units
