"""Validate and freeze an experiment's explicit configuration before execution."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from .storage import bundle_hash, canonical_hash, read_json


def _positive(value, name, *,integer=False, zero=False):
    valid = type(value) is int if integer else isinstance(value, (float, int)) and not isinstance(value, bool)
    if not valid or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"Invalid {name}")


def load_config(path: Path) -> dict:
    path = Path(path).resolve()
    config = read_json(path)
    return validate_config(config, path.parent)


def validate_config(value: dict, base: Path) -> dict:
    config = copy.deepcopy(value)
    if config.get("version") != 1:
        raise ValueError("Configuration version must be 1")
    task = config["task"]
    shapes = task["shape_ids"]
    if not isinstance(task["id"], str) or not task["id"] or not isinstance(task["description"], str) or not task["description"]:
        raise ValueError("Task id and description are required")
    if not isinstance(shapes, list) or not shapes or any(not isinstance(s, str) or not s for s in shapes) or len(set(shapes)) != len(shapes):
        raise ValueError("Unique nonempty shape IDs required")
    if set(task["reference_us"]) != set(shapes):
        raise ValueError("Frozen reference must cover all shapes")
    for number in task["reference_us"].values():
        _positive(number, "reference latency")
    weights = task.setdefault("weights", {s: 1 / len(shapes) for s in shapes})
    if set(weights) != set(shapes):
        raise ValueError("Weights must cover all shapes")
    for number in weights.values():
        _positive(number, "shape weight")
    total = sum(weights.values())
    if not math.isfinite(total):
        raise ValueError("Weight sum must be finite")
    task["weights"] = dict(weights) if math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12) else {s: weights[s] / total for s in shapes}

    search = config.setdefault("search", {})
    implementation_only = search.get("implementation_only_bundle", False)
    if type(implementation_only) is not bool:
        raise ValueError("search.implementation_only_bundle must be a boolean")

    initialization = config.setdefault("initialization", {})
    from_scratch = initialization.get("from_scratch", False)
    if type(from_scratch) is not bool:
        raise ValueError("initialization.from_scratch must be a boolean")
    seeds = config["initial_candidates"]
    if not isinstance(seeds, list):
        raise ValueError("initial_candidates must be a list")
    if from_scratch and (seeds or initialization.get("generated_candidates", 0) != 0):
        raise ValueError("from_scratch requires an empty initial_candidates list and zero generated_candidates")
    if not from_scratch and not seeds:
        raise ValueError("At least one initial source bundle is required")
    for i, seed in enumerate(seeds):
        source = Path(seed["source_dir"])
        source = base / source if not source.is_absolute() else source
        if source.is_symlink() or (hasattr(source, "is_junction") and source.is_junction()):
            raise ValueError("Initial source directory cannot be a link/junction")
        source = source.resolve()
        seed["source_dir"] = str(source)
        seed["source_sha256"] = bundle_hash(source, implementation_only=implementation_only)
        seed.setdefault("family_id", f"import-{i}")
        if not isinstance(seed["family_id"], str) or not seed["family_id"]:
            raise ValueError("Seed family_id must be a nonempty string")

    initialization.setdefault("generated_candidates", 0)
    initialization.setdefault("instructions", [])
    _positive(initialization["generated_candidates"], "generated_candidates", integer=True, zero=True)
    if not isinstance(initialization["instructions"], list) or any(not isinstance(x, str) for x in initialization["instructions"]):
        raise ValueError("Initialization instructions must be a list of strings")
    if len(initialization["instructions"]) > initialization["generated_candidates"]:
        raise ValueError("Too many initialization instructions")

    for key, default in {"policy": "shape_softmax", "capacity": 8, "temperature": 0.25, "epsilon": 0.1, "seed": 0}.items():
        search.setdefault(key, default)
    if search["policy"] not in {"shape_softmax", "aggregate_best", "uniform", "gepa_frontier"}:
        raise ValueError("Unknown selection policy")
    _positive(search["capacity"], "capacity", integer=True)
    _positive(search["temperature"], "temperature")
    _positive(search["epsilon"], "epsilon", zero=True)
    if search["epsilon"] > 1 or type(search["seed"]) is not int:
        raise ValueError("Invalid epsilon/seed")
    if type(search.get("auto_evaluate_submission", True)) is not bool:
        raise ValueError("search.auto_evaluate_submission must be a boolean")

    limits = config["limits"]
    validation = config.setdefault("validation", {"repetitions": 3})
    _positive(validation["repetitions"], "validation repetitions", integer=True)
    _positive(limits["max_active_seconds"], "max_active_seconds")
    time_only = limits.get("mode") == "time_only"
    if time_only:
        if set(limits) != {"mode", "max_active_seconds"}:
            raise ValueError("time_only limits accept only max_active_seconds")
        if search.get("workflow") not in {"single_session", "parent_search"}:
            raise ValueError("time_only requires a single_session or parent_search workflow")
        if search["workflow"] == "single_session" and initialization["generated_candidates"]:
            raise ValueError("A single session cannot schedule extra initialization calls")
    else:
        if "mode" in limits or "workflow" in search:
            raise ValueError("Unknown budget mode or workflow")
        for key in ("max_tokens", "max_evaluations", "max_agent_calls", "per_call_tokens", "per_call_evaluations"):
            _positive(limits[key], key, integer=True, zero=(key == "max_agent_calls"))
        for key in ("max_wall_seconds", "per_call_seconds"):
            _positive(limits[key], key)
        if limits["max_evaluations"] < len(seeds) + validation["repetitions"]:
            raise ValueError("Evaluation budget must cover initial bundles and reserved final validation")
        if initialization["generated_candidates"] > limits["max_agent_calls"]:
            raise ValueError("Initialization generations consume the agent-call budget")

    agent = config["agent"]
    evaluator = config["evaluator"]
    if agent["backend"] not in {"codex", "synthetic"} or evaluator["kind"] not in {"command", "synthetic"}:
        raise ValueError("Unknown agent/evaluator backend")
    if (agent["backend"] == "synthetic") != (evaluator["kind"] == "synthetic"):
        raise ValueError("Synthetic fixtures must not be mixed with live backends")
    allow_subagents = agent.get("allow_subagents", False)
    if type(allow_subagents) is not bool:
        raise ValueError("agent.allow_subagents must be a boolean")
    if allow_subagents and (agent["backend"] != "codex" or not time_only):
        raise ValueError("agent.allow_subagents requires time_only with the Codex backend")
    if "native_goal" in agent:
        goal = agent["native_goal"]
        if (agent["backend"] != "codex" or not time_only or search["workflow"] != "single_session"
                or not isinstance(goal, str) or not goal.strip()):
            raise ValueError("agent.native_goal requires a nonempty Codex goal in a time_only single session")
    if "reactivate_goal_until_budget" in agent:
        if type(agent["reactivate_goal_until_budget"]) is not bool or "native_goal" not in agent:
            raise ValueError("agent.reactivate_goal_until_budget requires a native Goal and a boolean")
    if "documentation" in agent:
        value = agent["documentation"]
        if not isinstance(value, str) or not value:
            raise ValueError("agent.documentation must be a Markdown file path")
        document = (base / value).resolve()
        data = document.read_bytes()
        if document.suffix.lower() != ".md" or not 0 < len(data) <= 1024 * 1024:
            raise ValueError("agent.documentation must be a nonempty Markdown file of at most 1 MiB")
        data.decode("utf-8")
        agent.update(documentation=str(document), documentation_sha256=hashlib.sha256(data).hexdigest())
    if "diagnostics" in evaluator and type(evaluator["diagnostics"]) is not bool:
        raise ValueError("evaluator.diagnostics must be a boolean")
    for flag in ("quick_check", "prepare_before_gpu_lock"):
        enabled = evaluator.get(flag, False)
        if type(enabled) is not bool:
            raise ValueError(f"evaluator.{flag} must be a boolean")
        if enabled and (evaluator["kind"] != "command" or not time_only):
            raise ValueError(f"evaluator.{flag} requires a time_only command evaluator")
    if evaluator.get("quick_check"):
        workloads = task.get("workloads")
        if (not isinstance(workloads, dict) or set(workloads) != set(shapes)
                or any(not isinstance(uuids, list) or not uuids
                       or any(not isinstance(uuid, str) or not uuid for uuid in uuids)
                       for uuids in workloads.values())):
            raise ValueError("evaluator.quick_check requires workload IDs for every task shape")
    if "profile" in evaluator:
        profile = evaluator["profile"]
        if (evaluator["kind"] != "command" or not time_only or not isinstance(profile, dict)
                or not profile.keys() <= {"ncu", "launch_cap", "capture"} or not isinstance(profile.get("ncu"), str)
                or not Path(profile["ncu"]).is_absolute()):
            raise ValueError("evaluator.profile requires a time_only command evaluator and an absolute ncu path")
        _positive(profile.setdefault("launch_cap", 8), "NCU launch cap", integer=True)
        if profile.get("capture", "wrapper") not in ("wrapper", "evaluator"):
            raise ValueError("Unknown NCU capture location")
        if evaluator.get("prepare_before_gpu_lock") and profile.get("capture") != "evaluator":
            raise ValueError("evaluator.prepare_before_gpu_lock requires in-evaluator NCU capture")
    if "hold_gpu_through_profile_import" in evaluator:
        if (type(evaluator["hold_gpu_through_profile_import"]) is not bool
                or not evaluator.get("prepare_before_gpu_lock") or "profile" not in evaluator):
            raise ValueError("hold_gpu_through_profile_import requires phased profiling and a boolean")
    if agent["backend"] == "codex":
        if not agent.get("model") or not agent.get("effort"):
            raise ValueError("Live model and reasoning effort must be explicitly configured")
        if not evaluator.get("global_gpu_lock"):
            raise ValueError("Explicit shared global_gpu_lock is required")
        command = evaluator.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            raise ValueError("Evaluator command must be an argv list")
        if time_only:
            if evaluator.setdefault("budget_mode", "time_only") != "time_only":
                raise ValueError("The evaluator must use the same time_only budget mode")
            if any(evaluator.get(key) is not None for key in ("timeout_seconds", "queue_timeout_seconds")):
                raise ValueError("time_only does not allow a separate evaluator or queue timeout")
        else:
            if "budget_mode" in evaluator:
                raise ValueError("Evaluator budget mode must match limits")
            for key in ("timeout_seconds", "queue_timeout_seconds"):
                _positive(evaluator[key], key)
        for key in ("search_seeds", "final_seeds"):
            values = evaluator[key]
            if not isinstance(values, list) or not values or any(type(s) is not int for s in values):
                raise ValueError(f"Invalid {key}")
        if evaluator.get("quick_check") and evaluator["search_seeds"][0] != 0:
            raise ValueError("evaluator.quick_check requires the first search seed to be 0")
        if set(evaluator["search_seeds"]) & set(evaluator["final_seeds"]):
            raise ValueError("Search and final correctness seeds must be disjoint")
        for key in ("global_gpu_lock", "cwd"):
            if evaluator.get(key):
                p = Path(evaluator[key])
                evaluator[key] = str((base / p).resolve() if not p.is_absolute() else p.resolve())
        for key in ("readable_roots", "additional_writable_roots"):
            if key in agent:
                if not isinstance(agent[key], list) or any(not isinstance(p, str) for p in agent[key]):
                    raise ValueError(f"Invalid {key}")
                agent[key] = [str((base / Path(p)).resolve() if not Path(p).is_absolute() else Path(p).resolve()) for p in agent[key]]
        # Freeze explicitly named evaluator files and direct script argv entries.
        # Imported library versions remain deployment provenance, not a claim
        # that every transitive dependency has been discovered automatically.
        explicit = evaluator.get("provenance_files", [])
        if not isinstance(explicit, list) or any(not isinstance(p, str) for p in explicit):
            raise ValueError("provenance_files must be a list of paths")
        paths = []
        for item in explicit + [arg for arg in command if arg.endswith(".py") and "{" not in arg]:
            p = Path(item)
            p = (base / p).resolve() if not p.is_absolute() else p.resolve()
            if not p.is_file():
                raise ValueError(f"Evaluator provenance file does not exist: {p}")
            paths.append(p)
        evaluator["provenance_files"] = sorted({str(p) for p in paths})
        evaluator["source_files_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
        evaluator["command"] = [str((base / Path(arg)).resolve()) if arg.endswith(".py") and "{" not in arg and not Path(arg).is_absolute() else arg for arg in command]
    return config


def plan(config: dict) -> dict:
    result = {"execute": False, "task": config["task"]["id"],
            "shape_ids": config["task"]["shape_ids"], "policy": config["search"]["policy"],
            "workflow": config["search"].get("workflow", "parent_search"),
            "candidate_selection_only": True, "initial_sources": len(config["initial_candidates"]),
            "from_scratch": config["initialization"].get("from_scratch", False),
            "initial_generations": config["initialization"]["generated_candidates"],
            "agent": config["agent"]["backend"], "model": config["agent"].get("model"),
            "effort": config["agent"].get("effort"),
            "limits": config["limits"], "final_repetitions": config["validation"]["repetitions"],
            "reserved_final_evaluations": (None if config["limits"].get("mode") == "time_only"
                                           else config["validation"]["repetitions"]),
            "global_gpu_lock": config["evaluator"].get("global_gpu_lock"),
            "config_sha256": canonical_hash(config)}
    if "native_goal" in config["agent"]:
        result["native_goal"] = True
        result["reactivate_goal_until_budget"] = config["agent"].get("reactivate_goal_until_budget", False)
    if "profile" in config["evaluator"]:
        result["profile"] = config["evaluator"]["profile"]
    return result
