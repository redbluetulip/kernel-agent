"""Explicit development-only learning, using the existing model and task runner."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment-tools"))
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
import subprocess

from archive_store import Archive, utc_now
from extension import TEMPLATES
from learning_store import LearningStore, verify_task_source
from planner import configure_planner
from planner_controller import PlannerRun
from shape_harness.storage import RunLock, atomic_json, canonical_hash, read_json
from standalone import validate


def check_environment(config, live):
    if config["evidence_kind"] == "cpu_fixture" and not live:
        return
    raise ValueError("This distribution supports only trusted CPU fixture configurations")


def check_manifest(manifest):
    if not isinstance(manifest, dict) or set(manifest) != {"tasks"} or not isinstance(manifest["tasks"], dict):
        raise ValueError("Manifest needs tasks mapping")
    groups = {}
    for task, row in manifest["tasks"].items():
        if not isinstance(row, dict) or set(row) != {"group", "split"} or not isinstance(row["group"], str) or not row["group"]:
            raise ValueError("Invalid task split declaration")
        if row["split"] not in ("development", "holdout"):
            raise ValueError("Invalid split")
        if row["group"] in groups and groups[row["group"]] != row["split"]:
            raise ValueError("Development/holdout group overlap")
        groups[row["group"]] = row["split"]


def development(manifest, task, extension=None):
    row = manifest["tasks"].get(task)
    if not row or row["split"] != "development":
        raise ValueError("Learning sources and validation must be declared development")
    if extension and (extension.get("split") != "development" or extension.get("task_family") != row["group"]):
        raise ValueError("Source frozen split/group disagrees with manifest")
    return row


def freeze_sources(sources, manifest, destination, evidence_kind):
    from intra_task import build_evidence_view
    result, identities, groups = {}, [], set()
    destination.mkdir(parents=True, exist_ok=True)
    for number, source in enumerate(sources):
        source = Path(source).resolve(strict=True)
        state = read_json(source / "execution.json")
        config = read_json(source / "configuration.json")
        if not state.get("ended_at") or not (source / "final.json").is_file():
            raise ValueError("Learning requires sealed task runs with final verification decisions")
        if config["evidence_kind"] != evidence_kind:
            raise ValueError("Cannot mix fixture and live evidence")
        ext = config.get("planner", {}).get("extension")
        if ext is None:
            raise ValueError("Source lacks frozen split/group; import through an explicit audited migration first")
        snapshot = read_json(source / "extension/snapshot.json")
        snapshot_hash = snapshot.pop("sha256")
        if (canonical_hash(snapshot) != snapshot_hash or snapshot["fingerprint"] != state["fingerprint"]
                or snapshot["split"] != ext["split"] or snapshot["task_family"] != ext["task_family"]):
            raise ValueError("Source frozen split/group or snapshot integrity mismatch")
        split = development(manifest, state["task_id"], ext)
        verify_task_source(source, evidence_kind=evidence_kind, group=split["group"])
        ident = state["execution_id"]
        if ident in identities:
            raise ValueError("Duplicate source run")
        identities.append(ident)
        groups.add(split["group"])
        folder = destination / f"source-{number:03d}"
        raw = build_evidence_view(Archive(source), state["workers"], folder / "raw", task_id=state["task_id"],
                                 run_id=ident, round_id=state["rounds"][-1] if state["rounds"] else "r000000")
        def add(key, kind, value, round_id="task-complete"):
            eid = f"{ident}:{key}"
            path = folder / (key.replace("/", "_").replace(":", "_") + ".json")
            atomic_json(path, value)
            result[eid] = {"task_id": state["task_id"], "group": split["group"], "split": "development",
                           "round_id": round_id, "kind": kind, "artifact": str(path), "value": value}
        add("raw-index", "cost", raw)
        add("task", "cost", config["task"])
        for rd in state["rounds"]:
            directory = source / "planning" / rd
            for name, kind in (("allocation", "allocation"), ("plan", "plan"), ("dispatch", "dispatch")):
                if (directory / (name + ".json")).exists():
                    add(rd + "/" + name, kind, read_json(directory / (name + ".json")), rd)
            for call in [c for c in state["calls"] if c["round_id"] == rd]:
                record = source / call["record"]
                add(rd + "/" + call["id"], "allocation" if call["role"] == "allocator" else "proposal",
                    {"call": call, "context": read_json(record / "context.json"),
                     "prompt": (record / "prompt.txt").read_text(encoding="utf-8")}, rd)
        for receipt in Archive(source).all():
            # Historical measurements remain available as evidence in raw view,
            # but are not relabelled as outcomes of this run's allocations.
            if not receipt.get("imported_from"):
                add(receipt["submission_id"], "receipt", receipt)
        add("final", "final", read_json(source / "final.json"))
        add("cost", "cost", state["used"])
    atomic_json(destination / "index.json", {})
    return {"evidence_map": result, "source_ids": identities, "training_groups": sorted(groups)}


def final_summary(directory, comparison_key, policy):
    state = read_json(directory / "execution.json")
    final = read_json(directory / "final.json")
    task = read_json(directory / "configuration.json")["task"]
    verified = final["status"] == "verified"
    score = None
    if verified:
        measured = final["independent_verification"]["latencies_us"]
        selection = task["selection"]
        weights = selection["weights"]
        references = selection.get("reference_us", {}) if selection["metric"] == "weighted_geomean_speedup" else {}
        total = math.fsum(weights.values())
        if set(measured) != set(weights):
            raise ValueError("Incomplete independent verification")
        score = math.fsum(weights[s] / total * (math.log(references.get(s, 1.0)) - math.log(measured[s])) for s in weights)
    return {"run_id": state["execution_id"], "comparison_key": comparison_key,
            "policy_sha256": hashlib.sha256(policy.encode()).hexdigest(), "verified": verified, "score": score,
            "cost": {k: state["used"][k] for k in ("budget_tokens", "active_seconds", "search_gpu_seconds")}}


def comparison_fingerprint(config, worker_versions):
    comparison = deepcopy(config)
    comparison["planner"]["extension"]["prompts"].pop("allocation_policy", None)
    comparison["planner"]["extension"]["file_sha256"].pop("allocation_policy", None)
    return canonical_hash({"config": comparison, "worker_templates": worker_versions, "initial": None, "references": []})


def validation_costs(root):
    """Keep independent verification separate from search budget consumption."""
    records = []
    for directory in sorted(root.glob("pair-*/*")):
        if not directory.is_dir() or not (directory / "final.json").is_file():
            continue
        state = read_json(directory / "execution.json")
        final = read_json(directory / "final.json")
        verification = final.get("independent_verification") or {}
        records.append({"run": str(directory), "execution_id": state["execution_id"], "search_and_planning": state["used"],
                        "verification_gpu_seconds": verification.get("gpu_seconds", 0),
                        "verification_queue_seconds": verification.get("queue_seconds", 0),
                        "verification_elapsed_seconds": verification.get("elapsed_seconds", 0)})
    return {"runs": records, "total_budget_tokens": sum(r["search_and_planning"]["budget_tokens"] for r in records),
            "total_search_gpu_seconds": sum(r["search_and_planning"]["search_gpu_seconds"] for r in records),
            "total_verification_gpu_seconds": sum(r["verification_gpu_seconds"] for r in records),
            "total_verification_queue_seconds": sum(r["verification_queue_seconds"] for r in records)}


def input_manifest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "planning/learning/view").rglob("*")) if p.is_file()}


def checked_learning_input(path):
    value = read_json(path)
    digest = value.pop("sha256")
    if canonical_hash(value) != digest or value["files"] != input_manifest(path.parent):
        raise ValueError("Frozen learning evidence changed")
    return value


def paired_runs(configs, manifest, root, baseline, challenger, *, live, resume, expected_configs):
    pairs = []
    for number, path in enumerate(configs):
        config = read_json(path)
        if canonical_hash(config) != expected_configs[number]["hash"]:
            raise ValueError("Development config changed after learning freeze")
        check_environment(config, live)
        info = development(manifest, config["task"]["id"], config.get("planner", {}).get("extension"))
        if config["planner"]["mode"] != "p1":
            raise ValueError("Policy validation requires P1")
        config["planner"].setdefault("extension", {})
        ext = config["planner"]["extension"]
        ext.update(allocation_mode="dynamic", split="development", task_family=info["group"])
        ext.pop("learning_store", None)
        ext.pop("learning_version", None)
        # Resolve/freeze every unchanged prompt relative to the original config.
        configure_planner(config, Path(path).parent)
        from worker_prompt import worker_templates, template_versions
        workers = worker_templates(config, Path(path).parent)
        if "worker" in config and "prompts" in config["worker"]:
            config["worker"]["prompts"] = {k: str((Path(path).parent / v).resolve()) for k, v in config["worker"]["prompts"].items()}
        key = comparison_fingerprint(config, template_versions(workers))
        sides = {}
        for side, policy in (("baseline", baseline), ("challenger", challenger)):
            side_config = deepcopy(config)
            directory = root / f"pair-{number:03d}" / side
            policy_path = root / f"pair-{number:03d}" / (side + ".md")
            policy_path.parent.mkdir(parents=True, exist_ok=True)
            if policy_path.exists() and policy_path.read_bytes().decode("utf-8") != policy:
                raise ValueError("Frozen validation policy changed")
            policy_path.write_bytes(policy.encode("utf-8"))
            side_config["planner"]["extension"]["prompts"]["allocation_policy"] = str(policy_path.resolve())
            cfg_path = policy_path.with_suffix(".json")
            atomic_json(cfg_path, side_config)
            command = [sys.executable, "-B", str(HERE / "standalone.py"), "--config", str(cfg_path), "--run-dir", str(directory)]
            if live:
                command.append("--live")
            if (directory / "execution.json").exists():
                command.append("--resume")
            proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
            atomic_json(policy_path.with_suffix(".process.json"), {"command": command, "returncode": proc.returncode,
                        "stdout": proc.stdout, "stderr": proc.stderr})
            if proc.returncode not in (0, 1) or not (directory / "final.json").exists():
                raise RuntimeError(f"Validation run needs recovery: {directory}: {proc.stderr[-2000:]}")
            actual_config = read_json(directory / "configuration.json")
            actual_state = read_json(directory / "execution.json")
            if comparison_fingerprint(actual_config, actual_state["worker_prompt_versions"]) != key:
                raise ValueError("Executed validation configuration differs from frozen comparison")
            actual_snapshot = read_json(directory / "extension/snapshot.json")
            if actual_snapshot["templates"]["allocation_policy"] != policy:
                raise ValueError("Executed allocation policy differs from challenger/baseline")
            sides[side] = final_summary(directory, key, policy)
        pairs.append({"task_id": config["task"]["id"], "split": "development", **sides})
    return pairs


def learn(args):
    config = read_json(args.config)
    check_environment(config, args.live)
    manifest = read_json(args.manifest)
    check_manifest(manifest)
    source_only = getattr(args, "source_only", False)
    if source_only and args.dev_config:
        raise ValueError("Source-only learning cannot run development validation")
    if not source_only:
        from prompt_evolution import paired_acceptance
        paired_acceptance([], {"min_mean_gain": args.min_mean_gain, "max_task_regression": args.max_task_regression})
    dev_tasks = set()
    for path in args.dev_config:
        dev = read_json(path)
        check_environment(dev, args.live)
        development(manifest, dev["task"]["id"], dev.get("planner", {}).get("extension"))
        if dev["task"]["id"] in dev_tasks:
            raise ValueError("Duplicate development task ID")
        dev_tasks.add(dev["task"]["id"])
    custom_prompts = config["planner"].get("extension", {}).get("prompts", {})
    config["planner"]["extension"] = {"allocation_mode": "original", "intra_task": False, "prompts": custom_prompts,
                                       "split": "development", "task_family": "learning"}
    configure_planner(config, args.config.resolve().parent)
    validate(config)
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    request = {"kind": args.kind, "store": str(args.store.resolve()), "sources": [str(p.resolve()) for p in args.source],
               "manifest": manifest, "dev_configs": [{"path": str(p.resolve()), "hash": canonical_hash(read_json(p))} for p in args.dev_config],
               "thresholds": {"min_mean_gain": args.min_mean_gain, "max_task_regression": args.max_task_regression}}
    if source_only:
        request["publication_mode"] = "source_only"
    with RunLock(root / "controller.lock"):
        run = PlannerRun(config, root)
        request_path = root / "learning-request.json"
        if request_path.exists() and read_json(request_path) != request:
            raise ValueError("Learning request changed on resume")
        frozen_path = root / "learning-input.json"
        if frozen_path.exists():
            checked_learning_input(frozen_path)
        if not run.prepare(args.resume):
            return run.state
        atomic_json(request_path, request)
        store = LearningStore(args.store, args.kind)
        if frozen_path.exists():
            frozen = checked_learning_input(frozen_path)
        else:
            sources = freeze_sources(args.source, manifest, root / "planning/learning/view", config["evidence_kind"])
            parent = store.read()
            if parent and parent["provenance"].get("evidence_kind") != config["evidence_kind"]:
                raise ValueError("Learning parent evidence_kind mismatch")
            # Include all ancestor training groups in future holdout exclusion.
            groups = set(sources["training_groups"])
            if parent:
                groups.update(parent["provenance"].get("training_groups", []))
            for path in args.dev_config:
                dev = read_json(path)
                groups.add(development(manifest, dev["task"]["id"], dev.get("planner", {}).get("extension"))["group"])
            frozen = {**sources, "parent": parent, "training_groups": sorted(groups), "files": input_manifest(root)}
            atomic_json(frozen_path, {**frozen, "sha256": canonical_hash(frozen)})
        parent = frozen["parent"]
        role = "experience_analyzer" if args.kind == "experience" else "prompt_optimizer"
        view = root / "planning/learning/view"
        limits = {"active_seconds": config["budget"]["active_seconds"]}
        if "noncached_tokens" in config["budget"]:
            limits["tokens"] = config["budget"]["noncached_tokens"]
        rd = {"id": "learning", "context": {"task": config["task"], "archive": {"root": str(view), "index": str(view / "index.json")}},
              "max_workers": 0, "call_limits": limits}
        if args.kind == "experience":
            from experience_evolution import empty_library, apply_delta
            library = parent["payload"] if parent else empty_library()
            extra = {"library": library}
        else:
            from prompt_evolution import policy_payload
            current = parent["payload"]["policy"] if parent else run.extension.text("allocation_policy")
            extra = {"current_policy": current, "parent_version": parent["version"] if parent else None}
        result = run.extension.call(rd, role, evidence_map=frozen["evidence_map"], **extra)
        output = result.get("output")
        payload, acceptance = None, None
        if output is not None and args.kind == "experience" and output["status"] == "update":
            payload = apply_delta(library, output, frozen["evidence_map"])
        elif output is not None and args.kind == "prompt" and output["policy"] is not None:
            if not source_only:
                pairs = paired_runs(args.dev_config, manifest, root / "validation", current, output["policy"], live=args.live,
                                    resume=args.resume, expected_configs=request["dev_configs"])
                atomic_json(root / "pairs.json", pairs)
                acceptance = paired_acceptance(pairs, request["thresholds"])
                atomic_json(root / "acceptance.json", acceptance)
            if source_only or acceptance["accepted"]:
                payload = policy_payload(output, parent_version=parent["version"] if parent else None,
                                         source_ids=frozen["source_ids"], acceptance=acceptance, source_only=source_only)
        provenance = {"source_ids": frozen["source_ids"], "training_groups": frozen["training_groups"],
                      "evidence_kind": config["evidence_kind"], "evidence_sha256": canonical_hash(frozen["evidence_map"]),
                      "learning_execution_id": run.state["execution_id"], "optimizer_cost": run.state["used"],
                      "validation": acceptance,
                      "validation_costs": None if source_only else validation_costs(root / "validation")}
        if source_only:
            provenance["publication_mode"] = "source_only"
        version = store.publish(payload, parent=parent["version"] if parent else None, provenance=provenance) if payload is not None else None
        atomic_json(root / "learning-result.json", {"version": version, "role_status": result["status"],
                    "acceptance": acceptance, "provenance": provenance, "reason": (output or {}).get("reason")})
        run.state.update(status="published" if version else "not_published", ended_at=utc_now(), learning_version=version)
        run.save()
        return run.state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("experience", "prompt"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-only", action="store_true", help="Freeze valid learning outputs for external evaluation")
    parser.add_argument("--dev-config", action="append", type=Path, default=[])
    parser.add_argument("--min-mean-gain", type=float, default=0.0)
    parser.add_argument("--max-task-regression", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.kind == "experience" and args.dev_config:
        parser.error("Experience updates do not run policy validation tasks")
    state = learn(args)
    print(json.dumps({k: state.get(k) for k in ("execution_id", "status", "learning_version", "used")}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
