"""Connect the KDA workflow to the frozen multi-workload JustGoal evaluator."""

from copy import deepcopy
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time

from prepare_tasks import GPU_LOCK, PROJECT, REPOSITORY, SMOKE_SHAPES, read_json, require, sha256


sys.dont_write_bytecode = True
sys.path.insert(0, str(REPOSITORY / "experiment-tools"))
from shape_harness.evaluation import CommandEvaluator
from shape_harness.feedback import public_profile_csv
from shape_harness.release_evaluator import evaluation_diagnostics
from shape_harness.storage import atomic_json, snapshot


def load_task(task_id):
    """Return trusted settings with the embedded, source-free operator contract."""
    require(task_id in SMOKE_SHAPES, f"Unknown prepared task {task_id!r}")
    config_path = PROJECT / "configs" / f"{task_id}.json"
    identity = read_json(PROJECT / "trusted-inputs.json")["tasks"][task_id]
    require(sha256(config_path) == identity["config_file_sha256"], "Prepared evaluator configuration changed")
    config = read_json(config_path)
    task_path = PROJECT / "task_inputs" / f"{task_id}.json"
    require(config["task_input"] == task_path.relative_to(PROJECT).as_posix(),
            "Invalid task file reference")
    require(sha256(task_path) == config["task_input_sha256"], "Public task contract changed")
    task = read_json(task_path)
    require(task["id"] == task_id and "reference" not in task, "Invalid public operator contract")
    config["task"] = task
    return config


def verify_trusted_inputs(*, transport_release=None):
    """Verify read-only files before starting a live session."""
    identity = read_json(PROJECT / "trusted-inputs.json")
    for name, digest in identity["sha256"].items():
        path = Path(name) if os.name != "nt" else REPOSITORY / name.removeprefix("/path/to/project/")
        require(sha256(path) == (transport_release or {}).get(name, digest), f"Trusted input changed: {path}")
    for task_id in SMOKE_SHAPES:
        task = load_task(task_id)
        require(task["task_input_sha256"] == identity["tasks"][task_id]["task_file_sha256"],
                f"Task differs from frozen identity: {task_id}")
    return identity


def snapshot_candidate(source_dir, record_dir):
    """Pair the exact implementation-only source snapshot with the evaluator record."""
    record_dir.mkdir(parents=True, exist_ok=False)
    manifest = snapshot(source_dir, record_dir / "source", implementation_only=True)
    atomic_json(record_dir / "source-manifest.json", manifest)
    return manifest


def _positive(number):
    return type(number) in (int, float) and math.isfinite(number) and number > 0


def score_evaluation(raw, task, shapes, seeds):
    """Check exact measured membership and derive weighted speedup from frozen references."""
    require(raw["task"] == task["id"] and raw["mode"] == "evaluate" and raw["all_pass"] is True,
            "Expected a successful evaluation from the frozen evaluator")
    require(set(raw["shapes"]) == set(shapes), "Evaluation shape membership differs")
    shape_latencies = {}
    shape_speedups = {}
    for shape in shapes:
        row = raw["shapes"][shape]
        require(row["all_pass"] is True and set(row["workloads"]) == set(task["workloads"][shape]),
                f"Evaluation workload membership differs: {shape}")
        latencies = []
        for uuid in task["workloads"][shape]:
            member = row["workloads"][uuid]
            samples = member["candidate"]["samples_us"]
            latency = member["candidate"]["median_us"]
            reference = task["reference_workload_us"][uuid]
            checks = member["checks"]
            require(member["all_pass"] is True and member["status"] == "pass"
                    and [check["seed"] for check in checks] == seeds
                    and all(check["all_pass"] is True and check["inputs_unchanged"] is True for check in checks),
                    f"Evaluation correctness is incomplete: {uuid}")
            require(len(samples) == 20 and all(_positive(value) for value in samples)
                    and _positive(latency) and latency == statistics.median(samples),
                    f"Expected a median of 20 positive CUDA event samples: {uuid}")
            require(member["reference"]["median_us"] == reference and
                    member["reference"]["source"] == "frozen_qualification",
                    f"Evaluation did not use the frozen time: {uuid}")
            latencies.append(latency)
        shape_latency = statistics.geometric_mean(latencies)
        shape_latencies[shape] = shape_latency
        shape_speedups[shape] = task["reference_us"][shape] / shape_latency
        require(math.isclose(shape_latency, row["candidate"]["median_us"], rel_tol=1e-12),
                f"Evaluation aggregation differs: {shape}")
    weight_total = sum(task["weights"][shape] for shape in shapes)
    log_speedup = sum(task["weights"][shape] * math.log(shape_speedups[shape]) for shape in shapes) / weight_total
    speedup = math.exp(log_speedup)
    require(math.isclose(speedup, raw["speedup"], rel_tol=1e-12), "Evaluation task speedup differs")
    return {"latencies_us": shape_latencies, "shape_speedups": shape_speedups, "log_score": log_speedup,
            "speedup": speedup, "min_shape_speedup": min(shape_speedups.values())}


class _DeferredUnlock:
    """Delegate acquisition and leave the actual unlock to the request's outer finally."""

    def __init__(self, lock):
        self.open = lock.open
        self.try_acquire = lock.try_acquire
        self.deferred_at = None

    def close(self):
        self.deferred_at = time.monotonic()


class ProfileCommandEvaluator(CommandEvaluator):
    """Use the phased permit and keep the same lock through NCU CSV import."""

    def _run_prepared(self, command, cwd, log, lock, ready, permit, result):
        self._profile_lock = _DeferredUnlock(lock)
        return super()._run_prepared(command, cwd, log, self._profile_lock, ready, permit, result)

    def _finish_profile(self, result, shape_id, record_dir, import_command, cwd, deadline):
        try:
            super()._finish_profile(result, shape_id, record_dir, import_command, cwd, deadline)
        finally:
            if result["gpu_seconds"] and self._profile_lock.deferred_at is not None:
                result["gpu_seconds"] += time.monotonic() - self._profile_lock.deferred_at


class FrozenEvaluator:
    """Use the frozen evaluator transport without importing its search workflow."""

    def __init__(self, config, run_root, *, smoke=False):
        self.config = config
        self.task = config["task"]
        transport = deepcopy(config["evaluator"])
        require(os.name != "nt" and os.environ.get("WSL_DISTRO_NAME") == "HISTORICAL_WSL",
                "The live evaluator requires HISTORICAL_WSL")
        require(Path(transport["global_gpu_lock"]) == GPU_LOCK and GPU_LOCK.is_file(),
                "The existing shared GPU lock must be present")
        temp = run_root.resolve() / "evaluator-tmp"
        require(temp.is_relative_to(PROJECT) and not temp.is_symlink(),
                "Evaluator temporary path must belong to this KDA deployment")
        temp.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.shapes = self.task["shape_ids"]
        if smoke:
            plan = config["smoke"]
            self.shapes = [plan["shape"]]
            transport.update(command=config["smoke_evaluator_command"], search_seeds=plan["search_seeds"],
                             timeout_seconds=plan["active_timeout_seconds"],
                             queue_timeout_seconds=plan["queue_timeout_seconds"])
            transport.pop("budget_mode")
        environment = ["/usr/bin/env", "PYTHONDONTWRITEBYTECODE=1", f"TMPDIR={temp}"]
        if not smoke:
            environment.extend(["CUDA_VISIBLE_DEVICES=0", f"PATH=/usr/lib/wsl/lib:{os.environ.get('PATH', os.defpath)}"])
        transport["command"] = [*environment, *transport["command"]]
        if smoke:
            self.profiling = CommandEvaluator({**transport, "prepare_before_gpu_lock": False}, self.shapes)
        else:
            require(transport["prepare_before_gpu_lock"] is True, "Cached profiling requires phased GPU permission")
            self.profiling = ProfileCommandEvaluator(transport, self.shapes)
        transport.pop("profile")
        self.scoring = CommandEvaluator(transport, self.shapes)
        self.seeds = self.scoring.seeds
        self._in_flight = threading.Lock()

    def queue_seconds(self):
        return self.scoring.queue_seconds() + self.profiling.queue_seconds()

    def cancel(self):
        self.scoring.cancel()
        self.profiling.cancel()

    def reset_cancelled(self):
        with self._in_flight:
            self.scoring.reset_cancelled()
            self.profiling.reset_cancelled()

    def evaluate(self, source_dir, record_dir, *, phase="search"):
        with self._in_flight:
            result = self.scoring.evaluate(source_dir, record_dir, phase=phase)
            if result["status"] != "ok":
                return result
            try:
                score = score_evaluation(result["raw_result"], self.task, self.shapes, self.scoring.seeds[phase])
                result.update(score)
            except (KeyError, TypeError, ValueError) as error:
                result.update(status="error", all_pass=False, latencies_us={}, error=str(error))
            admission = {key: result[key] for key in (
                "status", "all_pass", "latencies_us", "error", "speedup", "shape_speedups", "log_score", "min_shape_speedup",
            ) if key in result}
            manifest = record_dir / "source-manifest.json"
            if manifest.is_file():
                admission["source_sha256"] = read_json(manifest)["sha256"]
            else:
                provenance = record_dir / "source.json"
                if provenance.is_file():
                    metadata = read_json(provenance)
                    admission["source_sha256"] = metadata.get("sha256", metadata.get("source_sha256"))
            atomic_json(record_dir / "admission.json", admission)
            return result

    def check(self, source_dir, record_dir, shape_id, workload=None):
        require(shape_id in self.shapes and (workload is None or workload in self.task["workloads"][shape_id]),
                "Check selection is outside the assigned workload")
        with self._in_flight:
            return self.scoring.check(source_dir, record_dir, shape_id, workload)

    def profile(self, source_dir, record_dir, shape_id):
        with self._in_flight:
            return self.profiling.profile(source_dir, record_dir, shape_id)

    def public_feedback(self, result, *, selection=None, mode="evaluate", phase="search", record_dir=None):
        """Return model-visible correctness, latency and bounded profiler rows."""
        require(mode in ("evaluate", "check", "profile"), "Unknown feedback mode")
        seeds = self.scoring.seeds[phase]
        sanitized_input = {key: result[key] for key in ("raw_result", "returncode") if key in result}
        diagnostics = evaluation_diagnostics(sanitized_input, selection or self.shapes,
                                             seeds[:1] if mode == "check" else seeds, list(self.task["outputs"]))
        diagnostics.pop("gpu_telemetry", None)
        feedback = {key: result[key] for key in (
            "status", "all_pass", "latencies_us", "shape_speedups", "speedup", "min_shape_speedup", "profile_status",
        ) if key in result}
        feedback["diagnostics"] = diagnostics
        if mode == "profile" and result.get("profile_status") == "collected" and record_dir is not None:
            feedback["ncu_csv"] = public_profile_csv(record_dir / "profile.csv").decode("utf-8")
        return feedback


def build_evaluator(task_id, run_root, *, smoke=False, runtime=None):
    """Return a lock-owning evaluator for the given run. Callers should never acquire another GPU lock."""
    config = load_task(task_id)
    if runtime is not None:
        command = config["evaluator"]["command"]
        command[1] = str(runtime / Path(command[1]).name)
    return FrozenEvaluator(config, Path(run_root), smoke=smoke)


def implementation_sha256(source_dir):
    """Return the archive hash from the frozen implementation-only bundle rules."""
    from shape_harness.storage import bundle_hash

    return bundle_hash(source_dir, implementation_only=True)
