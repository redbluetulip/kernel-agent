"""One sequential search trajectory; independent trajectories may run in parallel.

The agent chooses its optimization direction. Only the parent program is selected
by this controller. Every admitted program was evaluated on the complete workload.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import threading
import time
import traceback

from .config import plan
from .feedback import public_profile_csv
from .release_evaluator import evaluation_diagnostics
from .selection import active_pool, select_parent
from .storage import RunLock, atomic_json, bundle_hash, canonical_hash, read_json, snapshot, verified_copy


class BudgetExceeded(RuntimeError):
    pass


def usage_counts(result: dict) -> dict:
    if result.get("usage_known", True) is not True or result.get("usage_complete", True) is not True:
        raise RuntimeError("Agent usage is incomplete; explicit evidence recovery required")
    values = result.get("usage")
    if not isinstance(values, dict):
        raise RuntimeError("Agent did not return authoritative token usage")
    for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
        if type(values.get(key)) is not int or values[key] < 0:
            raise RuntimeError("Invalid agent token usage")
    if values["cached_input_tokens"] > values["input_tokens"]:
        raise RuntimeError("Cached input exceeds total input")
    values = {key: values[key] for key in ("input_tokens", "cached_input_tokens", "output_tokens")}
    values["budget_tokens"] = values["input_tokens"] - values["cached_input_tokens"] + values["output_tokens"]
    return values


class Controller:
    def __init__(self, config: dict, run_dir: Path, backend, evaluator):
        self.config = config
        self.root = Path(run_dir).resolve()
        self.backend = backend
        self.evaluator = evaluator
        self.time_only = config["limits"].get("mode") == "time_only"
        self.implementation_only = config["search"].get("implementation_only_bundle", False)
        self.mutex = threading.RLock()
        self.state = None
        self.start = None
        self.base_active = 0.0
        self.base_queue = 0.0
        self.evaluator_start_queue = 0.0

    @property
    def shapes(self):
        return self.config["task"]["shape_ids"]

    @property
    def weights(self):
        return self.config["task"]["weights"]

    def _score(self, candidate):
        reference = self.config["task"]["reference_us"]
        return sum(self.weights[s] * (math.log(reference[s]) - math.log(candidate["latencies_us"][s])) for s in self.shapes)

    def _best(self):
        candidates = self.state["candidates"]
        if not candidates:
            raise RuntimeError("No fully correct measured candidate is available")
        return min(candidates, key=lambda c: (-self._score(c), c["created_index"], c["id"]))

    def _refresh_clock(self):
        if self.start is None:
            return
        elapsed = time.monotonic() - self.start
        queued = max(0.0, self.evaluator.queue_seconds() - self.evaluator_start_queue)
        self.state["queue_seconds"] = self.base_queue + queued
        self.state["active_seconds"] = self.base_active + max(0.0, elapsed - queued)
        self.state["wall_seconds"] = max(0.0, time.time() - self.state["created_unix"])
        if self.time_only and not self.state.get("stop_reason"):
            self.state["search_active_seconds"] = self.state["active_seconds"]
            self.state["search_queue_seconds"] = self.state["queue_seconds"]

    def _save(self):
        with self.mutex:
            self._refresh_clock()
            self.state["updated_unix"] = time.time()
            atomic_json(self.root / "state.json", self.state)

    def _event(self, event: dict):
        with self.mutex:
            with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"at": time.time(), **event}, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()

    def _prepare(self, resume):
        state_path = self.root / "state.json"
        fingerprint = canonical_hash(self.config)
        if state_path.exists():
            self.state = read_json(state_path)
            if self.state["config_sha256"] != fingerprint:
                raise RuntimeError("Configuration or initial sources changed; use a separate run directory")
            if self.state["status"] == "no_valid_candidate":
                final = read_json(self.root / "final.json")
                if (self.state["candidates"] or self.state["selected_id"] is not None or
                    final.get("status") != "no_valid_candidate" or final.get("selected_id") is not None or
                    final.get("used") != self.state["used"] or final.get("stop_reason") != self.state["stop_reason"]):
                    raise RuntimeError("No-valid-candidate run evidence is inconsistent")
                return False
            if self.state["status"] == "complete":
                final = read_json(self.root / "final.json")
                selection = read_json(self.root / "selection.json")["candidate"]
                if (final.get("all_final_repetitions_pass") is not True or
                    final.get("selected_id") != self.state["selected_id"] or
                    selection["id"] != self.state["selected_id"] or
                    bundle_hash(self.root / "selected/source") != final["source_sha256"] or
                    selection["source_sha256"] != final["source_sha256"] or
                    len(self.state["validation"]) != self.config["validation"]["repetitions"]):
                    raise RuntimeError("Completed run evidence is inconsistent")
                return False
            if not resume:
                raise RuntimeError("Partial run retained; pass --resume explicitly")
            recorded = read_json(self.root / "implementation.json")["files_sha256"]
            if recorded != self._implementation_hashes():
                raise RuntimeError("Harness implementation changed since this run started; recovery requires an explicit migration")
            self.base_active = self.state["active_seconds"]
            self.base_queue = self.state["queue_seconds"]
            self.evaluator_start_queue = self.evaluator.queue_seconds()
            self.start = time.monotonic()
            self._recover_pending()
        else:
            if resume:
                raise RuntimeError("Cannot resume a run without state.json")
            leftovers = [p for p in self.root.iterdir() if p.name != "controller.lock"]
            if leftovers:
                raise RuntimeError("New run requires an empty directory")
            self.state = {"version": 1, "config_sha256": fingerprint, "status": "prepared",
                          "created_unix": time.time(), "candidates": [], "evaluations": [],
                          "agent_calls": [], "pending_call": None, "pending_evaluations": [],
                          "postprocess_pending": [],
                          "imported_count": 0, "generated_count": 0, "initial_parent_id": None,
                          "used": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                                   "budget_tokens": 0, "evaluations": 0, "agent_calls": 0},
                          "active_seconds": 0.0, "queue_seconds": 0.0, "wall_seconds": 0.0,
                          "validation": [], "selected_id": None}
            if self.time_only:
                self.state.update(search_active_seconds=0.0, search_queue_seconds=0.0)
            if "profile" in self.config["evaluator"]:
                self.state["profiles"] = []
                self.state["used"]["profile_calls"] = 0
            if self.config["evaluator"].get("quick_check"):
                self.state["checks"] = []
                self.state["used"]["quick_check_calls"] = 0
            atomic_json(self.root / "config.json", self.config)
            atomic_json(self.root / "implementation.json", {
                "version": "0.1.0", "files_sha256": self._implementation_hashes()})
            self._save()
        self.base_active = self.state["active_seconds"]
        self.base_queue = self.state["queue_seconds"]
        self.evaluator_start_queue = self.evaluator.queue_seconds()
        self.start = time.monotonic()
        self.state["status"] = "running"
        self.state.pop("error", None)
        self._save()
        return True

    def _implementation_hashes(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py")) if not p.name.startswith("test_")}

    def _recover_pending(self):
        # No unknown-cost model request is silently restarted. Completed output can
        # be reconciled; an interrupted live conversation needs evidence recovery.
        for entry in list(self.state["pending_evaluations"]):
            record = self.root / entry["record"]
            outcome = record / "outcome.json"
            if outcome.exists():
                result = read_json(outcome)
                if self.time_only and entry["phase"] == "search" and "search_active_seconds" in result:
                    self._restore_search_clock(result["search_active_seconds"], 0)
                self._finish_evaluation(entry, result)
            else:
                self._finish_evaluation(entry, {"status": "interrupted_unknown_result", "all_pass": False,
                                               "latencies_us": {}, "error": "No durable outcome; charged attempt is not retried"})
        for entry in self.state.get("profiles", []):
            if entry["status"] != "running":
                continue
            outcome = self.root / entry["record"] / "outcome.json"
            result = read_json(outcome) if outcome.exists() else {
                "status": "interrupted_unknown_result", "profile_status": "collection_failed",
                "error": "No durable profile outcome; request is not retried"}
            if "search_active_seconds" in result:
                self._restore_search_clock(result["search_active_seconds"], 0)
            self._finish_profile(entry, result)
        for entry in self.state.get("checks", []):
            if entry["status"] != "running":
                continue
            outcome = self.root / entry["record"] / "outcome.json"
            result = read_json(outcome) if outcome.exists() else {
                "status": "interrupted_unknown_result", "all_pass": False,
                "error": "No durable check outcome; request is not retried"}
            if "search_active_seconds" in result:
                self._restore_search_clock(result["search_active_seconds"], 0)
            self._finish_check(entry, result)
        pending = self.state["pending_call"]
        if pending:
            result_path = self.root / pending["record"] / "agent-result.json"
            if not result_path.exists():
                backend_result = self.root / pending["record"] / "trace" / "backend-result.json"
                if not backend_result.exists():
                    raise RuntimeError("Interrupted agent has no final usage record; recover its trace before resuming")
                durable_result = read_json(backend_result)
                usage_counts(durable_result)
                atomic_json(result_path, durable_result)
            result = read_json(result_path)
            if self.time_only:
                # A crash can occur while a long-running turn has no IPC activity.
                # Reconcile the last durable timing evidence before spending more time.
                if "controller_active_seconds_at_return" in result:
                    active = result["controller_active_seconds_at_return"]
                    queued = result["controller_queue_seconds_at_return"]
                else:
                    active = pending["started_active_seconds"] + result["active_seconds"]
                    queued = pending["started_queue_seconds"] + result["queue_seconds"]
                self._restore_search_clock(active, queued)
            self._settle_agent(pending, result)
        for pending in list(self.state["postprocess_pending"]):
            self._postprocess(pending)
        self._event({"type": "explicit_resume", "prior_status": self.state["status"]})

    def _restore_search_clock(self, active, queued):
        if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (active, queued)):
            raise RuntimeError("Invalid search timing evidence on recovery")
        self.base_active = max(self.base_active, active)
        self.base_queue = max(self.base_queue, queued)
        self._refresh_clock()

    def _search_evaluation_available(self):
        if self.time_only:
            return True
        reserve = self.config["validation"]["repetitions"]
        return self.state["used"]["evaluations"] < self.config["limits"]["max_evaluations"] - reserve

    def _clock_limit(self, phase="search"):
        self._refresh_clock()
        limits = self.config["limits"]
        if self.time_only and phase == "final":
            return None  # Independent measurement begins after search and source selection.
        if not self.time_only and self.state["wall_seconds"] >= limits["max_wall_seconds"]:
            return "wall_time_cap"
        if self.state["active_seconds"] >= limits["max_active_seconds"]:
            return "active_time_cap"
        return None

    def _evaluation(self, source: Path, *, parent_id, family_id, phase="search", episode_id=None, import_index=None):
        with self.mutex:
            if phase == "search" and not self._search_evaluation_available():
                raise BudgetExceeded("Search evaluation budget exhausted; final validation is reserved")
            if not self.time_only and self.state["used"]["evaluations"] >= self.config["limits"]["max_evaluations"]:
                raise BudgetExceeded("Evaluation budget exhausted")
            if self._clock_limit(phase):
                raise BudgetExceeded("Time budget exhausted")
            if episode_id and not self.time_only:
                calls = sum(e.get("episode_id") == episode_id for e in self.state["evaluations"] + self.state["pending_evaluations"])
                if calls >= self.config["limits"]["per_call_evaluations"]:
                    raise BudgetExceeded("This agent call's evaluation budget is exhausted")
            number = self.state["used"]["evaluations"] + 1
            record = self.root / "evaluations" / f"e{number:06d}"
            record.mkdir(parents=True, exist_ok=False)
            entry = {"id": f"e{number:06d}", "record": str(record.relative_to(self.root)),
                     "parent_id": parent_id, "family_id": family_id, "phase": phase, "episode_id": episode_id,
                     "import_index": import_index}
            self.state["used"]["evaluations"] += 1
            self.state["pending_evaluations"].append(entry)
            self._save()  # Reserve before even validating/snapshotting the submission.
        result = self._measure(source, record, lambda src: self.evaluator.evaluate(src, record, phase=phase), phase)
        return self._finish_evaluation(entry, result)

    def _measure(self, source, record, operation, phase):
        completed_at = None
        try:
            manifest = snapshot(source, record / "source", implementation_only=self.implementation_only)
            atomic_json(record / "source-manifest.json", manifest)
            finished = threading.Event()
            budget_stop = []
            def supervise():
                while not finished.wait(0.025):
                    with self.mutex:
                        reason = self._clock_limit(phase)
                    if reason:
                        budget_stop.append(reason)
                        self.evaluator.cancel()
                        return
            watchdog = threading.Thread(target=supervise, name="evaluation-budget-watchdog", daemon=False)
            watchdog.start()
            try:
                if self.time_only and phase == "search" and self._clock_limit():
                    # Large bundles can exhaust the remaining time during snapshotting.
                    result = {"status": "timeout", "all_pass": False, "latencies_us": {}, "error": "active_time_cap"}
                else:
                    result = operation(record / "source")
                if self.time_only and phase == "search":
                    with self.mutex:
                        self._refresh_clock()
                        completed_at = self.state["search_active_seconds"]
            finally:
                finished.set()
                watchdog.join()
                self.evaluator.reset_cancelled()
            if budget_stop and (completed_at is None or completed_at > self.config["limits"]["max_active_seconds"]):
                result.update(status="timeout", all_pass=False, latencies_us={}, error=budget_stop[0])
            if completed_at is not None and completed_at > self.config["limits"]["max_active_seconds"]:
                result.update(status="timeout", all_pass=False, latencies_us={}, error="active_time_cap")
            if bundle_hash(record / "source") != manifest["sha256"]:
                raise RuntimeError("Evaluation changed its source bundle")
            result["source_sha256"] = manifest["sha256"]
            json.dumps(result, allow_nan=False)
        except Exception as exc:
            result = {"status": "error", "all_pass": False, "latencies_us": {},
                      "error": f"{type(exc).__name__}: {exc}", "queue_seconds": 0.0, "gpu_seconds": 0.0}
        if self.time_only and phase == "search":
            with self.mutex:
                self._refresh_clock()
                result["search_active_seconds"] = self.state["search_active_seconds"] if completed_at is None else completed_at
        atomic_json(record / "outcome.json", result)
        return result

    def _check(self, source, episode_id, shape, workload):
        members = self.config["task"]["workloads"].get(shape)
        if not members or (workload is not None and workload not in members):
            return {"status": "error", "all_pass": False,
                    "error": "Check requires an assigned shape and an optional workload within that shape"}
        with self.mutex:
            if self._clock_limit():
                return {"status": "timeout", "all_pass": False, "error": "active_time_cap"}
            number = self.state["used"]["quick_check_calls"] + 1
            ident = f"k{number:06d}"
            record = self.root / "checks" / ident
            record.mkdir(parents=True, exist_ok=False)
            seed = self.config["evaluator"]["search_seeds"][0]
            entry = {"check_id": ident, "episode_id": episode_id, "shape": shape, "workload": workload,
                     "seed": seed, "record": str(record.relative_to(self.root)), "status": "running"}
            self.state["checks"].append(entry)
            self.state["used"]["quick_check_calls"] = number
            self._save()
        result = self._measure(source, record, lambda src: self.evaluator.check(src, record, shape, workload), "search")
        self._finish_check(entry, result)
        public = {key: entry[key] for key in ("check_id", "shape", "workload", "seed", "status", "all_pass", "error")}
        public["diagnostics"] = evaluation_diagnostics(
            result, (shape,), (seed,), list(self.config["task"].get("outputs", {})))
        return public

    def _finish_check(self, entry, result):
        with self.mutex:
            entry.update(status=result["status"], all_pass=result.get("all_pass") is True, error=result.get("error"),
                         source_sha256=result.get("source_sha256"), queue_seconds=result.get("queue_seconds", 0),
                         gpu_seconds=result.get("gpu_seconds", 0),
                         search_active_seconds=result.get("search_active_seconds", self.state["search_active_seconds"]))
            self._save()
            self._event({"type": "quick_check", **entry})

    def _profile(self, source, episode_id, shape):
        if shape not in self.shapes:
            return {"status": "error", "profile_status": "collection_failed", "all_pass": False,
                    "error": "Profile requires one assigned shape"}, None
        with self.mutex:
            if self._clock_limit():
                return {"status": "timeout", "profile_status": "collection_failed", "all_pass": False,
                        "error": "active_time_cap"}, None
            number = self.state["used"]["profile_calls"] + 1
            profile_id = f"p{number:06d}"
            record = self.root / "profiles" / profile_id
            record.mkdir(parents=True, exist_ok=False)
            entry = {"profile_id": profile_id, "episode_id": episode_id, "shape": shape,
                     "record": str(record.relative_to(self.root)), "status": "running"}
            self.state["profiles"].append(entry)
            self.state["used"]["profile_calls"] = number
            self._save()
        result = self._measure(source, record, lambda src: self.evaluator.profile(src, record, shape), "search")
        profile_csv = None
        csv_status = "not_generated"
        artifact_error = None
        if result["status"] != "timeout" and result.get("profile_status") == "collected":
            try:
                profile_csv = public_profile_csv(record / "profile.csv")
                csv_status = "generated"
            except (OSError, ValueError) as exc:
                csv_status = "generation_failed"
                artifact_error = str(exc)
        public = self._finish_profile(entry, result, csv_status=csv_status, artifact_error=artifact_error)
        public["diagnostics"] = self._diagnostics(result, (shape,))
        return public, profile_csv

    def _finish_profile(self, entry, result, *, csv_status="not_generated", artifact_error=None):
        with self.mutex:
            status = result["status"]
            public = {"profile_id": entry["profile_id"], "shape": entry["shape"], "status": status,
                      "launch_cap": self.config["evaluator"]["profile"]["launch_cap"],
                      "profile_status": result.get("profile_status", "collection_failed") if status != "timeout"
                      else "collection_failed",
                      "profile_csv_status": csv_status, "all_pass": result.get("all_pass") is True,
                      "error": result.get("error")}
            if artifact_error is not None:
                public["artifact_error"] = artifact_error
            entry.update(public, source_sha256=result.get("source_sha256"),
                         queue_seconds=result.get("queue_seconds", 0), gpu_seconds=result.get("gpu_seconds", 0),
                         search_active_seconds=result.get("search_active_seconds", self.state["search_active_seconds"]))
            self._save()
            self._event({"type": "profile", **entry})
            return public

    def _diagnostics(self, result, shapes):
        return evaluation_diagnostics(result, shapes, self.config["evaluator"]["search_seeds"],
                                      list(self.config["task"].get("outputs", {})))

    def _recommend(self, episode_id, candidate_id):
        with self.mutex:
            if self._clock_limit():
                return {"status": "error", "error": "active_time_cap"}
            candidate = next((c for c in self.state["candidates"] if c["id"] == candidate_id), None)
            if candidate is None:
                return {"status": "error", "error": "Recommendation requires a fully evaluated candidate ID from this run"}
            entry = {"candidate_id": candidate_id, "evaluation_id": candidate["evaluation_id"],
                     "log_score": self._score(candidate), "search_active_seconds": self.state["search_active_seconds"],
                     "episode_id": episode_id}
            self.state["agent_recommendation"] = entry
            self._save()
            self._event({"type": "agent_recommendation", **entry})
            return {"status": "ok", **entry}

    def _finish_evaluation(self, entry, result):
        with self.mutex:
            # Revalidate the normalized contract. Bad adapters cannot admit partial results.
            valid = result.get("status") == "ok" and result.get("all_pass") is True
            latency = result.get("latencies_us", {})
            if not isinstance(latency, dict):
                latency = {}
            valid = valid and set(latency) == set(self.shapes) and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in latency.values())
            public = {"evaluation_id": entry["id"], "status": result.get("status", "error"),
                      "all_pass": bool(valid), "latencies_us": latency if valid else {},
                      "error": result.get("error"), "phase": entry["phase"]}
            if result.get("all_pass") and not valid:
                public.update(status="error", error="Evaluator returned an incomplete or invalid performance vector")
            if self.time_only and entry["phase"] == "search":
                self._refresh_clock()
                elapsed = result.get("search_active_seconds")
                if elapsed is None and not valid:
                    elapsed = self.state["search_active_seconds"]  # Interrupted or incomplete result.
                if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                    raise RuntimeError("Time-budgeted search evidence lacks a valid completion timestamp")
                public["search_active_seconds"] = elapsed
                if valid and elapsed > self.config["limits"]["max_active_seconds"]:
                    valid = False
                    public.update(status="timeout", all_pass=False, latencies_us={}, error="active_time_cap")
            if valid and entry["phase"] == "search":
                digest = result["source_sha256"]
                existing = next((c for c in self.state["candidates"] if c["source_sha256"] == digest), None)
                if existing:
                    public["candidate_id"] = existing["id"]
                    public["duplicate_source"] = True
                else:
                    source = self.root / entry["record"] / "source"
                    destination = self.root / "archive" / digest
                    if destination.exists():
                        if bundle_hash(destination) != digest:
                            raise RuntimeError("Corrupted archive encountered during recovery")
                    else:
                        verified_copy(source, destination, digest)
                    candidate = {"id": "c-" + digest, "source_sha256": digest,
                                 "source_dir": str(destination.relative_to(self.root)),
                                 "parent_id": entry["parent_id"], "family_id": entry["family_id"],
                                 "created_index": len(self.state["candidates"]),
                                 "latencies_us": {s: float(latency[s]) for s in self.shapes},
                                 "evaluation_id": entry["id"]}
                    candidate["log_score"] = self._score(candidate)
                    self.state["candidates"].append(candidate)
                    public["candidate_id"] = candidate["id"]
                    public["duplicate_source"] = False
                public["log_score"] = self._score(existing or candidate)
            record = {**entry, **public, "queue_seconds": result.get("queue_seconds", 0),
                      "gpu_seconds": result.get("gpu_seconds", 0), "source_sha256": result.get("source_sha256")}
            self.state["evaluations"].append(record)
            if entry in self.state["pending_evaluations"]:
                self.state["pending_evaluations"].remove(entry)
            if entry["phase"] == "final":
                self.state["validation"].append(record)
            if entry.get("import_index") is not None:
                self.state["imported_count"] = max(self.state["imported_count"], entry["import_index"] + 1)
            self._save()
            self._event({"type": "evaluation", **record})
            if (entry["phase"] == "search" and public["status"] != "timeout"
                    and self.config["evaluator"].get("diagnostics")):
                return {**public, "diagnostics": self._diagnostics(result, self.shapes)}
            return public

    def _prompt(self, parent, generated_index):
        task = self.config["task"]
        if parent is None:
            context = "Start from scratch in the empty candidate/ directory and implement candidate.py."
            task_details = "See task.json for the frozen operator interface, shape list, reference latencies and weights."
            table_label = "Per-shape frozen reference measurements (microseconds):"
            table = {s: {"reference_us": task["reference_us"][s], "weight": self.weights[s]} for s in self.shapes}
        else:
            context = "The harness selected a parent program; it does not assign a target shape."
            task_details = "See task.json for the frozen interface, shape list, weights, and parent performance."
            table_label = "Per-shape parent measurements (microseconds):"
            table = {s: {"parent_us": parent["latencies_us"][s], "reference_us": task["reference_us"][s],
                         "weight": self.weights[s]} for s in self.shapes}
        lines = ["Optimize the complete GPU operator described below.", task["description"],
                 "Your editable source bundle is candidate/, with candidate.py as the entry point.",
                 "Preserve the required interface and correctness on EVERY listed shape.",
                 "The objective is the weighted geometric mean of per-shape speedups against the frozen reference.",
                 "You decide the optimization direction, grouping, and any internal shape dispatch.",
                 context,
                 "Use the provided evaluate.py tool for complete-workload evaluation: python evaluate.py",
                 "Do not modify the evaluator client or IPC files, or run GPU workloads outside that tool.",
                 "Do not read other runs or reference implementation sources. Keep all implementation dependencies in candidate/.",
                 task_details,
                 "Use the feedback to debug and improve. Leave your final complete implementation in candidate/."]
        table_start = len(lines)
        lines.extend([table_label, json.dumps(table, indent=2)])
        if self.config["agent"].get("documentation"):
            lines.append("Read toolchain.md for offline API references, tools, and the measurement protocol.")
        if self.implementation_only:
            lines.append('Keep notes, logs, and saved results outside candidate/. List required .json, .toml, or .txt '
                         'files in candidate/bundle.json as {"runtime_files": ["relative/path.json"]}.')
        if "profile" in self.config["evaluator"]:
            lines.append("Optional NCU diagnostics for one assigned shape: python evaluate.py profile --shape SHAPE_ID. "
                         "Wait for each GPU request before submitting another. Use complete-workload evaluate.py results for scoring.")
        if self.config["evaluator"].get("quick_check"):
            lines.append("Quick correctness: python evaluate.py check --shape SHAPE_ID [--workload UUID]. "
                         "Seed 0 only. Submit with full evaluate to score.")
        if self.config["agent"].get("allow_subagents"):
            lines.append("Subagents may work in this workspace. Coordinate edits and submit GPU requests sequentially.")
        if generated_index is not None:
            lines += ["This call explores an alternative initial implementation from the common seed.",
                      "Choose your own computational approach; a different implementation must still cover the full workload."]
            instructions = self.config["initialization"]["instructions"]
            if generated_index < len(instructions):
                lines += ["Configured initialization instruction:", instructions[generated_index]]
        prompt = "\n\n".join(lines)
        native_goal = self.config["agent"].get("native_goal")
        # The app-server counts the prompt and native objective together. The table is in task.json.
        if native_goal and len(prompt.strip()) + 2 + len(native_goal.strip()) > 4000:
            del lines[table_start:table_start + 2]
            prompt = "\n\n".join(lines)
        return prompt

    def _settle_agent(self, pending, result):
        with self.mutex:
            counts = usage_counts(result)
            for key, number in counts.items():
                self.state["used"][key] += number
            entry = {**pending, "status": result["status"], "usage": counts,
                     "thread_id": result.get("thread_id"), "elapsed_seconds": result.get("elapsed_seconds")}
            if "usage_scope" in result:
                entry["usage_scope"] = result["usage_scope"]
            if self.config["agent"].get("native_goal"):
                entry["stop_reason"] = result.get("stop_reason")
            if not self.time_only:
                entry["token_reservation_exceeded"] = counts["budget_tokens"] > pending["reserved_tokens"]
            self.state["agent_calls"].append(entry)
            self.state["pending_call"] = None
            self.state["postprocess_pending"].append(pending)
            self.state["used"]["agent_calls"] += 1
            if pending["generated_index"] is not None:
                self.state["generated_count"] += 1
            self._save()
            self._event({"type": "agent_call_settled", **entry})

    def _episode_decision(self, candidates, active, generated_index, draw_seed):
        search = self.config["search"]
        if not candidates and self.config["initialization"].get("from_scratch"):
            return {"parent_id": None, "policy": "from_scratch", "probabilities": {}}
        if generated_index is None:
            return select_parent(active, self.shapes, self.weights, policy=search["policy"],
                                 temperature=search["temperature"], epsilon=search["epsilon"], rng=random.Random(draw_seed))
        seed = self.state["initial_parent_id"]
        return {"parent_id": seed, "policy": "initialization_common_seed", "probabilities": {seed: 1.0}}

    def _prepare_episode_workspace(self, workspace):
        """Allow a study controller to restore its recorded workspace before the bridge starts."""

    def _run_episode(self, generated_index=None):
        from .bridge import EvaluationBridge
        with self.mutex:
            index = self.state["used"]["agent_calls"]
            ident = f"a{index + 1:06d}"
            candidates = self.state["candidates"]
            search = self.config["search"]
            pool_ids = active_pool(candidates, self.shapes, self.weights, search["capacity"])
            active = [c for c in candidates if c["id"] in pool_ids]
            # Deriving the draw seed from an immutable call index makes safe resume
            # reproducible without serializing interpreter-specific RNG internals.
            draw_seed = search["seed"] + index
            decision = self._episode_decision(candidates, active, generated_index, draw_seed)
            decision.update(call_id=ident, draw_seed=draw_seed, active_pool=pool_ids)
            parent_id = decision["parent_id"]
            parent = next(c for c in candidates if c["id"] == parent_id) if parent_id is not None else None
            record = self.root / "agent_calls" / ident
            record.mkdir(parents=True, exist_ok=False)
            atomic_json(record / "decision.json", decision)
            workspace = self.root / "workspaces" / ident
            workspace.mkdir(parents=True, exist_ok=False)
            task = dict(self.config["task"])
            if parent is None:
                (workspace / "candidate").mkdir()
                family = f"from-scratch-{ident}"
            else:
                verified_copy(self.root / parent["source_dir"], workspace / "candidate", parent["source_sha256"])
                task["parent_performance_us"] = parent["latencies_us"]
                family = parent["family_id"] if generated_index is None else f"generated-seed-{generated_index}"
            atomic_json(workspace / "task.json", task)
            agent_config = self.config["agent"]
            if agent_config.get("documentation"):
                data = Path(agent_config["documentation"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != agent_config["documentation_sha256"]:
                    raise RuntimeError("Agent documentation changed after configuration freeze")
                (workspace / "toolchain.md").write_bytes(data)
            self._prepare_episode_workspace(workspace)
            prompt = self._prompt(parent, generated_index)
            (record / "prompt.txt").write_text(prompt, encoding="utf-8")
            limits = self.config["limits"]
            pending = {"id": ident, "record": str(record.relative_to(self.root)), "parent_id": parent_id,
                       "family_id": family, "generated_index": generated_index}
            if not self.time_only:
                remaining_tokens = limits["max_tokens"] - self.state["used"]["budget_tokens"]
                pending["reserved_tokens"] = min(limits["per_call_tokens"], remaining_tokens)
            # No model call has started yet; if setup used the remaining time,
            # mark this as a pre-start stop rather than unknown model usage.
            if self._clock_limit():
                self._event({"type": "agent_not_started", "call_id": ident, "reason": self._clock_limit()})
                return
            if self.time_only:
                pending.update(started_active_seconds=self.state["active_seconds"],
                               started_queue_seconds=self.state["queue_seconds"])
            self.state["pending_call"] = pending
            self._save()
            baseline_queue = self.evaluator.queue_seconds()
            request = {"workspace": str(workspace), "prompt": prompt, "model": self.config["agent"].get("model", "synthetic"),
                       "effort": self.config["agent"].get("effort", "none"),
                       "trace_dir": str(record / "trace"),
                       "queue_seconds": lambda: max(0.0, self.evaluator.queue_seconds() - baseline_queue)}
            if self.time_only:
                request.update(budget_mode="time_only", continue_same_thread=search["workflow"] == "single_session"
                               and not agent_config.get("native_goal"))
                if agent_config.get("native_goal"):
                    request["native_goal"] = agent_config["native_goal"]
                    request["reactivate_goal_until_budget"] = agent_config.get("reactivate_goal_until_budget", False)
            else:
                request.update(max_tokens=pending["reserved_tokens"],
                               max_seconds=min(limits["per_call_seconds"], limits["max_active_seconds"] - self.state["active_seconds"]),
                               max_wall_seconds=max(0.01, limits["max_wall_seconds"] - self.state["wall_seconds"]))
            for key in ("restrict_read_access", "readable_roots", "additional_writable_roots", "allow_subagents"):
                if key in self.config["agent"]:
                    request[key] = self.config["agent"][key]
        source = workspace / "candidate"
        callback = lambda: self._evaluation(source, parent_id=parent_id, family_id=family, episode_id=ident)
        check = None
        if self.config["evaluator"].get("quick_check"):
            check = lambda shape, workload: self._check(source, ident, shape, workload)
        profile = (lambda shape: self._profile(source, ident, shape)) if "profile" in self.config["evaluator"] else None
        recommend = (lambda candidate: self._recommend(ident, candidate)) if agent_config.get("native_goal") else None
        bridge = EvaluationBridge(workspace, callback, time_only=self.time_only, profile=profile,
                                  recommend=recommend, check=check)
        bridge.start()
        result = None
        try:
            if self.time_only:
                # Workspace preparation, IPC setup, and all previous calls consume
                # the same search clock. Pass only what is left at dispatch time.
                if self._clock_limit():
                    self.state["pending_call"] = None
                    self._save()
                    self._event({"type": "agent_not_started", "call_id": ident, "reason": "active_time_cap"})
                    return
                request["max_seconds"] = limits["max_active_seconds"] - self.state["search_active_seconds"]
            result = self.backend.generate(request)
            if self.time_only:
                with self.mutex:
                    self._refresh_clock()
                    result.update(controller_active_seconds_at_return=self.state["active_seconds"],
                                  controller_queue_seconds_at_return=self.state["queue_seconds"])
            atomic_json(record / "agent-result.json", result)
        finally:
            # generate() owns its model/tool process cleanup; no background writer
            # should still be running when the bridge is drained and files frozen.
            try:
                bridge.close(timeout=None if self.time_only and result and result["status"] == "completed" else 0.1)
            except TimeoutError:
                self.evaluator.cancel()
                bridge.close(timeout=35.0)
            finally:
                self.evaluator.reset_cancelled()
        self._settle_agent(pending, result)
        self._postprocess(pending)
        if result["status"] == "error":
            raise RuntimeError("Agent call failed: " + str(result.get("error")))

    def _postprocess(self, pending):
        """Archive a completed call and apply its configured submission policy."""
        ident = pending["id"]
        record = self.root / pending["record"]
        workspace = self.root / "workspaces" / ident
        parent_id, family = pending["parent_id"], pending["family_id"]
        # Preserve final source even if there is no remaining measurement budget.
        try:
            final_source = record / "agent_submission"
            if final_source.exists():
                manifest_path = record / "submission-manifest.json"
                if not manifest_path.exists():
                    raise RuntimeError("Interrupted source snapshot has no manifest; inspect the retained submission")
                manifest = read_json(manifest_path)
                if bundle_hash(final_source) != manifest["sha256"]:
                    raise RuntimeError("Final submission changed after snapshot")
            else:
                manifest = snapshot(workspace / "candidate", final_source, implementation_only=self.implementation_only)
                atomic_json(record / "submission-manifest.json", manifest)
            evaluated = any(e.get("episode_id") == ident and e.get("source_sha256") == manifest["sha256"] for e in self.state["evaluations"])
            completed_goal = self.state["agent_calls"][-1].get("stop_reason") == "goal_complete"
            if (self.config["search"].get("auto_evaluate_submission", True) and not evaluated and not completed_goal
                    and self._search_evaluation_available() and not self._clock_limit()):
                try:
                    self._evaluation(final_source, parent_id=parent_id, family_id=family, episode_id=ident)
                except BudgetExceeded:
                    reason = "active_time_cap" if self.time_only else "evaluation_cap"
                    self._event({"type": "submission_unmeasured", "call_id": ident, "reason": reason})
        except (ValueError, OSError) as exc:
            self._event({"type": "invalid_final_submission", "call_id": ident, "error": str(exc)})
        with self.mutex:
            self.state["postprocess_pending"].remove(pending)
            self._save()

    def _stop_reason(self):
        clock = self._clock_limit()
        if clock:
            return clock
        if self.time_only:
            if self.config["search"]["workflow"] == "single_session" and self.state["used"]["agent_calls"]:
                last = self.state["agent_calls"][-1]
                if (self.config["agent"].get("native_goal") and last["status"] == "completed"
                        and last.get("stop_reason") == "goal_complete"):
                    return "goal_complete"
                raise RuntimeError("Continuous single-session backend ended before the active-time deadline")
            return None
        limits = self.config["limits"]
        if self.state["used"]["budget_tokens"] >= limits["max_tokens"]:
            return "token_cap"
        if self.state["used"]["agent_calls"] >= limits["max_agent_calls"]:
            return "agent_call_cap"
        if not self._search_evaluation_available():
            return "search_evaluation_cap"
        return None

    def _freeze_selection(self):
        # Selection uses search data only and is frozen before independent testing.
        if self.state["selected_id"] is None:
            selected = self._best()
            self.state["selected_id"] = selected["id"]
            atomic_json(self.root / "selection.json", {"candidate": selected,
                        "rule": "highest frozen-reference weighted log speedup among full-workload search measurements",
                        "selected_before_final_validation": True})
            self._save()
        selected = next(c for c in self.state["candidates"] if c["id"] == self.state["selected_id"])
        exported = self.root / "selected" / "source"
        if not exported.exists():
            verified_copy(self.root / selected["source_dir"], exported, selected["source_sha256"])
        elif bundle_hash(exported) != selected["source_sha256"]:
            raise RuntimeError("Selected export changed")
        return selected, exported

    def _finalize(self):
        selected, exported = self._freeze_selection()
        self.state["status"] = "validating"
        self._save()
        while len(self.state["validation"]) < self.config["validation"]["repetitions"]:
            try:
                self._evaluation(exported, parent_id=selected["id"], family_id=selected["family_id"], phase="final")
            except BudgetExceeded as exc:
                self.state["status"] = "validation_incomplete"
                self.state["error"] = str(exc)
                self._save()
                return
        passed = all(e["all_pass"] for e in self.state["validation"])
        # Every scheduled repeat is retained, including failures. No re-selection
        # or best-repeat cherry-picking using final evidence.
        scores = [self._score(e) for e in self.state["validation"] if e["all_pass"]]
        summary = {"selected_id": selected["id"], "source_sha256": selected["source_sha256"],
                   "all_final_repetitions_pass": passed, "final_log_scores": scores,
                   "final_geomean_speedup": math.exp(sum(scores) / len(scores)) if passed else None,
                   "synthetic": self.config["agent"]["backend"] == "synthetic",
                   "used": self.state["used"], "stop_reason": self.state.get("stop_reason")}
        atomic_json(self.root / "final.json", summary)
        self.state["status"] = "complete" if passed else "validation_failed"
        self._save()

    def run(self, *, resume=False, phase="all") -> dict:
        if phase not in {"all", "search", "finalize"}:
            raise ValueError("Unknown run phase")
        self.root.mkdir(parents=True, exist_ok=True)
        with RunLock(self.root / "controller.lock"):
            if not self._prepare(resume):
                return {"status": self.state["status"], "completed_skipped": True, "run_dir": str(self.root)}
            try:
                if phase == "finalize" and self.state["selected_id"] is None:
                    raise RuntimeError("Search must finish and freeze a selection before finalization")
                if self.state["selected_id"] is None:
                    seeds = self.config["initial_candidates"]
                    while self.state["imported_count"] < len(seeds):
                        i = self.state["imported_count"]
                        seed = seeds[i]
                        if bundle_hash(Path(seed["source_dir"]), implementation_only=self.implementation_only) != seed["source_sha256"]:
                            raise RuntimeError("Initial source changed after configuration freeze")
                        self._evaluation(Path(seed["source_dir"]), parent_id=None, family_id=seed["family_id"], import_index=i)
                    if seeds and self.state["initial_parent_id"] is None:
                        self.state["initial_parent_id"] = self._best()["id"]
                        self._save()
                    while not self._stop_reason():
                        index = self.state["generated_count"]
                        generated = index if index < self.config["initialization"]["generated_candidates"] else None
                        self._run_episode(generated)
                    self.state["stop_reason"] = self._stop_reason()
                if not self.state["candidates"] and self.config["initialization"].get("from_scratch"):
                    self.state["status"] = "no_valid_candidate"
                    atomic_json(self.root / "final.json", {
                        "status": self.state["status"], "selected_id": None, "source_sha256": None,
                        "all_final_repetitions_pass": False, "final_log_scores": [], "final_geomean_speedup": None,
                        "synthetic": self.config["agent"]["backend"] == "synthetic",
                        "used": self.state["used"], "stop_reason": self.state["stop_reason"]})
                    self._save()
                elif phase == "search":
                    self._freeze_selection()
                    self.state["status"] = "awaiting_validation"
                    self._save()
                else:
                    self._finalize()
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    self.state["status"] = "interrupted"
                else:
                    self.state["status"] = "needs_recovery" if self.state["pending_call"] else "failed"
                self.state["error"] = f"{type(exc).__name__}: {exc}"
                self._save()
                (self.root / "controller-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                raise
            return {"status": self.state["status"], "run_dir": str(self.root), "used": self.state["used"],
                    "candidates": len(self.state["candidates"]), "selected_id": self.state["selected_id"]}
