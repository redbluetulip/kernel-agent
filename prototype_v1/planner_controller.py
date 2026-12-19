"""Plan and dispatch rounds through the prototype's Standalone execution."""

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from threading import Event
import time
import uuid

from archive_store import Archive, utc_now
from experiment_skills import materialize_skills
from model_slots import model_slot
from planner import MAX_MODEL_SESSIONS, archive_output, frozen_text, role_instructions, validate_output
from search_clock import SearchWave, active_seconds
from standalone import Execution, backend_budget, validate
from shape_harness.codex_backend import CodexBackend
from shape_harness.controller import usage_counts
from shape_harness.storage import RunLock, atomic_json, canonical_hash, read_json
from worker_prompt import template_versions, worker_templates
from extension import ExtensionRuntime, ROLES as EXTENSION_ROLES, validate_role


class PlannerRun:
    def __init__(self, config, root, *, initial=None, refs=(), instruction=None, templates=None):
        self.config = config
        self.settings = config["planner"]
        self.root = Path(root).resolve()
        self.options = {"initial": initial, "references": list(refs), "instruction": instruction}
        self.fingerprint = canonical_hash({"config": config, "options": self.options})
        self.templates = templates or worker_templates(config)
        self.worker_prompt_versions = template_versions(self.templates)
        self.state_path = self.root / "execution.json"
        self.state = None
        self.extension = ExtensionRuntime(self)
        self.time_only = config["budget"].get("mode") == "time_only"

    def save(self):
        atomic_json(self.state_path, self.state)

    def prepare(self, resume):
        validate(self.config)
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            if self.state["fingerprint"] != self.fingerprint:
                raise ValueError("Planner configuration, prompts or initial arguments changed")
            if self.state.get("worker_prompt_versions", self.worker_prompt_versions) != self.worker_prompt_versions:
                raise ValueError("Worker prompt templates changed since the run was frozen")
            if self.state.get("ended_at"):
                return False
            if not resume:
                raise ValueError("Partial Planner run retained. Use --resume explicitly")
            self.archive = Archive(self.root)
            self.extension.prepare()
            self.state.setdefault("worker_prompt_versions", self.worker_prompt_versions)
            legacy = self.state.pop("pending_worker", None)
            self.state.setdefault("pending_workers", [legacy] if legacy else [])
            self.settle_planning()
            self.settle_workers(recover=True)
            return True
        if resume:
            raise ValueError("There is no Planner run to resume")
        if any(path.name != "controller.lock" for path in self.root.iterdir()):
            raise ValueError("Planner requires a new run directory")
        self.archive = Archive(self.root)
        self.state = {
            "execution_id": "p-" + uuid.uuid4().hex, "fingerprint": self.fingerprint,
            "status": "running", "created_at": utc_now(), "started_unix": time.time(),
            "task_id": self.config["task"]["id"], "task_sha256": canonical_hash(self.config["task"]),
            "evidence_kind": self.config["evidence_kind"], "planner_mode": self.settings["mode"],
            "observed_changes": {}, "initial": None, "references": [], "rounds": [], "round": None,
            "pending_planners": [], "pending_workers": [], "calls": [], "workers": [],
            "worker_prompt_versions": self.worker_prompt_versions,
            "used": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                     "budget_tokens": 0, "active_seconds": 0.0, "gpu_queue_seconds": 0.0,
                     "search_gpu_seconds": 0.0, "model_queue_seconds": 0.0},
        }
        atomic_json(self.root / "configuration.json", self.config)
        if self.options["initial"]:
            self.state["initial"] = self.import_source(self.options["initial"])
        self.state["references"] = [self.import_source(ref) for ref in self.options["references"]]
        self.save()
        self.extension.prepare()
        return True

    def import_source(self, spec):
        if "#" in spec:
            run, ident = spec.rsplit("#", 1)
            if self.extension.settings is not None:
                from learning_store import verify_task_source
                verify_task_source(run, evidence_kind=self.config["evidence_kind"],
                                   group=self.extension.settings["task_family"], split=self.extension.settings["split"])
            return self.archive.import_candidate(run, ident)["candidate_id"]
        return self.archive.capture(Path(spec).resolve(strict=True))[0]

    def resources(self):
        total, used = self.config["budget"], self.state["used"]
        remaining = {"active_seconds": max(0.0, total["active_seconds"] - used["active_seconds"]),
                     "wall_seconds": max(0.0, total["wall_seconds"] - (time.time() - self.state["started_unix"]))}
        if not self.time_only:
            remaining["tokens"] = max(0, total["noncached_tokens"] - used["budget_tokens"])
        if "gpu_seconds" in total:
            remaining["gpu_seconds"] = max(0.0, total["gpu_seconds"] - used.get("search_gpu_seconds", 0))
        return remaining

    def charge(self, usage):
        for key, amount in usage.items():
            self.state["used"][key] = self.state["used"].get(key, 0) + amount

    def begin_round(self):
        resources = self.resources()
        proposers = self.settings["proposer_count"] if self.settings["mode"] == "p1" else 0
        workers = self.settings["max_workers"]
        if not self.time_only:
            workers = min(workers, resources["tokens"] - proposers - 1 - self.extension.extra_stages)
        if workers < 1 or not all(resources.values()):
            return False
        number = len(self.state["rounds"]) + 1
        while (self.root / "planning" / f"r{number:06d}").exists():
            number += 1
        ident = f"r{number:06d}"
        view = self.root / "planning" / ident / "view"
        round_archive = Archive(view)
        rows = round_archive.copy_search_from(self.archive, public=True)
        index = {path.name: {"source": path.relative_to(view).as_posix(), "candidate_id": path.name}
                 for path in sorted(round_archive.bundles.iterdir())}
        for row in rows:
            candidate = row.get("candidate_id")
            doc = {"receipt": f"archive/submissions/{row['submission_id']}.json", "candidate_id": candidate,
                   "source": index.get(candidate, {}).get("source"), "status": row["status"]}
            index[row["submission_id"]] = doc
            if row.get("evaluation_id"):
                index[row["evaluation_id"]] = doc
        knowledge = json.loads(frozen_text(self.settings, "knowledge_file") or "{}")
        knowledge = self.extension.knowledge(knowledge)
        initial_context = json.loads(frozen_text(self.settings, "context_file") or "{}")
        history = self.state["workers"]
        atomic_json(view / "index.json", index)
        atomic_json(view / "knowledge.json", knowledge)
        atomic_json(view / "worker-history.json", history)
        if self.time_only:
            call_limits = {"active_seconds": self.settings["time_only"]["planning_seconds"],
                           "worker_seconds": self.settings["time_only"]["worker_seconds"]}
        else:
            stages = proposers + 1 + workers + self.extension.extra_stages
            rounds_left = self.settings["max_rounds"] - len(self.state["rounds"])
            divisor = stages * rounds_left
            call_limits = {"tokens": max(1, resources["tokens"] // divisor),
                           "active_seconds": resources["active_seconds"] / divisor}
        context = {
            "round_id": ident, "snapshot_id": canonical_hash({"index": index, "receipts": rows, "knowledge": knowledge}),
            "task": self.config["task"], "initial_id": self.state["initial"],
            "initial_reference_ids": self.state["references"], "instruction": self.options["instruction"],
            "archive": {"root": str(view), "index": str(view / "index.json"),
                        "knowledge": str(view / "knowledge.json"), "worker_history": str(view / "worker-history.json")},
            "initial_context": initial_context,
        }
        self.state["round"] = {"id": ident, "context": context, "proposers": proposers, "max_workers": workers,
                               "call_limits": call_limits, "initial_resources": resources}
        self.save()
        return True

    def call_dir(self, ident, slot):
        return self.root / "planning" / ident / "calls" / slot

    def prepare_call(self, round_data, slot, role, remaining, **extra):
        limit = round_data["call_limits"]
        record = self.call_dir(round_data["id"], slot)
        # A setup failure may leave a directory before the reservation checkpoint.
        attempt = 1
        while record.exists():
            attempt += 1
            record = self.call_dir(round_data["id"], f"{slot}-attempt-{attempt}")
        workspace = record / "workspace"
        workspace.mkdir(parents=True)
        context = {**round_data["context"], **extra, "role": role,
                   "limits": {"max_workers": round_data["max_workers"], "remaining": remaining,
                              "call_seconds": min(limit["active_seconds"], remaining["active_seconds"],
                                                  remaining["wall_seconds"])}}
        if not self.time_only:
            context["limits"]["call_tokens"] = min(limit["tokens"], remaining["tokens"])
        if role in EXTENSION_ROLES:
            prompt = self.extension.prompt(role, context)
            guide = "Read context.json and its frozen evidence paths. Follow the output schema in the supplied Prompt. Write only result.json in this workspace. No new measurements.\n"
        else:
            prompt = frozen_text(self.settings, role)
            guide = role_instructions(role)
            if role == "proposer" and "allocation_assignment" in extra:
                prompt += "\n\n# Your initial exploration assignment\n" + json.dumps(extra["allocation_assignment"], ensure_ascii=False)
                prompt += "\nRead the current knowledge at context.archive.knowledge. This is a starting perspective; retain independent analysis.\n"
        guide += materialize_skills(self.config["agent"], workspace)
        atomic_json(record / "context.json", context)
        atomic_json(workspace / "context.json", context)
        (record / "prompt.txt").write_bytes(prompt.encode("utf-8"))
        (record / "WORKSPACE.md").write_text(guide, encoding="utf-8")
        (workspace / "WORKSPACE.md").write_text(guide, encoding="utf-8")
        return {"id": record.name, "slot": slot, "round_id": round_data["id"], "role": role,
                "tokens": context["limits"].get("call_tokens"), "active_seconds": context["limits"]["call_seconds"],
                "record": record.relative_to(self.root).as_posix()}

    def invoke(self, call, activity=None):
        record = self.root / call["record"]
        agent = self.config["agent"]
        context = read_json(record / "context.json")
        if min(call["active_seconds"], call["wall_seconds"]) <= 0:
            result = {"status": "not_started_budget", "elapsed_seconds": 0,
                      "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}}
        else:
            with model_slot(self.config["evaluator"]["global_gpu_lock"], call["wall_seconds"],
                            should_cancel=activity.expired if activity else lambda: False) as (wait, acquired):
                wall = call["wall_seconds"] - wait
                if acquired and wall > 0:
                    deadline = time.monotonic() + wall
                    timing = {}
                    if activity:
                        activity.set_running(call["slot"], True)
                        timing["should_cancel"] = lambda: time.monotonic() >= deadline or activity.expired()
                    try:
                        result = CodexBackend(self.settings.get("command", agent.get("command"))).generate({
                            "workspace": str(record / "workspace"), "trace_dir": str(record / "trace"),
                            "prompt": (record / "prompt.txt").read_bytes().decode("utf-8"),
                            "model": agent["model"], "effort": agent["effort"],
                            **backend_budget({"mode": self.config["budget"].get("mode"),
                                              "noncached_tokens": call["tokens"]}, call["active_seconds"], wall),
                            **timing,
                            "restrict_read_access": True,
                            "managed_namespace": self.config["evidence_kind"] == "live_codex_gpu",
                            "readable_roots": [context["archive"]["root"], *agent.get("readable_roots", [])],
                        })
                    finally:
                        if activity:
                            activity.set_running(call["slot"], False)
                else:
                    result = {"status": "not_started_budget", "elapsed_seconds": 0,
                              "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}}
                result["model_queue_seconds"] = wait
        if activity:
            result["active_intervals"] = activity.intervals(call["slot"])
        atomic_json(record / "agent-result.json", result)

    def settle_planning(self):
        calls = self.state["pending_planners"]
        if not calls:
            return
        settled = []
        for call in calls:
            record = self.root / call["record"]
            result_path = record / "agent-result.json"
            if not result_path.is_file():
                durable = record / "trace" / "backend-result.json"
                if not durable.is_file():
                    raise RuntimeError(f"Interrupted planning call has no durable usage: {record}")
                atomic_json(result_path, read_json(durable))
            result = read_json(result_path)
            usage = usage_counts(result)
            elapsed = result["elapsed_seconds"]
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                raise RuntimeError("Invalid planning elapsed time")
            status, output, error = result["status"], None, result.get("error")
            context = read_json(record / "context.json")
            try:
                raw = archive_output(record / "workspace", record)
                if status == "completed":
                    allowed = {p["id"] for batch in context.get("proposal_batches", []) for p in batch["proposals"]}
                    if call["role"] in EXTENSION_ROLES:
                        output = validate_role(raw, call["role"], context)
                    else:
                        output = validate_output(raw, call["role"], read_json(Path(context["archive"]["index"])),
                                                 worker_limit=context["limits"]["max_workers"], proposal_ids=allowed)
            except (OSError, ValueError) as exc:
                if status == "completed":
                    status, error = "invalid_output", str(exc)
            row = {**call, "status": status, "output": output, "error": error, "usage": usage,
                   "thread_id": result.get("thread_id"), "elapsed_seconds": elapsed,
                   "model_queue_seconds": result.get("model_queue_seconds", 0)}
            if self.time_only:
                # A wrapper interrupted after the backend commits still has timing evidence.
                intervals = result.get("active_intervals")
                row["active_intervals"] = intervals if intervals is not None else [result["elapsed_interval"]]
            atomic_json(record / "settlement.json", row)
            settled.append(row)
        for row in settled:
            self.charge({**row["usage"], "model_queue_seconds": row["model_queue_seconds"]})
        duration = (active_seconds(span for row in settled for span in row["active_intervals"])
                    if self.time_only else max(row["elapsed_seconds"] for row in settled))
        self.charge({"active_seconds": duration})
        self.state["calls"].extend(settled)
        self.state["pending_planners"] = []
        self.save()

    def launch(self, calls):
        resources = self.resources()
        for call in calls:
            call["wall_seconds"] = resources["wall_seconds"]
            call["active_seconds"] = min(call["active_seconds"], resources["active_seconds"])
        self.state["pending_planners"] = calls
        self.save()
        activity = SearchWave(max(call["active_seconds"] for call in calls)) if self.time_only else None
        if len(calls) == 1:
            if activity:
                self.invoke(calls[0], activity)
            else:
                self.invoke(calls[0])
        else:
            with ThreadPoolExecutor(max_workers=len(calls)) as pool:
                if activity:
                    list(pool.map(lambda call: self.invoke(call, activity), calls))
                else:
                    list(pool.map(self.invoke, calls))
        self.settle_planning()

    def round_calls(self, round_data):
        return {call["slot"]: call for call in self.state["calls"] if call["round_id"] == round_data["id"]}

    def propose(self, round_data):
        allocation = self.extension.allocate(round_data)
        if allocation is not None and not allocation.get("output"):
            return []
        assignments = {a["slot"]: a for a in allocation["output"]["assignments"]} if allocation else {}
        slots = [f"proposer-{i + 1:03d}" for i in range(round_data["proposers"])]
        finished = self.round_calls(round_data)
        remaining = [slot for slot in slots if slot not in finished]
        for first in range(0, len(remaining), MAX_MODEL_SESSIONS):
            wave = remaining[first:first + MAX_MODEL_SESSIONS]
            budget = self.resources()
            if (not all(budget.values()) or not self.time_only
                    and budget["tokens"] < len(wave) * round_data["call_limits"]["tokens"] + 1):
                break
            self.launch([self.prepare_call(round_data, slot, "proposer", round_data["initial_resources"],
                         **({"allocation_assignment": assignments[slot]} if assignments else {})) for slot in wave])
        finished = self.round_calls(round_data)
        batches = []
        for slot in slots:
            call = finished.get(slot, {})
            output = call.get("output") or {}
            proposals = [{"id": f"{slot}:{i + 1}", **p} for i, p in enumerate(output.get("proposals", []))]
            status = call.get("status", "not_started_budget")
            batches.append({"proposer": slot, "call_id": call.get("id"),
                            "status": "empty" if status == "completed" and not proposals else status,
                            "reason": output.get("reason"), "error": call.get("error"), "proposals": proposals})
        return batches

    def plan(self, round_data):
        role = "integrator" if round_data["proposers"] else "single_planner"
        call = self.round_calls(round_data).get(role)
        if call is None:
            extra = {"proposal_batches": self.propose(round_data)} if role == "integrator" else {}
            if round_data.get("allocation"):
                allocation = round_data["allocation"]
                if not allocation.get("output"):
                    return {"status": allocation["status"], "tasks": [], "reason": "Allocation did not complete"}
                extra["allocation"] = allocation["output"]
            resources = self.resources()
            if not all(resources.values()):
                return {"status": "not_started_budget", "tasks": [], "reason": "No remaining planning budget"}
            self.launch([self.prepare_call(round_data, role, role, resources, **extra)])
            call = self.round_calls(round_data)[role]
        return {"status": call["status"], "call_id": call["id"], "tasks": [],
                "reason": call["error"], **(call["output"] or {})}

    def start_worker(self, round_data, pending, cancelled, activity=None):
        task = pending["task"]
        view = Path(round_data["context"]["archive"]["root"])
        index = read_json(view / "index.json")
        base = index[task["base_id"]]["candidate_id"] if task["base_id"] else None
        refs = list(dict.fromkeys(index[ident]["candidate_id"] for ident in task["reference_ids"]
                                  if index[ident]["candidate_id"]))
        root = self.root / pending["record"]
        assignment = {"run_id": self.state["execution_id"], "round_id": round_data["id"],
                      "snapshot_id": round_data["context"]["snapshot_id"], "task_id": pending["task_id"], **task}
        try:
            worker = Execution({**self.config, "budget": pending["budget"]}, root, initial=base, refs=refs,
                               instruction=task["instruction"], history=Archive(view), assignment=assignment,
                               knowledge=read_json(view / "knowledge.json"), templates=self.templates)
        except (OSError, ValueError, RuntimeError) as error:
            root.mkdir(parents=True, exist_ok=True)
            atomic_json(root / "setup-error.json", {"status": "setup_error", "error": str(error)})
            return
        worker.run(finalize=False, cancelled=cancelled, activity=activity)

    def settle_workers(self, *, recover=False):
        errors = []
        for pending in list(self.state["pending_workers"]):
            root = self.root / pending["record"]
            setup_error = root / "setup-error.json"
            if setup_error.is_file():
                row = {**pending, **read_json(setup_error), "execution_id": None, "submission_ids": []}
            elif recover and not root.exists():
                self.state["pending_workers"].remove(pending)
                self.save()
                continue
            else:
                try:
                    state = read_json(root / "execution.json")
                    closed = root / "episode-closed.json"
                    if recover and not state.get("ended_at") and closed.is_file():
                        checkpoint = read_json(closed)
                        if checkpoint["execution_id"] != state["execution_id"]:
                            raise RuntimeError("Worker close checkpoint does not match the execution")
                        usage_counts(checkpoint["agent_result"])
                        if any(item["execution_id"] == state["execution_id"] and not item.get("finished_at")
                               for item in Archive(root).all()):
                            raise RuntimeError("Worker close checkpoint has unfinished submissions")
                        state.update(checkpoint, recovered_from_closed_bridge=True)
                        atomic_json(root / "execution.json", state)
                    if not state.get("ended_at") or state["status"] not in ("episode_complete", "interrupted"):
                        raise RuntimeError("Worker lacks a completed episode record")
                    rows = self.archive.copy_search_from(Archive(root), execution_id=state["execution_id"])
                    usage = usage_counts(state["agent_result"])
                except (OSError, ValueError, RuntimeError) as error:
                    errors.append(f"{root}: {error}")
                    continue
                queue = state["agent_queue_seconds"]
                used = {**usage, "active_seconds": state.get("episode_active_seconds",
                                                            max(0.0, state["episode_elapsed_seconds"] - queue)),
                        "gpu_queue_seconds": queue, "model_queue_seconds": state.get("model_queue_seconds", 0),
                        "search_gpu_seconds": sum(item.get("gpu_seconds", 0) for item in rows)}
                row = {**pending, "execution_id": state["execution_id"], "status": state["agent_result"]["status"],
                       "stop_reason": state["stop_reason"], "usage": usage, "resources_used": used,
                       "submission_ids": [item["submission_id"] for item in rows]}
                if self.time_only:
                    row["active_intervals"] = state["active_intervals"]
                    existing = [span for prior in self.state["workers"] if prior.get("wave") == row["wave"]
                                for span in prior.get("active_intervals", [])]
                    charged = {**used, "active_seconds": active_seconds(existing + row["active_intervals"])
                               - active_seconds(existing)}
                    self.charge(charged)
                else:
                    self.charge(used)
            self.state["workers"].append(row)
            self.state["pending_workers"].remove(pending)
            self.save()
        if errors:
            raise RuntimeError("Unsettled Worker evidence. Explicit recovery required: " + " | ".join(errors))

    def launch_workers(self, round_data, tasks):
        resources, limits = self.resources(), round_data["call_limits"]
        size = len(tasks)
        if self.time_only:
            budget = {"mode": "time_only", "active_seconds": min(limits["worker_seconds"], resources["active_seconds"],
                                                                  resources["wall_seconds"]),
                      "wall_seconds": resources["wall_seconds"]}
        else:
            budget = {"noncached_tokens": min(limits["tokens"], resources["tokens"] // size),
                      "active_seconds": min(limits["active_seconds"], resources["active_seconds"] / size,
                                            resources["wall_seconds"]),
                      "wall_seconds": resources["wall_seconds"]}
        if "gpu_seconds" in resources:
            budget["gpu_seconds"] = resources["gpu_seconds"] / size
        entries = [{"task_id": ident, "round_id": round_data["id"], "record": f"workers/{ident}",
                    "instruction": task["instruction"], "base_id": task["base_id"],
                    "reference_ids": task["reference_ids"], "task": task, "budget": budget} for ident, task in tasks]
        activity = SearchWave(budget["active_seconds"]) if self.time_only else None
        if activity:
            for entry in entries:
                entry["wave"] = entries[0]["task_id"]
        self.state["pending_workers"] = entries
        self.save()
        cancelled = Event()
        with ThreadPoolExecutor(max_workers=size) as pool:
            try:
                activity_arg = (activity,) if activity else ()
                calls = [pool.submit(self.start_worker, round_data, entry, cancelled, *activity_arg) for entry in entries]
                for call in calls:
                    call.result()
            except BaseException:
                cancelled.set()
                raise
        self.settle_workers()

    def advance(self, round_data):
        directory = self.root / "planning" / round_data["id"]
        if "plan" not in round_data:
            round_data["plan"] = self.plan(round_data)
            self.save()
        plan = round_data["plan"]
        atomic_json(directory / "plan.json", plan)
        tasks = [(f"{round_data['id']}-t{i:03d}", task) for i, task in enumerate(plan["tasks"], 1)]
        finished = {row["task_id"]: row for row in self.state["workers"]}
        pending = [(ident, task) for ident, task in tasks if ident not in finished]
        while pending and all((resources := self.resources()).values()):
            count = min(MAX_MODEL_SESSIONS, resources.get("tokens", len(pending)), len(pending))
            self.launch_workers(round_data, pending[:count])
            pending = pending[count:]
        finished = {row["task_id"]: row for row in self.state["workers"]}
        dispatched = [finished.get(ident, {"task_id": ident, "status": "not_dispatched_budget"}) for ident, _ in tasks]
        atomic_json(directory / "dispatch.json", dispatched)
        self.extension.analyze(round_data)
        self.state["rounds"].append(round_data["id"])
        self.state["round"] = None
        if not plan["tasks"]:
            self.state["stop_reason"] = "planner_empty_plan" if plan["status"] == "completed" else plan["status"]
        self.save()

    def finish(self):
        root = self.root / "verification"
        if root.exists():
            result = read_json(root / "final.json")
            if result["status"] == "verification_pending":
                raise RuntimeError("Independent verification is interrupted. Inspect the retained run")
        else:
            current_workers = {worker["execution_id"] for worker in self.state["workers"]}
            qualified = [row for row in self.archive.all() if row["execution_id"] in current_workers
                         and row["qualified"] and not row.get("imported_from")]
            verifier = Execution(self.config, root, initial=None, refs=[], instruction=None, templates=self.templates)
            verifier.state.update(status="verifying", started_at=utc_now())
            verifier.save()
            for ident in sorted({row["candidate_id"] for row in qualified}):
                verifier.archive.capture(self.archive.source(ident), expected=ident)
            result = verifier.finalize(qualified=qualified)
        verification = read_json(root / "execution.json")
        verification.update(status=result["status"], final="final.json",
                            ended_at=verification.get("ended_at") or utc_now())
        atomic_json(root / "execution.json", verification)
        if result.get("independent_verification"):
            evidence = result["independent_verification"]
            if evidence.get("artifacts"):
                evidence["artifacts"] = "verification/" + evidence["artifacts"]
        if result.get("delivery"):
            result["delivery"]["path"] = "verification/" + result["delivery"]["path"]
        atomic_json(self.root / "final.json", result)
        self.state.update(status=result["status"], final="final.json", ended_at=utc_now())
        self.save()

    def run(self, *, resume=False):
        self.root.mkdir(parents=True, exist_ok=True)
        with RunLock(self.root / "controller.lock"):
            if self.prepare(resume):
                try:
                    max_rounds = self.settings["max_rounds"]
                    while not self.state.get("stop_reason") and (max_rounds is None or len(self.state["rounds"]) < max_rounds):
                        if self.state["round"] is None and not self.begin_round():
                            self.state["stop_reason"] = "budget_exhausted"
                            break
                        self.advance(self.state["round"])
                    self.state.setdefault("stop_reason", "round_limit")
                    self.save()
                    self.finish()
                except BaseException as exc:
                    self.state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "needs_recovery",
                                      error=f"{type(exc).__name__}: {exc}")
                    self.save()
                    raise
        return self.state
