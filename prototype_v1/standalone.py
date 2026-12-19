"""Standalone entry point for one fresh Codex execution."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment-tools"))

import argparse
import json
import math
import os
import re
import shutil
import stat
import time
import uuid

from archive_store import Archive, candidate_id, utc_now
from experiment_skills import materialize_skills, validate_skills
from model_slots import model_slot
from shape_harness.bridge import EvaluationBridge
from shape_harness.codex_backend import CodexBackend
from shape_harness.evaluation import CommandEvaluator
from shape_harness.feedback import evaluation_diagnostics, public_profile_csv
from shape_harness.storage import atomic_json, bundle_hash, canonical_hash, read_json, verified_copy
from worker_prompt import worker_templates, write_worker_prompt

QUERIES = {"list": {2}, "show": {1}, "shapes": {3}, "source": {1, 2}, "diff": {2}, "report": {2},
           "evidence": {1, 2}, "base": {1}}


class Bridge(EvaluationBridge):
    def __init__(self, workspace, callback, *, archive, **diagnostics):
        super().__init__(workspace, callback, **diagnostics)
        self.archive = archive

    def _operation(self, request):
        if not isinstance(request, dict) or request.get("op") != "archive":
            return super()._operation(request)
        if set(request) != {"op", "query", "args"}:
            raise ValueError("Invalid Archive request")
        query, args = request["query"], request["args"]
        if (not isinstance(query, str) or not isinstance(args, list) or
                len(args) not in QUERIES.get(query, ()) or
                any(not isinstance(arg, str) for arg in args)):
            raise ValueError("Invalid Archive query")
        return self.archive, (query, args)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def backend_budget(budget, active, wall):
    if budget.get("mode") == "time_only":
        return {"budget_mode": "time_only", "max_seconds": active}
    return {"max_seconds": min(wall, active), "max_wall_seconds": wall,
            "max_tokens": budget["noncached_tokens"]}


def validate(config):
    task, budget, evaluator, agent = (config[key] for key in ("task", "budget", "evaluator", "agent"))
    for key in ("id", "description", "signature", "hardware", "correctness", "performance"):
        if not task.get(key):
            raise ValueError(f"Missing task field {key}")
    if not all(isinstance(task.get(key), dict) for key in ("inputs", "outputs")):
        raise ValueError("Task requires input and output schema objects")
    if type(task.get("require_implementation_check", False)) is not bool:
        raise ValueError("task.require_implementation_check must be a boolean")
    shapes = task["shape_ids"]
    if not isinstance(shapes, list):
        raise ValueError("shape_ids must be a list")
    if "workload_ids" in task:
        assignments = task["workload_ids"]
        if set(assignments) != set(shapes) or any(
            not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != len(ids) for ids in assignments.values()
        ):
            raise ValueError("Each Shape needs a nonempty list of unique workload IDs")
    selection = task["selection"]
    if selection.get("metric") not in ("weighted_geomean_speedup", "weighted_geomean_latency"):
        raise ValueError("Unsupported selection metric")
    if set(selection["weights"]) != set(shapes) or not all(map(positive, selection["weights"].values())):
        raise ValueError("Selection requires one positive weight per Shape")
    if selection["metric"] == "weighted_geomean_speedup" and (
        set(selection["reference_us"]) != set(shapes) or not all(map(positive, selection["reference_us"].values()))
    ):
        raise ValueError("Speedup requires one positive frozen reference latency per Shape")
    if not all(positive(budget.get(key)) for key in ("active_seconds", "wall_seconds")):
        raise ValueError("Provide positive active_seconds and wall_seconds")
    if budget["wall_seconds"] < budget["active_seconds"]:
        raise ValueError("Wall-time cap must cover the active-time cap")
    if budget.get("mode") not in (None, "time_only"):
        raise ValueError("Unknown Prototype budget mode")
    if budget.get("mode") == "time_only":
        if "noncached_tokens" in budget:
            raise ValueError("time_only does not accept a token ceiling")
    elif type(budget.get("noncached_tokens")) is not int or budget["noncached_tokens"] <= 0:
        raise ValueError("Provide a positive integer noncached_tokens ceiling")
    if "gpu_seconds" in budget and not positive(budget["gpu_seconds"]):
        raise ValueError("budget.gpu_seconds must be positive when supplied")
    if not all(isinstance(agent.get(key), str) and agent[key].strip() for key in ("model", "effort")):
        raise ValueError("Provide model and reasoning effort")
    validate_skills(agent.get("skills", {}))
    if evaluator.get("budget_mode") == "time_only":
        raise ValueError("Standalone requires a finite evaluator timeout for independent final verification")
    profile_seed = evaluator.get("profile_capture_seed")
    if profile_seed is not None and (type(profile_seed) is not int or profile_seed < 0):
        raise ValueError("profile_capture_seed must be a nonnegative integer")
    if not {"{candidate}", "{seeds}", "{shapes}", "{output}"} <= set(evaluator["command"]):
        raise ValueError("Evaluator argv must specify frozen candidate, seeds, Shapes and output")
    engine = CommandEvaluator(evaluator, shapes)
    if set(engine.seeds["search"]) & set(engine.seeds["final"]):
        raise ValueError("Search and final verification must use disjoint seeds")
    return engine


def coverage(result, scope):
    raw = result["raw_result"]
    rows = raw.get("shapes", {}) if isinstance(raw, dict) else {}
    shapes = {}
    for shape in scope["shape_ids"]:
        row = rows.get(shape, {}) if isinstance(rows, dict) else {}
        if not isinstance(row, dict):
            row = {}
        cases = row.get("workloads", {})
        if not isinstance(cases, dict):
            cases = {}
        expected = scope.get("workload_ids", {}).get(shape)
        required = cases if expected is not None else {shape: row}
        verdict = row.get("all_pass")
        seed_coverage = {}
        passed_seeds = {}
        for key, case in required.items():
            checks = case.get("checks", []) if isinstance(case, dict) else []
            valid_rows = [check for check in checks if isinstance(check, dict) and
                          type(check.get("seed")) is int] if isinstance(checks, list) else []
            seed_coverage[key] = [check["seed"] for check in valid_rows]
            passed_seeds[key] = [check["seed"] for check in valid_rows if check.get("all_pass") is True]
        required_ids = set(expected) if expected is not None else {shape}
        confirmed = set(required) == required_ids and all(
            isinstance(case, dict) and case.get("all_pass") is True
            and sorted(passed_seeds[key]) == sorted(scope["seeds"])
            and sorted(seed_coverage[key]) == sorted(scope["seeds"])
            for key, case in required.items()
        )
        shapes[shape] = {"all_pass": verdict if type(verdict) is bool else None,
                         "reported_workloads": list(cases), "reported_seeds": seed_coverage,
                         "coverage_confirmed": confirmed}
    return shapes


class Execution:
    def __init__(self, config, root, *, initial, refs, instruction, history=None, assignment=None,
                 knowledge=None, templates=None):
        self.config = config
        self.engine = validate(config)
        self.task, self.budget = config["task"], config["budget"]
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.workspace = self.root / "workspace"
        self.candidate = self.workspace / "candidate"
        self.workspace.mkdir()
        self.archive = Archive(self.root)
        self.events = self.root / "events.jsonl"
        self.ident = "x-" + uuid.uuid4().hex
        self.recommendation = None
        self.reports = {}
        self.closed = False
        self.began = None
        self.activity = None
        self.search_wall_limit = None
        self.trace_position = 0
        self.interrupt_at = None
        self.assignment = assignment
        self.previous = None
        self.submission_order = 0
        self.declared_base = None
        self.gpu_spent = 0.0
        self.gpu_limit = self.budget.get("gpu_seconds")
        self.state = {"schema": 1, "execution_id": self.ident, "created_at": utc_now(), "ended_at": None,
                      "evidence_kind": config["evidence_kind"], "task_id": self.task["id"],
                      "task_sha256": canonical_hash(self.task), "budget": self.budget,
                      "agent": config["agent"], "task_instruction": instruction,
                      "trace": "trace/protocol.jsonl", "tool_events": "events.jsonl",
                      "measurement_deadline": "active or wall cap, outbound turn interrupt, or Agent backend return",
                      "provided": None, "status": "preparing"}
        self.save()
        atomic_json(self.root / "configuration.json", config)
        try:
            if history is not None:
                self.archive.copy_search_from(history, public=True)
            start = self.material(initial) if initial else self.empty_candidate()
            references = [self.material(ref) for ref in refs]
        except Exception as error:
            self.state.update(status="setup_error", ended_at=utc_now(), error=str(error))
            self.save()
            raise
        self.provided = {"initial": start, "references": references}
        self.state["provided"] = self.provided
        self.save()
        verified_copy(self.archive.source(start["candidate_id"]), self.candidate, start["manifest"]["sha256"])
        atomic_json(self.workspace / "task.json", self.task)
        shutil.copyfile(HERE / "archive_client.py", self.workspace / "archive.py")
        public = {"execution_id": self.ident, "instruction": instruction,
                  "initial": {key: start[key] for key in ("candidate_id", "kind")},
                  "references": [{key: ref[key] for key in ("candidate_id", "kind")} for ref in references],
                  "budget": self.budget, "evidence_kind": self.config["evidence_kind"]}
        if assignment is not None:
            public["assignment"] = assignment
            self.state["assignment"] = assignment
            self.save()
            atomic_json(self.archive.bundles.parent / "knowledge.json", knowledge if knowledge is not None else {})
            public["knowledge"] = str(self.archive.bundles.parent / "knowledge.json")
        atomic_json(self.workspace / "inputs.json", public)
        try:
            self.skills_help = materialize_skills(config["agent"], self.workspace)
            self.prompt = write_worker_prompt(self.root, templates or worker_templates(config), public, instruction)
        except (OSError, ValueError) as error:
            self.state.update(status="setup_error", ended_at=utc_now(), error=str(error))
            self.save()
            raise

    def save(self):
        atomic_json(self.root / "execution.json", self.state)

    def material(self, value):
        if "#" in value:
            root, ident = value.rsplit("#", 1)
            return self.archive.import_candidate(root, ident)
        if self.assignment is not None and re.fullmatch(r"c-[0-9a-f]{64}", value):
            ident, manifest = self.archive.capture(self.archive.source(value), expected=value)
            return {"kind": "archive", "candidate_id": ident, "manifest": manifest}
        path = Path(value).resolve(strict=True)
        ident, manifest = self.archive.capture(path)
        return {"kind": "source_bundle", "path": str(path), "candidate_id": ident, "manifest": manifest}

    def empty_candidate(self):
        starter = self.root / "empty-start"
        starter.mkdir()
        (starter / "candidate.py").write_text(
            'def run(**named_inputs):\n    raise NotImplementedError("Implement the operator in task.json")\n',
            encoding="utf-8", newline="\n")
        ident, manifest = self.archive.capture(starter)
        return {"kind": "empty", "candidate_id": ident, "manifest": manifest}

    def event(self, operation, **details):
        row = {"at": utc_now(), "execution_id": self.ident, "operation": operation, **details}
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def archive_query(self, operation, args):
        try:
            if operation == "report":
                ident, description = args
                self.archive.source(ident)
                self.reports.setdefault(ident, []).append(description)
                response = {"candidate_id": ident, "reported_changes": self.reports[ident]}
            elif operation == "base":
                ident = args[0]
                self.archive.source(ident)
                self.declared_base = ident
                response = {"candidate_id": ident, "status_basis": "worker_declared"}
            else:
                response = self.archive.query(operation, args[:1] if operation == "source" else args)
                if operation == "list":
                    response["provided"] = {
                        "initial": self.provided["initial"]["candidate_id"],
                        "references": [ref["candidate_id"] for ref in self.provided["references"]],
                    }
                if operation == "show":
                    ident = response["submission"]["candidate_id"]
                    response["reports_in_this_execution"] = self.reports.get(ident)
                if operation == "source" and len(args) == 2:
                    base = Path(response["sources"][0]["path"])
                    target = (base / args[1]).resolve()
                    if not target.is_relative_to(base) or not target.is_file():
                        raise ValueError("File is absent from the archived bundle")
        except (OSError, ValueError) as error:
            self.event("archive." + operation, arguments=args, status="error")
            return {"status": "error", "error": str(error)}
        self.event("archive." + operation, arguments=args, status="ok",
                   candidate_ids=[row["candidate_id"] for row in response.get("sources", [])])
        return {"status": "ok", **response}

    def recommend(self, ident):
        try:
            self.archive.source(candidate_id(ident))
        except ValueError as error:
            self.event("recommend", candidate_id=ident, status="error")
            return {"status": "error", "error": str(error)}
        self.recommendation = ident
        self.event("recommend", candidate_id=ident, status="ok")
        return {"status": "ok", "candidate_id": ident}

    def active_seconds(self):
        return max(0.0, time.monotonic() - self.began - self.engine.queue_seconds())

    def in_budget(self):
        return (not self.closed and self.active_seconds() < self.budget["active_seconds"]
                and (self.search_wall_limit is None or time.monotonic() < self.search_wall_limit)
                and (self.activity is None or not self.activity.expired())
                and self.find_interrupt() is None)

    def find_interrupt(self):
        # The shared app-server logs and flushes each outbound request before sending it.
        if self.interrupt_at is not None:
            return self.interrupt_at
        try:
            trace = (self.root / self.state["trace"]).open("rb")
        except FileNotFoundError:
            return None
        with trace:
            trace.seek(self.trace_position)
            while (line := trace.readline()).endswith(b"\n"):
                self.trace_position = trace.tell()
                if b'"turn/interrupt"' not in line:
                    continue
                event = json.loads(line)
                if event["direction"] == "client" and event["message"].get("method") == "turn/interrupt":
                    self.interrupt_at = event["time"]
                    break
        return self.interrupt_at

    def measure(self, operation, shape=None, workload=None, *, frozen=None):
        phase = "final" if frozen else "search"
        shapes = [shape] if shape is not None else self.task["shape_ids"]
        seeds = self.engine.seeds[phase][:1] if operation == "check" else self.engine.seeds[phase]
        scope = {"kind": "complete_workload" if shape is None else ("one_workload" if workload else "one_shape"),
                 "shape_ids": shapes, "seeds": seeds}
        assignments = self.task.get("workload_ids")
        if assignments is not None and all(s in assignments for s in shapes):
            scope["workload_ids"] = {s: [workload] if workload else assignments[s] for s in shapes}
        submission = "s-" + uuid.uuid4().hex
        receipt = {"execution_id": self.ident, "task_sha256": self.state["task_sha256"],
                   "evidence_kind": self.config["evidence_kind"],
                   "submission_id": submission, "candidate_id": None, "evaluation_id": None,
                   "operation": operation, "phase": phase, "submitted_at": utc_now(), "scope": scope,
                   "status": "pending", "measurement_state": "not_started", "qualified": False,
                   "all_pass": False, "latencies_us": {}, "coverage": {}, "reported_changes": None,
                   "source": {"initial_candidate": self.provided["initial"]["candidate_id"],
                              "references": [ref["candidate_id"] for ref in self.provided["references"]],
                              "caller_instruction": self.state["task_instruction"]}}
        self.archive.save(receipt)
        self.event(operation + ".submitted", submission_id=submission, scope=scope, phase=phase)
        if operation == "profile":
            receipt["profile_status"] = "collection_failed"
        started = time.monotonic()
        csv = None
        if not frozen:
            self.submission_order += 1
            receipt["submission_order"] = self.submission_order
            declared_base, self.declared_base = self.declared_base, None
            initial = self.provided["initial"]["candidate_id"]
            receipt["source"].update(self.archive.provenance(None, initial=initial, previous=self.previous,
                                                             declared_base=declared_base))
            if self.assignment is not None:
                receipt["assignment"] = self.assignment
        try:
            if frozen:
                ident, manifest = frozen["candidate_id"], frozen["manifest"]
            else:
                known_sources = self.archive.source_ids()
                ident, manifest = self.archive.capture(self.candidate)
                receipt["source"].update(self.archive.provenance(ident, initial=initial, previous=self.previous,
                                                                 declared_base=declared_base,
                                                                 known=ident in known_sources))
                self.previous = {"candidate_id": ident, "submission_id": submission}
            receipt.update(candidate_id=ident, manifest=manifest, reported_changes=self.reports.get(ident))
            self.archive.save(receipt)
            if shape is not None and shape not in self.task["shape_ids"]:
                raise ValueError("Shape is outside the task workload")
            if workload is not None and (assignments is None or workload not in assignments[shape]):
                raise ValueError("Workload ID is outside the requested Shape or no workload IDs were declared")
            if not frozen and not self.in_budget():
                receipt.update(status="budget_exhausted", error="Agent measurement budget expired")
            elif not frozen and self.gpu_limit is not None and self.gpu_spent >= self.gpu_limit:
                receipt.update(status="budget_exhausted", error="Search GPU budget expired")
            else:
                timeout = self.engine.timeout
                try:
                    if not frozen and self.gpu_limit is not None:
                        self.engine.timeout = min(timeout, self.gpu_limit - self.gpu_spent)
                    csv = self.evaluate(receipt, started, shape, workload)
                finally:
                    self.engine.timeout = timeout
        except (OSError, RuntimeError, ValueError) as error:
            receipt.update(status="error", qualified=False, all_pass=False,
                           measurement_state="result_unavailable" if receipt["evaluation_id"] else "not_started",
                           error=str(error))
        receipt["finished_at"] = utc_now()
        receipt["elapsed_seconds"] = time.monotonic() - started
        self.archive.save(receipt)
        if not frozen:
            self.gpu_spent += receipt.get("gpu_seconds", 0)
            try:
                self.archive.publish_evidence(receipt, profile_csv=csv)
            except (OSError, ValueError) as error:
                receipt["public_evidence_error"] = str(error)
            self.archive.save(receipt)
        self.event(operation + ".returned", submission_id=submission, candidate_id=receipt["candidate_id"],
                   evaluation_id=receipt["evaluation_id"], status=receipt["status"], phase=phase)
        return receipt, csv

    def evaluate(self, receipt, started, shape, workload):
        phase, operation, ident = (receipt[key] for key in ("phase", "operation", "candidate_id"))
        evaluation = "e-" + uuid.uuid4().hex
        # The frozen GDN evaluator resolves evaluations/<id>/ back to the run's oracle cache.
        record = self.root / "evaluations" / evaluation
        source = record / "source"
        verified_copy(self.archive.source(ident), source, ident[2:])
        receipt.update(evaluation_id=evaluation, measurement_state="awaiting_result",
                       artifacts=record.relative_to(self.root).as_posix())
        self.archive.save(receipt)
        if operation == "check":
            result = self.engine.check(source, record, shape, workload)
        elif operation == "profile":
            result = self.engine.profile(source, record, shape)
        else:
            result = self.engine.evaluate(source, record, phase=phase)
        raw = result["raw_result"]
        scope = receipt["scope"]
        covered = coverage(result, scope)
        diagnostics = evaluation_diagnostics(result, scope["shape_ids"], scope["seeds"], list(self.task["outputs"]))
        verified = all(row["coverage_confirmed"] for row in covered.values())
        timed = result["status"] == "ok" and operation == "evaluate"
        status, error = result["status"], result["error"]
        try:
            source_verified = "c-" + bundle_hash(source) == ident
        except (OSError, ValueError):
            source_verified = False
        numerical_pass = result["all_pass"] and verified and source_verified
        all_pass = numerical_pass
        if not source_verified:
            status, error = "invalid_source", "Evaluator source differs from the frozen submission"
        elif result["all_pass"] and not verified:
            status, error = "incomplete_coverage", "Declared workload or seed coverage was not confirmed"
        if operation == "evaluate":
            verdict = raw.get("implementation_pass") if isinstance(raw, dict) else None
            receipt["numerical_pass"] = numerical_pass
            receipt["implementation_check"] = {True: "passed", False: "failed"}.get(
                verdict if type(verdict) is bool else None, "unverified")
            if numerical_pass and verdict is False:
                status, error, all_pass = "implementation_failed", "Evaluator rejected the implementation contract", False
            elif numerical_pass and verdict is not True and self.task.get("require_implementation_check", False):
                status, error, all_pass = "implementation_unverified", "Evaluator did not verify the implementation contract", False
        paths = {path.name for path in record.iterdir() if path.is_file()}
        state = "result_reported" if "evaluation.json" in paths and raw else "result_unavailable"
        if result.get("returncode") not in (0, None) and not raw:
            state = "process_failed"
        within_gpu_limit = self.gpu_limit is None or self.gpu_spent + result["gpu_seconds"] <= self.gpu_limit
        receipt.update(status=status, error=error, all_pass=all_pass, measurement_state=state,
                       coverage=covered, diagnostics=diagnostics, queue_seconds=result["queue_seconds"],
                       gpu_seconds=result["gpu_seconds"], source_verified=source_verified,
                       latencies_us=result["latencies_us"] if timed and all_pass else {},
                       qualified=timed and all_pass and phase == "search" and self.in_budget() and within_gpu_limit,
                       record_files=sorted(paths))
        if operation == "profile":
            receipt["profile_status"] = result["profile_status"] if all_pass or not result["all_pass"] else "invalid_evidence"
            receipt["profile_elapsed_seconds"] = time.monotonic() - started
            stages = raw.get("stage_seconds") if isinstance(raw, dict) else None
            receipt["ncu_capture_seconds"] = stages["ncu_capture"] if (
                isinstance(stages, dict) and positive(stages.get("ncu_capture"))
            ) else None
            if receipt["profile_status"] == "collected":
                profile_uuid = raw.get("profile_workload_uuid")
                profile_seed = raw.get("profile_seed", self.config["evaluator"].get("profile_capture_seed"))
                receipt["profile_scope"] = {
                    "shape_id": shape,
                    "workload_id": profile_uuid if profile_uuid in covered[shape]["reported_workloads"] else None,
                    "seed": profile_seed if type(profile_seed) is int and profile_seed >= 0 else None,
                }
                try:
                    return public_profile_csv(record / "profile.csv")
                except (OSError, ValueError) as error:
                    receipt.update(status="error", profile_status="csv_unavailable", error=str(error))
        return None

    def score(self, row):
        selection = self.task["selection"]
        weights = selection["weights"]
        references = selection.get("reference_us", {}) if selection["metric"] == "weighted_geomean_speedup" else {}
        scale = max(weights.values())
        total = math.fsum(weight / scale for weight in weights.values())
        return math.fsum((weights[s] / scale) / total * (math.log(references.get(s, 1.0)) - math.log(us))
                         for s, us in row["latencies_us"].items())

    def finalize(self, *, qualified=None):
        if qualified is None:
            qualified = [row for row in self.archive.all()
                         if row["execution_id"] == self.ident and row["qualified"] and not row.get("imported_from")]
        decision = {"agent_recommendation": self.recommendation, "rule": self.task["selection"],
                    "tie_break": "earliest submission, then submission ID",
                    "status": "no_qualified_candidate", "selected": None,
                    "independent_verification": None, "delivery": None}
        if not qualified:
            atomic_json(self.root / "final.json", decision)
            return decision
        selected = min(qualified, key=lambda row: (-self.score(row), row["submitted_at"], row["submission_id"]))
        decision.update(status="verification_pending", selected={
            key: selected[key] for key in ("candidate_id", "manifest", "submission_id", "evaluation_id")
        }, selected_log_score=self.score(selected))
        atomic_json(self.root / "final.json", decision)
        self.engine.reset_cancelled()
        final, _ = self.measure("evaluate", frozen=selected)
        decision.update(status="verified" if final["all_pass"] else "verification_failed",
                        independent_verification=final)
        if final["all_pass"]:
            ident = selected["candidate_id"]
            verified_copy(self.archive.source(ident), self.root / "delivery", ident[2:])
            decision["delivery"] = {"candidate_id": ident, "path": "delivery"}
        atomic_json(self.root / "final.json", decision)
        return decision

    def write_help(self):
        lines = [
            "# Kernel workspace",
            "",
            "Read task.json for the operator, exact input/output contract, GPU, workload and scoring rule.",
            "Edit candidate/candidate.py and keep its source dependencies under candidate/.",
            "inputs.json gives the editable start, explicitly provided Archive references and budget.",
            "Each measurement snapshots the current candidate. Only on-time successful complete evaluations qualify.",
            ("The Controller independently verifies the selected source after search."
             if self.assignment else "The selected source is independently verified with different seeds after the Agent exits."),
            "",
            "## Tools",
            "",
            "- `python evaluate.py` submits the current candidate against the complete workload.",
            "- `python evaluate.py recommend CANDIDATE_ID` records your recommendation.",
        ]
        if self.engine.quick_check:
            lines.append("- `python evaluate.py check --shape SHAPE_ID` checks one Shape with one search seed."
                         + (" Add `--workload WORKLOAD_ID` for one case." if "workload_ids" in self.task else ""))
        if self.engine.profile_config:
            lines.append("- `python evaluate.py profile --shape SHAPE_ID` requests an NCU CSV with metric units. "
                         "Profile timings carry no benchmark score.")
        if self.assignment is not None:
            lines.append("inputs.json also identifies the assignment, submission references and frozen knowledge file.")
        lines.extend([
            "- `python archive.py --help` lists receipt, source, diff, Shape and change-report commands.",
            "- `python archive.py evidence SUBMISSION_ID` lists the available public diagnostic files for a submission.",
            "- `python archive.py base CANDIDATE_ID` optionally declares the historical edit base for the next attempt.",
            "",
            "Receipts include a submission ID, source ID when frozen, evaluation ID when attempted, and evidence scope.",
            "A local pass is limited to the indicated Shape, workloads and seeds. Read error and diagnostics on failures.",
            "Archive source paths are read-only. Copy any code you choose to adapt into candidate/.",
            "The Agent budget stops at turn completion, an error, or the first active-time, wall-time or token threshold.",
            "Active time excludes GPU-lock wait. The token threshold monitors uncached input plus output tokens.",
            "",
        ])
        (self.workspace / "WORKSPACE.md").write_text("\n".join(lines) + self.skills_help, encoding="utf-8")

    def run(self, *, finalize=True, cancelled=None, activity=None):
        self.activity = activity
        slot = self.assignment["task_id"] if activity is not None else None
        if activity is not None:
            self.engine.queue_active_callback = lambda running: activity.set_running(slot, running)
        backend = CodexBackend(self.config["agent"].get("command"))
        self.write_help()
        bridge = Bridge(
            self.workspace, lambda: self.measure("evaluate")[0],
            check=(lambda shape, workload: self.measure("check", shape, workload)[0]) if self.engine.quick_check else None,
            profile=(lambda shape: self.measure("profile", shape)) if self.engine.profile_config else None,
            recommend=self.recommend, archive=self.archive_query,
        )
        self.began = time.monotonic()
        episode_began = self.began
        result = {"status": "error", "usage_known": False, "usage": None}
        interrupted = False
        slot_wait = 0.0
        acquired = False
        active_limit_reached = False

        def should_cancel():
            if cancelled is not None and cancelled.is_set():
                self.engine.cancel()
                return True
            if (self.budget.get("mode") == "time_only" and self.search_wall_limit is not None
                    and time.monotonic() >= self.search_wall_limit
                    or activity is not None and activity.expired()):
                self.engine.cancel()
                return True
            return False

        try:
            bridge.start()
            self.configure_client()
            self.state.update(status="running", started_at=utc_now())
            self.save()
            agent = self.config["agent"]
            wall = self.budget["wall_seconds"] - (time.monotonic() - episode_began)
            with model_slot(self.engine.lock_path, wall, should_cancel=should_cancel) as (slot_wait, acquired):
                self.began = time.monotonic()
                wall = self.budget["wall_seconds"] - (self.began - episode_began)
                self.search_wall_limit = self.began + max(0.0, wall)
                if acquired and wall > 0:
                    if activity is not None:
                        activity.set_running(slot, True)
                    result = backend.generate({
                        "workspace": str(self.workspace), "trace_dir": str(self.root / "trace"),
                        "prompt": self.prompt, "model": agent["model"], "effort": agent["effort"],
                        **backend_budget(self.budget, self.budget["active_seconds"], wall),
                        "queue_seconds": self.engine.queue_seconds,
                        "should_cancel": should_cancel,
                        "managed_namespace": self.config["evidence_kind"] == "live_codex_gpu",
                        "restrict_read_access": True,
                        "readable_roots": [str(self.archive.bundles.parent), *agent.get("readable_roots", [])],
                    })
                    active_limit_reached = activity is not None and activity.expired()
                else:
                    result = {"status": "not_started_budget",
                              "stop_reason": "operator_interrupt" if should_cancel() else "model_slot_wall_limit",
                              "usage_known": True, "usage_complete": True,
                              "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}}
        except Exception as error:
            result.update(error=f"{type(error).__name__}: {error}")
        except KeyboardInterrupt:
            interrupted = True
            result.update(stop_reason="operator_interrupt")
        finally:
            self.closed = True
            bridge.stop_accepting()
            self.engine.cancel()
            try:
                bridge.close(timeout=30)
            except TimeoutError as error:
                self.state.update(status="needs_recovery", agent_result=result, error=str(error))
                self.save()
                raise
            finally:
                if activity is not None:
                    activity.set_running(slot, False)
            if result.get("stop_reason") == "operator_interrupt" and (cancelled is None or not cancelled.is_set()):
                if active_limit_reached:
                    result.update(status="budget_exhausted", stop_reason="active_time_limit")
                elif (self.budget.get("mode") == "time_only" and self.search_wall_limit is not None
                      and time.monotonic() >= self.search_wall_limit):
                    result.update(status="budget_exhausted", stop_reason="wall_time_limit")
            interrupted = interrupted or result.get("stop_reason") == "operator_interrupt"
            search_events = self.root / "search-events.jsonl"
            if self.events.exists():
                shutil.copyfile(self.events, search_events)
            else:
                search_events.touch()
            self.state.update(agent_ended_at=utc_now(), agent_result=result,
                              episode_elapsed_seconds=time.monotonic() - episode_began,
                              episode_active_seconds=self.active_seconds() if acquired else 0.0,
                              model_queue_seconds=slot_wait,
                              search_gpu_seconds=self.gpu_spent,
                              stop_reason=result.get("stop_reason") or result["status"],
                              agent_interrupt_unix_seconds=self.find_interrupt(),
                              agent_queue_seconds=self.engine.queue_seconds(),
                              observed_changes=self.reports,
                              archive_access_evidence="events.jsonl plus trace/protocol.jsonl")
            self.preserve_notes()
            if activity is not None:
                self.state["active_intervals"] = activity.intervals(slot)
            atomic_json(self.root / "episode-closed.json", {"execution_id": self.ident, "agent_result": result,
                        "episode_elapsed_seconds": self.state["episode_elapsed_seconds"],
                        "episode_active_seconds": self.state["episode_active_seconds"],
                        "agent_queue_seconds": self.state["agent_queue_seconds"],
                        "model_queue_seconds": slot_wait, "stop_reason": self.state["stop_reason"],
                        "status": "interrupted" if interrupted else "episode_complete", "ended_at": utc_now(),
                        **({"active_intervals": self.state["active_intervals"]} if activity is not None else {})})
            self.save()
        try:
            if interrupted:
                self.state.update(status="interrupted")
            elif finalize:
                decision = self.finalize()
                self.state.update(status=decision["status"], final="final.json")
            else:
                self.state.update(status="episode_complete")
        except Exception as error:
            self.state.update(status="finalization_error", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            rows = [row for row in self.archive.all() if row["execution_id"] == self.ident]
            self.state.update(ended_at=utc_now(), gpu_queue_seconds=self.engine.queue_seconds(),
                              evaluate_gpu_seconds=sum(r.get("gpu_seconds", 0) for r in rows
                                                       if r["operation"] == "evaluate"),
                              check_gpu_seconds=sum(r.get("gpu_seconds", 0) for r in rows
                                                    if r["operation"] == "check"),
                              profile_gpu_seconds=sum(r.get("gpu_seconds", 0) for r in rows
                                                      if r["operation"] == "profile"))
            self.save()
        return self.state

    def preserve_notes(self):
        for name in ("notes.md", "worker-notes.md"):
            source = self.workspace / name
            try:
                info = source.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
                    continue
                if getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                    continue
                with source.open("rb") as stream:
                    data = stream.read(1024 * 1024 + 1)
                if len(data) <= 1024 * 1024:
                    target = self.root / "observations" / name
                    target.parent.mkdir(exist_ok=True)
                    target.write_bytes(data)
            except FileNotFoundError:
                continue
            except OSError as error:
                self.state.setdefault("observation_errors", {})[name] = str(error)

    def configure_client(self):
        # The shared client defaults to showing every legacy operation in argparse.
        # Limit this generated help to the operations exposed by this bridge.
        path = self.workspace / "evaluate.py"
        client = path.read_text(encoding="utf-8")
        choices = ["evaluate", "recommend"]
        if self.engine.quick_check:
            choices.append("check")
        if self.engine.profile_config:
            choices.append("profile")
        legacy = 'choices=("evaluate", "check", "profile", "recommend")'
        if client.count(legacy) != 1:
            raise RuntimeError("Shared evaluator CLI changed. Update the Standalone help integration.")
        client = client.replace(legacy, f"choices={tuple(choices)!r}")
        if not (self.engine.quick_check or self.engine.profile_config):
            client = client.replace('help="Assigned shape to check or profile"', "help=argparse.SUPPRESS")
        if not self.engine.quick_check or "workload_ids" not in self.task:
            client = client.replace('help="Optional workload UUID within the checked shape"', "help=argparse.SUPPRESS")
        path.write_text(client, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Task, budget, evaluator and app-server configuration")
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for this execution")
    parser.add_argument("--initial", help="Source bundle directory or RUN_DIR#CANDIDATE_ID")
    parser.add_argument("--reference", action="append", default=[], help="Read-only bundle or RUN_DIR#CANDIDATE_ID")
    parser.add_argument("--instruction", help="Caller-supplied optimization instruction")
    parser.add_argument("--resume", action="store_true", help="Resume a retained Planner run")
    parser.add_argument("--episode-only", action="store_true", help="Run a single Worker episode without final verification")
    parser.add_argument("--live", action="store_true", help="Reserved for the private GPU deployment")
    args = parser.parse_args()
    config = read_json(args.config)
    if config["evidence_kind"] != "cpu_fixture" or args.live:
        parser.error("This distribution supports only trusted CPU fixture configurations")
    templates = worker_templates(config, args.config.resolve().parent)
    if "planner" in config:
        if args.episode_only:
            parser.error("--episode-only requires a configuration without planner mode")
        from planner import configure_planner
        from planner_controller import PlannerRun
        configure_planner(config, args.config.resolve().parent)
        state = PlannerRun(config, args.run_dir, initial=args.initial, refs=args.reference,
                           instruction=args.instruction, templates=templates).run(resume=args.resume)
        print(json.dumps({key: state.get(key) for key in ("execution_id", "status", "stop_reason", "used")},
                         ensure_ascii=False))
        return 0 if state["status"] == "verified" else 1
    if args.resume:
        parser.error("--resume applies to Planner runs")
    state = Execution(config, args.run_dir, initial=args.initial, refs=args.reference,
                      instruction=args.instruction, templates=templates).run(finalize=not args.episode_only)
    print(json.dumps({key: state[key] for key in ("execution_id", "status", "stop_reason")}, ensure_ascii=False))
    if args.episode_only:
        return 0 if state["status"] == "episode_complete" and state["agent_result"]["status"] == "completed" else 1
    return 0 if state["status"] == "verified" and state["agent_result"]["status"] != "error" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
