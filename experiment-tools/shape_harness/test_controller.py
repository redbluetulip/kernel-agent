"""End-to-end invariants through the real state store and file IPC."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from .config import load_config, validate_config
from .controller import BudgetExceeded, Controller
from .feedback import evaluation_diagnostics
from .storage import atomic_json, bundle_hash, read_json
from .synthetic import SyntheticBackend, SyntheticEvaluator, create_demo


class Clock:
    def __init__(self):
        self.elapsed = 0

    def monotonic(self):
        return self.elapsed

    def time(self):
        return 1_800_000_000 + self.elapsed


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="shape-harness-tests-")
        self.base = Path(self.temp.name) / "demo"
        self.path = create_demo(self.base)
        self.config = load_config(self.path)
        self.root = self.base / "run"

    def tearDown(self):
        self.temp.cleanup()

    def controller(self, backend=None, evaluator=None, config=None):
        config = config or self.config
        return Controller(config, self.root, backend or SyntheticBackend(), evaluator or SyntheticEvaluator(config["task"]["shape_ids"]))

    def cold_config(self, agent_calls):
        self.config.update(initial_candidates=[], initialization={"from_scratch": True, "generated_candidates": 0})
        self.config["limits"]["max_agent_calls"] = agent_calls
        return validate_config(self.config, self.base)

    def timed_config(self, workflow):
        cfg = self.cold_config(agent_calls=1)
        cfg["limits"] = {"mode": "time_only", "max_active_seconds": 7200}
        cfg["search"]["workflow"] = workflow
        return validate_config(cfg, self.base)

    def test_time_only_disallows_additional_numeric_budgets(self):
        cfg = self.timed_config("parent_search")
        for key in ("per_call_seconds", "max_tokens", "max_evaluations", "max_agent_calls", "max_wall_seconds"):
            mixed = copy.deepcopy(cfg)
            mixed["limits"][key] = 1
            with self.assertRaisesRegex(ValueError, "only max_active_seconds"):
                validate_config(mixed, self.base)

    def test_timed_single_session_excludes_queue_and_freezes_time_before_validation(self):
        clock = Clock()
        class Queued(SyntheticEvaluator):
            queued = 0
            def queue_seconds(self):
                return self.queued
            def evaluate(self, source_dir, record_dir, *, phase="search"):
                if phase == "search":
                    self.queued += 90000
                    clock.elapsed += 90005
                else:
                    clock.elapsed += 15
                return super().evaluate(source_dir, record_dir, phase=phase)
        class LongSession(SyntheticBackend):
            def generate(self, request):
                self.request = request
                result = super().generate(request)
                clock.elapsed += 7195
                result["usage"]["output_tokens"] = 3_000_000
                return result
        cfg = self.timed_config("single_session")
        ev, agent = Queued(cfg["task"]["shape_ids"]), LongSession()
        with patch("shape_harness.controller.time", clock):
            self.controller(agent, ev, cfg).run(phase="search")
            state = read_json(self.root / "state.json")
            self.assertEqual(state["stop_reason"], "active_time_cap")
            self.assertEqual(state["search_active_seconds"], 7200)
            self.assertEqual(state["search_queue_seconds"], 90000)
            self.assertEqual(state["evaluations"][0]["search_active_seconds"], 5)
            self.assertEqual(state["used"]["agent_calls"], 1)
            self.assertGreater(state["used"]["budget_tokens"], 3_000_000)
            self.assertTrue(agent.request["continue_same_thread"])
            self.assertEqual(agent.request["max_seconds"], 7200)
            self.assertNotIn("max_tokens", agent.request)
            self.assertNotIn("max_wall_seconds", agent.request)
            clock.elapsed += 100000  # Batch barrier / offline interval.
            self.controller(agent, ev, cfg).run(phase="finalize", resume=True)
            final = read_json(self.root / "state.json")
        self.assertEqual(final["status"], "complete")
        self.assertEqual(final["search_active_seconds"], 7200)
        self.assertEqual(final["active_seconds"], 7245)
        self.assertEqual(final["queue_seconds"], 90000)

    def test_quick_check_is_recorded_separately_and_cannot_admit_a_candidate(self):
        config = self.timed_config("parent_search")
        shape = config["task"]["shape_ids"][0]
        workload = "12345678-1234-1234-1234-123456789abc"
        config["task"]["workloads"] = {shape: [workload]}
        config["evaluator"].update(quick_check=True, search_seeds=[0, 1, 2])

        class CheckEvaluator(SyntheticEvaluator):
            def check(self, source, record, shape_id, uuid):
                self.selection = shape_id, uuid
                return {"status": "ok", "all_pass": True, "latencies_us": {shape_id: 2.0}, "gpu_seconds": 1.2}

        evaluator = CheckEvaluator(config["task"]["shape_ids"])
        controller = self.controller(evaluator=evaluator, config=config)
        self.root.mkdir()
        controller._prepare(resume=False)
        source = self.base / "checking-source"
        source.mkdir()
        (source / "candidate.py").write_text("# correctness-only candidate\n", encoding="utf-8")
        self.assertEqual(controller._check(source, "a000001", shape, "other")["status"], "error")
        result = controller._check(source, "a000001", shape, workload)
        self.assertTrue(result["all_pass"])
        self.assertNotIn("latencies_us", result)
        self.assertEqual(evaluator.selection, (shape, workload))
        state = read_json(self.root / "state.json")
        self.assertEqual(state["checks"][0]["gpu_seconds"], 1.2)
        self.assertEqual(state["used"]["quick_check_calls"], 1)
        self.assertEqual(state["used"]["evaluations"], 0)
        self.assertEqual(state["candidates"], [])

    def test_timed_parent_search_can_exceed_six_calls_and_rejects_late_result(self):
        clock = Clock()
        class TimedEvaluator(SyntheticEvaluator):
            def evaluate(self, source_dir, record_dir, *, phase="search"):
                if phase == "search":
                    clock.elapsed += 1000 if clock.elapsed < 7000 else 201
                return super().evaluate(source_dir, record_dir, phase=phase)
        class Episodes(SyntheticBackend):
            remaining = []
            def generate(self, request):
                self.remaining.append(request["max_seconds"])
                if request["continue_same_thread"]:
                    raise AssertionError("Expected independently selected parents")
                return super().generate(request)
        cfg = self.timed_config("parent_search")
        agent = Episodes()
        with patch("shape_harness.controller.time", clock):
            self.controller(agent, TimedEvaluator(cfg["task"]["shape_ids"]), cfg).run()
        state = read_json(self.root / "state.json")
        self.assertEqual(state["used"]["agent_calls"], 8)
        self.assertEqual(agent.remaining, [7200, 6200, 5200, 4200, 3200, 2200, 1200, 200])
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["stop_reason"], "active_time_cap")
        self.assertEqual(state["evaluations"][7]["status"], "timeout")
        self.assertEqual(state["evaluations"][7]["search_active_seconds"], 7201)
        self.assertNotIn(state["evaluations"][7]["source_sha256"], {c["source_sha256"] for c in state["candidates"]})

    def test_parent_search_can_archive_an_unmeasured_draft_without_evaluating_it(self):
        class LeavesDraft(SyntheticBackend):
            def __init__(self, clock):
                self.clock = clock
                self.remaining = []

            def generate(self, request):
                source = Path(request["workspace"]) / "candidate"
                self.remaining.append(request["max_seconds"])
                if len(self.remaining) == 1:
                    self.result = super().generate(request)  # Candidate X is evaluated through the real file IPC.
                    self.measured_hash = bundle_hash(source)
                    (source / "candidate.py").write_text("# Unmeasured draft Y\n", encoding="utf-8")
                    self.draft_hash = bundle_hash(source)
                    self.clock.elapsed = 120
                else:
                    self.inherited_hash = bundle_hash(source)
                    self.clock.elapsed = 7200
                return {**self.result, "thread_id": f"synthetic-{len(self.remaining)}"}

        for enabled in (False, None):
            with self.subTest(auto_evaluate_submission=enabled):
                clock = Clock()
                cfg = self.timed_config("parent_search")
                if enabled is not None:
                    cfg["search"]["auto_evaluate_submission"] = enabled
                cfg = validate_config(cfg, self.base)
                agent = LeavesDraft(clock)
                root = self.root / ("explicit-only" if enabled is False else "legacy")
                evaluator = SyntheticEvaluator(cfg["task"]["shape_ids"])
                with patch("shape_harness.controller.time", clock):
                    result = Controller(cfg, root, agent, evaluator).run(phase="search")
                self.assertEqual(result["status"], "awaiting_validation")
                self.assertEqual(agent.remaining, [7200, 7080])
                self.assertNotEqual(agent.measured_hash, agent.draft_hash)
                draft = root / "agent_calls/a000001"
                self.assertEqual(bundle_hash(draft / "agent_submission"), agent.draft_hash)
                self.assertEqual(read_json(draft / "submission-manifest.json")["sha256"], agent.draft_hash)
                state = read_json(root / "state.json")
                expected = [agent.measured_hash] if enabled is False else [agent.measured_hash, agent.draft_hash]
                self.assertEqual([row["source_sha256"] for row in state["evaluations"]], expected)
                self.assertEqual([row["source_sha256"] for row in state["candidates"]], expected)
                self.assertEqual({path.name for path in (root / "archive").iterdir()}, set(expected))
                if enabled is False:
                    self.assertEqual(agent.inherited_hash, agent.measured_hash)
                    self.assertEqual(bundle_hash(root / "selected/source"), agent.measured_hash)

    def test_implementation_only_search_deduplicates_notes_and_passes_required_files_to_parent(self):
        clock = Clock()
        cfg = self.timed_config("parent_search")
        cfg["search"].update(implementation_only_bundle=True, auto_evaluate_submission=False)
        cfg = validate_config(cfg, self.base)
        fixture = self
        expected_files = {"candidate.py", "bundle.json", "synthetic.json"}

        class WritesNotes(SyntheticBackend):
            def generate(self, request):
                workspace = Path(request["workspace"])
                source = workspace / "candidate"
                if workspace.name == "a000001":
                    atomic_json(source / "bundle.json", {"runtime_files": ["synthetic.json"]})
                    (source / "notes.md").write_text("First draft notes", encoding="utf-8")
                    (source / "benchmark.log").write_text("Benchmark log", encoding="utf-8")
                    atomic_json(source / "evaluations.json", {"observations": ["not a runtime file"]})
                    self.result = super().generate(request)
                    trace = Path(request["trace_dir"])
                    self.first_feedback = read_json(trace / "client.stdout")
                    (source / "notes.md").write_text("Updated draft notes", encoding="utf-8")
                    invoked = subprocess.run([sys.executable, "evaluate.py"], cwd=workspace,
                                             capture_output=True, text=True, timeout=15)
                    fixture.assertEqual(invoked.returncode, 0, invoked.stdout + invoked.stderr)
                    self.repeat_feedback = json.loads(invoked.stdout)
                    clock.elapsed = 120
                    return self.result
                fixture.assertEqual(workspace.name, "a000002")
                fixture.assertEqual({path.name for path in source.iterdir()}, expected_files)
                fixture.assertEqual(read_json(source / "bundle.json"), {"runtime_files": ["synthetic.json"]})
                fixture.assertIn("parent_performance_us", read_json(workspace / "task.json"))
                clock.elapsed = 7200
                return {**self.result, "thread_id": "synthetic-2"}

        agent = WritesNotes()
        with patch("shape_harness.controller.time", clock):
            result = self.controller(agent, config=cfg).run()

        self.assertEqual(result["status"], "complete")
        self.assertTrue(agent.first_feedback["all_pass"])
        self.assertFalse(agent.first_feedback["duplicate_source"])
        self.assertTrue(agent.repeat_feedback["duplicate_source"])
        self.assertEqual(agent.first_feedback["candidate_id"], agent.repeat_feedback["candidate_id"])
        state = read_json(self.root / "state.json")
        self.assertEqual(len(state["candidates"]), 1)
        candidate = state["candidates"][0]
        digest = candidate["source_sha256"]
        self.assertEqual(state["agent_calls"][1]["parent_id"], candidate["id"])
        searches = [row for row in state["evaluations"] if row["phase"] == "search"]
        self.assertEqual([row["source_sha256"] for row in searches], [digest, digest])
        self.assertEqual(state["used"]["evaluations"], 2 + cfg["validation"]["repetitions"])
        snapshots = [self.root / candidate["source_dir"], self.root / "selected/source",
                     self.root / "agent_calls/a000001/agent_submission"]
        snapshots.extend(self.root / row["record"] / "source" for row in state["evaluations"])
        for source in snapshots:
            with self.subTest(source=source):
                self.assertEqual({path.name for path in source.iterdir()}, expected_files)
                self.assertEqual(bundle_hash(source, implementation_only=True), digest)
        first_workspace = self.root / "workspaces/a000001/candidate"
        self.assertEqual((first_workspace / "notes.md").read_text(encoding="utf-8"), "Updated draft notes")
        self.assertTrue((first_workspace / "benchmark.log").is_file())
        self.assertTrue((first_workspace / "evaluations.json").is_file())
        self.assertTrue((self.root / searches[0]["record"] / "outcome.json").is_file())
        self.assertTrue((self.root / "agent_calls/a000001/trace/client.stdout").is_file())

    def test_timed_single_session_early_backend_exit_is_not_a_completed_run(self):
        cfg = self.timed_config("single_session")
        with self.assertRaisesRegex(RuntimeError, "ended before"):
            self.controller(config=cfg).run()
        self.assertEqual(read_json(self.root / "state.json")["used"]["agent_calls"], 1)
        self.assertFalse((self.root / "final.json").exists())

    def test_native_goal_omits_an_oversize_inline_shape_table_only(self):
        cfg = self.timed_config("single_session")
        controller = self.controller(config=cfg)
        short_prompt = controller._prompt(None, None)
        objective = "Improve for the allocated time"
        cfg["agent"]["native_goal"] = objective
        self.assertEqual(controller._prompt(None, None), short_prompt)

        shape_ids = [f"shape-{index}" for index in range(80)]
        cfg["task"].update(shape_ids=shape_ids, reference_us=dict.fromkeys(shape_ids, 100),
                           weights=dict.fromkeys(shape_ids, 1 / len(shape_ids)))
        compact = controller._prompt(None, None)
        self.assertLessEqual(len("\n\n".join((compact.strip(), objective))), 4000)
        self.assertIn(cfg["task"]["description"], compact)
        self.assertIn("See task.json for the frozen operator interface, shape list, reference latencies and weights.", compact)
        del cfg["agent"]["native_goal"]
        full = controller._prompt(None, None)
        before, table = full.split("\n\nPer-shape frozen reference measurements (microseconds):\n\n")
        self.assertEqual(compact, before)
        self.assertEqual(list(json.loads(table)), shape_ids)

    def test_goal_run_profiles_and_records_advisory_recommendation_without_extra_evaluation(self):
        clock = Clock()
        cfg = self.timed_config("single_session")
        doc = self.base / "ref.md"
        doc.write_text("Offline toolchain fixture", encoding="utf-8")
        cfg["agent"].update(backend="codex", model="fixture", effort="medium",
                            native_goal="Improve for the allocated time", documentation=str(doc))
        cfg["evaluator"].update(kind="command", global_gpu_lock=str(self.base / "gpu.lock"),
                                command=[sys.executable], search_seeds=[0, 1], final_seeds=[101],
                                diagnostics=True, profile={"ncu": str(self.base / "fake-ncu")})
        cfg = validate_config(cfg, self.base)

        class FixtureEvaluator(SyntheticEvaluator):
            queued = 0

            def queue_seconds(self):
                return self.queued

            def profile(self, source, record, shape):
                self.queued += 10
                clock.elapsed += 14
                report = "Process ID,Kernel Name,Metric Name,Metric Unit,Metric Value,Optional\n"
                if shape == "small":
                    report += "47,k,Duration,us,3.5\n"
                (record / "profile.csv").write_text(report, encoding="utf-8")
                return {"status": "ok", "profile_status": "collected", "all_pass": True,
                        "queue_seconds": 10, "gpu_seconds": 4, "error": None}

        case = self

        class FixtureGoal(SyntheticBackend):
            def generate(self, request):
                case.assertEqual(request["native_goal"], cfg["agent"]["native_goal"])
                case.assertFalse(request["continue_same_thread"])
                result = super().generate(request)
                workspace = Path(request["workspace"])
                case.assertEqual((workspace / "toolchain.md").read_bytes(), doc.read_bytes())
                feedback = read_json(Path(request["trace_dir"]) / "client.stdout")
                candidate = feedback["candidate_id"]

                def call(*args):
                    completed = subprocess.run([sys.executable, "evaluate.py", *args], cwd=workspace,
                                               capture_output=True, text=True, timeout=8)
                    return completed.returncode, json.loads(completed.stdout)

                code, invalid = call("profile", "--shape", "outside")
                case.assertEqual(code, 1)
                case.assertEqual(invalid["error"], "Profile requires one assigned shape")
                code, profile = call("profile", "--shape", "small")
                case.assertEqual(code, 0)
                case.assertEqual(profile["profile_csv_status"], "generated")
                case.assertEqual((workspace / profile["profile_csv"]).read_text(encoding="utf-8"),
                                 "Kernel Name,Metric Name,Metric Unit,Metric Value,Optional\nk,Duration,us,3.5,\n")
                code, failed_csv = call("profile", "--shape", "large")
                case.assertEqual(code, 1)
                case.assertEqual(failed_csv["profile_status"], "collected")
                case.assertEqual(failed_csv["profile_csv_status"], "generation_failed")
                case.assertIn("artifact_error", failed_csv)
                case.assertNotIn("profile_csv", failed_csv)
                case.assertEqual(call("recommend", candidate)[0], 0)
                (workspace / "candidate/candidate.py").write_text("# Unmeasured draft", encoding="utf-8")
                return {**result, "stop_reason": "goal_complete"}

        with patch("shape_harness.controller.time", clock):
            self.controller(FixtureGoal(), FixtureEvaluator(cfg["task"]["shape_ids"]), cfg).run(phase="search")
        state = read_json(self.root / "state.json")
        self.assertEqual(state["stop_reason"], "goal_complete")
        self.assertEqual(state["used"]["evaluations"], 1)
        self.assertEqual(state["used"]["profile_calls"], 2)
        self.assertEqual(state["profiles"][0]["search_active_seconds"], 4)
        self.assertEqual([row["profile_csv_status"] for row in state["profiles"]], ["generated", "generation_failed"])
        self.assertEqual(state["search_queue_seconds"], 20)
        self.assertEqual(state["agent_recommendation"]["candidate_id"], state["selected_id"])
        archived_draft = self.root / "agent_calls/a000001/agent_submission/candidate.py"
        self.assertEqual(archived_draft.read_text(encoding="utf-8"), "# Unmeasured draft")

    def test_diagnostics_preserve_partial_timing_and_failed_output_without_other_seeds(self):
        raw = {"shapes": {
            "small": {"all_pass": True, "candidate": {"median_us": 6, "samples_us": [5, 7]},
                      "reference": {"median_us": 12}, "speedup": 2},
            "large": {"all_pass": False, "checks": [
                {"seed": 0, "all_pass": False, "inputs_unchanged": True,
                 "outputs": [{"pass": True}, {"pass": False, "max_abs_error": .01, "atol": .0002, "rtol": .002}]},
                {"seed": 101, "all_pass": False, "outputs": []}]}}}
        diagnostics = evaluation_diagnostics({"raw_result": raw}, ("small", "large"), [0, 1], ["output", "new_state"])
        self.assertEqual(diagnostics["shapes"]["small"]["candidate"]["samples_us"], [5, 7])
        failed = diagnostics["shapes"]["large"]
        self.assertEqual(failed["unchecked_seeds"], [1])
        self.assertEqual(failed["checks"][0]["outputs"][1]["output"], "new_state")
        self.assertEqual(len(failed["checks"]), 1)

    def test_time_only_evaluations_limited_by_time_with_no_request_count_limit(self):
        clock = Clock()
        cfg = self.timed_config("single_session")
        ctl = self.controller(config=cfg)
        source = self.base / "seeds/balanced"
        self.root.mkdir()
        with patch("shape_harness.controller.time", clock):
            ctl._prepare(False)
            for _ in range(25):
                ctl._evaluation(source, parent_id=None, family_id="test", episode_id="a000001")
            clock.elapsed = 7200
            with self.assertRaisesRegex(BudgetExceeded, "Time budget"):
                ctl._evaluation(source, parent_id=None, family_id="test", episode_id="a000001")
        self.assertEqual(ctl.state["used"]["evaluations"], 25)
        self.assertEqual(len(ctl.state["candidates"]), 1)

    def test_time_only_resume_reconciles_elapsed_time_before_settlement(self):
        clock = Clock()
        class LongSession(SyntheticBackend):
            calls = 0
            def generate(self, request):
                self.calls += 1
                result = super().generate(request)
                clock.elapsed += 7201
                return result
        cfg = self.timed_config("single_session")
        agent = LongSession()
        ctl = self.controller(agent, config=cfg)
        self.root.mkdir()
        with patch("shape_harness.controller.time", clock):
            ctl._prepare(False)
            with patch.object(ctl, "_settle_agent", side_effect=RuntimeError("simulated interruption")):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    ctl._run_episode()
            self.assertEqual(read_json(self.root / "state.json")["active_seconds"], 0)
            clock.elapsed += 20000  # Offline between loss and explicit resume.
            self.controller(agent, config=cfg).run(resume=True)
        state = read_json(self.root / "state.json")
        self.assertEqual(state["search_active_seconds"], 7201)
        self.assertEqual(state["stop_reason"], "active_time_cap")
        self.assertEqual(agent.calls, 1)
        self.assertEqual(state["status"], "complete")

    def test_from_scratch_is_explicit_and_excludes_seeded_initialization(self):
        self.config["initial_candidates"] = []
        with self.assertRaisesRegex(ValueError, "At least one initial source"):
            validate_config(self.config, self.base)
        self.config["initialization"]["from_scratch"] = True
        with self.assertRaisesRegex(ValueError, "zero generated_candidates"):
            validate_config(self.config, self.base)
        self.config["initialization"]["generated_candidates"] = 0
        self.config["initial_candidates"] = [{"source_dir": "seeds/balanced"}]
        with self.assertRaisesRegex(ValueError, "empty initial_candidates"):
            validate_config(self.config, self.base)

    def test_cold_start_uses_empty_source_directory_and_charged_ipc(self):
        test = self
        class Inspect(SyntheticBackend):
            def generate(self, request):
                workspace = Path(request["workspace"])
                task = read_json(workspace / "task.json")
                test.assertEqual(list((workspace / "candidate").iterdir()), [])
                test.assertNotIn("parent_performance_us", task)
                test.assertNotIn("parent_us", request["prompt"])
                test.assertIn("from scratch", request["prompt"])
                test.assertEqual(task["weights"], test.config["task"]["weights"])
                test.assertEqual(task["reference_us"], test.config["task"]["reference_us"])
                return super().generate(request)
        cfg = self.cold_config(agent_calls=1)
        self.assertEqual(self.controller(Inspect(), config=cfg).run()["status"], "complete")
        state = read_json(self.root / "state.json")
        self.assertEqual(state["used"]["agent_calls"], 1)
        self.assertEqual(state["used"]["budget_tokens"], 140)
        self.assertEqual(state["used"]["evaluations"], 1 + cfg["validation"]["repetitions"])
        self.assertIsNone(state["evaluations"][0]["parent_id"])
        self.assertEqual(state["evaluations"][0]["episode_id"], "a000001")
        decision = read_json(self.root / "agent_calls/a000001/decision.json")
        self.assertEqual((decision["policy"], decision["active_pool"], decision["probabilities"]), ("from_scratch", [], {}))

    def test_cold_start_retries_after_invalid_source_then_selects_a_parent(self):
        class IncorrectOnce(SyntheticEvaluator):
            def evaluate(self, source_dir, record_dir, *, phase="search"):
                result = super().evaluate(source_dir, record_dir, phase=phase)
                if Path(record_dir).name == "e000001":
                    result.update(status="incorrect", all_pass=False, latencies_us={})
                return result
        cfg = self.cold_config(agent_calls=3)
        self.controller(evaluator=IncorrectOnce(cfg["task"]["shape_ids"]), config=cfg).run()
        state = read_json(self.root / "state.json")
        first, second, third = state["agent_calls"]
        self.assertIsNone(first["parent_id"])
        self.assertIsNone(second["parent_id"])
        self.assertNotEqual(first["family_id"], second["family_id"])
        self.assertEqual(third["parent_id"], state["candidates"][0]["id"])
        self.assertEqual(third["family_id"], second["family_id"])
        self.assertEqual(state["used"]["evaluations"], 3 + cfg["validation"]["repetitions"])

    def test_cold_start_without_valid_candidate_is_terminal_on_resume(self):
        class Incorrect(SyntheticEvaluator):
            def evaluate(self, source_dir, record_dir, *, phase="search"):
                return {"status": "incorrect", "all_pass": False, "latencies_us": {}}
        cfg = self.cold_config(agent_calls=1)
        controller = self.controller(evaluator=Incorrect(cfg["task"]["shape_ids"]), config=cfg)
        self.assertEqual(controller.run(phase="search")["status"], "no_valid_candidate")
        final = read_json(self.root / "final.json")
        self.assertEqual(final["stop_reason"], "agent_call_cap")
        self.assertEqual(final["used"]["evaluations"], 1)
        self.assertIsNone(final["final_geomean_speedup"])
        self.assertIsNone(final["source_sha256"])
        self.assertFalse((self.root / "selected").exists())
        before = (self.root / "state.json").read_bytes()
        self.assertEqual(controller.run(resume=True)["status"], "no_valid_candidate")
        self.assertEqual((self.root / "state.json").read_bytes(), before)

    def test_complete_loop_uses_real_ipc_and_charges_initialization(self):
        result = self.controller().run()
        self.assertEqual(result["status"], "complete")
        state = read_json(self.root / "state.json")
        self.assertEqual(state["used"]["budget_tokens"], 560)
        self.assertEqual(state["used"]["evaluations"], 10)
        self.assertEqual(state["used"]["agent_calls"], 4)
        self.assertEqual(state["generated_count"], 1)
        self.assertEqual(len(state["validation"]), 3)
        self.assertTrue(read_json(self.root / "final.json")["synthetic"])
        self.assertEqual(bundle_hash(self.root / "selected/source"), read_json(self.root / "final.json")["source_sha256"])
        decision = read_json(self.root / "agent_calls/a000002/decision.json")
        self.assertNotIn("targets", decision)
        self.assertNotIn("target_shapes", decision)
        self.assertIn("probabilities", decision)
        prompt = (self.root / "agent_calls/a000002/prompt.txt").read_text()
        self.assertIn("does not assign a target shape", prompt)
        for shape in self.config["task"]["shape_ids"]:
            self.assertIn(shape, prompt)

    def test_final_evaluations_reserved_before_search(self):
        self.config["limits"]["max_evaluations"] = 6
        self.controller().run()
        state = read_json(self.root / "state.json")
        self.assertEqual(state["used"]["agent_calls"], 0)
        self.assertEqual(state["used"]["evaluations"], 6)
        self.assertEqual(state["stop_reason"], "search_evaluation_cap")

    def test_failed_import_counts_and_never_enters_pool(self):
        source = self.base / "seeds/small/synthetic.json"
        data = read_json(source); data["correct"] = False; atomic_json(source, data)
        self.config = load_config(self.path)
        self.config["limits"]["max_agent_calls"] = 0
        self.config["initialization"]["generated_candidates"] = 0
        self.controller().run()
        state = read_json(self.root / "state.json")
        self.assertEqual(state["used"]["evaluations"], 6)
        self.assertEqual(len(state["candidates"]), 2)
        self.assertFalse(state["evaluations"][1]["all_pass"])

    def test_completed_run_is_skipped_without_new_calls(self):
        self.controller().run()
        before = (self.root / "state.json").read_bytes()
        result = self.controller().run()
        self.assertTrue(result["completed_skipped"])
        self.assertEqual(before, (self.root / "state.json").read_bytes())

    def test_configuration_change_cannot_resume_or_replace_run(self):
        self.controller().run()
        changed = copy.deepcopy(self.config)
        changed["search"]["seed"] += 1
        with self.assertRaisesRegex(RuntimeError, "Configuration"):
            self.controller(config=changed).run(resume=True)

    def test_unknown_model_cost_stops_and_is_not_retried(self):
        class Unknown:
            calls = 0
            def generate(self, request):
                self.calls += 1
                return {"status": "error", "usage": None, "usage_known": False, "usage_complete": False}
        backend = Unknown()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.controller(backend).run()
        self.assertEqual(read_json(self.root / "state.json")["status"], "needs_recovery")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.controller(backend).run(resume=True)
        self.assertEqual(backend.calls, 1)

    def test_partial_run_requires_explicit_resume(self):
        ctl = self.controller()
        self.root.mkdir()
        ctl._prepare(False)
        with self.assertRaisesRegex(RuntimeError, "--resume"):
            self.controller().run()

    def test_interrupted_import_is_charged_once_and_not_retried(self):
        ctl = self.controller()
        self.root.mkdir(); ctl._prepare(False)
        state = read_json(self.root / "state.json")
        entry = {"id": "e000001", "record": "evaluations/e000001", "parent_id": None,
                 "family_id": "balanced", "phase": "search", "episode_id": None, "import_index": 0}
        (self.root / entry["record"]).mkdir(parents=True)
        state["pending_evaluations"] = [entry]
        state["used"]["evaluations"] = 1
        atomic_json(self.root / "state.json", state)
        self.controller().run(resume=True)
        state = read_json(self.root / "state.json")
        self.assertEqual(state["evaluations"][0]["status"], "interrupted_unknown_result")
        self.assertEqual(state["imported_count"], 3)
        self.assertEqual(sum(e.get("import_index") == 0 for e in state["evaluations"]), 1)

    def test_postprocessing_resume_does_not_repeat_model_or_charge(self):
        class Counting(SyntheticBackend):
            count = 0
            def generate(self, request):
                self.count += 1
                return super().generate(request)
        class Crash(Controller):
            def _postprocess(self, pending):
                raise RuntimeError("injected crash after token settlement")
        backend = Counting()
        self.config["limits"]["max_agent_calls"] = 1
        with self.assertRaisesRegex(RuntimeError, "injected"):
            Crash(self.config, self.root, backend, SyntheticEvaluator(self.config["task"]["shape_ids"])).run()
        self.controller(backend).run(resume=True)
        state = read_json(self.root / "state.json")
        self.assertEqual(backend.count, 1)
        self.assertEqual(state["used"]["budget_tokens"], 140)
        self.assertEqual(state["postprocess_pending"], [])
        self.assertTrue((self.root / "agent_calls/a000001/submission-manifest.json").exists())

    def test_final_failure_does_not_trigger_reselection(self):
        class FailFinal(SyntheticEvaluator):
            def evaluate(self, source_dir, record_dir, *, phase="search"):
                result = super().evaluate(source_dir, record_dir, phase=phase)
                if phase == "final":
                    result.update(status="incorrect", all_pass=False, latencies_us={})
                return result
        result = self.controller(evaluator=FailFinal(self.config["task"]["shape_ids"])).run()
        self.assertEqual(result["status"], "validation_failed")
        state = read_json(self.root / "state.json")
        self.assertEqual(len(state["validation"]), 3)
        self.assertEqual(state["selected_id"], read_json(self.root / "selection.json")["candidate"]["id"])
        self.assertIsNone(read_json(self.root / "final.json")["final_geomean_speedup"])

    def test_evaluator_watchdog_limits_non_agent_stages(self):
        clock = Clock()

        class Slow(SyntheticEvaluator):
            def __init__(self, shapes):
                super().__init__(shapes)
                self.cancelled = threading.Event()
            def cancel(self):
                self.cancelled.set()
            def reset_cancelled(self):
                self.cancelled.clear()
            def evaluate(self, source_dir, record_dir, *, phase="search"):
                clock.elapsed = 1
                if not self.cancelled.wait(3):
                    raise AssertionError("The evaluator was not cancelled at the deadline")
                return {"status": "error", "all_pass": False, "latencies_us": {}, "error": "cancelled"}
        self.config["limits"]["max_active_seconds"] = 0.12
        with patch("shape_harness.controller.time", clock), self.assertRaisesRegex(RuntimeError, "Time budget"):
            self.controller(evaluator=Slow(self.config["task"]["shape_ids"])).run()
        state = read_json(self.root / "state.json")
        self.assertEqual(state["evaluations"][0]["status"], "timeout")
        self.assertEqual(state["pending_evaluations"], [])

    def test_token_overrun_is_recorded_and_stops_new_calls(self):
        self.config["limits"]["max_tokens"] = 100
        result = self.controller().run()
        self.assertEqual(result["status"], "complete")
        state = read_json(self.root / "state.json")
        self.assertEqual(state["used"]["agent_calls"], 1)
        self.assertEqual(state["used"]["budget_tokens"], 140)
        self.assertTrue(state["agent_calls"][0]["token_reservation_exceeded"])
        self.assertEqual(state["stop_reason"], "token_cap")

    def test_normalized_configuration_is_idempotent(self):
        first = validate_config(self.config, self.base)
        second = validate_config(first, self.base)
        self.assertEqual(first, second)

    def test_changed_initial_source_is_detected(self):
        (self.base / "seeds/balanced/candidate.py").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "Initial source changed"):
            self.controller().run()

    def test_search_phase_freezes_selection_before_separate_finalization(self):
        result = self.controller().run(phase="search")
        self.assertEqual(result["status"], "awaiting_validation")
        before = read_json(self.root / "state.json")
        self.assertEqual(before["validation"], [])
        self.assertTrue((self.root / "selected/source/candidate.py").exists())
        result = self.controller().run(resume=True, phase="finalize")
        self.assertEqual(result["status"], "complete")
        after = read_json(self.root / "state.json")
        self.assertEqual(before["used"]["agent_calls"], after["used"]["agent_calls"])
        self.assertEqual(before["selected_id"], after["selected_id"])
        self.assertEqual(after["used"]["evaluations"] - before["used"]["evaluations"], 3)


if __name__ == "__main__":
    unittest.main()
