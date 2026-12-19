"""CPU regression checks for cancellation and recovery from a durable close."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest

from gdn import cpu_config
from planner import configure_planner
from planner_controller import PlannerRun
from standalone import Execution
from shape_harness.storage import atomic_json, read_json


class WorkerLifecycleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="worker-close-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def config(self, scenario):
        config = cpu_config({"active_seconds": 25, "wall_seconds": 40, "noncached_tokens": 3000}, scenario)
        config["evaluator"]["global_gpu_lock"] = str(self.root / "gpu.lock")
        return config

    def test_operator_interrupt_waits_for_accounting_and_keeps_rejected_submission(self):
        work = self.root / "cancelled"
        worker = Execution(self.config("token-limit"), work, initial=None, refs=[], instruction=None)
        cancelled = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            attempt = pool.submit(worker.run, finalize=False, cancelled=cancelled)
            try:
                protocol = work / "trace/protocol.jsonl"
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    if protocol.exists() and '"thread/tokenUsage/updated"' in protocol.read_text(encoding="utf-8"):
                        break
                    time.sleep(0.025)
                else:
                    self.fail("Fixture did not reach an active turn")
            finally:
                cancelled.set()
            state = attempt.result(timeout=8)
        self.assertEqual(state["status"], "interrupted")
        self.assertEqual(state["stop_reason"], "operator_interrupt")
        self.assertEqual(state["agent_result"]["budget_tokens"], 130)
        self.assertTrue(state["agent_result"]["usage_complete"])
        self.assertFalse((work / "final.json").exists())
        attempts = worker.archive.all()
        # The bridge can close before the cancelled tool has sent its request.
        self.assertTrue(all(row["evaluation_id"] is None for row in attempts))

    def test_resume_settles_worker_from_durable_close_without_rerunning(self):
        config = self.config("planner")
        config["planner"] = {"mode": "p0", "max_workers": 1}
        configure_planner(config, self.root)
        path = self.root / "recover"
        controller = PlannerRun(config, path)
        path.mkdir()
        controller.prepare(False)
        self.assertTrue(controller.begin_round())
        round_data = controller.state["round"]
        task = {"instruction": "Fixture assignment", "base_id": None, "reference_ids": []}
        pending = {"task_id": "r000001-t001", "round_id": "r000001", "task": task,
                   "record": "workers/r000001-t001", "budget": config["budget"], **task}
        controller.state["pending_workers"] = [pending]
        controller.save()
        controller.start_worker(round_data, pending, Event())
        directory = path / pending["record"]
        execution_path = directory / "execution.json"
        state = read_json(execution_path)
        self.assertEqual(state["status"], "episode_complete")
        state.update(ended_at=None, status="running")
        atomic_json(execution_path, state)
        trace = (directory / "trace/protocol.jsonl").read_bytes()
        restarted = PlannerRun(config, path)
        self.assertTrue(restarted.prepare(True))
        self.assertFalse(restarted.state["pending_workers"])
        self.assertEqual(restarted.state["used"]["budget_tokens"], 130)
        self.assertEqual(len(restarted.archive.all()), 1)
        self.assertTrue(read_json(execution_path)["recovered_from_closed_bridge"])
        self.assertEqual((directory / "trace/protocol.jsonl").read_bytes(), trace)
        receipt = restarted.archive.all()[0]
        evidence = restarted.archive.evidence / receipt["submission_id"] / "diagnostics.json"
        evidence.unlink()
        raw = restarted.archive.raw_evidence(receipt["evaluation_id"])
        self.assertEqual(raw["public_evidence_unavailable"], ["diagnostics.json"])
        self.assertTrue(Path(raw["evaluation"]["evaluation.json"]).is_file())
        self.assertEqual(PlannerRun(config, path).run(resume=True)["used"]["budget_tokens"], 260)

    def test_required_implementation_verdict_is_separate_from_correctness(self):
        config = self.config("scratch")
        config["task"]["require_implementation_check"] = True
        worker = Execution(config, self.root / "policy", initial=None, refs=[], instruction=None)
        worker.began = time.monotonic()
        for marker, result, eligible in (("", "implementation_unverified", False),
                                         ("# policy-fail", "implementation_failed", False),
                                         ("# policy-pass", "ok", True)):
            with self.subTest(marker=marker):
                (worker.candidate / "candidate.py").write_text(f"# fast\n{marker}\n", encoding="utf-8")
                receipt, _ = worker.measure("evaluate")
                self.assertTrue(receipt["numerical_pass"])
                self.assertEqual(receipt["status"], result)
                self.assertIs(receipt["qualified"], eligible)
        self.assertEqual(worker.finalize()["status"], "verified")


if __name__ == "__main__":
    unittest.main()
