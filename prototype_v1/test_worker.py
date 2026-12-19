"""CPU acceptance through Standalone, P0/P1, app-server protocol, and Archive IPC."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from gdn import cpu_config, fixture_ncu
from model_slots import model_slot
from planner import configure_planner
from planner_controller import PlannerRun
from standalone import Execution, HERE
from shape_harness.storage import atomic_json, read_json


FIXTURE = HERE / "fixtures" / "fake_worker.py"


class WorkerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="proto-worker-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def config(self, scenario):
        budget = {"noncached_tokens": 9000, "active_seconds": 120, "wall_seconds": 180}
        config = cpu_config(budget, "scratch")
        config["agent"]["command"] = [sys.executable, "-u", str(FIXTURE), scenario, str(self.root)]
        config["evaluator"]["global_gpu_lock"] = str(self.root / "fixture.lock")
        return config

    def run_cli(self, config, name, *args, expected=0):
        path, run = self.root / f"{name}.json", self.root / name
        atomic_json(path, config)
        command = [sys.executable, "-B", "-X", "utf8", str(HERE / "standalone.py"),
                   "--config", str(path), "--run-dir", str(run), *args]
        result = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=55)
        if result.returncode != expected:
            traces = {p.relative_to(run).as_posix(): p.read_text(encoding="utf-8", errors="replace")[-2500:]
                      for p in run.rglob("*.stderr.log")}
            worker_failures = {}
            for branch in (run / "workers").glob("*"):
                path = branch / "setup-error.json"
                if path.is_file():
                    worker_failures[branch.name] = read_json(path)
                elif (branch / "execution.json").is_file():
                    state = read_json(branch / "execution.json")
                    worker_failures[branch.name] = (state.get("status"), state.get("agent_result", {}).get("error"))
            self.fail(f"exit={result.returncode}, expected={expected}\n{result.stdout}\n{result.stderr}\n"
                      f"{worker_failures}\n{traces}")
        return run

    def archive(self, run, *args):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(HERE / "archive_store.py"),
                                 str(run), *args], capture_output=True, encoding="utf-8", timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def seed(self, name, marker):
        path = self.root / name
        path.mkdir()
        (path / "candidate.py").write_text(f"# fast\n# {marker}\ndef run(**kwargs):\n    return 1\n",
                                           encoding="utf-8")
        return path

    def protocol(self, episode):
        events = [json.loads(line) for line in (episode / "trace/protocol.jsonl").read_text(encoding="utf-8").splitlines()]
        return {row["message"]["method"]: row["message"]["params"] for row in events
                if row["direction"] == "client" and row["message"].get("method") in {"thread/start", "turn/start"}}

    def test_worker_prompt_and_provenance_through_real_ipc(self):
        config = self.config("worker-provenance")
        config["evaluator"]["profile"]["ncu"] = fixture_ncu(self.root / "fixture-config.json")
        fixed = self.root / "test-fixed.txt"
        fixed.write_text("TEST ONLY. Read WORKSPACE.md before using fixture tools.", encoding="utf-8")
        dynamic = self.root / "test-dynamic.txt"
        dynamic.write_text("Instruction=$instruction\nFiles=$task_file $inputs_file $workspace_file", encoding="utf-8")
        config["worker"] = {"prompts": {"fixed": fixed.name, "dynamic": dynamic.name}}
        initial = self.seed("starter", "starter marker")
        reference = self.seed("reference", "reference marker")
        instruction = "Preserve exact argument: 检验 $task_file"
        run = self.run_cli(config, "evidence", "--initial", str(initial), "--reference", str(reference),
                           "--instruction", instruction)

        prompt_bytes = (run / "prompt.txt").read_bytes()
        prompt = prompt_bytes.decode("utf-8")
        self.assertIn(fixed.read_text(encoding="utf-8"), prompt)
        self.assertIn(f"Instruction={instruction}\nFiles=task.json inputs.json WORKSPACE.md", prompt.replace("\r\n", "\n"))
        self.assertEqual(self.protocol(run)["turn/start"]["input"][0]["text"], prompt)
        manifest = read_json(run / "prompt-manifest.json")
        self.assertEqual(manifest["sha256"], hashlib.sha256(prompt_bytes).hexdigest())
        for role, file in (("fixed", fixed), ("dynamic", dynamic)):
            self.assertEqual(manifest["templates"][role]["sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
        inputs = read_json(run / "workspace/inputs.json")
        rows = [read_json(p) for p in (run / "archive/submissions").glob("*.json")]
        search = sorted((r for r in rows if r["phase"] == "search"), key=lambda r: r["submitted_at"])
        first, missing, broken, profile, retest = search
        self.assertEqual(first["source"]["initial_candidate"], inputs["initial"]["candidate_id"])
        self.assertIsNone(first["source"]["adjacent_snapshot"])
        self.assertIsNone(missing["candidate_id"])
        self.assertIsNone(missing["evaluation_id"])
        self.assertIsNone(self.archive(run, "show", missing["submission_id"])["source"])
        self.assertIn(missing["submission_id"], {r["submission_id"] for r in self.archive(run, "index")["attempts"]})
        self.assertEqual(broken["source"]["actual_edit_base"]["status"], "unknown")
        self.assertEqual(broken["source"]["adjacent_snapshot"]["submission_id"], first["submission_id"])
        self.assertEqual(profile["source"]["actual_edit_base"]["status"], "worker_declared")
        self.assertEqual(profile["source"]["actual_edit_base"]["candidate_id"], inputs["references"][0]["candidate_id"])
        self.assertEqual(profile["source"]["adjacent_snapshot"]["candidate_id"], broken["candidate_id"])
        self.assertTrue(retest["source"]["matches_archived_source"])
        self.assertEqual(retest["source"]["adjacent_snapshot"]["submission_id"], profile["submission_id"])
        raw = self.archive(run, "show", broken["evaluation_id"])
        self.assertEqual(raw["submission"]["submission_id"], broken["submission_id"])
        self.assertIn("def broken", (Path(raw["source"]) / "candidate.py").read_text(encoding="utf-8"))
        self.assertIn("protocol.jsonl", " ".join(map(str, raw["execution"].values())))
        self.assertTrue(raw["evaluation"])
        self.assertTrue(all(Path(path).is_file() for path in raw["evaluation"].values()))
        notes = Path(raw["execution"]["observations/worker-notes.md"])
        self.assertIn("retained reference refinement", notes.read_text(encoding="utf-8"))

    def test_p0_and_p1_dispatch_and_merge_isolated_parallel_episodes(self):
        for mode in ("p0", "p1"):
            with self.subTest(mode=mode):
                self.exercise_planner(mode)

    def exercise_planner(self, mode):
        config = self.config("worker-parallel")
        seed = self.seed(mode + "-initial", "planner seed")
        knowledge = self.root / "knowledge.json"
        atomic_json(knowledge, {"fixture": "frozen"})
        config["planner"] = {"mode": mode, "max_workers": 2, "max_rounds": 2, "knowledge_file": str(knowledge)}
        command = config["evaluator"]["command"]
        guard = self.root / (mode + ".evaluator-guard")
        config["evaluator"]["command"] = [sys.executable, str(FIXTURE), "guarded-eval", str(guard), *command[2:]]
        rendezvous = self.root / (mode + "-rendezvous")
        rendezvous.mkdir()
        config["agent"]["command"][-1] = str(rendezvous)
        run = self.run_cli(config, mode, "--initial", str(seed))
        state = read_json(run / "execution.json")
        self.assertEqual(state["status"], "verified")
        self.assertEqual(len(state["workers"]), 4)
        self.assertEqual(state["used"]["budget_tokens"], 130 * (len(state["workers"]) + len(state["calls"])))

        receipts = {r["submission_id"]: r for r in (read_json(p) for p in (run / "archive/submissions").glob("*.json"))}
        self.assertEqual(len(receipts), 4)
        self.assertGreater(sum(r["queue_seconds"] for r in receipts.values()), 0.05)
        self.assertEqual({r["phase"] for r in receipts.values()}, {"search"})
        self.assertFalse(guard.exists())
        for worker in state["workers"]:
            episode = run / worker["record"]
            protocol = self.protocol(episode)
            params = protocol["thread/start"]
            profile = params["config"]["permissions"][params["permissions"]]
            self.assertFalse(profile["network"]["enabled"])
            self.assertEqual(params["approvalPolicy"], "never")
            roots = {Path(p).resolve() for p in profile["filesystem"] if not p.startswith(":")}
            self.assertIn((episode / "workspace").resolve(), roots)
            self.assertIn((episode / "read-only").resolve(), roots)
            self.assertTrue(all(root.is_relative_to(episode.resolve()) for root in roots))
            self.assertFalse((episode / "final.json").exists())
            raw = self.archive(run, "show", worker["submission_ids"][0])
            self.assertTrue(any(str(episode) in path for path in raw["execution"].values()))
        final = read_json(run / "final.json")
        self.assertEqual(final["independent_verification"]["scope"]["seeds"], [101, 102])
        self.assertEqual(len(list((run / "verification/evaluations").iterdir())), 1)

    def test_search_gpu_budget_leaves_a_record_for_the_rejected_attempt(self):
        config = self.config("worker-gpu-budget")
        config["budget"]["gpu_seconds"] = 0.5
        command = config["evaluator"]["command"]
        config["evaluator"]["command"] = [sys.executable, str(FIXTURE), "guarded-eval",
                                          str(self.root / "gpu-budget.lock"), *command[2:]]
        run = self.run_cli(config, "budget", expected=1)
        self.assertEqual(read_json(run / "final.json")["status"], "no_qualified_candidate")
        rows = sorted((read_json(p) for p in (run / "archive/submissions").glob("*.json")),
                      key=lambda row: row["submitted_at"])
        first, second = rows
        self.assertIsNotNone(first["evaluation_id"])
        self.assertLess(first["gpu_seconds"], 3.0)
        self.assertFalse(first["qualified"])
        self.assertEqual(second["status"], "budget_exhausted")
        self.assertIsNone(second["evaluation_id"])
        self.assertEqual(first["candidate_id"], second["candidate_id"])

    def test_model_slot_cap_is_shared_between_processes(self):
        lock = self.root / "shared.lock"
        code = ("import sys; import standalone; from model_slots import model_slot\n"
                "with model_slot(sys.argv[1], 0.20) as (_, acquired): print(acquired)\n")
        command = [sys.executable, "-B", "-c", code, str(lock)]
        with ExitStack() as stack:
            for _ in range(3):
                self.assertTrue(stack.enter_context(model_slot(lock, 1))[1])
            result = subprocess.check_output(command, cwd=HERE, encoding="utf-8", timeout=5)
            self.assertEqual(result.strip(), "False")
        result = subprocess.check_output(command, cwd=HERE, encoding="utf-8", timeout=5)
        self.assertEqual(result.strip(), "True")

    def test_resume_does_not_mix_worker_prompt_versions(self):
        class PauseBeforePlanning(PlannerRun):
            def plan(self, round_data):
                raise KeyboardInterrupt

        config = self.config("worker-parallel")
        config["planner"] = {"mode": "p0"}
        configure_planner(config, self.root)
        fixed = self.root / "test-fixed.txt"
        fixed.write_text("Original", encoding="utf-8")
        config["worker"] = {"prompts": {"fixed": str(fixed)}}
        run = self.root / "paused"
        with self.assertRaises(KeyboardInterrupt):
            PauseBeforePlanning(config, run).run()
        fixed.write_text("Replaced", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Worker prompt templates changed"):
            PlannerRun(config, run).run(resume=True)
        self.assertFalse((run / "workers").exists())

    def test_failed_workspace_setup_does_not_discard_a_peers_receipt(self):
        budget = {"noncached_tokens": 3000, "active_seconds": 60, "wall_seconds": 120}
        config = cpu_config(budget, "planner")
        config["evaluator"]["global_gpu_lock"] = str(self.root / "fixture.lock")
        config["planner"] = {"mode": "p0", "max_workers": 2}
        configure_planner(config, self.root)

        def fail_first(config, root, **kwargs):
            if root.name == "r000001-t001":
                raise ValueError("Fixture workspace setup failure")
            return Execution(config, root, **kwargs)

        run = self.root / "setup-failure"
        with patch("planner_controller.Execution", side_effect=fail_first):
            state = PlannerRun(config, run).run()
        first, second = state["workers"]
        self.assertEqual(state["status"], "verified")
        self.assertEqual(first["status"], "setup_error")
        self.assertFalse(first["submission_ids"])
        self.assertTrue(second["submission_ids"])
        self.assertEqual(state["used"]["budget_tokens"], 260)
        self.assertEqual(read_json(run / "final.json")["selected"]["submission_id"], second["submission_ids"][0])


if __name__ == "__main__":
    unittest.main()
