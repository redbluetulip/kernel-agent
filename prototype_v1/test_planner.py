"""CPU acceptance for the Planner through the Standalone execution and Archive."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from gdn import cpu_config
from planner import configure_planner
from planner_controller import PlannerRun
from standalone import HERE
from shape_harness.storage import atomic_json, read_json


class PlannerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="proto-planner-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def config(self, mode, *, rounds=1, **options):
        config = cpu_config({"noncached_tokens": 3000, "active_seconds": 60, "wall_seconds": 120}, "planner")
        config["evaluator"]["global_gpu_lock"] = str(self.root / "fixture.lock")
        config["planner"] = {"mode": mode, "proposer_count": 2, "max_workers": 2, "max_rounds": rounds, **options}
        return config

    def cli(self, config, run):
        path = self.root / f"{run}.json"
        atomic_json(path, config)
        directory = self.root / run
        proc = subprocess.run([sys.executable, "-B", str(HERE / "standalone.py"),
                               "--config", str(path), "--run-dir", str(directory)],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["status"], "verified")
        return directory

    def assert_prompt_sent(self, call_dir, source):
        expected = source.read_bytes().decode("utf-8-sig")
        self.assertEqual((call_dir / "prompt.txt").read_bytes(), expected.encode("utf-8"))
        trace = call_dir / "trace/protocol.jsonl"
        events = map(json.loads, trace.read_text(encoding="utf-8").splitlines())
        actual = [event["message"]["params"]["input"][0]["text"] for event in events
                  if event["direction"] == "client" and event["message"].get("method") == "turn/start"]
        self.assertEqual(actual, [expected])

    def test_both_modes_use_real_cli_worker_and_finalization(self):
        prompt_dir = HERE / "prompts" / "planner"
        prompt_paths = {"single_planner": prompt_dir / "Single_Planner.txt",
                        "proposer": prompt_dir / "Proposer.txt", "integrator": prompt_dir / "Integrator.txt"}
        for mode, planning_roles in (("p0", ["single_planner"]), ("p1", ["proposer", "proposer", "integrator"])):
            with self.subTest(mode=mode):
                directory = self.cli(self.config(mode), mode)
                state = read_json(directory / "execution.json")
                self.assertEqual([call["role"] for call in state["calls"]], planning_roles)
                frozen = read_json(directory / "configuration.json")["planner"]["prompts"]
                self.assertEqual(frozen, {role: str(path) for role, path in prompt_paths.items()})
                for call in state["calls"]:
                    self.assert_prompt_sent(directory / call["record"], prompt_paths[call["role"]])
                self.assertEqual(state["used"]["budget_tokens"], 130 * (len(planning_roles) + 2))
                self.assertEqual(len(state["workers"]), 2)
                final = read_json(directory / "final.json")
                self.assertEqual(final["independent_verification"]["scope"]["seeds"], [101, 102])
                self.assertTrue((directory / final["delivery"]["path"] / "candidate.py").exists())
                self.assertIn(final["selected"]["submission_id"], state["workers"][1]["submission_ids"])
                self.assertIn("# fast", (directory / final["delivery"]["path"] / "candidate.py").read_text())
                for worker in state["workers"]:
                    branch = directory / worker["record"]
                    self.assertEqual(read_json(branch / "execution.json")["status"], "episode_complete")
                    self.assertFalse((branch / "final.json").exists())
                receipts = [read_json(path) for path in (directory / "archive/submissions").glob("*.json")]
                self.assertTrue(receipts)
                self.assertTrue(all(r["phase"] == "search" for r in receipts))

    def test_p1_shares_frozen_input_and_opens_new_round_after_workers(self):
        prompt = self.root / "role.md"
        prompt.write_text("TEST ONLY replacement from config", encoding="utf-8")
        config = self.config("p1", rounds=2, prompts={"proposer": str(prompt)})
        directory = self.cli(config, "history")
        calls = directory / "planning/r000001/calls"
        left = calls / "proposer-001"
        right = calls / "proposer-002"
        self.assertEqual((left / "context.json").read_bytes(), (right / "context.json").read_bytes())
        self.assert_prompt_sent(left, prompt)
        self.assert_prompt_sent(right, prompt)
        self.assertTrue((right / "trace/protocol.jsonl").exists())
        self.assertFalse((left / "workspace/evaluate.py").exists())
        plan = read_json(directory / "planning/r000001/plan.json")
        self.assertEqual([task["proposal_ids"] for task in plan["tasks"]], [["proposer-001:1"], []])
        first = read_json(directory / "workers/r000001-t001/execution.json")
        sibling = directory / "workers/r000001-t002/archive/submissions"
        self.assertFalse(any(read_json(path)["execution_id"] == first["execution_id"] for path in sibling.glob("*.json")))
        following = directory / "planning/r000002/view/archive/submissions"
        self.assertTrue(any(read_json(path)["execution_id"] == first["execution_id"] for path in following.glob("*.json")))
        self.assertFalse(any(read_json(path)["phase"] == "final" for path in following.glob("*.json")))

    def test_resume_reuses_completed_proposer_calls(self):
        class Pause(PlannerRun):
            def plan(self, round_data):
                self.propose(round_data)
                raise KeyboardInterrupt

        config = self.config("p1", max_workers=1)
        configure_planner(config, self.root)
        root = self.root / "recover"
        with self.assertRaises(KeyboardInterrupt):
            Pause(config, root).run()
        persisted = read_json(root / "execution.json")
        self.assertEqual([row["role"] for row in persisted["calls"]], ["proposer", "proposer"])
        with self.assertRaisesRegex(ValueError, "--resume"):
            PlannerRun(config, root).run()
        resumed = PlannerRun(config, root).run(resume=True)
        self.assertEqual(resumed["status"], "verified")
        self.assertEqual(resumed["calls"][:2], persisted["calls"])
        self.assertEqual(resumed["used"]["budget_tokens"], 520)
        self.assertEqual(PlannerRun(config, root).run()["used"], resumed["used"])

    def test_partial_proposer_failure_keeps_valid_peer_and_raw_evidence(self):
        class BadProposer(PlannerRun):
            def invoke(self, call):
                super().invoke(call)
                if call["slot"] == "proposer-002":
                    (self.root / call["record"] / "workspace/result.json").write_text('{"proposals":null}')

        config = self.config("p1", max_workers=1)
        configure_planner(config, self.root)
        root = self.root / "partial"
        result = BadProposer(config, root).run()
        self.assertEqual(result["status"], "verified")
        calls = root / "planning/r000001/calls"
        self.assertEqual(read_json(calls / "proposer-002/output.raw.json"), {"proposals": None})
        batches = read_json(calls / "integrator/context.json")["proposal_batches"]
        self.assertEqual([b["status"] for b in batches], ["completed", "invalid_output"])
        self.assertEqual(batches[1]["proposals"], [])


if __name__ == "__main__":
    unittest.main()
