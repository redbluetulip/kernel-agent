"""CPU integration of the production controller, Codex RPC, command evaluator, IPC.

Both executable endpoints are temporary local Python fixtures. No installed Codex,
model service, CUDA runtime, candidate code execution, or GPU is used in this test.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from .codex_backend import CodexBackend
from .config import validate_config
from .controller import Controller
from .evaluation import CommandEvaluator
from .storage import atomic_json, bundle_hash, read_json


_APP_SERVER = r'''
import json, pathlib, subprocess, sys
mode = sys.argv[1]
workspace = pathlib.Path.cwd()
episode = workspace.name
thread_id = 'cpu-fixture-' + episode
turn_id = 'turn-' + episode
turn_number = 0
received = []

def send(value):
    print(json.dumps(value), flush=True)

def usage(i, cached, out):
    send({'method':'thread/tokenUsage/updated','params':{
        'threadId':thread_id,'turnId':turn_id,
        'tokenUsage':{'total':{'inputTokens':i,'cachedInputTokens':cached,'outputTokens':out}}}})

for line in sys.stdin:
    message = json.loads(line)
    received.append(message)
    (workspace / 'fake-protocol-received.json').write_text(json.dumps(received), encoding='utf-8')
    method = message.get('method')
    if method == 'initialize':
        send({'id':message['id'],'result':{'userAgent':'CPU protocol fixture, not Codex'}})
    elif method == 'thread/start':
        send({'id':message['id'],'result':{'thread':{'id':thread_id},
             'model':message['params']['model'],
             'reasoningEffort':message['params']['config']['model_reasoning_effort']}})
    elif method == 'turn/start':
        turn_number += 1
        if mode == 'time_study':
            turn_id = episode + '-turn-' + str(turn_number)
        send({'id':message['id'],'result':{'turn':{'id':turn_id,'status':'inProgress'}}})
        if mode == 'time_study' and (turn_number > 1 or episode != 'a000001'):
            usage(1000000, 20, 60)
            continue  # Work until the real backend interrupts this turn at the search deadline.
        if mode != 'missing_usage':
            usage(40, 0, 10)
        task = json.loads((workspace / 'task.json').read_text(encoding='utf-8'))
        values = [60.0, 130.0, 100.0] if episode == 'a000001' else [70.0, 75.0, 80.0]
        fixture = {'cpu_test_only':True,'revision':episode,
                   'latencies_us':dict(zip(task['shape_ids'],values))}
        (workspace / 'candidate' / 'fixture.json').write_text(json.dumps(fixture), encoding='utf-8')
        (workspace / 'candidate' / 'candidate.py').write_text(
            '# CPU test fixture: never executed as a GPU kernel.\nREVISION = ' + repr(episode) + '\n',encoding='utf-8')
        client = subprocess.run([sys.executable, str(workspace / 'evaluate.py')],
                                capture_output=True, text=True, encoding='utf-8', timeout=12)
        (workspace / 'fake-evaluation-client.json').write_text(json.dumps({
             'returncode':client.returncode,'stdout':client.stdout,'stderr':client.stderr}),encoding='utf-8')
        feedback = json.loads(client.stdout)
        if mode != 'missing_usage':
            usage(120, 20, 50)
        passed = client.returncode == 0 and feedback.get('all_pass') is True
        send({'method':'turn/completed','params':{'threadId':thread_id,
             'turn':{'id':turn_id,'status':'completed' if passed else 'failed',
                     'error':None if passed else {'message':'CPU evaluator IPC failed'}}}})
    elif method == 'turn/interrupt':
        send({'id':message['id'],'result':{}})
        send({'method':'turn/completed','params':{'threadId':thread_id,
             'turn':{'id':turn_id,'status':'interrupted','error':None}}})
'''


_EVALUATOR = r'''
import argparse, hashlib, json, pathlib
parser = argparse.ArgumentParser()
parser.add_argument('--source',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--shapes',required=True)
parser.add_argument('--seeds',required=True)
parser.add_argument('--phase',required=True,choices=['search','final'])
parser.add_argument('--selection',required=True)
args = parser.parse_args()
source = pathlib.Path(args.source)
fixture = json.loads((source / 'fixture.json').read_text(encoding='utf-8'))
assert fixture['cpu_test_only'] is True
shapes = args.shapes.split(',')
seeds = list(map(int,args.seeds.split(',')))
assert set(shapes) == set(fixture['latencies_us'])
raw = {'mode':'evaluate','all_pass':True,'cpu_test_only':True,'phase':args.phase,
       'fixture_revision':fixture['revision'],'seeds':seeds,
       'shapes':{s:{'all_pass':True,'candidate':{'median_us':fixture['latencies_us'][s]}}
                 for s in shapes}}
if args.phase == 'final':
    # Fails the subprocess if selection was not frozen before final measurement.
    selection_path = pathlib.Path(args.selection)
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    assert selection['selected_before_final_validation'] is True
    raw['selection_seen_before_measurement'] = selection['candidate']['id']
    raw['selection_source_sha256'] = selection['candidate']['source_sha256']
    raw['selection_file_sha256'] = hashlib.sha256(selection_bytes).hexdigest()
pathlib.Path(args.output).write_text(json.dumps(raw),encoding='utf-8')
'''


class ProductionPathIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="shape-harness-full-protocol-")
        self.base = Path(self.temp.name)
        self.root = self.base / "run"
        self.shapes = ["small", "medium", "large"]
        self.seed = self.base / "seed"
        self.seed.mkdir()
        (self.seed / "candidate.py").write_text("# CPU fixture, never executed\nREVISION = 'seed'\n", encoding="utf-8")
        atomic_json(self.seed / "fixture.json", {"cpu_test_only": True, "revision": "seed",
                    "latencies_us": {s: 100.0 for s in self.shapes}})
        self.server = self.base / "fake_app_server.py"
        self.server.write_text(_APP_SERVER, encoding="utf-8")
        self.evaluator_script = self.base / "fake_evaluator.py"
        self.evaluator_script.write_text(_EVALUATOR, encoding="utf-8")
        self.config = validate_config({
            "version": 1,
            "task": {"id": "cpu-protocol-fixture", "description": "CPU ONLY: fabricated timing fixture for integration tests.",
                     "shape_ids": self.shapes, "reference_us": {s: 100 for s in self.shapes}},
            "initial_candidates": [{"source_dir": str(self.seed), "family_id": "fixture-seed"}],
            "initialization": {"generated_candidates": 0, "instructions": []},
            "search": {"policy": "shape_softmax", "capacity": 4, "seed": 7, "temperature": .25, "epsilon": .1},
            "limits": {"max_tokens": 2000, "max_evaluations": 5, "max_agent_calls": 2,
                       "per_call_tokens": 500, "per_call_evaluations": 1, "per_call_seconds": 10,
                       "max_active_seconds": 40, "max_wall_seconds": 60},
            "validation": {"repetitions": 2},
            "agent": {"backend": "codex", "model": "cpu-fake-model", "effort": "medium"},
            "evaluator": {"kind": "command", "global_gpu_lock": str(self.base / "cpu-fixture.lock"),
                          "timeout_seconds": 10, "queue_timeout_seconds": 10,
                          "search_seeds": [0, 1], "final_seeds": [101, 102],
                          "command": [sys.executable, str(self.evaluator_script),
                                      "--source", "{source_dir}", "--output", "{output}",
                                      "--shapes", "{shapes}", "--seeds", "{seeds}",
                                      "--phase", "{phase}", "--selection", str(self.root / "selection.json")]}
        }, self.base)

    def tearDown(self):
        self.temp.cleanup()

    def controller(self, mode="normal"):
        # Production wrappers, with explicit temporary Python argv at both ends.
        backend = CodexBackend([sys.executable, "-u", str(self.server), mode])
        evaluator = CommandEvaluator(self.config["evaluator"], self.shapes)
        return Controller(self.config, self.root, backend, evaluator)

    def test_two_optimization_rounds_through_rpc_ipc_command_and_final_freeze(self):
        result = self.controller().run()
        self.assertEqual(result["status"], "complete")
        state = read_json(self.root / "state.json")
        self.assertEqual(state["used"]["agent_calls"], 2)
        self.assertEqual(state["used"]["evaluations"], 5)  # seed + two IPC + two final
        self.assertEqual(state["used"]["input_tokens"], 240)
        self.assertEqual(state["used"]["cached_input_tokens"], 40)
        self.assertEqual(state["used"]["output_tokens"], 100)
        self.assertEqual(state["used"]["budget_tokens"], 300)
        self.assertEqual(state["pending_evaluations"], [])
        self.assertIsNone(state["pending_call"])
        self.assertEqual(state["postprocess_pending"], [])
        self.assertEqual(len(state["candidates"]), 3)
        self.assertEqual(len(state["validation"]), 2)

        by_id = {c["id"]: c for c in state["candidates"]}
        for candidate in by_id.values():
            self.assertEqual(bundle_hash(self.root / candidate["source_dir"]), candidate["source_sha256"])
        for index in (1, 2):
            ident = f"a{index:06d}"
            record = self.root / "agent_calls" / ident
            workspace = self.root / "workspaces" / ident
            decision = read_json(record / "decision.json")
            self.assertIn(decision["parent_id"], by_id)
            self.assertNotIn("targets", decision)
            self.assertNotIn("target_shapes", decision)
            self.assertNotIn("target_shape", decision)
            task = read_json(workspace / "task.json")
            self.assertEqual(task["parent_performance_us"], by_id[decision["parent_id"]]["latencies_us"])
            messages = read_json(workspace / "fake-protocol-received.json")
            turn = next(m["params"] for m in messages if m.get("method") == "turn/start")
            prompt = turn["input"][0]["text"]
            self.assertIn("does not assign a target shape", prompt)
            self.assertTrue(all(s in prompt for s in self.shapes))
            self.assertFalse(turn["sandboxPolicy"]["networkAccess"])
            feedback = read_json(workspace / "fake-evaluation-client.json")
            self.assertEqual(feedback["returncode"], 0)
            self.assertTrue(json.loads(feedback["stdout"])["all_pass"])
            self.assertFalse(read_json(workspace / ".harness-ipc/state.json")["active"])
            usage = read_json(record / "trace/backend-result.json")
            self.assertTrue(usage["usage_known"] and usage["usage_complete"])
            self.assertEqual(usage["budget_tokens"], 150)
            self.assertEqual(usage["thread_id"], "cpu-fixture-" + ident)
            manifest = read_json(record / "submission-manifest.json")
            self.assertEqual(bundle_hash(record / "agent_submission"), manifest["sha256"])
            # The postprocessing path must recognize the already evaluated bytes.
            self.assertEqual(sum(e.get("episode_id") == ident for e in state["evaluations"]), 1)

        selection = read_json(self.root / "selection.json")
        final = read_json(self.root / "final.json")
        self.assertEqual(state["selected_id"], selection["candidate"]["id"])
        self.assertEqual(final["source_sha256"], bundle_hash(self.root / "selected/source"))
        self.assertEqual(read_json(self.root / "selected/source/fixture.json")["revision"], "a000002")
        final_selection_hashes = set()
        for entry in state["evaluations"]:
            raw = read_json(self.root / entry["record"] / "evaluation.json")
            self.assertTrue(raw["cpu_test_only"])
            self.assertEqual(set(raw["shapes"]), set(self.shapes))
            if entry["phase"] == "final":
                self.assertEqual(raw["seeds"], [101, 102])
                self.assertEqual(raw["selection_seen_before_measurement"], state["selected_id"])
                self.assertEqual(raw["selection_source_sha256"], final["source_sha256"])
                final_selection_hashes.add(raw["selection_file_sha256"])
            else:
                self.assertEqual(raw["seeds"], [0, 1])
        self.assertEqual(len(final_selection_hashes), 1)
        frozen_state = (self.root / "state.json").read_bytes()
        self.assertTrue(self.controller().run()["completed_skipped"])
        self.assertEqual((self.root / "state.json").read_bytes(), frozen_state)

    def test_missing_usage_stops_real_chain_after_ipc_without_free_model_retry(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.controller("missing_usage").run()
        state = read_json(self.root / "state.json")
        self.assertEqual(state["status"], "needs_recovery")
        self.assertEqual(state["used"]["evaluations"], 2)  # Both seed and IPC work are retained.
        self.assertEqual(state["used"]["agent_calls"], 0)  # Unsettled, not free or complete.
        self.assertEqual(state["pending_call"]["id"], "a000001")
        self.assertIsNone(read_json(self.root / "agent_calls/a000001/agent-result.json")["usage"])
        self.assertFalse((self.root / "workspaces/a000002").exists())
        self.assertFalse(read_json(self.root / "workspaces/a000001/.harness-ipc/state.json")["active"])
        protocol_before = (self.root / "agent_calls/a000001/trace/protocol.jsonl").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.controller("missing_usage").run(resume=True)
        self.assertEqual((self.root / "agent_calls/a000001/trace/protocol.jsonl").read_bytes(), protocol_before)
        self.assertFalse((self.root / "workspaces/a000002").exists())

    def test_time_only_study_preserves_thread_or_reselects_and_validates_after_deadline(self):
        initial = self.config
        for workflow in ("single_session", "parent_search"):
            with self.subTest(workflow=workflow):
                self.root = self.base / workflow
                evaluator = {**initial["evaluator"], "budget_mode": "time_only"}
                evaluator.pop("timeout_seconds")
                evaluator.pop("queue_timeout_seconds")
                evaluator["command"] = [*evaluator["command"][:-1], str(self.root / "selection.json")]
                self.config = validate_config({
                    **initial, "evaluator": evaluator, "initial_candidates": [],
                    "initialization": {"from_scratch": True}, "search": {**initial["search"], "workflow": workflow},
                    "limits": {"mode": "time_only", "max_active_seconds": 4},
                }, self.base)
                result = self.controller("time_study").run(phase="search")
                self.assertEqual(result["status"], "awaiting_validation")
                search = read_json(self.root / "state.json")
                self.assertEqual(search["stop_reason"], "active_time_cap")
                self.assertGreaterEqual(search["search_active_seconds"], 4)
                self.assertGreaterEqual(search["used"]["budget_tokens"], 1000000)
                self.assertTrue(any(row["all_pass"] and row["search_active_seconds"] <= 4
                                    for row in search["evaluations"]))
                expected_calls = 1 if workflow == "single_session" else 2
                self.assertEqual(search["used"]["agent_calls"], expected_calls)
                first = read_json(self.root / "workspaces/a000001/fake-protocol-received.json")
                methods = [row.get("method") for row in first]
                self.assertEqual(methods.count("thread/start"), 1)
                self.assertEqual(methods.count("turn/start"), 2 if workflow == "single_session" else 1)
                if workflow == "parent_search":
                    decision = read_json(self.root / "agent_calls/a000002/decision.json")
                    self.assertEqual(decision["parent_id"], search["candidates"][0]["id"])
                final = self.controller("time_study").run(resume=True, phase="finalize")
                self.assertEqual(final["status"], "complete")
                state = read_json(self.root / "state.json")
                self.assertEqual(state["search_active_seconds"], search["search_active_seconds"])
                self.assertEqual(len(state["validation"]), self.config["validation"]["repetitions"])


if __name__ == "__main__":
    unittest.main()
