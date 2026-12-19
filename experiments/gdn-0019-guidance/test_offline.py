"""Exercise the actual campaign protocol, controller, bridge and evaluator with CPU fixtures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import campaign
from shape_harness.storage import read_json

TEMP_PARENT = campaign.HERE if os.name == "nt" else None


def fake_app_server(fail_mode=None):
    work = Path.cwd()
    label = work.parents[1].name
    thread_id = "fixture-" + label
    goal = None
    active = None

    def emit(message):
        print(json.dumps(message), flush=True)

    def notify(method, **params):
        emit({"method": method, "params": {"threadId": thread_id, **params}})

    def started(ident):
        notify("turn/started", turn={"id": ident, "status": "inProgress"})

    def finish(ident, actual_status, output):
        notify("thread/tokenUsage/updated", turnId=ident,
               tokenUsage={"total": {"inputTokens": 100, "cachedInputTokens": 0, "outputTokens": output}})
        notify("turn/completed", turn={"id": ident, "status": actual_status, "error": None})

    for line in sys.stdin:
        call = json.loads(line)
        method, params = call["method"], call.get("params", {})
        reply = {"id": call.get("id"), "result": {}}
        if method == "initialize":
            reply["result"]["codexHome"] = str(work.parent / "private")
        elif method == "initialized":
            continue
        elif method == "thread/start":
            reply["result"] = {"thread": {"id": thread_id, "status": {"type": "idle"}},
                               "model": params["model"], "reasoningEffort": params["config"]["model_reasoning_effort"],
                               "activePermissionProfile": {"id": params["permissions"]},
                               "sandbox": {"networkAccess": False}, "approvalPolicy": params["approvalPolicy"]}
        elif method == "thread/settings/update" and fail_mode == "premature":
            started("premature")
        elif method == "turn/start":
            assert goal is None and active is None
            active = "first-" + label
            reply["result"]["turn"] = {"id": active, "status": "inProgress"}
            emit(reply)
            started(active)
            if fail_mode == "deadline":
                continue
            if fail_mode == "failed":
                finish(active, "failed", 10)
                active = None
                continue
            if label == "A":
                path = work / "candidate/candidate.py"
                path.write_bytes(path.read_bytes() + b"\n# CPU fixture changed branch A\n")
            result = subprocess.run([sys.executable, "evaluate.py", "--timeout", "5"], cwd=work,
                                    check=True, capture_output=True, text=True, timeout=8)
            (work / "cpu-fixture-response.json").write_text(result.stdout, encoding="utf-8")
            finish(active, "completed", 10)
            active = None
            continue
        elif method == "thread/goal/set":
            if params["status"] == "active":
                assert active is None
                goal = {"threadId": thread_id, "objective": params["objective"],
                        "status": "active", "tokenBudget": None}
                emit({**reply, "result": {"goal": goal}})
                notify("thread/goal/updated", goal=goal)
                active = "automatic-" + label
                started(active)
                continue
            goal["status"] = "paused"
            reply["result"]["goal"] = goal
            notify("thread/goal/updated", goal=goal)
        elif method == "turn/interrupt":
            assert params["turnId"] == active
            emit(reply)
            finish(active, "interrupted", 20)
            active = None
            continue
        emit(reply)


def fake_evaluator():
    parser = argparse.ArgumentParser()
    for field in ("mode", "candidate", "shapes", "seeds", "output", "gpu-ready", "gpu-permit"):
        parser.add_argument("--" + field, required=True)
    args = parser.parse_args(sys.argv[2:])
    Path(args.gpu_ready).touch()
    deadline = time.monotonic() + 8
    while not Path(args.gpu_permit).is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("No CPU fixture permit")
        time.sleep(0.005)
    began = time.monotonic()
    time.sleep(0.14)
    shapes = {shape: {"all_pass": True, "candidate": {"median_us": 1.0}}
              for shape in args.shapes.split(",")}
    result = {"mode": args.mode, "all_pass": True, "shapes": shapes, "cpu_interval": [began, time.monotonic()]}
    Path(args.output).write_text(json.dumps(result), encoding="utf-8")


def fixture_config(root, checkpoint):
    config = campaign.make_config(checkpoint)
    config["limits"]["max_active_seconds"] = 3
    config["agent"].update(command=[sys.executable, "-B", str(Path(__file__).resolve()), "--fake-app-server"],
                           readable_roots=[str(root)], documentation=str(campaign.STUDY / "toolchain-reference.md"))
    config["evaluator"].update(
        command=[sys.executable, "-B", str(Path(__file__).resolve()), "--fake-evaluator", "--mode", "evaluate",
                 "--candidate", "{candidate}", "--shapes", "{shapes}", "--seeds", "{seeds}", "--output", "{output}"],
        global_gpu_lock=str(root / "fixture-gpu.lock"), diagnostics=False)
    if "profile" in config["evaluator"]:
        config["evaluator"]["profile"]["ncu"] = sys.executable
    return config


class CampaignTests(unittest.TestCase):
    def test_full_pair(self):
        checkpoint = campaign.Checkpoint()
        plan = campaign.campaign_plan(checkpoint)
        with tempfile.TemporaryDirectory(dir=TEMP_PARENT) as temporary:
            root = Path(temporary)
            config = fixture_config(root, checkpoint)
            cancel = threading.Event()
            with ThreadPoolExecutor(max_workers=2) as workers:
                jobs = [workers.submit(campaign.run_branch, label, root, checkpoint, config, cancel)
                        for label in plan["slot_order"]]
                for job in jobs:
                    self.assertEqual(job.result()["status"], "awaiting_validation")
            prompts = []
            intervals = []
            for label in campaign.PROMPTS:
                branch = root / label
                state = read_json(branch / "state.json")
                self.assertEqual(state["search_active_seconds"] >= 3, True)
                self.assertEqual(state["used"]["agent_calls"], 1)
                self.assertEqual(state["used"]["evaluations"], 20)
                self.assertEqual(state["evaluations"][-1]["evaluation_id"], "e000020")
                self.assertEqual(state["evaluations"][-1]["duplicate_source"], label == "B")
                self.assertEqual(read_json(branch / "workspaces/a000001/cpu-fixture-response.json")["evaluation_id"], "e000020")
                trace = branch / "agent_calls/a000001/trace/protocol.jsonl"
                rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
                calls = [r["message"] for r in rows if r["direction"] == "client"]
                opened = next(row["params"] for row in calls if row["method"] == "thread/start")
                prompts.append(opened["developerInstructions"])
                self.assertIs(opened["config"]["features.multi_agent"], False)
                turns = [(i, row) for i, row in enumerate(calls) if row["method"] == "turn/start"]
                self.assertEqual(len(turns), 1)
                self.assertEqual((plan["model"], plan["effort"]), ("gpt-6.1-sol", "high"))
                self.assertEqual(opened["model"], plan["model"])
                self.assertEqual(opened["config"]["model_reasoning_effort"], plan["effort"])
                self.assertEqual(turns[0][1]["params"]["model"], plan["model"])
                self.assertEqual(turns[0][1]["params"]["effort"], plan["effort"])
                self.assertEqual(turns[0][1]["params"]["input"], [{"type": "text", "text": campaign.PROMPTS[label]}])
                self.assertGreater(next(i for i, row in enumerate(calls) if row["method"] == "thread/goal/set"), turns[0][0])
                first_turn_complete = next(i for i, r in enumerate(rows) if r["message"].get("method") == "turn/completed")
                first_goal_set = next(i for i, r in enumerate(rows) if r["message"].get("method") == "thread/goal/set")
                self.assertLess(first_turn_complete, first_goal_set)
                self.assertNotIn(campaign.PROMPTS[label], opened["developerInstructions"])
                self.assertEqual(opened["developerInstructions"], next(row["params"]["objective"] for row in calls
                                 if row["method"] == "thread/goal/set" and row["params"]["status"] == "active"))
                evaluation = read_json(branch / "evaluations/e000020/evaluation.json")
                intervals.append(evaluation["cpu_interval"])
            self.assertEqual(prompts[0], prompts[1])
            intervals.sort()
            self.assertLessEqual(intervals[0][1], intervals[1][0])
            sources = campaign.collect_search(root, config)
            self.assertNotEqual(sources["A"][1], sources["B"][1])
            self.assertEqual(sources["B"][1], sources["0019"][1])
            campaign.final_evaluations(root, config, plan["validation_order"], sources)
            final = read_json(root / "validation/summary.json")
            self.assertEqual([[row["label"] for row in block] for block in final["blocks"]], plan["validation_order"])
            self.assertEqual(final["paired_ratios"]["B/0019"]["implementation_gain"], 0)
            for invocation in (root / "validation").rglob("invocation.json"):
                self.assertEqual(read_json(invocation)["seeds"], [101, 102, 103])
                self.assertEqual(read_json(invocation)["phase"], "final")
            self.assertEqual(len(list((root / "validation").rglob("invocation.json"))), 12)
            campaign.final_evaluations(root, config, plan["validation_order"], sources)

    def test_first_turn_failure_and_deadline(self):
        checkpoint = campaign.Checkpoint()
        for mode in ("premature", "failed", "deadline"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=TEMP_PARENT) as temporary:
                root = Path(temporary)
                config = fixture_config(root, checkpoint)
                config["agent"]["command"].append(mode)
                if mode == "deadline":
                    config["limits"]["max_active_seconds"] = 0.25
                    self.assertEqual(campaign.run_branch("A", root, checkpoint, config, threading.Event())["status"],
                                     "awaiting_validation")
                else:
                    with self.assertRaises(RuntimeError):
                        campaign.run_branch("A", root, checkpoint, config, threading.Event())
                trace = root / "A/agent_calls/a000001/trace/protocol.jsonl"
                calls = [r["message"] for r in map(json.loads, trace.read_text(encoding="utf-8").splitlines())
                         if r["direction"] == "client"]
                self.assertFalse(any(row["method"] == "thread/goal/set" for row in calls))
                self.assertEqual(sum(row["method"] == "turn/start" for row in calls), mode != "premature")
                self.assertEqual(sum(row["method"] == "turn/interrupt" for row in calls), mode == "deadline")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fake-app-server"]:
        fake_app_server(next(iter(sys.argv[2:]), None))
    elif sys.argv[1:2] == ["--fake-evaluator"]:
        fake_evaluator()
    else:
        unittest.main()
