"""Protocol tests with real local fake-server processes; no Codex/model calls."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from shape_harness.codex_backend import CodexBackend


_FAKE = r'''
import json, pathlib, subprocess, sys, threading, time
mode = sys.argv[1]
seen = []
turn_number = 0
goal = None
def emit(value):
    print(json.dumps(value), flush=True)
def usage(i=100, cache=20, o=30, thread='thread-1'):
    emit({'method':'thread/tokenUsage/updated','params':{'threadId':thread,'turnId':f'turn-{turn_number}',
          'tokenUsage':{'total':{'inputTokens':i,'cachedInputTokens':cache,'outputTokens':o}}}})
def finish(status='completed'):
    emit({'method':'turn/completed','params':{'threadId':'thread-1','turn':{'id':f'turn-{turn_number}','status':status,'error':None}}})
def goal_turn():
    global turn_number
    turn_number += 1
    emit({'method':'turn/started','params':{'threadId':'thread-1','turn':{'id':f'turn-{turn_number}','status':'inProgress'}}})
def goal_update(status):
    goal['status'] = status
    emit({'method':'thread/goal/updated','params':{'threadId':'thread-1','turnId':f'turn-{turn_number}', 'goal':goal}})
for raw in sys.stdin:
    message = json.loads(raw); seen.append(message)
    pathlib.Path('received.json').write_text(json.dumps(seen))
    method = message.get('method')
    if method == 'initialize':
        if mode == 'slow_setup':
            time.sleep(.6)
        emit({'id':message['id'],'result':{'userAgent':'fake',
              'codexHome':str(pathlib.Path.cwd().parent / 'codex-home')}})
    elif method == 'thread/start':
        params = message['params']
        result = {'thread':{'id':'thread-1'},
              'model':'wrong-model' if mode=='wrong_model' else message['params']['model'],
              'reasoningEffort':params['config']['model_reasoning_effort']}
        if 'permissions' in params:
            result.update(activePermissionProfile={'id':'other-profile' if mode=='wrong_profile' else params['permissions']},
                          sandbox={'networkAccess':mode == 'network_enabled'}, approvalPolicy=params['approvalPolicy'])
        emit({'id':message['id'],'result':result})
    elif method == 'thread/settings/update':
        if mode == 'goal_missing_settings':
            emit({'id':message['id'],'error':{'code':-32601,'message':'unsupported'}})
        else:
            emit({'id':message['id'],'result':{}})
    elif method == 'thread/goal/set':
        params = message['params']
        if params['status'] == 'active':
            goal = {'threadId':params['threadId'], 'objective':params['objective'], 'status':'active',
                    'tokenBudget':40000 if mode == 'goal_hidden_token_limit' else None}
            emit({'id':message['id'],'result':{'goal':goal}})
            goal_update('active')
            if mode in ('goal_reactivate', 'goal_reactivate_fault'):
                goal_turn()
                usage(i=turn_number*100, cache=20, o=turn_number*30)
                if turn_number == 1:
                    finish()  # A regular turn ends with the Goal still active.
                    goal_turn()
                    usage(i=200, cache=20, o=60)
                    goal_update('complete')
                    finish()
                elif mode == 'goal_reactivate_fault':
                    finish('failed')
            elif mode != 'goal_missing_start':
                goal_turn()
                usage()
                finish()
            if mode in ('goal_complete', 'goal_deadline', 'goal_missing_usage', 'goal_blocked'):
                goal_turn()
                if mode != 'goal_missing_usage':
                    usage(i=1000,cache=50,o=75)
                if mode != 'goal_deadline':
                    goal_update('blocked' if mode == 'goal_blocked' else 'complete')
                    finish()
        else:
            goal_update('paused')
            emit({'id':message['id'],'result':{'goal':goal}})
    elif method == 'turn/start':
        turn_number += 1
        if mode == 'rpc_error':
            usage()
            emit({'id':message['id'],'error':{'code':1,'message':'controlled failure'}})
            continue
        emit({'id':message['id'],'result':{'turn':{'id':f'turn-{turn_number}','status':'inProgress'}}})
        if mode == 'malformed_json':
            print('NOT JSON',flush=True)
        elif mode == 'missing_usage':
            finish()
        elif mode == 'invalid_usage':
            usage(i=100,cache=101)
            finish()
        elif mode == 'regressing_usage':
            usage(i=100,cache=20,o=30)
            usage(i=99,cache=20,o=30)
            finish()
        elif mode == 'token_cap':
            usage(i=1000,cache=0,o=50)
        elif mode == 'time_only_session':
            usage(i=turn_number*1000000,cache=100,o=turn_number*10000)
            if turn_number==1: finish()
        elif mode in ('timeout','no_interrupt_ack'):
            usage()
        elif mode == 'delayed':
            usage()
            def later():
                time.sleep(.6); finish()
            threading.Thread(target=later,daemon=True).start()
        elif mode == 'early_exit':
            usage()
            sys.exit(3)
        elif mode == 'orphan_child':
            child = subprocess.Popen([sys.executable, '-u', '-c',
                "import pathlib,time\np=pathlib.Path('child-alive.txt')\nwhile True:\n p.write_text(str(time.monotonic())); time.sleep(.025)"],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            pathlib.Path('child.pid').write_text(str(child.pid))
            for unused in range(100):
                if pathlib.Path('child-alive.txt').exists(): break
                time.sleep(.01)
            usage(); finish(); sys.exit(0)
        elif mode == 'approval':
            usage()
            emit({'id':100,'method':'item/commandExecution/requestApproval','params':{'threadId':'thread-1'}})
        elif mode == 'rerouted':
            usage()
            emit({'method':'model/rerouted','params':{'threadId':'thread-1','toModel':'different'}})
        else:
            usage(i=100000,cache=0,o=100,thread='someone-else')
            usage()
            usage(i=140,cache=40,o=80)
            finish()
    elif method == 'turn/interrupt':
        if mode == 'no_interrupt_ack':
            continue
        emit({'id':message['id'],'result':{}})
        if mode == 'token_cap':
            usage(i=1100,cache=0,o=60)
        finish('interrupted')
'''


class CodexBackendTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="shape-codex-protocol-")
        self.root = Path(self.temporary.name).resolve()
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.fake = self.root / "server.py"
        self.fake.write_text(_FAKE, encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def request(self, **overrides):
        return {"workspace": str(self.workspace), "trace_dir": str(self.root / "traces"),
                "prompt": "Optimize the full workload. Do not choose a prescribed shape.",
                "model": "test-explicit-model", "effort": "medium",
                "max_seconds": 5, "max_tokens": 10000, "interrupt_grace_seconds": .4,
                **overrides}

    def run_case(self, mode="normal", **overrides):
        return CodexBackend([sys.executable, "-u", str(self.fake), mode]).generate(self.request(**overrides))

    def received(self):
        return json.loads((self.workspace / "received.json").read_text())

    def test_reactivation_preserves_thread_objective_and_budget(self):
        result = self.run_case("goal_reactivate", native_goal="Improve the full workload.",
                               reactivate_goal_until_budget=True, budget_mode="time_only",
                               max_tokens=None, max_seconds=0.8)
        self.assertEqual(result["status"], "budget_exhausted", result)
        self.assertEqual(result["stop_reason"], "active_time_limit")
        calls = self.received()
        active = [row["params"] for row in calls if row["method"] == "thread/goal/set"
                  and row["params"]["status"] == "active"]
        self.assertEqual(len(active), 2)
        self.assertEqual(active[0], active[1])
        self.assertEqual(sum(row["method"] == "thread/start" for row in calls), 1)
        self.assertEqual(calls[-2]["params"]["status"], "paused")
        self.assertEqual(calls[-1]["method"], "turn/interrupt")
        ledger = self.root / "traces" / "goal-lifecycle.jsonl"
        events = [json.loads(line) for line in ledger.read_text().splitlines()]
        self.assertEqual([row["event"] for row in events], ["early_completion", "reactivated"])
        self.assertTrue(all(row["turn_count"] == 2 and row["thread_id"] == "thread-1" for row in events))

    def test_fault_after_goal_reactivation_stays_a_fault(self):
        result = self.run_case("goal_reactivate_fault", native_goal="Improve the full workload.",
                               reactivate_goal_until_budget=True, budget_mode="time_only",
                               max_tokens=None)
        self.assertEqual(result["status"], "error", result)
        self.assertIn("Native Goal turn ended with failed", result["error"])
        self.assertFalse(any(row["method"] == "turn/interrupt" for row in self.received()))

    def test_full_protocol_and_real_cumulative_accounting(self):
        value = self.run_case()
        self.assertEqual(value["status"], "completed")
        self.assertTrue(value["usage_known"])
        self.assertTrue(value["usage_complete"])
        self.assertEqual(value["budget_tokens"], 180)
        self.assertEqual(value["usage"], {"input_tokens": 140, "cached_input_tokens": 40, "output_tokens": 80})
        methods = [row.get("method") for row in self.received()]
        self.assertEqual(methods[:4], ["initialize", "initialized", "thread/start", "turn/start"])
        self.assertFalse(self.received()[2]["params"]["config"]["features.multi_agent"])
        self.assertNotIn("usage_scope", value)
        turn = self.received()[3]["params"]
        self.assertFalse(turn["sandboxPolicy"]["networkAccess"])
        self.assertEqual(turn["approvalPolicy"], "never")
        self.assertEqual(turn["model"], "test-explicit-model")
        self.assertNotIn("target_shapes", turn)
        protocol = self.root / "traces" / "protocol.jsonl"
        self.assertTrue(protocol.exists())
        self.assertEqual(json.loads((protocol.parent / "backend-result.json").read_text())["budget_tokens"], 180)

    def test_subagents_can_be_enabled_in_both_time_only_workflows(self):
        common = {"budget_mode": "time_only", "max_tokens": None,
                  "restrict_read_access": True, "allow_subagents": True}
        for native_goal, expected_tokens in ((None, 180), ("Use the native Goal.", 1025)):
            with self.subTest(native_goal=native_goal):
                mode = "goal_complete" if native_goal else "normal"
                value = self.run_case(mode, **common, native_goal=native_goal,
                                      trace_dir=str(self.root / mode))
                thread = self.received()[2]["params"]
                self.assertTrue(thread["config"]["features.multi_agent"])
                self.assertEqual(thread["approvalPolicy"], "never")
                profile = thread["permissions"]
                self.assertFalse(thread["config"]["permissions"][profile]["network"]["enabled"])
                self.assertEqual(value["status"], "completed")
                self.assertEqual(value["usage_scope"], "primary_thread")
                self.assertTrue(value["usage_complete"])
                self.assertEqual(value["budget_tokens"], expected_tokens)

    def test_subagents_reject_non_boolean_values_and_token_limited_runs(self):
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            self.run_case(allow_subagents="true")
        with self.assertRaisesRegex(ValueError, "requires time_only"):
            self.run_case(allow_subagents=True)

    def test_token_cap_interrupts_and_records_overshoot(self):
        value = self.run_case("token_cap", max_tokens=100)
        self.assertEqual(value["status"], "budget_exhausted")
        self.assertEqual(value["stop_reason"], "token_limit")
        self.assertEqual(value["budget_tokens"], 1160)
        self.assertEqual(value["token_limit_overshoot"], 1060)
        self.assertTrue(value["usage_complete"])
        self.assertIn("turn/interrupt", [row.get("method") for row in self.received()])

    def test_active_time_interrupt(self):
        value = self.run_case("timeout", max_seconds=.3)
        self.assertEqual(value["status"], "budget_exhausted")
        self.assertEqual(value["stop_reason"], "active_time_limit")
        self.assertTrue(value["usage_known"])

    def test_time_only_continues_same_thread_until_deadline_with_cumulative_usage(self):
        value = self.run_case("time_only_session", budget_mode="time_only", continue_same_thread=True,
                              max_tokens=None, max_seconds=1)
        self.assertEqual(value["turn_ids"], ["turn-1", "turn-2"])
        self.assertEqual(value["stop_reason"], "active_time_limit")
        self.assertEqual(value["budget_tokens"], 2019900)
        self.assertTrue(value["usage_complete"])
        self.assertIsNone(value["token_limit_overshoot"])
        sent = self.received()
        self.assertEqual(sum(msg.get("method") == "thread/start" for msg in sent), 1)
        turns = [msg["params"] for msg in sent if msg.get("method") == "turn/start"]
        self.assertEqual([msg["threadId"] for msg in turns], ["thread-1", "thread-1"])
        self.assertEqual(turns[0]["cwd"], turns[1]["cwd"])
        self.assertIn("Continue optimizing", turns[1]["input"][0]["text"])
        self.assertEqual(sent[-1]["params"]["turnId"], "turn-2")

    def run_goal_case(self, mode="goal_complete", **overrides):
        return self.run_case(mode, **{"budget_mode": "time_only", "max_tokens": None,
                                     "native_goal": "Pursue this through the native Goal.", **overrides})

    def test_native_goal_lets_server_start_every_turn_and_waits_for_terminal_goal(self):
        value = self.run_goal_case(restrict_read_access=True)
        self.assertEqual(value["status"], "completed")
        self.assertEqual(value["stop_reason"], "goal_complete")
        self.assertEqual(value["native_goal_status"], "complete")
        self.assertEqual(value["turn_ids"], ["turn-1", "turn-2"])
        self.assertEqual(value["budget_tokens"], 1025)
        self.assertTrue(value["usage_complete"])
        self.assertFalse(value["live_isolation_verified"])
        requests = self.received()
        self.assertEqual([row["method"] for row in requests],
                         ["initialize", "initialized", "thread/start", "thread/settings/update", "thread/goal/set"])
        self.assertEqual(requests[0]["params"]["capabilities"], {"experimentalApi": True})
        thread = requests[2]["params"]
        thread_config = thread["config"]
        self.assertTrue(thread_config["features.goals"])
        profile = thread["permissions"]
        self.assertEqual(thread_config["default_permissions"], profile)
        self.assertEqual(thread_config["permissions"][profile]["network"], {"enabled": False})
        self.assertNotIn("sandbox", thread)
        settings = requests[3]["params"]
        self.assertEqual(settings["approvalPolicy"], "never")
        self.assertEqual(settings["permissions"], profile)
        self.assertNotIn("sandboxPolicy", settings)
        activation = requests[4]["params"]
        self.assertIsNone(activation["tokenBudget"])
        self.assertEqual(activation["objective"], self.request()["prompt"] + "\n\nPursue this through the native Goal.")

    def test_native_goal_pauses_before_interrupting_latest_turn_at_external_deadline(self):
        value = self.run_goal_case("goal_deadline", max_seconds=.7)
        self.assertEqual(value["status"], "budget_exhausted")
        self.assertEqual(value["stop_reason"], "active_time_limit")
        self.assertEqual(value["native_goal_status"], "paused")
        self.assertEqual(value["turn_ids"], ["turn-1", "turn-2"])
        self.assertTrue(value["usage_complete"])
        requests = self.received()
        self.assertEqual([row["method"] for row in requests[-2:]], ["thread/goal/set", "turn/interrupt"])
        self.assertEqual(requests[-2]["params"]["status"], "paused")
        self.assertEqual(requests[-1]["params"]["turnId"], "turn-2")

    def test_native_goal_does_not_treat_an_idle_active_goal_as_complete(self):
        value = self.run_goal_case("goal_idle", max_seconds=.7)
        self.assertEqual(value["status"], "budget_exhausted")
        self.assertEqual(value["stop_reason"], "active_time_limit")
        self.assertTrue(value["usage_complete"])
        self.assertEqual(value["turn_ids"], ["turn-1"])
        methods = [row["method"] for row in self.received()]
        self.assertNotIn("turn/start", methods)
        self.assertNotIn("turn/interrupt", methods)

    def test_native_goal_errors_preserve_distinct_terminal_state_and_usage(self):
        for index, (mode, expected_state, complete) in enumerate((
            ("goal_blocked", "blocked", True), ("goal_missing_usage", "complete", False),
            ("goal_hidden_token_limit", None, False), ("goal_missing_settings", None, True),
            ("goal_missing_start", "active", False),
        )):
            with self.subTest(mode=mode):
                trace_dir = str(self.root / f"trace-goal-{index}")
                value = self.run_goal_case(mode, trace_dir=trace_dir, rpc_timeout_seconds=.6)
                self.assertEqual(value["status"], "error")
                self.assertNotEqual(value["stop_reason"], "goal_complete")
                self.assertEqual(value["native_goal_status"], expected_state)
                self.assertEqual(value["usage_complete"], complete)
        self.assertEqual(self.run_goal_case("goal_missing_settings")["budget_tokens"], 0)

    def test_native_goal_rejects_manual_continuation_and_overlong_objectives(self):
        with self.assertRaisesRegex(ValueError, "without manual continuation"):
            self.run_goal_case(continue_same_thread=True)
        with self.assertRaisesRegex(ValueError, "4000-character"):
            self.run_goal_case(native_goal="x" * 4001)

    def test_time_only_parent_call_returns_after_natural_turn_with_gpu_queue_excluded(self):
        began = time.monotonic()
        value = self.run_case("delayed", budget_mode="time_only", max_tokens=None,
                              max_seconds=.3, queue_seconds=lambda: max(0, time.monotonic() - began - .05))
        self.assertEqual(value["status"], "completed")
        self.assertGreater(value["queue_seconds"], .4)
        self.assertTrue(value["usage_complete"])
        self.assertIsNone(value["token_limit_overshoot"])
        self.assertNotIn("turn/interrupt", [row.get("method") for row in self.received()])

    def test_time_only_deadline_during_setup_proves_zero_model_usage(self):
        value = self.run_case("slow_setup", budget_mode="time_only", max_tokens=None, max_seconds=.25)
        self.assertEqual(value["status"], "budget_exhausted")
        self.assertEqual(value["stop_reason"], "active_time_limit")
        self.assertTrue(value["deadline_before_first_turn"])
        self.assertTrue(value["usage_complete"])
        self.assertEqual(value["budget_tokens"], 0)
        with (self.root / "traces/protocol.jsonl").open(encoding="utf-8") as stream:
            methods = [json.loads(line)["message"].get("method") for line in stream]
        self.assertNotIn("turn/start", methods)

    def test_gpu_queue_does_not_consume_active_budget(self):
        began = time.monotonic()
        value = self.run_case("delayed", max_seconds=.3, queue_seconds=lambda: max(0, time.monotonic() - began - .05))
        self.assertEqual(value["status"], "completed")
        self.assertGreater(value["queue_seconds"], .4)
        # Process-tree cleanup is charged CPU time and can extend past the cap.
        # The .6 s turn itself must not be interrupted by the .3 s active cap.
        self.assertNotIn("turn/interrupt", [row.get("method") for row in self.received()])

    def test_wall_limit_applies_while_waiting(self):
        began = time.monotonic()
        value = self.run_case("timeout", max_seconds=.3, max_wall_seconds=.4,
                              queue_seconds=lambda: max(0, time.monotonic() - began - .05))
        self.assertEqual(value["status"], "budget_exhausted")
        self.assertEqual(value["stop_reason"], "wall_time_limit")

    def test_missing_usage_is_not_free(self):
        value = self.run_case("missing_usage")
        self.assertEqual(value["status"], "error")
        self.assertIsNone(value["usage"])
        self.assertIsNone(value["budget_tokens"])
        self.assertFalse(value["usage_known"])

    def test_invalid_or_regressing_usage_fails_closed(self):
        for index, mode in enumerate(("invalid_usage", "regressing_usage")):
            with self.subTest(mode=mode):
                value = self.run_case(mode, trace_dir=str(self.root / f"trace-{index}"))
                self.assertEqual(value["status"], "error")
                self.assertFalse(value["usage_known"])

    def test_rpc_error_preserves_observed_usage(self):
        value = self.run_case("rpc_error")
        self.assertEqual(value["status"], "error")
        self.assertTrue(value["usage_known"])
        self.assertFalse(value["usage_complete"])
        self.assertEqual(value["budget_tokens"], 110)

    def test_transport_and_interactive_errors_fail_closed(self):
        for index, mode in enumerate(("early_exit", "malformed_json", "approval", "rerouted", "wrong_model")):
            with self.subTest(mode=mode):
                value = self.run_case(mode, trace_dir=str(self.root / f"trace-{index}"))
                self.assertEqual(value["status"], "error")
                self.assertIsNotNone(value["error"])
        received = self.received()
        self.assertNotIn("turn/start", [row.get("method") for row in received])

    def test_missing_interrupt_ack_is_error_not_success(self):
        value = self.run_case("no_interrupt_ack", max_seconds=.3, interrupt_grace_seconds=.2)
        self.assertEqual(value["status"], "error")
        self.assertFalse(value["usage_complete"])
        self.assertLess(value["elapsed_seconds"], 4)

    def test_existing_attempt_cannot_be_replaced(self):
        self.run_case()
        with self.assertRaises(FileExistsError):
            self.run_case()

    def test_trace_is_outside_writable_workspace(self):
        with self.assertRaises(ValueError):
            self.run_case(trace_dir=str(self.workspace / "trace"))

    def test_optional_restricted_reads_and_extra_write_root(self):
        extra = self.root / "extra"
        extra.mkdir()
        runtime = self.root / "runtime"
        runtime.mkdir()
        value = self.run_case(restrict_read_access=True, readable_roots=[str(extra), str(runtime)],
                              additional_writable_roots=[str(extra)])
        self.assertEqual(value["status"], "completed")
        requests = self.received()
        self.assertEqual(requests[0]["params"]["capabilities"], {"experimentalApi": True})
        thread, turn = requests[2]["params"], requests[3]["params"]
        profile = thread["permissions"]
        self.assertEqual(turn["permissions"], profile)
        self.assertNotIn("sandboxPolicy", turn)
        self.assertNotIn("sandbox_workspace_write.network_access", thread["config"])
        permission = thread["config"]["permissions"][profile]
        self.assertEqual(permission["filesystem"][":root"], "deny")
        self.assertEqual(permission["filesystem"][str(extra.resolve())], "write")
        self.assertEqual(permission["filesystem"][str(runtime.resolve())], "read")
        self.assertEqual(permission["filesystem"][str(self.root / "codex-home" / "auth.json")], "deny")
        self.assertEqual(permission["network"], {"enabled": False})
        self.assertEqual(thread["config"]["shell_environment_policy"],
                         {"inherit": "core", "include_only": ["PATH", "HOME", "LANG", "LC_*", "TMPDIR"]})
        self.assertFalse(value["live_isolation_verified"])

    def test_restricted_permissions_must_be_effective_before_starting_model(self):
        for mode in ("wrong_profile", "network_enabled"):
            with self.subTest(mode=mode):
                value = self.run_case(mode, restrict_read_access=True, trace_dir=str(self.root / mode))
                self.assertEqual(value["status"], "error")
                self.assertIn("restricted permission profile", value["error"])
                self.assertEqual(value["budget_tokens"], 0)
                self.assertNotIn("turn/start", [row["method"] for row in self.received()])

    def test_launched_processes_are_reaped(self):
        original = subprocess.Popen
        processes = []
        def launch(*args, **kwargs):
            process = original(*args, **kwargs)
            processes.append(process)
            return process
        with patch("shape_harness.codex_backend.subprocess.Popen", side_effect=launch):
            self.assertEqual(self.run_case()["status"], "completed")
        self.assertTrue(processes)
        self.assertTrue(all(process.poll() is not None for process in processes))

    def test_tool_child_is_stopped_even_if_app_server_exited(self):
        value = self.run_case("orphan_child")
        self.assertEqual(value["status"], "completed")
        marker = self.workspace / "child-alive.txt"
        before = marker.read_text()
        time.sleep(.2)
        self.assertEqual(marker.read_text(), before, "A tool process kept writing after generate returned")


if __name__ == "__main__":
    unittest.main()
