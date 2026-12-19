"""File-IPC integration tests with local CPU callbacks only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid

from shape_harness.bridge import EvaluationBridge


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="shape-bridge-test-")
        self.root = Path(self.temp.name)
        self.workspace = self.root / "agent workspace"
        self.workspace.mkdir()
        (self.workspace / "candidate").mkdir()
        (self.workspace / "candidate/candidate.py").write_text("# fixture\n")
        self.bridges = []

    def tearDown(self):
        for bridge in self.bridges:
            bridge.close()
        self.temp.cleanup()

    def start(self, callback):
        bridge = EvaluationBridge(self.workspace, callback).start()
        self.bridges.append(bridge)
        return bridge

    def client(self):
        return subprocess.run([sys.executable, "evaluate.py", "--timeout", "5"], cwd=self.workspace,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=8,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)

    def request(self, payload, *, raw=False):
        path = self.workspace / ".harness-ipc" / (uuid.uuid4().hex + ".request.json")
        path.write_text(payload if raw else json.dumps(payload))
        return path

    def response(self, request):
        path = request.with_name(request.name.replace(".request.json", ".response.json"))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if path.exists():
                return json.loads(path.read_text())
            time.sleep(0.02)
        self.fail("Bridge did not return a response")

    def test_generated_client_calls_fixed_callback(self):
        count = []
        self.start(lambda: (count.append(1) or {"status": "ok", "all_pass": True,
                                                "latencies_us": {"small": 4.0, "large": 8.0}}))
        result = self.client()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["latencies_us"]["small"], 4.0)
        self.assertEqual(count, [1])

    def test_optional_operations_publish_profile_csv_and_accept_only_candidate_id(self):
        calls = []
        ident = "c-" + "f" * 64
        metrics = b"Kernel Name,Metric Name,Metric Unit,Metric Value\nkernel,Duration,us,4.0\n"

        def profile(shape):
            calls.append(shape)
            return {"status": "ok", "profile_status": "collected", "all_pass": True}, metrics

        bridge = EvaluationBridge(self.workspace, lambda: {"all_pass": True}, profile=profile,
                                  recommend=lambda candidate: {"status": "ok", "candidate_id": candidate}).start()
        self.bridges.append(bridge)
        result = subprocess.run([sys.executable, "evaluate.py", "profile", "--shape", "small"], cwd=self.workspace,
                                capture_output=True, text=True, timeout=8)
        self.assertEqual(result.returncode, 0, result.stderr)
        csv_path = self.workspace / json.loads(result.stdout)["profile_csv"]
        self.assertEqual(csv_path.read_bytes(), metrics)
        self.assertEqual(calls, ["small"])
        self.assertEqual(self.response(self.request({"op": "recommend", "candidate_id": ident}))["candidate_id"], ident)
        self.assertEqual(self.response(self.request({"op": "profile", "shape": "small", "seed": 101}))["error"],
                         "invalid_evaluation_request")
        self.assertEqual(self.response(self.request({"op": "recommend", "candidate_id": "../other"}))["error"],
                         "invalid_evaluation_request")

    def test_time_only_client_waits_even_after_a_long_wall_clock_queue(self):
        def callback():
            time.sleep(.15)
            return {"all_pass": True}

        bridge = EvaluationBridge(self.workspace, callback, time_only=True).start()
        self.bridges.append(bridge)
        service = json.loads((self.workspace / ".harness-ipc/state.json").read_text())
        self.assertIsNone(service["client_timeout_seconds"])
        # A wall-clock jump after request submission exceeds the legacy one-day
        # timeout. The service-side active clock remains the only run deadline.
        probe = ("import runpy,time; origin=time.monotonic(); clock=time.monotonic; "
                 "time.monotonic=lambda: clock()+(100000 if clock()-origin>.06 else 0); "
                 "runpy.run_path('evaluate.py',run_name='__main__')")
        result = subprocess.run([sys.executable, "-c", probe], cwd=self.workspace,
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def test_check_scope_is_explicit_and_cannot_change_evaluate(self):
        calls = []
        workload = "12345678-1234-1234-1234-123456789abc"
        bridge = EvaluationBridge(
            self.workspace, lambda: self.fail("check must not call evaluate"),
            check=lambda shape, uuid: calls.append((shape, uuid)) or {"status": "ok", "all_pass": True},
        ).start()
        self.bridges.append(bridge)
        result = subprocess.run([sys.executable, "evaluate.py", "check", "--shape", "small", "--workload", workload],
                                cwd=self.workspace, capture_output=True, text=True, timeout=8)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, [("small", workload)])
        for payload in ({"op": "check", "shape": "small", "seed": 101},
                        {"op": "evaluate", "shape": "small", "workload": workload}):
            self.assertEqual(self.response(self.request(payload))["error"], "invalid_evaluation_request")

    def test_incorrect_result_is_visible_and_nonzero_exit(self):
        self.start(lambda: {"status": "incorrect", "all_pass": False, "error": "wrong output"})
        result = self.client()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["error"], "wrong output")

    def test_two_clients_are_serialized(self):
        state = {"active": 0, "maximum": 0, "calls": 0}
        guard = threading.Lock()

        def callback():
            with guard:
                state["active"] += 1
                state["calls"] += 1
                state["maximum"] = max(state["maximum"], state["active"])
            time.sleep(0.15)
            with guard:
                state["active"] -= 1
            return {"status": "ok", "all_pass": True}

        self.start(callback)
        clients = []
        try:
            for _ in range(2):
                clients.append(subprocess.Popen([sys.executable, "evaluate.py", "--timeout", "5"],
                                                cwd=self.workspace, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
            for client in clients:
                stdout, stderr = client.communicate(timeout=8)
                self.assertEqual(client.returncode, 0, (stdout, stderr))
            self.assertEqual(state, {"active": 0, "maximum": 1, "calls": 2})
        finally:
            for client in clients:
                if client.poll() is None:
                    client.kill()
                client.wait(timeout=3)

    def test_request_cannot_change_shape_path_or_operation(self):
        calls = []
        self.start(lambda: (calls.append(1) or {"all_pass": True}))
        for payload in ({"op": "evaluate", "shape": "small"}, {"op": "evaluate", "candidate": "../private"},
                        {"op": "profile"}, [], {"op": "evaluate", "seeds": [101]}):
            response = self.response(self.request(payload))
            self.assertEqual(response["error"], "invalid_evaluation_request")
        self.assertEqual(calls, [])

    def test_large_or_malformed_request_does_not_execute(self):
        calls = []
        self.start(lambda: (calls.append(1) or {"all_pass": True}))
        for text in ('{"op":"evaluate",', "x" * 5000):
            response = self.response(self.request(text, raw=True))
            self.assertEqual(response["status"], "error")
        self.assertEqual(calls, [])

    def test_reused_request_id_does_not_double_charge(self):
        calls = []
        self.start(lambda: (calls.append(1) or {"all_pass": True}))
        path = self.request({"op": "evaluate"})
        self.assertTrue(self.response(path)["all_pass"])
        path.write_text(json.dumps({"op": "evaluate"}))
        time.sleep(0.15)
        self.assertEqual(calls, [1])

    def test_callback_exception_message_is_not_exposed(self):
        def callback():
            raise RuntimeError("private-credential-looking-value")

        bridge = self.start(callback)
        result = self.client()
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("private-credential-looking-value", result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["error_type"], "RuntimeError")
        self.assertIsInstance(bridge.last_error, RuntimeError)

    def test_close_waits_for_callback_and_marks_service_inactive(self):
        began = threading.Event()
        release = threading.Event()

        def callback():
            began.set()
            release.wait(timeout=5)
            return {"all_pass": True}

        bridge = self.start(callback)
        request = self.request({"op": "evaluate"})
        self.assertTrue(began.wait(timeout=3))
        try:
            with self.assertRaises(TimeoutError):
                bridge.close(timeout=0.02)
        finally:
            release.set()
            bridge.close()
        self.assertTrue(self.response(request)["all_pass"])
        self.assertFalse(json.loads((self.workspace / ".harness-ipc/state.json").read_text())["active"])
        result = self.client()
        self.assertEqual(result.returncode, 1)
        self.assertIn("not active", json.loads(result.stdout)["error"])

    def test_request_symlink_rejected_without_reading_target(self):
        calls = []
        self.start(lambda: (calls.append(1) or {"all_pass": True}))
        outside = self.root / "outside.json"
        outside.write_text(json.dumps({"op": "evaluate"}))
        path = self.workspace / ".harness-ipc" / (uuid.uuid4().hex + ".request.json")
        try:
            path.symlink_to(outside)
        except OSError as error:
            self.skipTest(f"Host does not permit test symlink creation: {error}")
        self.assertEqual(self.response(path)["error"], "invalid_evaluation_request")
        self.assertEqual(calls, [])

    def test_existing_client_is_never_overwritten(self):
        helper = self.workspace / "evaluate.py"
        helper.write_text("preserve user file")
        with self.assertRaises(FileExistsError):
            EvaluationBridge(self.workspace, lambda: {"all_pass": True}).start()
        self.assertEqual(helper.read_text(), "preserve user file")

    def test_directory_replacement_cannot_redirect_response_writes(self):
        bridge = self.start(lambda: {"all_pass": True})
        ipc = self.workspace / ".harness-ipc"
        displaced = self.workspace / "displaced-ipc"
        outside = self.root / "outside"
        outside.mkdir()
        try:
            ipc.rename(displaced)
        except PermissionError:
            # Windows anchored directory handle deliberately denies deletion/rename.
            self.assertEqual(os.name, "nt")
            self.assertEqual(list(outside.iterdir()), [])
            return
        try:
            try:
                ipc.symlink_to(outside, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"Host does not permit test symlink creation: {error}")
            time.sleep(0.15)
            self.assertEqual(list(outside.iterdir()), [])
            self.assertIsNotNone(bridge.last_error)
        finally:
            bridge.close()
            if ipc.is_symlink():
                ipc.unlink()
            displaced.rename(ipc)


if __name__ == "__main__":
    unittest.main()
