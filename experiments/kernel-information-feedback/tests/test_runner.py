"""Exercise live-entry gates and orchestration with in-memory transports only.

No WSL, network, credentials, Codex processes or GPU processes are used here.
The only subprocess test invokes the sealed runner entrypoint, which must reject
before importing the live transport or Linux-only gateway.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import runner
from controller import Session


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class ControllerContractTests(unittest.TestCase):
    def test_three_turns_preserve_one_thread_and_cumulative_usage(self):
        result = runner.simulate()
        self.assertEqual(result['completed_turns'], 3)
        self.assertEqual(result['thread_start_count'], 1)
        self.assertEqual(result['cumulative_tokens'], 270)
        self.assertTrue(result['same_thread_preserved'])
        self.assertEqual(result['model_calls'], 0)
        self.assertEqual(result['gpu_calls'], 0)

    def test_queue_wait_is_excluded_but_wall_limit_is_not(self):
        s = Session('fixed-thread', {'active_seconds': 100, 'budget_tokens': 1000,
                                   'wall_seconds': 200}, 0)
        action, active, wall = s.decide(150, 60)
        self.assertEqual((action, active, wall), ('continue_same_session', 90, 150))
        self.assertEqual(s.decide(200, 150)[0], 'wall_cap')

    def test_repeated_or_late_usage_event_does_not_double_spend(self):
        s = Session('fixed-thread', {'active_seconds': 100, 'budget_tokens': 1000,
                                   'wall_seconds': 200}, 0)
        s.update_usage({'inputTokens': 200, 'cachedInputTokens': 40, 'outputTokens': 20})
        s.update_usage({'inputTokens': 200, 'cachedInputTokens': 40, 'outputTokens': 20})
        s.update_usage({'inputTokens': 100, 'cachedInputTokens': 20, 'outputTokens': 10})
        self.assertEqual(s.tokens, 180)
        s.update_usage({'inputTokens': 300, 'cachedInputTokens': 60, 'outputTokens': 30})
        self.assertEqual(s.tokens, 270)

    def test_stall_is_three_consecutive_turns_and_new_candidate_resets(self):
        s = Session('fixed-thread', {'active_seconds': 100, 'budget_tokens': 1000,
                                   'wall_seconds': 200}, 0)
        for n, count in enumerate((0, 0, 1, 1, 1), 1):
            s.turn_id = f'turn-{n}'
            self.assertEqual(s.finish_turn(n, 0, count, 'completed')[0], 'continue_same_session')
        self.assertEqual(s.no_progress_turns, 2)
        self.assertEqual(s.finish_turn(6, 0, 1, 'completed')[0], 'stalled_three_turns')


class LaunchGateTests(unittest.TestCase):
    def test_real_launch_entrypoint_is_sealed_before_live_import(self):
        result = subprocess.run([sys.executable, str(ROOT/'runner.py'), '--launch'],
                                capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Experiment sealed', result.stderr)
        self.assertNotIn('No module named', result.stderr)

    def test_all_required_flags_must_be_boolean_true(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tests") as directory:
            root = Path(directory)
            save(root/'study.json', {'launch_enabled': 'false', 'inputs_sha256': {}})
            save(root/'activation.json', {'authorized': 'false'})
            save(root/'preflight.json', dict.fromkeys((
                'offline_verified', 'gpu_verified', 'ncu_sections_verified',
                'filesystem_isolation_verified', 'network_boundary_verified',
                'model_and_auth_verified', 'ready_to_launch'), 'false'))
            save(root/'frozen-manifest.json', {'files': {}})
            with self.assertRaises(RuntimeError):
                runner.launch_gates(root)

    def test_unverified_prerequisites_do_not_reach_frozen_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tests") as directory:
            root = Path(directory)
            save(root/'study.json', {'launch_enabled': True})
            save(root/'activation.json', {'authorized': True})
            save(root/'preflight.json', {'offline_verified': True})
            with self.assertRaisesRegex(RuntimeError, 'Unverified live prerequisites'):
                runner.launch_gates(root)


class TransportOfflineTests(unittest.TestCase):
    def test_send_logs_and_serializes_without_starting_process(self):
        import transport
        app = transport.AppServer.__new__(transport.AppServer)
        app.lock = threading.Lock()
        app.log = io.StringIO()
        app.proc = types.SimpleNamespace(stdin=io.StringIO())
        message = {'method': 'synthetic-no-network', 'params': {}}
        app.send(message)
        self.assertEqual(json.loads(app.proc.stdin.getvalue()), message)
        record = json.loads(app.log.getvalue())
        self.assertEqual(record['message'], message)
        self.assertEqual(record['direction'], 'client')
        self.assertIsInstance(record['time'], float)


class FakeProcess:
    def __init__(self, failed=False):
        self.failed = failed
        self.closed = False

    def poll(self):
        return 1 if self.failed else (0 if self.closed else None)


class LiveLoopWithFakeTransportTests(unittest.TestCase):
    def setup_case(self, root, *, startup_failure=False):
        job = {'id': 'synthetic-job', 'task': 'synthetic-task', 'shape': 'synthetic-shape',
               'arm': 'feedback_only', 'task_spec': 'inputs/task.json',
               'prompt': 'inputs/prompt.txt'}
        config = {'model': 'requested-model', 'effort': 'medium',
                  'limits': {'active_seconds': 1000, 'budget_tokens': 270,
                             'wall_seconds': 2000}}
        save(root/'study.json', config)
        save(root/'runtime-env.json', {'read_only_runtime_paths': []})
        save(root/'inputs/task.json', {'synthetic': True})
        (root/'inputs/prompt.txt').write_text('Synthetic controller test.', encoding='utf-8')
        (root/'client.py').write_text('# synthetic client; never executed\n', encoding='utf-8')
        work = None  # Assigned from the actual gateway CLI, not a path convention.
        records = root/'runs/synthetic-job/evaluations'
        observed = {'methods': [], 'app_closed': False, 'snapshot_closed_flags': [],
                    'app_constructed': 0, 'gateway_stops': 0, 'turn_threads': []}

        def fake_gateway_process(command, **kwargs):
            nonlocal work
            work = Path(command[command.index('--workspace')+1])
            proc = FakeProcess(failed=startup_failure)
            if not startup_failure:
                save(work/'.evaluator.json', {'port': 0, 'capability': 'synthetic-only'})
            return proc

        def fake_stop(proc):
            observed['gateway_stops'] += 1
            proc.closed = True

        def fake_snapshot(source, destination):
            observed['snapshot_closed_flags'].append(observed['app_closed'])
            shutil.copytree(source, destination)
            return hashlib.sha256((source/'candidate.py').read_bytes()).hexdigest()

        class FakeAppServer:
            def __init__(self, folder, auth, **kwargs):
                observed['app_constructed'] += 1
                self.events = queue.Queue()
                self.proc = FakeProcess()
                self.turn_number = 0

            def call(self, method, params, **kwargs):
                observed['methods'].append(method)
                if method == 'thread/start':
                    return {'model': 'requested-model',
                            'thread': {'id': 'one-thread', 'path': None}}
                if method == 'turn/start':
                    self.turn_number += 1
                    n = self.turn_number
                    if n > 3:
                        raise AssertionError('Controller exceeded synthetic token budget')
                    observed['turn_threads'].append(params['threadId'])
                    (work/'candidate/candidate.py').write_text(f'# source {n}\n', encoding='utf-8')
                    snap = records/f'eval-{n}'/'source'
                    shutil.copytree(work/'candidate', snap)
                    digest = hashlib.sha256((snap/'candidate.py').read_bytes()).hexdigest()
                    with (records/'events.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps({'id': f'eval-{n}', 'source_sha256': digest,
                                            'all_pass': True, 'speedup': 1.2+n/10})+'\n')
                    self.events.put({'method': 'thread/tokenUsage/updated', 'params': {
                        'threadId': 'one-thread', 'tokenUsage': {'total': {
                            'inputTokens': 100*n, 'cachedInputTokens': 20*n,
                            'outputTokens': 10*n}}}})
                    self.events.put({'method': 'turn/completed', 'params': {
                        'threadId': 'one-thread', 'turn': {'id': f'turn-{n}', 'status': 'completed'}}})
                    return {'turn': {'id': f'turn-{n}'}}
                if method == 'turn/interrupt':
                    return {}
                raise AssertionError('Unexpected live RPC: '+method)

            def close(self, auth):
                observed['app_closed'] = True
                self.proc.closed = True

        modules = {
            'transport': types.SimpleNamespace(AppServer=FakeAppServer, stop=fake_stop),
            'gateway': types.SimpleNamespace(snapshot=fake_snapshot),
            'sandbox': types.SimpleNamespace(command_prefix=lambda *args: ['synthetic-prefix']),
        }
        return config, job, observed, modules, fake_gateway_process

    def test_live_loop_uses_one_thread_and_snapshots_only_after_shutdown(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tests") as directory:
            root = Path(directory)
            config, job, seen, modules, process = self.setup_case(root)
            with patch.object(runner, 'ROOT', root), patch.dict(sys.modules, modules), \
                 patch.object(runner.subprocess, 'Popen', side_effect=process):
                runner.run_job(config, job, root/'never-read-auth.json')
            self.assertEqual(seen['methods'].count('thread/start'), 1)
            self.assertEqual(seen['methods'].count('turn/start'), 3)
            self.assertEqual(seen['turn_threads'], ['one-thread']*3)
            self.assertEqual(seen['snapshot_closed_flags'], [True])
            final = json.loads((root/'runs/synthetic-job/final.json').read_text())
            self.assertEqual(final['budget_tokens'], 270)
            self.assertEqual(final['completed_turns'], 3)
            self.assertEqual(final['stop_reason'], 'token_cap')
            self.assertFalse(final['selection']['hidden_validation_complete'])

    def test_gateway_startup_failure_does_not_start_model_or_snapshot(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tests") as directory:
            root = Path(directory)
            config, job, seen, modules, process = self.setup_case(root, startup_failure=True)
            with patch.object(runner, 'ROOT', root), patch.dict(sys.modules, modules), \
                 patch.object(runner.subprocess, 'Popen', side_effect=process):
                with self.assertRaisesRegex(RuntimeError, 'Gateway startup failed'):
                    runner.run_job(config, job, root/'never-read-auth.json')
            self.assertEqual(seen['app_constructed'], 0)
            self.assertEqual(seen['snapshot_closed_flags'], [])
            self.assertTrue((root/'runs/synthetic-job/failure.json').exists())
            self.assertFalse((root/'runs/synthetic-job/final.json').exists())
            self.assertGreaterEqual(seen['gateway_stops'], 1)


if __name__ == '__main__':
    unittest.main()
