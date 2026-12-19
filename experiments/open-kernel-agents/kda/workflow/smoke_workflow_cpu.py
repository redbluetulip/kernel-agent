"""Exercise manual phases, evidence linkage and model-route guards without a model."""

import csv
import json
import os
from pathlib import Path
import queue
import select
import signal
import subprocess
import sys
import tempfile
import unittest

import driver
import model_smoke


class FakeAppServer:
    def __init__(self, workspace, *, effort='medium', thread='thread-1'):
        self.workspace = workspace
        self.calls = []
        self.effort = effort
        self.thread = thread
        self.events = iter([
            {'method': 'thread/tokenUsage/updated', 'params': {
                'threadId': self.thread, 'turnId': 't1', 'tokenUsage': {'total': {'inputTokens': 30, 'outputTokens': 10}},
            }},
            {'method': 'turn/completed', 'params': {
                'threadId': self.thread, 'turn': {'id': 't1', 'status': 'completed'},
            }},
        ])

    def call(self, method, params, _timeout):
        self.calls.append((method, params))
        if method == 'initialize':
            return {'codexHome': '/session-home/codex-home'}
        if method in ('thread/start', 'thread/resume'):
            return {'cwd': str(self.workspace), 'approvalPolicy': 'never', 'thread': {'id': self.thread},
                    'model': 'gpt-6-astra', 'modelProvider': 'openai', 'reasoningEffort': self.effort,
                    'sandbox': {'networkAccess': False}, 'activePermissionProfile': {'id': 'kda-plan'}}
        if method == 'turn/start':
            return {'turn': {'id': 't1'}}
        raise AssertionError(f'Unexpected RPC {method}')

    def send(self, message):
        self.calls.append((message['method'], message.get('params')))

    def event(self, _timeout):
        try:
            return next(self.events)
        except StopIteration:
            raise queue.Empty from None


class WorkflowTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux parent-death signal')
    def test_parent_death_closes_nested_process(self):
        child = ('import os, signal, sys; from driver import guard_parent; '
                 'guard_parent(int(sys.argv[1])); print(os.getpid(), flush=True); signal.pause()')
        parent = ('import os, signal, subprocess, sys; '
                  'subprocess.Popen([sys.executable, "-B", "-c", sys.argv[1], str(os.getpid())]); signal.pause()')
        process = subprocess.Popen([sys.executable, '-B', '-c', parent, child], cwd=Path(driver.__file__).parent,
                                   stdout=subprocess.PIPE, text=True)
        child_pid = None
        with process:
            try:
                ready, _, _ = select.select([process.stdout], [], [], 5)
                self.assertTrue(ready, 'Nested Python process did not reach its parent guard')
                child_pid = int(process.stdout.readline())
                process.kill()
                process.wait(timeout=5)
                closed, _, _ = select.select([process.stdout], [], [], 5)
                self.assertTrue(closed, 'Nested app-server mock outlived its parent')
                self.assertEqual(process.stdout.read(1), '')
                child_pid = None
            finally:
                if process.poll() is None:
                    process.kill()
                if child_pid is not None:
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_frozen_native_prompt_and_three_task_contracts(self):
        for task_id in ('dsa_decode_fwd', 'gdn_fwd', 'moe_fp8_fwd'):
            task = json.loads((driver.ROOT / 'task_inputs' / f'{task_id}.json').read_text(encoding='utf-8'))
            prompt = driver.phase_prompt('draft', task, [])
            self.assertIn(task['description'], prompt)
            self.assertIn('docs/draft.md', prompt)
            self.assertNotIn('<fill in', prompt)
        self.assertIn('docs/plan.md', driver.phase_prompt('plan', {}, []))
        self.assertIn('e-previous', driver.phase_prompt('implementation', {}, ['e-previous']))

    def test_phase_permissions_and_persistent_thread_mapping(self):
        workspace = driver.ROOT / 'smoke' / 'fake-workspace'
        access = driver.access_config(workspace)
        plan = access['permissions'][driver.PLAN_PROFILE]['filesystem']
        build = access['permissions'][driver.BUILD_PROFILE]['filesystem']
        self.assertEqual(plan[str(workspace)], 'read')
        self.assertNotIn(str(workspace / 'candidate'), plan)
        self.assertNotIn(str(workspace / '.harness-ipc'), plan)
        self.assertEqual(build[str(workspace / 'candidate')], 'write')
        self.assertEqual(build[str(workspace / '.harness-ipc')], 'write')
        self.assertEqual(build[str(workspace / 'docs/plan.md')], 'read')
        for settings in (plan, build):
            self.assertEqual(settings[model_smoke.AUTH_PATH], 'deny')
            self.assertEqual(settings[driver.SESSIONS], 'deny')
            self.assertEqual(settings[driver.SKILLS], 'read')
        app = FakeAppServer(workspace)
        self.assertEqual(driver.open_thread(app, workspace, None), 'thread-1')
        self.assertEqual(driver.run_turn(app, workspace, 'thread-1', 'draft', 'test')['usage']['outputTokens'], 10)
        self.assertEqual(app.calls[-1][1]['permissions'], driver.PLAN_PROFILE)
        resumed = FakeAppServer(workspace)
        self.assertEqual(driver.open_thread(resumed, workspace, 'thread-1'), 'thread-1')
        self.assertEqual(resumed.calls[-1][0], 'thread/resume')
        driver.run_turn(resumed, workspace, 'thread-1', 'implementation', 'test')
        self.assertEqual(resumed.calls[-1][1]['permissions'], driver.BUILD_PROFILE)
        with self.assertRaisesRegex(RuntimeError, 'different model'):
            driver.open_thread(FakeAppServer(workspace, effort='high'), workspace, None)
        with self.assertRaisesRegex(RuntimeError, 'original Codex'):
            driver.open_thread(FakeAppServer(workspace, thread='other'), workspace, 'thread-1')

    def test_provenance_decisions_and_staged_artifacts(self):
        with tempfile.TemporaryDirectory(dir=driver.ROOT / 'smoke', prefix='workflow-cpu-') as directory:
            root = Path(directory)
            workspace = root / 'workspace'
            docs = workspace / 'docs'
            docs.mkdir(parents=True)
            state = {'turns': []}
            self.assertEqual(driver.workflow_phase(state), 'draft')
            with self.assertRaisesRegex(RuntimeError, 'did not produce'):
                driver.check_phase_artifact(workspace, 'draft')
            (docs / 'draft.md').write_text('A draft\n', encoding='utf-8')
            driver.check_phase_artifact(workspace, 'draft')
            state['turns'].append({'phase': 'draft'})
            self.assertEqual(driver.workflow_phase(state), 'plan')
            (docs / 'plan.md').write_text('An executable plan\n', encoding='utf-8')
            driver.check_phase_artifact(workspace, 'plan')
            state['turns'].append({'phase': 'plan'})
            self.assertEqual(driver.workflow_phase(state), 'implementation')
            digests = driver.planning_digests(workspace)
            self.assertEqual(set(digests), {'draft', 'plan'})
            (docs / 'plan.md').write_text('A changed plan\n', encoding='utf-8')
            self.assertNotEqual(digests, driver.planning_digests(workspace))
            for index, verdict in enumerate((('e1', 'abc', True, 'evaluate'), ('e2', 'def', False, 'evaluate'),
                                              ('e3', 'abc', False, 'check'))):
                ident, digest, passed, op = verdict
                path = root / 'measurements' / ident
                path.mkdir(parents=True)
                row = {'operation': op, 'evaluation_id': ident, 'source_sha256': digest,
                       'active_seconds': index + 1, 'all_pass': passed, 'status': 'ok' if passed else 'error'}
                if passed:
                    row.update(candidate_id='c-' + digest, log_score=0.2)
                (path / 'verdict.json').write_text(json.dumps(row), encoding='utf-8')
            results = driver.trusted_results(workspace)
            self.assertEqual(list(results), ['e1', 'e2'])
            keep = {'evaluation_id': 'e1', 'candidate_id': 'c-abc', 'parent_candidate_id': None,
                    'decision': 'keep', 'reason': 'Full test passed and had a positive score.'}
            reject = {'evaluation_id': 'e2', 'candidate_id': 'c-def', 'parent_candidate_id': 'c-abc',
                      'decision': 'reject', 'reason': 'Correctness failed after changing tiling.'}
            (docs / 'decisions.jsonl').write_text('\n'.join(map(json.dumps, (keep, reject))), encoding='utf-8')
            records = driver.decisions(workspace)
            self.assertFalse(driver.reconcile(records, {}, results))
            self.assertEqual(driver.reconcile({'e1': keep}, {}, results), ['e2'])
            with self.assertRaisesRegex(RuntimeError, 'no eligible'):
                driver.reconcile({'e2': {**reject, 'decision': 'keep'}}, {}, results)
            with self.assertRaisesRegex(RuntimeError, 'changed'):
                driver.reconcile({}, records, results)
            with self.assertRaisesRegex(RuntimeError, 'distinct previously evaluated'):
                driver.reconcile({'e1': {**keep, 'parent_candidate_id': 'c-def'}}, {}, results)
            weak = {**results['e1'], 'candidate_id': 'c-ghi', 'log_score': 0.1}
            with self.assertRaisesRegex(RuntimeError, 'regresses the qualified parent'):
                driver.reconcile({'e4': {**keep, 'evaluation_id': 'e4', 'candidate_id': 'c-ghi',
                                         'parent_candidate_id': 'c-abc'}}, {}, {**results, 'e4': weak})
            driver.publish_results(workspace, results, records)
            with (workspace / 'benchmark.csv').open(encoding='utf-8', newline='') as handle:
                self.assertEqual([row['evaluation_id'] for row in csv.DictReader(handle)], ['e1', 'e2'])
            ledger = [json.loads(line) for line in (workspace / 'candidates.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(ledger[1]['adjudication']['decision'], 'reject')

    def test_bounded_smoke_requires_command_and_model_echo(self):
        expected = 'KDA-SMOKE-example'
        key = {'threadId': 'thread-1', 'turnId': 'turn-1'}
        messages = [
            {'method': 'item/completed', 'params': {**key, 'item': {
                'type': 'commandExecution', 'exitCode': 0, 'command': '/usr/bin/python3 -B tool_probe.py --implementation-profile',
                'aggregatedOutput': expected + '\n',
            }}},
            {'method': 'item/completed', 'params': {**key, 'item': {'type': 'agentMessage', 'text': expected}}},
            {'method': 'thread/tokenUsage/updated', 'params': {**key, 'tokenUsage': {'total': {
                'inputTokens': 30, 'cachedInputTokens': 5, 'outputTokens': 10,
            }}}},
            {'method': 'turn/completed', 'params': {**key, 'turn': {'id': 'turn-1', 'status': 'completed'}}},
        ]
        self.assertEqual(model_smoke.verify_observations(messages, 'thread-1', 'turn-1', expected)['outputTokens'], 10)
        with self.assertRaisesRegex(RuntimeError, 'isolated command return'):
            model_smoke.verify_observations(messages[1:], 'thread-1', 'turn-1', expected)
        with self.assertRaisesRegex(RuntimeError, 'isolated command return'):
            model_smoke.verify_observations([messages[0], *messages], 'thread-1', 'turn-1', expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
