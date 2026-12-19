"""CPU-only intervention/continuation contract tests; no model, GPU or network.

Run: python -m unittest discover -s kernel_information_study/tests -v
Set STUDY_CONFIG to test another prepared study.json. Plan checks explicitly skip
until preparation exists; do not confuse a skipped plan check with acceptance.
"""
from __future__ import annotations

import collections
import copy
import csv
import io
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import policy

HEADERS = (
    'ID', 'Process ID', 'Process Name', 'Host Name', 'Kernel Name',
    'Section Name', 'Metric Name', 'Metric Unit', 'Metric Value',
    'Rule Name', 'Rule Type', 'Rule Description', 'Estimated Speedup',
)


def fixture_csv():
    """Include duplicate counters, unavailable values and NCU recommendation rows."""
    fields = [
        ('0', 'kernel_a', 'SpeedOfLight', 'Duration', 'us', '123.4'),
        ('0', 'kernel_a', 'SpeedOfLight', 'Duration', 'us', '123.4'),
        ('1', 'kernel_a', 'SpeedOfLight', 'Duration', 'us', '98.7'),
        ('1', 'kernel_b', 'Occupancy', 'Achieved Occupancy', '%', 'N/A'),
        ('1', 'kernel_b', 'Occupancy', 'Missing Counter', '%', ''),
        ('1', 'kernel_b', 'SpeedOfLight', 'Elapsed Cycles', 'cycle', '1,234.5'),
        ('2', 'kernel_c', 'SchedulerStats', 'Signed Probe', '', '-1.2e-3'),
    ]
    stream = io.StringIO(newline='')
    stream.write('==PROF== synthetic diagnostic; not an NCU header\n')
    writer = csv.DictWriter(stream, HEADERS, lineterminator='\n')
    writer.writeheader()
    for launch, kernel, section, metric, unit, value in fields:
        writer.writerow({
            'ID': launch, 'Process ID': '999999', 'Process Name': 'private_process',
            'Host Name': 'PRIVATE_HOST', 'Kernel Name': kernel,
            'Section Name': section, 'Metric Name': metric,
            'Metric Unit': unit, 'Metric Value': value,
            'Rule Description': 'PRIVATE_RULE_ADVICE_should_not_be_exposed',
            'Estimated Speedup': '999',
        })
    writer.writerow({
        'ID': '0', 'Kernel Name': 'kernel_a', 'Section Name': 'SpeedOfLight',
        'Rule Name': 'SOLBottleneck', 'Rule Type': 'OPT',
        'Rule Description': 'PRIVATE_RULE_ADVICE: inspect warp stalls',
        'Estimated Speedup': '99.9',
    })
    writer.writerow({'ID': '0', 'Rule Name': 'EMPTY_RULE_ONLY'})
    return stream.getvalue(), fields


def row_multiset(rows):
    """Normalization permits integer/string row IDs but never drops duplicate rows."""
    return collections.Counter(
        tuple((key, str(value)) for key, value in sorted(row.items()))
        for row in rows
    )


class MetricInterventionTests(unittest.TestCase):
    def setUp(self):
        self.text, self.fields = fixture_csv()

    def test_rule_advice_and_process_metadata_are_excluded(self):
        rows = policy.canonical_metrics(self.text)
        content = json.dumps(rows)
        for sentinel in ('PRIVATE_RULE_ADVICE', 'SOLBottleneck', 'EMPTY_RULE_ONLY',
                         'PRIVATE_HOST', 'private_process', '999999'):
            self.assertNotIn(sentinel, content)
        for row in rows:
            self.assertEqual(set(row), set(policy.METRIC_FIELDS))
            self.assertNotIn('Rule Description', row)
            self.assertNotIn('Estimated Speedup', row)

    def test_missing_values_duplicates_and_launch_identity_survive(self):
        rows = policy.canonical_metrics(self.text)
        self.assertEqual(len(rows), len(self.fields))
        self.assertEqual(len({row['row_id'] for row in rows}), len(rows))
        durations = [row for row in rows if row['metric'] == 'Duration']
        self.assertEqual(len(durations), 3)
        self.assertEqual(collections.Counter(row['launch_id'] for row in durations),
                         {'0': 2, '1': 1})
        self.assertEqual(next(r['value'] for r in rows if r['metric'] == 'Achieved Occupancy'), 'N/A')
        self.assertEqual(next(r['value'] for r in rows if r['metric'] == 'Missing Counter'), '')
        self.assertEqual(next(r['value'] for r in rows if r['metric'] == 'Elapsed Cycles'), '1,234.5')
        self.assertEqual(next(r['value'] for r in rows if r['metric'] == 'Signed Probe'), '-1.2e-3')
        self.assertEqual(rows, policy.canonical_metrics(self.text))

    def test_raw_and_grouped_are_reversible_same_information(self):
        rows = policy.canonical_metrics(self.text)
        before = copy.deepcopy(rows)
        csv_rows = list(csv.DictReader(io.StringIO(policy.raw_packet(rows))))
        grouped_rows = policy.flatten_grouped(policy.grouped_packet(rows))
        self.assertEqual(row_multiset(rows), row_multiset(csv_rows))
        self.assertEqual(row_multiset(rows), row_multiset(grouped_rows))
        self.assertEqual(rows, before, 'Rendering must not mutate canonical measurements')

    def test_all_arms_share_status_but_control_gets_no_panel(self):
        rows = policy.canonical_metrics(self.text)
        packets = {arm: policy.information_packet(arm, rows, 'collected') for arm in policy.ARMS}
        control = packets['feedback_only']
        self.assertIsNone(control['data'])
        self.assertEqual(control['format'], 'withheld')
        self.assertNotIn('kernel_a', json.dumps(control))
        self.assertNotIn('123.4', json.dumps(control))
        self.assertEqual({p['profile_status'] for p in packets.values()}, {'collected'})
        self.assertEqual(len({p['collection_policy'] for p in packets.values()}), 1)
        csv_rows = list(csv.DictReader(io.StringIO(packets['raw_metrics']['data'])))
        grouped_rows = policy.flatten_grouped(packets['grouped_metrics']['data'])
        self.assertEqual(row_multiset(csv_rows), row_multiset(grouped_rows))

    def test_missing_header_fails_closed(self):
        for value in ('', '==ERROR== profile import failed', 'Metric Name,Other\nDuration,1\n'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                policy.canonical_metrics(value)

    def test_real_ncu_omitted_advisory_tail_keeps_numeric_rows(self):
        stream = io.StringIO(newline='')
        writer = csv.writer(stream)
        writer.writerow(HEADERS)
        writer.writerow(['0', '5724', 'python', 'localhost', 'part',
                         'GPU Speed Of Light Throughput', 'Duration', 'us', '25.73', ''])
        # Truncation before Metric Value must still be rejected.
        writer.writerow(['0', '5724', 'python', 'localhost', 'part',
                         'GPU Speed Of Light Throughput', 'Duration', 'us'])
        rows = policy.canonical_metrics(stream.getvalue())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['value'], '25.73')


class PublicEvaluationTests(unittest.TestCase):
    def test_sensitive_nested_fields_are_not_forwarded(self):
        marker = 'DO_NOT_EXPOSE_PRIVATE_VALUE'
        private = {
            'id': 'evaluation-001', 'source_sha256': 'a' * 64, 'all_pass': True,
            'speedup': 1.4, 'min_shape_speedup': 1.4, 'goal_reached': True,
            'error': marker, 'profile_directory': marker, 'process_log': marker,
            'baseline': {'commit': marker}, 'gpu_telemetry': {'before': marker},
            'shapes': {'shape_a': {
                'all_pass': True, 'speedup': 1.4, 'baseline': {'source': marker},
                'candidate': {'median_us': 10, 'samples_us': [marker], 'method': marker},
                'reference': {'median_us': 14, 'private_source': marker},
                'checks': [{'seed': 101, 'all_pass': True, 'inputs_unchanged': True,
                    'private_input': marker, 'reason': marker,
                    'outputs': [{'pass': True, 'max_abs_error': 0.0,
                                 'atol': 0.01, 'rtol': 0.02, 'oracle': marker}]}],
            }},
        }
        before = copy.deepcopy(private)
        result = policy.public_evaluation(private)
        self.assertNotIn(marker, json.dumps(result))
        self.assertNotIn('seed', json.dumps(result))
        self.assertNotIn('goal_reached', result)
        self.assertEqual(result['shapes']['shape_a']['candidate_median_us'], 10)
        self.assertEqual(result['shapes']['shape_a']['reference_median_us'], 14)
        self.assertEqual(result['shapes']['shape_a']['checks'][0]['outputs'][0]['max_abs_error'], 0.0)
        self.assertEqual(private, before)

    def test_execution_failure_is_generic(self):
        result = policy.public_evaluation({'returncode': 124,
            'error': 'PRIVATE_PATH /private/fixture/secret.py',
            'profile_directory': 'PRIVATE_REPORT', 'all_pass': False})
        self.assertEqual(result['execution_status'], 'candidate_execution_failed')
        self.assertNotIn('PRIVATE', json.dumps(result))

    def test_candidate_diagnostic_never_preserves_bearer_token_or_private_path(self):
        # Synthetic markers only: no real credentials are read by this test.
        result = policy.public_evaluation({'returncode': 1, 'all_pass': False,
            'error': 'CompilationError: bad tensor rank\n'
                     'Authorization: Bearer ' + 'SYNTHETIC_PRIVATE_BEARER\n'
                     'access_token=' + 'SYNTHETIC_PRIVATE_ACCESS\n'
                     'File /private/fixture/reference.py line 1\n'})
        rendered = json.dumps(result)
        for marker in ('SYNTHETIC_PRIVATE_BEARER', 'SYNTHETIC_PRIVATE_ACCESS',
                       '/private/fixture/reference.py'):
            self.assertNotIn(marker, rendered)


class ContinuationTests(unittest.TestCase):
    LIMITS = {'active_seconds': 7200, 'budget_tokens': 1000000, 'wall_seconds': 86400}

    def action(self, **overrides):
        args = {'active_seconds': 60, 'tokens': 1000, 'wall_seconds': 120,
                'limits': self.LIMITS, 'no_progress_turns': 0, 'turn_status': 'completed'}
        args.update(overrides)
        return policy.next_action(**args)

    def test_completed_turn_and_performance_target_do_not_end_session(self):
        # Goal score is deliberately not an input to the stopping policy.
        for achieved_score in (0.5, 1.2, 10.0):
            evaluation = {'goal_reached': achieved_score >= 1.2, 'speedup': achieved_score}
            self.assertEqual(self.action(), 'continue_same_session', evaluation)
        self.assertEqual(self.action(no_progress_turns=2), 'continue_same_session')
        text = policy.continuation(60, 1000, self.LIMITS)
        self.assertIn('same implementation in this session', text)
        self.assertIn('reaching 1.2x does not end', text)

    def test_each_budget_expires_at_its_boundary(self):
        self.assertEqual(self.action(active_seconds=7200), 'active_time_cap')
        self.assertEqual(self.action(tokens=1000000), 'token_cap')
        self.assertEqual(self.action(wall_seconds=86400), 'wall_cap')
        self.assertEqual(self.action(active_seconds=7199.9, tokens=999999, wall_seconds=86399.9),
                         'continue_same_session')

    def test_stall_and_failure_are_not_success(self):
        self.assertEqual(self.action(no_progress_turns=3), 'stalled_three_turns')
        self.assertEqual(self.action(turn_status='failed'), 'infrastructure_or_model_failure')
        self.assertEqual(self.action(turn_status='interrupted'), 'infrastructure_or_model_failure')

    def test_continuation_does_not_create_negative_remaining_budget(self):
        text = policy.continuation(8000, 1100000, self.LIMITS)
        self.assertIn('0 seconds', text)
        self.assertIn('budget: 0', text)
        self.assertNotIn('-800', text)
        self.assertNotIn('-100000', text)


class PreparedDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get('STUDY_CONFIG',
            ROOT / 'study.json'))
        if not path.is_file():
            raise unittest.SkipTest('study.json not prepared yet; rerun after preparation')
        cls.path = path
        cls.study = json.loads(path.read_text(encoding='utf-8-sig'))

    def test_complete_27_job_factorial_and_nine_job_pilot(self):
        jobs = self.study['jobs']
        self.assertEqual(len(jobs), 27)
        self.assertEqual(len({j['id'] for j in jobs}), 27)
        self.assertEqual([j['order'] for j in jobs], list(range(27)))
        keys = [(j['task'], j['shape'], j['repeat'], j['arm']) for j in jobs]
        self.assertEqual(len(set(keys)), 27)
        self.assertEqual(collections.Counter(j['arm'] for j in jobs), dict.fromkeys(policy.ARMS, 9))
        pilot = self.study['pilot_job_ids']
        self.assertEqual(len(pilot), 9)
        self.assertEqual(set(pilot), {j['id'] for j in jobs if j['repeat'] == 1})

    def test_arm_order_is_balanced_within_each_task_over_repeats(self):
        blocks = collections.defaultdict(list)
        for job in self.study['jobs']:
            blocks[(job['task'], job['shape'], job['repeat'])].append(job)
        positions = collections.defaultdict(collections.Counter)
        for (task, shape, repeat), jobs in blocks.items():
            ordered = sorted(jobs, key=lambda j: j['order'])
            self.assertEqual({j['arm'] for j in ordered}, set(policy.ARMS))
            self.assertEqual(len(ordered), 3)
            for position, job in enumerate(ordered):
                positions[(task, shape, job['arm'])][position] += 1
        for counter in positions.values():
            self.assertEqual(counter, {0: 1, 1: 1, 2: 1})

    def test_common_prompt_specs_and_no_automatic_activation(self):
        jobs = self.study['jobs']
        self.assertEqual(len({j['prompt'] for j in jobs}), 1)
        specs = collections.defaultdict(set)
        for job in jobs:
            specs[(job['task'], job['shape'])].add(job['task_spec'])
            self.assertTrue((self.path.parent / job['task_spec']).is_file())
            self.assertTrue((self.path.parent / job['prompt']).is_file())
        self.assertTrue(all(len(v) == 1 for v in specs.values()))
        self.assertFalse(self.study['launch_enabled'])
        self.assertFalse(self.study['formal_runs_started'])
        activation = json.loads((self.path.parent / 'activation.json').read_text(encoding='utf-8-sig'))
        self.assertFalse(activation['authorized'])
        self.assertTrue(self.study['continuation']['same_session'])
        self.assertFalse(self.study['continuation']['stop_on_target'])
        self.assertTrue(self.study['profiling']['all_arms_collect'])
        self.assertFalse(self.study['profiling']['rule_prose_exposed'])


if __name__ == '__main__':
    unittest.main()
