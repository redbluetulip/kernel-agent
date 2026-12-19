import ast
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analysis import analyze
from src.checkpoint_manager import load_prepared, prepare, transform
from src.cli import parser_for
from src.config import ROOT, load_config, matrix
from src.evaluator import evaluate, objective
from src.experiment_logger import digest, file_hash, lock, read_json, write_json
from src.feedback_builder import build_messages
from src.generation_runner import evaluate_saved, generate_one, run_pilot
from src.harness_adapter import MockProvider, api_parameters, contract_check, extract_code
from src.selection_fidelity import kendall_tau_b, measure_parents, rank_metrics, run_selection


CODE = "def kernel_function(x):\n    return x\n"


def requires_checkouts(test):
    exp = load_config()["experiment"]
    available = all((Path(exp[key]) / ".git").exists() for key in ("harness_root", "kernelbench_root"))
    return unittest.skipUnless(available, "Requires the pinned KernelAgent and KernelBench checkouts")(test)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def test_matrix_is_48_independent_units(self):
        plan = matrix(self.cfg)
        self.assertEqual(len(plan), 48)
        self.assertEqual(len({u['id'] for u in plan}), 48)
        self.assertEqual(plan, matrix(self.cfg))
        for task in self.cfg['tasks']:
            for cp in self.cfg['tasks'][task]['checkpoints']:
                for condition in self.cfg['experiment']['conditions']:
                    self.assertEqual(sum(u['task'] == task and u['checkpoint'] == cp and u['condition'] == condition for u in plan), 4)

    def test_controlled_prompt_only_feedback_varies(self):
        task = self.cfg['tasks']['matvec']
        perf = {'clear_l2_cache': True, 'per_shape': {s['id']: {'candidate_ms': 123.456+i,
                'candidate_block_medians_ms': [123.456+i]*5} for i, s in enumerate(task['shapes'])}}
        messages = {c: build_messages('matvec', task, CODE, c, perf, {'gpu_name': 'fake'}) for c in self.cfg['experiment']['conditions']}
        prefix = lambda msg: msg[1]['content'].split('PERFORMANCE_FEEDBACK\n')[0]
        self.assertEqual(prefix(messages['full']), prefix(messages['cheap_shape']))
        self.assertEqual(prefix(messages['full']), prefix(messages['no_performance']))
        self.assertEqual(messages['full'][0], messages['no_performance'][0])
        cheap = messages['cheap_shape'][1]['content']
        none = messages['no_performance'][1]['content']
        self.assertIn('123.456', cheap)
        self.assertNotIn('124.456', cheap)
        self.assertNotIn('123.456', none)
        self.assertIn('unmeasured', cheap)

    @requires_checkouts
    def test_static_transform_out_of_place(self):
        for tid, task in self.cfg['tasks'].items():
            source = (Path(self.cfg['experiment']['harness_root']) / task['source']).read_text(encoding='utf-8')
            for params in task['pool']:
                code, recipe = transform(source, tid, params)
                ast.parse(code)
                contract_check(code)
                self.assertTrue(recipe)
                if tid == 'rmsnorm':
                    self.assertIn('out=torch.empty_like(x)', code)

    def test_tau_and_ties(self):
        self.assertEqual(kendall_tau_b([1,2,3],[1,2,3]), 1)
        self.assertEqual(kendall_tau_b([1,2,3],[3,2,1]), -1)
        self.assertIsNone(kendall_tau_b([1,1],[1,1]))
        self.assertFalse(rank_metrics([1,1,2],[1,1,2])['top1_agreement'])
        self.assertAlmostEqual(rank_metrics([1,2,3],[3,2,1])['full_regret_of_cheap_top1'], 2)

    def test_objective_renormalizes_subset(self):
        task = self.cfg['tasks']['matvec']
        self.assertEqual(objective({'small': {'candidate_ms': 2}}, task), 2)
        self.assertEqual(objective({s['id']: {'candidate_ms': i+1} for i,s in enumerate(task['shapes'])}, task), 2.5)

    def test_params_no_silent_override(self):
        model = dict(self.cfg['model'], model='fixed-model', seed_supported=True, temperature=None)
        params = api_parameters(model, [], 81)
        self.assertEqual(params['seed'],81)
        self.assertNotIn('temperature',params)
        self.assertEqual(params['n'],1)
        self.assertFalse(params['stream'])
        self.assertNotIn('tools',params)

    def test_bad_code_not_executed(self):
        for code in ('import os\ndef kernel_function(x): return x', 'def kernel_function(x): return torch.matmul(x,x)',
                     'def kernel_function(x): return open("x")', 'def invalid(:'):
            with self.assertRaises((ValueError,SyntaxError)):
                contract_check(code)

    def test_parser_requires_explicit_mode(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser_for('run_pilot').parse_args(['--prepared','p','--selection','s','--output','o'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser_for('check_selection_fidelity').parse_args(['--prepared','p','--output','o','--mode','wrong'])

    def test_lock_is_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            with lock(Path(temp)/'lock'):
                with self.assertRaises(RuntimeError):
                    with lock(Path(temp)/'lock'):
                        pass

    @requires_checkouts
    def test_no_gpu_or_sdk_import_from_cli(self):
        code = "import sys; from src.config import load_config; from src.environment import check_environment; check_environment(load_config(), True); assert 'torch' not in sys.modules; assert 'openai' not in sys.modules; assert 'triton' not in sys.modules"
        subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True,capture_output=True)

    def test_real_supervisor_rejects_bad_syntax_without_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'bad.py').write_text('def invalid(:',encoding='utf-8')
            with patch('src.evaluator.subprocess.Popen',side_effect=AssertionError('must not execute')):
                result=evaluate(self.cfg,'matvec',root/'bad.py',root/'bad.py',root/'out')
            self.assertEqual(result['status'],'candidate_failure')
            self.assertEqual(result['failure'],'syntax_or_contract')

    def test_timeout_supervision_without_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'code.py').write_text(CODE,encoding='utf-8')
            write_json(root/'out/stage.json',{'owner':'candidate','phase':'compile_correctness'})
            class Process:
                pid=999999999
                calls=0
                def wait(inner,timeout=None):
                    inner.calls+=1
                    if inner.calls == 1:
                        raise subprocess.TimeoutExpired('fake-worker',timeout)
                    return 0
                def kill(inner):
                    pass
            with patch('src.evaluator.subprocess.Popen',return_value=Process()), patch('src.evaluator.os.killpg',create=True):
                result=evaluate(self.cfg,'matvec',root/'code.py',root/'code.py',root/'out')
            self.assertEqual(result['status'],'candidate_failure')
            self.assertEqual(result['failure'],'timeout_or_interruption')


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.cfg = load_config()
        self.cfg['model']['retry_backoff_seconds'] = 0
        self.unit = matrix(self.cfg)[0]
        self.messages = [{'role':'user','content':'fixed'}]
        self.ledger = {'attempts': []}

    def tearDown(self):
        self.temp.cleanup()

    def run_one(self, **kwargs):
        defaults = dict(cfg=self.cfg, unit=self.unit, directory=self.path/'unit', messages=self.messages, parent_code=CODE,
                        mock=False, ledger=self.ledger, ledger_path=self.path/'ledger.json', cap=48)
        defaults.update(kwargs)
        return generate_one(**defaults)

    def raw(self):
        raw = MockProvider(CODE).generate({})
        del raw['synthetic']
        return raw

    def test_ambiguous_request_never_silently_retried(self):
        class Provider:
            calls=0
            def generate(inner, params):
                inner.calls+=1
                raise TimeoutError('SECRET_DO_NOT_LOG')
        provider=Provider()
        self.assertEqual(self.run_one(provider=provider)['status'],'api_uncertain')
        self.assertEqual(self.run_one(provider=provider)['status'],'api_uncertain')
        self.assertEqual(provider.calls,1)
        self.assertNotIn('SECRET_DO_NOT_LOG',(self.path/'unit/state.json').read_text())
        self.run_one(provider=provider,retry_uncertain=True)
        self.assertEqual(provider.calls,2)

    def test_started_before_crash_is_uncertain(self):
        write_json(self.path/'unit/state.json', dict(self.unit,status='request_started',attempts=1))
        with patch('src.generation_runner.RealProvider', side_effect=AssertionError('must not instantiate')):
            self.assertEqual(self.run_one()['status'],'api_uncertain')

    def test_saved_response_recovered_without_api(self):
        write_json(self.path/'unit/raw_response.json',self.raw())
        write_json(self.path/'unit/state.json',dict(self.unit,status='request_started',attempts=1))
        with patch('src.generation_runner.RealProvider',side_effect=AssertionError('No API')):
            state=self.run_one()
        self.assertEqual(state['status'],'generated')
        self.assertTrue((self.path/'unit/candidate.py').exists())

    def test_global_call_cap(self):
        with patch('src.generation_runner.RealProvider',side_effect=AssertionError('No API')):
            self.assertEqual(self.run_one(cap=0)['status'],'budget_exhausted')

    def test_rate_limit_counts_all_attempts(self):
        class Limit(Exception):
            status_code=429
        class Provider:
            calls=0
            def generate(inner,params):
                inner.calls+=1
                raise Limit()
        provider=Provider()
        state=self.run_one(provider=provider)
        self.assertEqual(state['status'],'rate_limited')
        self.assertEqual(provider.calls,3)
        self.assertEqual(len(self.ledger['attempts']),3)

    def test_rejection_not_retried(self):
        class Rejected(Exception):
            status_code=400
        class Provider:
            calls=0
            def generate(inner,params):
                inner.calls+=1
                raise Rejected()
        provider=Provider()
        self.run_one(provider=provider)
        self.run_one(provider=provider)
        self.assertEqual(provider.calls,1)

    def test_malformed_response_is_candidate_failure(self):
        raw=self.raw()
        raw['response']['choices'][0]['message']['content']='not python'
        write_json(self.path/'unit/raw_response.json',raw)
        self.assertEqual(self.run_one()['status'],'candidate_failure')

    def test_truncated_response_is_failure(self):
        raw=self.raw()
        raw['response']['choices'][0]['finish_reason']='length'
        with self.assertRaises(ValueError):
            extract_code(raw)

    def test_missing_raw_for_generated_state_blocks_resampling(self):
        write_json(self.path/'unit/state.json',dict(self.unit,status='generated',attempts=1))
        with self.assertRaises(ValueError):
            self.run_one()


@requires_checkouts
class EndToEndTests(unittest.TestCase):
    def test_mock_48_partial_resume_and_analysis(self):
        cfg=load_config()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            prepared=root/'prepared'
            prepare(cfg,prepared)
            parents=measure_parents(cfg,prepared,True)
            self.assertTrue(parents['passed'])
            selection=run_selection(cfg,prepared,root/'selection',True)
            self.assertTrue(selection['passed'])
            selected=root/'selection/selection_report.json'
            selected_hash=file_hash(selected)
            run_selection(cfg,prepared,root/'selection',True)
            self.assertEqual(file_hash(selected),selected_hash)
            output=root/'pilot'
            original_popen = subprocess.Popen
            def only_non_gpu_processes(args, **kwargs):
                if 'src.gpu_worker' in args:
                    raise AssertionError('no GPU process')
                return original_popen(args, **kwargs)
            with patch('src.generation_runner.RealProvider',side_effect=AssertionError('no API')), patch('src.evaluator.subprocess.Popen',side_effect=only_non_gpu_processes):
                partial=run_pilot(cfg,prepared,selected,output,True,max_units=5)
                self.assertEqual(partial['statuses']['complete'],5)
                partial_report=analyze(output)
                self.assertEqual(sum(g['unresolved'] for g in partial_report['groups']),43)
                originals={p:file_hash(p) for p in output.glob('units/*/raw_response.json')}
                final=run_pilot(cfg,prepared,selected,output,True)
                self.assertEqual(final['statuses'],{'complete':48})
                self.assertEqual(final['api_attempts'],0)
                for path,h in originals.items():
                    self.assertEqual(file_hash(path),h)
                complete_hashes={p:file_hash(p) for p in output.glob('units/*/state.json')}
                run_pilot(cfg,prepared,selected,output,True)
                for path,h in complete_hashes.items():
                    self.assertEqual(file_hash(path),h)
            report=analyze(output)
            self.assertTrue(report['synthetic'])
            self.assertFalse(report['selection_prerequisite_met'])
            self.assertEqual(len(report['groups']),12)
            import csv
            with (output/'analysis/candidate_results.csv').open(encoding='utf-8') as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            # Mode separation must be enforced before any real GPU or API work.
            with patch('src.generation_runner.gpu_environment',return_value={'fingerprint':'mock-environment-v1'}):
                with self.assertRaises(ValueError):
                    run_pilot(cfg,prepared,selected,root/'real',False)
            changed=copy.deepcopy(cfg)
            changed['tasks']['matvec']['atol']=0.03
            with self.assertRaises(ValueError):
                load_prepared(changed,prepared)

    def test_generate_only_and_separate_evaluation(self):
        cfg=load_config()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            prepare(cfg,root/'p')
            measure_parents(cfg,root/'p',True)
            run_selection(cfg,root/'p',root/'s',True)
            run_pilot(cfg,root/'p',root/'s/selection_report.json',root/'o',True,max_units=2,generate_only=True)
            run_pilot(cfg,root/'p',root/'s/selection_report.json',root/'o',True,max_units=2,generate_only=True)
            self.assertEqual(len(list((root/'o').glob('units/*/candidate.py'))),4)
            with patch('src.generation_runner.RealProvider',side_effect=AssertionError('no API')):
                evaluate_saved(cfg,root/'p',root/'o',True)
            states=[read_json(p)['status'] for p in (root/'o').glob('units/*/state.json')]
            self.assertEqual(states,['complete']*4)

    def test_failed_fidelity_blocks_pilot(self):
        cfg=load_config()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            prepare(cfg,root/'p')
            measure_parents(cfg,root/'p',True)
            report=run_selection(cfg,root/'p',root/'s',True)
            report['passed']=False
            write_json(root/'s/selection_report.json',report)
            with self.assertRaisesRegex(ValueError,'prerequisite'):
                run_pilot(cfg,root/'p',root/'s/selection_report.json',root/'o',True)

    def test_failure_denominators_and_infrastructure_resume(self):
        cfg=load_config()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            prepare(cfg,root/'p')
            measure_parents(cfg,root/'p',True)
            run_selection(cfg,root/'p',root/'s',True)
            raw=MockProvider(CODE).generate({})
            raw['response']['choices'][0]['message']['content']='not python'
            with patch('src.harness_adapter.MockProvider.generate',return_value=raw):
                run_pilot(cfg,root/'p',root/'s/selection_report.json',root/'o',True,max_units=1)
            report=analyze(root/'o')
            self.assertEqual(sum(g['resolved'] for g in report['groups']),1)
            failed=[g for g in report['groups'] if g['resolved']][0]
            self.assertEqual(failed['correctness_rate_bounds'],[0,0.75])
            with patch('src.evaluator.mock_evaluation',return_value={'status':'infrastructure_failure','correctness':None,'failure':'simulated_unavailable'}):
                run_pilot(cfg,root/'p',root/'s/selection_report.json',root/'o',True,max_units=1)
            states=[read_json(p) for p in (root/'o').glob('units/*/state.json')]
            self.assertEqual({s['status'] for s in states},{'candidate_failure','infrastructure_failure'})
            saved={p:file_hash(p) for p in (root/'o').glob('units/*/raw_response.json')}
            with patch('src.harness_adapter.MockProvider.generate',side_effect=AssertionError('do not regenerate')):
                evaluate_saved(cfg,root/'p',root/'o',True)
            for p,h in saved.items():
                self.assertEqual(file_hash(p),h)
            report=analyze(root/'o')
            self.assertEqual(sum(g['resolved'] for g in report['groups']),2)

    def test_tampered_checkpoint_is_rejected(self):
        cfg=load_config()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifest=prepare(cfg,root)
            source=next(iter(manifest['tasks']['matvec']['pool'].values()))
            path=root/source['path']
            path.write_text(path.read_text(encoding='utf-8')+'\n# mutation',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'modified'):
                load_prepared(cfg,root)


if __name__ == '__main__':
    unittest.main()
