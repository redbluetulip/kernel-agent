"""Frozen JustGoal task contract and trusted evaluator transport for K-Search."""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parent
WSL_PROJECT = Path('/path/to/runtime/experiments/open-kernel-agents/k-search')
QUALIFICATION = 'experiments/justgoal-shape-qualification'
HARNESS = 'experiments/shape-harness-vs-serial'
PREPARED = HARNESS + '/prepared-justgoal-gpu-efficiency'
GPU_LOCK = '/path/to/runtime/experiments/local-justgoal-fixed-eval-20261103/gpu.lock'
TASK_SPECS = {
    'dsa_decode_fwd': (5, 23, 't1_p8462', '0c23b10c7b7645719517828c12eaa1d2'),
    'gdn_fwd': (77, 100, 't6_n1', '77daf91d-0660-4c4b-8c32-336a69281cd9'),
    'moe_fp8_fwd': (17, 17, 't1', 'e05c6c03-5603-4a1c-b34c-dcce0ecaeea4'),
}
SERIAL_HASHES = {
    'dsa_decode_fwd': '2a3c9b4ed6c385dc2fb2a494f846bfb6c5a48410ad462fb4a10220a4d950e366',
    'gdn_fwd': 'c45b3277b8d577ecccb8cac88d855b34093828fb8c7db242780cc58c2748b3cb',
    'moe_fp8_fwd': '335f114ceeaf74b6dff592b000508d8c11954d8d07c5a30964f32d76eb3fc10a',
}
PINNED_FILES = {
    f'{PREPARED}/manifest.json': 'db4cc2a732c70d7d73129afc95aa1033b1de701c6f0451b3cca2524b49f63dd8',
    f'{PREPARED}/reference-workload-us.json': 'b63b5e5b3a653494ce7e4f071a931fcc8290f6f74723c9107b145e57efa40018',
    f'{PREPARED}/source-identity.json': '7a1e4a9b489d5e69acf6bd9ecc92a6b6694458b50b96c5265187212e8580076c',
    f'{HARNESS}/justgoal_evaluator_prepared.py': 'f6af794d53ffce6eee3b8114ce58956fe092659c74afb056a6cbd2f26e62e404',
    f'{HARNESS}/justgoal_worker_prepared.py': 'dcc1492f23de24898ca78e868115db64ff5b6b748e6a0a1f2360ecf0cc56946c',
    f'{HARNESS}/justgoal_evaluator.py': '2c59335fa6b1153f03432c54bd9798d1f1b2f5dc98f3ca00bf49b5e1ea82c9f5',
    f'{HARNESS}/justgoal_worker.py': 'cfbea3aaab5eb176c98c43f21c6e3bb1e805f48819383f042b6650d0c0bd814c',
    f'{HARNESS}/justgoal_workloads.py': '837440b849b6b116194f148b72635bb28ff7eea1b445933297394450fa2e1094',
    f'{HARNESS}/candidate_worker.py': '56f560d11e17cf51fd6926f5c34e22ba1da6c5a01e5c81f1ab0a6679d509970d',
    f'{HARNESS}/isolated_evaluator.py': '40d7b0f7a2c8e4d010aa28f45a5e255322b54074338b74ed76b4874d1f8fe730',
    f'{HARNESS}/toolchain-reference.md': 'f08ce4d934a0866b1ba4ea8cb268e8b1eb29877b16e9f2b309d2792295b0d38a',
    f'{QUALIFICATION}/moe.py': 'f35e31f3ca28446918d81145e701662fc1c306b20b67af1f8fcf0043c52ebdf5',
    'experiment-tools/shape_harness/evaluation.py': '369b6841c5b31a49152b2af462d35fe1d6e61598378ccaace60362a90c1ad6ca',
}
MODEL = 'gpt-6-astra'
EFFORT = 'medium'
SEARCH_SEEDS = (0, 1, 2)
FINAL_SEEDS = (101, 102, 103)
FINAL_REPETITIONS = 3
ACTIVE_SECONDS = 7200


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha256(value):
    return hashlib.sha256(value).hexdigest()


def _canonical_hash(value):
    return _sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def _verify_file(path, expected):
    if _sha256(path.read_bytes()) != expected:
        raise ValueError(f'Frozen source content changed: {path}')


def _workspace_path(workspace):
    if workspace is not None:
        return Path(workspace).resolve(strict=True)
    for path in (PROJECT.parents[2], Path('/path/to/project')):
        if (path / PREPARED / 'manifest.json').is_file():
            return path
    raise FileNotFoundError('Frozen workspace was not found, supply --workspace')


@lru_cache(maxsize=None)
def _trusted_import(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _geomean(values):
    return math.exp(statistics.mean(math.log(value) for value in values))


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _close(value, expected):
    return _positive(value) and math.isclose(value, expected, rel_tol=1e-9)


@dataclass(frozen=True)
class FrozenTask:
    task_id: str
    workspace: Path
    contract: dict
    config: dict
    provenance: dict
    evaluator: dict
    feedback_workloads: tuple[str, ...]
    feedback_axes: dict

    @property
    def shape_ids(self):
        return tuple(self.contract['shape_ids'])

    @property
    def search_seeds(self):
        return SEARCH_SEEDS

    @property
    def final_seeds(self):
        return FINAL_SEEDS

    @property
    def final_repetitions(self):
        return FINAL_REPETITIONS

    def make_evaluator(self):
        return self._make_evaluator(self.evaluator, self.shape_ids)

    def make_smoke_evaluator(self):
        shape = TASK_SPECS[self.task_id][2]
        config = dict(self.evaluator, search_seeds=[0], budget_mode='bounded_smoke',
                      timeout_seconds=180, queue_timeout_seconds=120, diagnostics=False,
                      profile=None, quick_check=False)
        return self._make_evaluator(config, (shape,))

    def _make_evaluator(self, config, shapes):
        if sys.platform != 'linux' or os.environ.get('WSL_DISTRO_NAME') != 'HISTORICAL_WSL':
            raise RuntimeError('The frozen live evaluator requires HISTORICAL_WSL')
        if not Path(GPU_LOCK).is_file() or Path(GPU_LOCK).is_symlink():
            raise RuntimeError(f'The frozen shared GPU lock is missing or unsafe: {GPU_LOCK}')
        from ks_evaluator import GuardedCommandEvaluator

        return GuardedCommandEvaluator(self.workspace / 'experiment-tools/shape_harness/evaluation.py', config, shapes)

    def evaluate(self, candidate_dir, records, record_id, *, phase='search', evaluator=None, smoke=False):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}', record_id):
            raise ValueError('Invalid evaluation record ID')
        if smoke and phase != 'search':
            raise ValueError('Preparation smoke uses only seed 0, never final validation')
        if evaluator is None:
            evaluator = self.make_smoke_evaluator() if smoke else self.make_evaluator()
        record_dir = Path(records).resolve() / record_id
        record_dir.mkdir(parents=True, exist_ok=False)
        result = evaluator.evaluate(Path(candidate_dir), record_dir, phase=phase)
        result['feedback'] = self.feedback(result, phase=phase, smoke=smoke)
        _write_json(record_dir / 'feedback.json', result['feedback'])
        if result['status'] == 'ok' and not result['feedback']['all_pass']:
            result.update(status='error', all_pass=False, latencies_us={}, error=result['feedback']['error'])
        return result

    def feedback(self, result, *, phase='search', smoke=False):
        """Translate trusted results, requiring complete UUID and timing evidence for scores."""
        if phase not in ('search', 'final'):
            raise ValueError(f'Unknown evaluation phase {phase!r}')
        scope = (TASK_SPECS[self.task_id][2],) if smoke else self.shape_ids
        seeds = (0,) if smoke else self.search_seeds if phase == 'search' else self.final_seeds
        raw = result.get('raw_result') or {}
        rows = raw.get('shapes', {})
        references = self.contract['reference_workload_us']
        shapes = {}
        for shape in scope:
            row = rows.get(shape, {})
            details = row.get('workloads', {})
            workloads = {
                uuid: {'status': details.get(uuid, {}).get('status', 'unreported'),
                       'reference_us': references[uuid]}
                for uuid in self.contract['workloads'][shape]
            }
            shapes[shape] = {'all_pass': False, 'workloads': workloads}
            if set(details) != set(workloads) or row.get('all_pass') is not True:
                continue
            timing = {}
            for uuid, report in details.items():
                measured = report.get('candidate', {})
                samples = measured.get('samples_us', [])
                checks = report.get('checks', [])
                if (report.get('all_pass') is not True or [item.get('seed') for item in checks] != list(seeds)
                        or not all(item.get('all_pass') is True and item.get('inputs_unchanged') is True for item in checks)
                        or len(samples) != 20 or not all(_positive(value) for value in samples)
                        or not _close(measured.get('median_us'), statistics.median(samples))
                        or not _close(report.get('reference', {}).get('median_us'), references[uuid])):
                    break
                timing[uuid] = measured['median_us']
            if set(timing) != set(workloads):
                continue
            candidate_us = _geomean(timing.values())
            speedup = _geomean(references[uuid] / latency for uuid, latency in timing.items())
            if not (_close(row.get('candidate', {}).get('median_us'), candidate_us)
                    and _close(row.get('speedup'), speedup)):
                continue
            for uuid, latency in timing.items():
                workloads[uuid].update(candidate_us=latency, speedup=references[uuid] / latency)
            shapes[shape].update(all_pass=True, candidate_us=candidate_us, speedup=speedup)

        error = result.get('error')
        if result.get('status') == 'ok':
            error = 'Trusted result failed UUID, correctness-seed or timing validation'
            weights = self.contract['weights']
            if (raw.get('task') == self.task_id and raw.get('mode') == 'evaluate'
                    and raw.get('all_pass') is True and set(rows) == set(scope)
                    and all(row['all_pass'] for row in shapes.values())):
                speedup = math.exp(math.fsum(weights[s] * math.log(shapes[s]['speedup']) for s in scope)
                                   / math.fsum(weights[s] for s in scope))
                minimum = min(row['speedup'] for row in shapes.values())
                if _close(raw.get('speedup'), speedup) and _close(raw.get('min_shape_speedup'), minimum):
                    return {'all_pass': True, 'scope': 'representative_smoke' if smoke else 'full',
                            'shapes': shapes, 'speedup': speedup, 'min_shape_speedup': minimum,
                            'eligible_for_selection': not smoke and phase == 'search', 'error': None}
        return {'all_pass': False, 'scope': 'representative_smoke' if smoke else 'full',
                'shapes': shapes, 'speedup': None, 'min_shape_speedup': None,
                'eligible_for_selection': False, 'error': error}

    @contextmanager
    def smoke_source(self, parent):
        """Stage a trusted implementation privately and delete it after the fixed-code smoke."""
        root = self.workspace / QUALIFICATION
        loader = _trusted_import('_ksearch_justgoal_workloads', self.workspace / HARNESS / 'justgoal_workloads.py')
        selection = loader.load_selection(self.task_id, qualification_root=root)
        source = selection.definition['reference']
        if self.task_id == 'moe_fp8_fwd':
            moe = (root / 'moe.py').read_text(encoding='utf-8')
            declarations = {node.name: node for node in ast.parse(moe).body
                            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
            helpers = [ast.get_source_segment(moe, declarations[name])
                       for name in ('_dequantize_expanded', '_ExpertWeights', '_reference')]
            source = '\n'.join(['import ast\nimport torch\n', *helpers,
                               f'definition = {{"reference": {source!r}}}',
                               'run = _reference(definition, _dequantize_expanded)\n'])
        with TemporaryDirectory(prefix='trusted-fixed-code-', dir=parent) as private:
            candidate = Path(private) / 'candidate.py'
            payload = source.encode('utf-8')
            candidate.write_bytes(payload)
            yield candidate.parent, _sha256(payload)


def load_task(task_id, workspace=None):
    if task_id not in TASK_SPECS:
        raise ValueError(f'Unknown task {task_id!r}')
    workspace = _workspace_path(workspace)
    prepared = workspace / PREPARED
    serial_name = f'configs/{task_id}-serial-r1.json'
    pins = {**PINNED_FILES, f'{PREPARED}/{serial_name}': SERIAL_HASHES[task_id]}
    for relative, digest in pins.items():
        _verify_file(workspace / relative, digest)
    manifest = _read_json(prepared / 'manifest.json')
    if {'id': f'{task_id}-serial-r1', 'config': serial_name,
        'run_dir': f'runs/{task_id}-serial-r1'} not in manifest['jobs']:
        raise ValueError(f'Frozen manifest lacks the requested serial comparison run: {task_id}')
    config = _read_json(prepared / serial_name)
    contract = config['task']
    reference = _read_json(prepared / 'reference-workload-us.json')[task_id]
    provenance = _read_json(prepared / 'source-identity.json')['tasks'][task_id]
    loader = _trusted_import('_ksearch_justgoal_workloads', workspace / HARNESS / 'justgoal_workloads.py')
    selection = loader.load_selection(task_id, qualification_root=workspace / QUALIFICATION)
    expected = selection.public_task()
    expected['workloads'] = expected.pop('workload_uuids')
    if any(contract.get(key) != value for key, value in expected.items() if key != 'description'):
        raise ValueError(f'Serial and qualification ABI, Shape or UUID coverage differs: {task_id}')
    n_shapes, n_workloads, smoke_shape, smoke_uuid = TASK_SPECS[task_id]
    uuids = tuple(selection.by_uuid)
    if (len(selection.shape_ids), len(uuids)) != (n_shapes, n_workloads) or provenance != selection.provenance:
        raise ValueError(f'Frozen source identity changed: {task_id}')
    if task_id == 'moe_fp8_fwd' and max(axes['seq_len'] for axes in contract['shape_set'].values()) != 901:
        raise ValueError('MoE sequence-length ceiling changed')
    if contract['workloads'][smoke_shape] != [smoke_uuid]:
        raise ValueError(f'The fixed smoke must cover exactly one workload: {task_id}')
    if (set(reference) != set(uuids) or reference != contract['reference_workload_us']
            or not all(_positive(val) for val in reference.values())
            or set(contract['weights']) != set(selection.shape_ids)
            or set(contract['reference_us']) != set(selection.shape_ids)
            or any(not _close(contract['weights'][shape], 1 / n_shapes)
                   or not _close(contract['reference_us'][shape],
                                 _geomean(reference[uuid] for uuid in contract['workloads'][shape]))
                   for shape in selection.shape_ids)):
        raise ValueError(f'Frozen reference or Shape weights changed: {task_id}')
    evaluator = dict(config['evaluator'])
    if (config['limits'] != {'mode': 'time_only', 'max_active_seconds': ACTIVE_SECONDS}
            or config['validation'] != {'repetitions': FINAL_REPETITIONS}
            or config['initialization'] != {'from_scratch': True, 'generated_candidates': 0}
            or config['initial_candidates'] != []
            or config['agent']['model'] != MODEL or config['agent']['effort'] != EFFORT
            or evaluator['global_gpu_lock'] != GPU_LOCK
            or evaluator['budget_mode'] != 'time_only' or evaluator['prepare_before_gpu_lock'] is not True
            or tuple(evaluator['search_seeds']) != SEARCH_SEEDS or tuple(evaluator['final_seeds']) != FINAL_SEEDS):
        raise ValueError(f'Frozen evaluation protocol changed: {task_id}')
    command = list(evaluator['command'])
    command[1] = str((prepared / serial_name).parent.joinpath(command[1]).resolve(strict=True))
    command[command.index('--reference-file') + 1] = str(prepared / 'reference-workload-us.json')
    command[1:1] = ['-B']  # Immutably invoke the existing trusted evaluator scripts.
    evaluator['command'] = command
    public = dict(contract)
    public['description'] = (public['description']
        .replace('Submit each version you want considered with python evaluate.py. ', '')
        .replace('Use python evaluate.py profile --shape SHAPE_ID for optional NCU diagnostics on a listed shape. ', '')
        .replace('See toolchain.md for runtime and API notes. Use the provided evaluate.py tool for all GPU feedback. ',
                 'K-Search evaluates complete candidate source through the trusted evaluator. '))
    return FrozenTask(task_id, workspace, public, config, provenance, evaluator, uuids,
                      {uuid: dict(selection.by_uuid[uuid]['axes']) for uuid in uuids})


def _write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def audit(workspace=None):
    tasks = {}
    for task_id, (_, _, shape, uuid) in TASK_SPECS.items():
        task = load_task(task_id, workspace)
        tasks[task_id] = {
            'shapes': len(task.shape_ids), 'workloads': len(task.feedback_workloads),
            'full_workload_uuid_sha256': _canonical_hash(task.feedback_workloads),
            'shape_to_workloads_sha256': _canonical_hash(task.contract['workloads']),
            'workloads_by_shape': task.contract['workloads'],
            'frozen_serial_config_sha256': SERIAL_HASHES[task_id],
            'representative_gpu_smoke': {'shape': shape, 'uuid': uuid, 'seed': 0},
        }
    return {'tasks': tasks, 'source_pins_sha256': PINNED_FILES, 'budget_mode': 'time_only',
            'max_active_seconds': ACTIVE_SECONDS, 'model': MODEL, 'effort': EFFORT, 'gpu_lock': GPU_LOCK,
            'search_seeds': SEARCH_SEEDS, 'final_seeds': FINAL_SEEDS, 'final_repetitions': FINAL_REPETITIONS,
            'timing': '20 CUDA event samples; 64 MiB eviction; workload median then Shape-weighted geometric mean'}


def run_gpu_smoke(task, attempt, handoff=None):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,40}', attempt):
        raise ValueError('Invalid smoke attempt ID')
    if PROJECT != WSL_PROJECT:
        raise RuntimeError(f'Stage preparation entry points under {WSL_PROJECT} for live smoke')
    root = PROJECT / 'smoke' / 'gpu' / task.task_id / attempt
    root.mkdir(parents=True, exist_ok=False)
    evaluator = task.make_smoke_evaluator()
    with task.smoke_source(root) as (source, digest):
        gpu_scope = TASK_SPECS[task.task_id][2:]
        _write_json(root / 'fixed-source.json', {'sha256': digest, 'shape': gpu_scope[0], 'uuid': gpu_scope[1],
                    'origin': 'Pinned qualification reference; MoE uses the qualification expanded-block comparator',
                    'scope': 'Smoke only. Source removed after evaluation. No formal candidate initialization.'})
        previous = os.environ.get('TMPDIR')
        os.environ['TMPDIR'] = str(root)
        try:
            if handoff is None:
                result = task.evaluate(source, root, 'evaluation', evaluator=evaluator, smoke=True)
            else:
                result = handoff(task, source, root, evaluator)
        finally:
            if previous is None:
                os.environ.pop('TMPDIR', None)
            else:
                os.environ['TMPDIR'] = previous
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--audit', action='store_true')
    group.add_argument('--gpu-smoke', choices=TASK_SPECS)
    parser.add_argument('--attempt')
    parser.add_argument('--native-handoff', action='store_true')
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args.workspace), indent=2))
        return 0
    if not args.attempt:
        parser.error('--gpu-smoke requires a fresh --attempt identifier')
    handoff = None
    if args.native_handoff:
        from ks_native import gpu_smoke_handoff

        handoff = gpu_smoke_handoff
    result = run_gpu_smoke(load_task(args.gpu_smoke, args.workspace), args.attempt, handoff=handoff)
    print(json.dumps({key: result.get(key) for key in ('status', 'queue_seconds', 'gpu_seconds', 'feedback')}, indent=2))
    return 0 if result['status'] == 'ok' and result['feedback']['all_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
