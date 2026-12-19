"""Evaluate all original workload UUIDs in the selected JustGoal A/B task."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

from isolated_evaluator import collect_profile, telemetry
from justgoal_workloads import QUALIFICATION_ROOT, TASK_IDS, load_selection

import torch


SEED_BASE = 20261126
TIMING_SAMPLES = 20
DEPENDENCIES = Path('/path/to/runtime/experiments/local-justgoal-fixed-eval-20261103/deps')


def geo_mean(values):
    return math.exp(statistics.mean(math.log(value) for value in values))


def oracle_cache_path(output):
    # Both arms pay their own cache warm-up from the same starting condition.
    record = output.resolve().parent
    run = record.parent.parent if record.parent.name in ('evaluations', 'profiles') else record
    return run / '.oracle-cache'


def reference_for(selection, qualification_root):
    if selection.reference_mode == 'per_expert_fp32':
        sys.path.insert(0, str(qualification_root))
        from moe import _dequantize_blocks, _reference

        return _reference(selection.definition, _dequantize_blocks)
    namespace = {}
    exec(compile(selection.definition['reference'], f'<pinned-{selection.task_id}>', 'exec'), namespace)
    return namespace['run']


def load_inputs(selection, row, seed):
    """Reproduce qualification input generation at seed 0; preserve captured structure."""
    from safetensors import safe_open

    axes = {name: spec['value'] for name, spec in selection.definition['axes'].items() if spec['type'] == 'const'}
    axes.update(row['axes'])
    generator = torch.Generator(device='cuda').manual_seed(SEED_BASE + seed)
    inputs = {}
    for name, spec in selection.definition['inputs'].items():
        item = row['inputs'][name]
        if item['type'] == 'scalar':
            inputs[name] = item['value']
            continue
        dims = tuple(axes[axis] if isinstance(axis, str) else axis for axis in spec['shape'])
        dtype = getattr(torch, spec['dtype'])
        if item['type'] == 'safetensors':
            with safe_open(selection.assets[item['path'].removeprefix('./')], framework='pt', device='cpu') as source:
                value = source.get_tensor(item['tensor_key'])
        elif dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            value = torch.randn(dims, device='cuda', dtype=torch.float32, generator=generator)
            value = value.clamp_(-2, 2).to(dtype).cpu()
        else:
            value = torch.randn(dims, device='cuda', dtype=dtype, generator=generator).cpu()
        if tuple(value.shape) != dims or value.dtype != dtype:
            raise ValueError(f'Input does not match pinned shape/dtype: {row["uuid"]}/{name}')
        inputs[name] = value

    if selection.task_id == 'gdn_fwd' and seed not in (0, 101):
        # Test additional numerical inputs while keeping the workload's exact packing.
        for name in ('q', 'v', 'state', 'a', 'b'):
            value = inputs[name]
            noise = torch.randn(value.shape, device='cuda', dtype=torch.float32, generator=generator)
            inputs[name] = (value.to('cuda', dtype=torch.float32) + noise * 0.01).to(value.dtype).cpu()
    torch.cuda.empty_cache()
    return inputs


class Oracle:
    def __init__(self, selection, reference, cache_root, qualification_root):
        self.reference = reference
        digest = hashlib.sha256()
        digest.update(Path(__file__).read_bytes())
        digest.update(str(torch.__version__).encode())
        digest.update(json.dumps(selection.provenance, sort_keys=True).encode())
        if selection.reference_mode == 'per_expert_fp32':
            digest.update((qualification_root / 'moe.py').read_bytes())
        self.root = cache_root / selection.task_id / digest.hexdigest()

    @torch.no_grad()
    def expected(self, uuid, seed, inputs):
        path = self.root / f'{uuid}-{seed}.pt'
        if path.is_file():
            return torch.load(path, map_location='cpu', weights_only=True)
        device_inputs = {name: value.to('cuda') if torch.is_tensor(value) else value for name, value in inputs.items()}
        result = self.reference(**device_inputs)
        expected = tuple(value.cpu() for value in ((result,) if torch.is_tensor(result) else result))
        del result, device_inputs
        torch.cuda.empty_cache()
        self.root.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=self.root, suffix='.partial')
        try:
            with os.fdopen(fd, 'wb') as stream:
                torch.save(expected, stream)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return expected


def check_outputs(outputs, expected, output_names, task):
    if len(outputs) != len(expected) or len(expected) != len(output_names):
        return {'all_pass': False, 'reason': 'unexpected output count', 'outputs': []}
    checks = []
    for name, actual, reference in zip(output_names, outputs, expected, strict=True):
        if actual is None or (actual.shape, actual.dtype, actual.device) != (reference.shape, reference.dtype, reference.device):
            checks.append({'output': name, 'pass': False, 'reason': 'output shape/dtype/device mismatch'})
            continue
        atol, rtol = (0.01, 0.02) if reference.dtype == torch.bfloat16 else (0.0002, 0.002)
        got, want = actual.float(), reference.float()
        if task == 'dsa_decode_fwd' and name == 'lse':
            masked = torch.isneginf(got) & torch.isneginf(want)
            got = got.masked_fill(masked, 0)
            want = want.masked_fill(masked, 0)
        if not bool(torch.isfinite(got).all() and torch.isfinite(want).all()):
            checks.append({'output': name, 'pass': False, 'reason': 'nonfinite output', 'atol': atol, 'rtol': rtol})
            continue
        error = (got - want).abs()
        checks.append({'output': name, 'pass': bool((error <= atol + rtol * want.abs()).all()),
                       'max_abs_error': error.max().item(), 'atol': atol, 'rtol': rtol})
    return {'all_pass': all(check['pass'] for check in checks), 'outputs': checks}


def evaluate_workload(selection, row, seeds, worker, oracle, frozen_us, mode):
    from justgoal_worker import WorkloadCandidateError

    result = {'all_pass': False, 'checks': []}
    output_names = list(selection.definition['outputs'])
    for seed in seeds:
        inputs = load_inputs(selection, row, seed)
        oracle_seed = 0 if selection.task_id == 'gdn_fwd' and seed == 101 else seed
        expected = oracle.expected(row['uuid'], oracle_seed, inputs)
        try:
            actual, unchanged = worker.check(inputs)
        except WorkloadCandidateError as error:
            result['status'] = error.kind
            result['checks'].append({'seed': seed, 'all_pass': False, 'reason': error.kind})
            return result
        verdict = check_outputs(actual, expected, output_names, selection.task_id)
        verdict.update(seed=seed, inputs_unchanged=unchanged is True)
        verdict['all_pass'] &= verdict['inputs_unchanged']
        result['checks'].append(verdict)
        del inputs, expected, actual
        if not verdict['all_pass']:
            result['status'] = 'incorrect'
            return result

    if mode == 'evaluate':
        inputs = load_inputs(selection, row, 0)
        try:
            samples = worker.timing(inputs, count=TIMING_SAMPLES)
        except WorkloadCandidateError as error:
            result['status'] = error.kind
            return result
        latency = statistics.median(samples)
        result.update(reference={'median_us': frozen_us, 'source': 'frozen_qualification'},
                      candidate={'median_us': latency, 'samples_us': samples,
                                 'method': 'CUDA events; 64 MiB eviction before each sample'},
                      speedup=frozen_us / latency)
    result.update(status='pass', all_pass=True)
    return result


def shape_result(shape, workloads, seeds, mode):
    all_pass = all(row['all_pass'] for row in workloads.values())
    by_seed = {seed: [check for row in workloads.values() for check in row['checks'] if check['seed'] == seed]
               for seed in seeds}
    checks = [dict(seed=seed, all_pass=len(rows) == len(workloads) and all(row['all_pass'] for row in rows),
                   inputs_unchanged=len(rows) == len(workloads) and all(row.get('inputs_unchanged') is True for row in rows))
              for seed, rows in by_seed.items() if rows]
    result = {'shape': shape, 'all_pass': all_pass, 'checks': checks, 'workloads': workloads}
    if all_pass and mode == 'evaluate':
        for key in ('reference', 'candidate'):
            result[key] = {'median_us': geo_mean(row[key]['median_us'] for row in workloads.values()),
                           'method': 'geometric mean of workload medians'}
        result['speedup'] = result['reference']['median_us'] / result['candidate']['median_us']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASK_IDS, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--mode', choices=('evaluate', 'profile'), required=True)
    parser.add_argument('--shapes', required=True)
    parser.add_argument('--seeds', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-file', type=Path, required=True)
    parser.add_argument('--qualification-root', type=Path, default=QUALIFICATION_ROOT)
    parser.add_argument('--ncu', type=Path)
    parser.add_argument('--ncu-launch-cap', type=int)
    parser.add_argument('--ncu-report', type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(DEPENDENCIES))
    from justgoal_worker import WorkloadWorker

    selection = load_selection(args.task, qualification_root=args.qualification_root, verify_assets=True)
    frozen = json.loads(args.reference_file.read_text(encoding='utf-8'))[args.task]
    if set(frozen) != set(selection.by_uuid) or any(type(time_us) not in (int, float)
                                                   or not math.isfinite(time_us) or time_us <= 0 for time_us in frozen.values()):
        parser.error('Frozen reference must contain exactly one positive latency per workload')
    shapes = args.shapes.split(',')
    seeds = [int(seed) for seed in args.seeds.split(',')]
    if len(shapes) != len(set(shapes)) or not set(shapes) <= set(selection.shape_ids):
        parser.error('Invalid shape set')
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
        parser.error('Expected distinct nonnegative seeds')
    if args.mode == 'profile' and (len(shapes) != 1 or not args.ncu or not args.ncu.is_absolute()
                                   or not args.ncu_report or not args.ncu_launch_cap or args.ncu_launch_cap < 1):
        parser.error('Profile requires one shape, an absolute NCU executable, an artifact path and a launch cap')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    oracle = Oracle(selection, reference_for(selection, args.qualification_root),
                    oracle_cache_path(args.output), args.qualification_root)

    started, before = time.monotonic(), telemetry()
    rows = {}
    members = selection.by_uuid
    with WorkloadWorker(args.candidate) as worker:
        for shape in shapes:
            workloads = {uuid: evaluate_workload(selection, members[uuid], seeds, worker, oracle, frozen[uuid], args.mode)
                         for uuid in selection.groups[shape]['workload_uuids']}
            rows[shape] = shape_result(shape, workloads, seeds, args.mode)
    all_pass = all(row['all_pass'] for row in rows.values())
    out = {'task': args.task, 'mode': args.mode, 'shapes': rows, 'all_pass': all_pass,
           'aggregation': 'equal-weight geometric mean within each shape, then across shapes',
           'candidate_execution': 'isolated_workload_worker', 'candidate_timing_source': 'worker_cuda_events',
           'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
           'candidate_worker_peak_allocated_mib': worker.peak_allocated_mib}
    if all_pass and args.mode == 'evaluate':
        out['speedup'] = geo_mean(row['speedup'] for row in rows.values())
        out['min_shape_speedup'] = min(row['speedup'] for row in rows.values())
    try:
        if all_pass and args.mode == 'profile':
            uuid = selection.groups[shapes[0]]['workload_uuids'][0]
            out['profile_workload_uuid'] = uuid
            collect_profile(WorkloadWorker, args, load_inputs(selection, members[uuid], 0))
    finally:
        out['elapsed_s'] = time.monotonic() - started
        out['gpu_telemetry'] = {'columns': 'name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent',
                                'before': before, 'after': telemetry()}
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
