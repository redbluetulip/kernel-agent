"""Measure pinned public kernels against the frozen JustGoal workload contracts."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from types import ModuleType, SimpleNamespace

import torch
import triton
import triton.language as tl


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = Path('/path/to/runtime')
OLD = HOME / 'experiments/local-justgoal-fixed-eval-20261103'
LOCK = OLD / 'gpu.lock'
sys.path[:0] = [str(ROOT / 'experiments/shape-harness-vs-serial'), str(OLD / 'deps')]

from candidate_worker import _measure_candidate
from isolated_evaluator import telemetry
from justgoal_compact_cache import CompactInputCache
from justgoal_evaluator import Oracle, check_outputs, load_inputs, reference_for
from justgoal_evaluator_cached import _device_identity
from justgoal_input_cache import InputCache, _read_staged, load_expected
from justgoal_workloads import QUALIFICATION_ROOT, TASK_IDS, load_selection


SEEDS = (0, 101, 102, 103)
KINDS = {
    'gdn_fwd': ('fla_recurrent', 'fla_chunk', 'fla_chunk_fp32', 'fla_chunk_fp32_fused_gate'),
    'dsa_decode_fwd': ('dogacel_final', 'dogacel_exp8', 'vllm_triton_mla'),
    'moe_fp8_fwd': ('ksearch_moe', 'ksearch_openevolve_moe', 'ksearch_shinka_moe',
                    'vllm_triton_moe_w8a8', 'vllm_triton_moe_fp32', 'vllm_triton_moe_fp32_ordered'),
}


def load_module(name, path, **globals_):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    vars(module).update(globals_)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def vllm_mla_entry():
    raise RuntimeError("The external vLLM source loader is not distributed")


def gdn_entry(name):
    wrappers = load_module('_public_fla', OLD / 'baselines_gdn.py')
    if name in wrappers.BASELINES:
        return wrappers.BASELINES[name]
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    def fused(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
        output, final_state = chunk_gated_delta_rule(
            q=q[None].float(), k=k[None].float(), v=v[None].float(),
            g=a[None], beta=b[None].float(), scale=scale, initial_state=state,
            output_final_state=True, cu_seqlens=cu_seqlens, state_v_first=True,
            use_qk_l2norm_in_kernel=False, use_gate_in_kernel=True,
            A_log=A_log, dt_bias=dt_bias, use_beta_sigmoid_in_kernel=True,
        )
        return output[0].to(q.dtype), final_state

    return fused


def moe_entry(name, build_root):
    from torch.utils.cpp_extension import load

    src = ROOT / ('experiments/open-kernel-agents/k-search/upstream/results/moe/'
                  'moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048')
    variants = {'ksearch_moe': 'ksearch', 'ksearch_openevolve_moe': 'openevolve', 'ksearch_shinka_moe': 'shinka'}
    prefix = variants[name]
    directory = build_root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'kernel.h').write_bytes((src / f'{prefix}_best_moe.h').read_bytes())
    wheel_includes = sorted(Path(torch.__file__).resolve().parent.parent.glob('nvidia/*/include'))
    extension = load(name=f'public_{name}',
                     sources=[str(src / f'{prefix}_best_moe.{ext}') for ext in ('cpp', 'cu')],
                     extra_include_paths=[str(path) for path in (directory, *wheel_includes)], extra_cflags=['-O3'],
                     extra_cuda_cflags=['-O3'], build_directory=str(directory))

    def run(**inputs):
        return extension.run(*(value.contiguous() if torch.is_tensor(value) else value for value in inputs.values()))

    return run


def resolve(name, build_root):
    if name.startswith('fla_'):
        return gdn_entry(name)
    if name.startswith('dogacel_'):
        wrappers = load_module('_public_dogacel', OLD / 'baselines_dsa.py')
        return wrappers.get('public_dsa_' + name.removeprefix('dogacel_'))
    if name == 'vllm_triton_mla':
        return vllm_mla_entry()
    if name.startswith('vllm_triton_moe_'):
        from vllm_moe import entry
        return entry(name)
    return moe_entry(name, build_root)


@contextmanager
def hold_gpu():
    with LOCK.open('rb') as stream:
        entered = time.monotonic()
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield time.monotonic() - entered


def get_cache(task, selection, scratch, phase):
    identity = {'gpu': _device_identity()}
    if task == 'gdn_fwd':
        return InputCache(HOME / 'cache/gdn-inputs-v1', selection, QUALIFICATION_ROOT,
                          phase=phase, identity=identity)
    return CompactInputCache(HOME / 'cache/justgoal-strict-v1', selection, QUALIFICATION_ROOT,
                             scratch_root=scratch, phase=phase, identity=identity,
                             max_bytes=(21 if task == 'dsa_decode_fwd' else 14) * 2**30)


def cached_case(cache, selection, row, seed, oracle):
    case = cache.find(row, seed, with_oracle=True)
    if case is None:
        inputs = load_inputs(selection, row, seed)
        oracle_seed = 0 if selection.task_id == 'gdn_fwd' and seed == 101 else seed
        return inputs, oracle.expected(row['uuid'], oracle_seed, inputs)
    if isinstance(cache, CompactInputCache):
        inputs = cache._read_inputs(case)
    else:
        inputs = _read_staged(case.input_path, selection.definition['inputs'], case.scalars)
    return inputs, load_expected(case)


def supported(name, inputs):
    if not name.startswith('dogacel_'):
        return True
    indices = inputs['sparse_indices']
    if name == 'dogacel_final' and indices.shape[0] > 2:
        return False
    padded = indices.ne(-1)
    return not bool((~padded[:, :-1] & padded[:, 1:]).any())


def to_device(inputs):
    return {key: value.to('cuda', copy=True) if torch.is_tensor(value) else value for key, value in inputs.items()}


def unchanged(device, original):
    # Compare bytes, including FP8 and NaNs, without copying a whole expert matrix to RAM.
    for name, previous in original.items():
        if not torch.is_tensor(previous):
            continue
        current = device[name]
        if current.shape != previous.shape or current.dtype != previous.dtype:
            return False
        actual = current.contiguous().reshape(-1).view(torch.uint8)
        expected = previous.contiguous().reshape(-1).view(torch.uint8)
        if any(not torch.equal(a.cpu(), b) for a, b in zip(actual.split(16 * 2**20), expected.split(16 * 2**20))):
            return False
    return True


@torch.no_grad()
def measure_case(selection, row, functions, caches, oracle, blocks):
    verdicts = {name: dict(status='pass', checks=[]) for name in functions}
    for seed in SEEDS:
        active = [name for name in functions if verdicts[name]['status'] == 'pass']
        if not active:
            break
        inputs, expected = cached_case(caches[seed == 0], selection, row, seed, oracle)
        if seed == 0:
            timing_input = inputs
        device = to_device(inputs)
        for name in active:
            entry = verdicts[name]
            if not supported(name, inputs):
                entry['status'] = 'unsupported_input'
                continue
            try:
                result = functions[name](**device)
                result = (result,) if torch.is_tensor(result) else result
                actual = tuple(output.cpu() if torch.is_tensor(output) else output for output in result)
                check = check_outputs(actual, expected, list(selection.definition['outputs']), selection.task_id)
                check.update(seed=seed, inputs_unchanged=unchanged(device, inputs))
                check['all_pass'] &= check['inputs_unchanged']
                entry['checks'].append(check)
                del result, actual
                if not check['all_pass']:
                    entry['status'] = 'incorrect'
                    if not check['inputs_unchanged']:
                        device = to_device(inputs)
            except Exception as exc:
                entry.update(status='error', error=f'{type(exc).__name__}: {exc}')
                device = to_device(inputs)
        del device, inputs, expected
    active = [name for name in functions if verdicts[name]['status'] == 'pass']
    if not active:
        return verdicts
    device = to_device(timing_input)
    for block in range(blocks):
        for name in (active if block % 2 == 0 else reversed(active)):
            entry = verdicts[name]
            if entry['status'] != 'pass':
                continue
            try:
                entry.setdefault('samples_us', []).append(_measure_candidate(functions[name], device, 20, torch))
            except Exception as exc:
                entry.update(status='timing_error', error=f'{type(exc).__name__}: {exc}')
    for name in active:
        entry = verdicts[name]
        if entry['status'] == 'pass':
            entry['median_us'] = statistics.median(sample for series in entry['samples_us'] for sample in series)
    return verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASK_IDS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build-root', type=Path, required=True)
    parser.add_argument('--include', nargs='+')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--blocks', type=int, default=2)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.build_root.mkdir(parents=True, exist_ok=True)
    if args.blocks < 1:
        parser.error('Require at least one timing block')
    names = args.include or KINDS[args.task]
    if not set(names) <= set(KINDS[args.task]):
        parser.error('Unknown implementation for task')
    selection = load_selection(args.task)
    oracle = Oracle(selection, reference_for(selection, QUALIFICATION_ROOT), args.build_root / 'oracle', QUALIFICATION_ROOT)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    functions, load_errors = {}, {}
    for name in names:
        try:
            functions[name] = resolve(name, args.build_root)
        except Exception:
            load_errors[name] = traceback.format_exc()
            print(load_errors[name], file=sys.stderr, flush=True)
    planned = [(shape, uuid) for shape, group in selection.groups.items() for uuid in group['workload_uuids']]
    metadata = dict(task=args.task, implementations=list(names), load_errors=load_errors, expected_coverage=len(planned),
                    seeds=SEEDS, timing_seed=0, blocks=args.blocks, samples_per_block=20,
                    method='same CUDA-event timing helper as search; 64 MiB eviction; forward/reverse implementation order',
                    lock=str(LOCK), torch=torch.__version__, triton=triton.__version__, gpu_identity=_device_identity(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not functions:
        args.output.write_text(json.dumps({'metadata': metadata, 'rows': {}}, indent=2) + '\n')
        raise SystemExit(1)
    results = {}
    with TemporaryDirectory(prefix='public-baselines-', dir=args.build_root) as scratch:
        caches = {phase == 'search': get_cache(args.task, selection, Path(scratch), phase) for phase in ('search', 'final')}
        for shape, uuid in planned[:args.limit]:
            with hold_gpu() as queued:
                start = time.monotonic()
                metadata.setdefault('gpu_name', torch.cuda.get_device_name())
                before = telemetry()
                try:
                    measured = measure_case(selection, selection.by_uuid[uuid], functions, caches, oracle, args.blocks)
                except Exception:
                    measured = {name: dict(status='case_error', error=traceback.format_exc()) for name in functions}
                torch.cuda.empty_cache()
                after = telemetry()
                held = time.monotonic() - start
            results[uuid] = dict(shape=shape, results=measured, queued_seconds=queued, held_seconds=held,
                                 gpu_telemetry={'before': before, 'after': after})
            temp = args.output.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(metadata=metadata, rows=results), indent=2, allow_nan=False) + '\n')
            os.replace(temp, args.output)
            print(shape, uuid, {name: entry.get('median_us', entry['status']) for name, entry in measured.items()}, flush=True)


if __name__ == '__main__':
    main()
