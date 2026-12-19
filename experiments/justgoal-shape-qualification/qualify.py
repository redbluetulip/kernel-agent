"""Check captured workloads and time the references under the shared WSL GPU lock."""

import argparse
import fcntl
import importlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from safetensors import safe_open


ROOT = Path(__file__).resolve().parent
HISTORICAL = Path('/path/to/runtime/experiments/local-justgoal-fixed-eval-20261103')
GPU_LOCK = HISTORICAL / 'gpu.lock'
SEED = 20261126


def random_input(shape, dtype, generator):
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return torch.randn(shape, device='cuda', dtype=torch.float32, generator=generator).clamp_(-2, 2).to(dtype)
    return torch.randn(shape, device='cuda', dtype=dtype, generator=generator)


def load_inputs(definition, row, paths):
    generator = torch.Generator(device='cuda').manual_seed(SEED)
    axes = {key: spec['value'] for key, spec in definition['axes'].items() if spec['type'] == 'const'}
    axes.update(row['axes'])
    values = []
    for name, spec in definition['inputs'].items():
        source = row['inputs'][name]
        kind = source['type']
        if kind == 'scalar':
            values.append(source['value'])
            continue
        shape = tuple(axes[axis] if isinstance(axis, str) else axis for axis in spec['shape'])
        dtype = getattr(torch, spec['dtype'])
        if kind == 'safetensors':
            with safe_open(paths[source['path'].removeprefix('./')], framework='pt', device='cpu') as captured:
                tensor = captured.get_tensor(source['tensor_key'])
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(f'Captured {name} has {tuple(tensor.shape)} {tensor.dtype}, expected {shape} {dtype}')
            values.append(tensor.to('cuda'))
        elif kind == 'random':
            values.append(random_input(shape, dtype, generator))
        else:
            raise ValueError(f'Unknown input kind {kind} for {name}')
    return values


def timing(operation):
    samples = []
    torch.cuda.synchronize()
    for _ in range(3):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        output = operation()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000)
        del output
    if any(sample <= 0 for sample in samples):
        raise ValueError(f'Non-positive GPU timing {samples}')
    return {'median_us': statistics.median(samples), 'samples_us': samples}


def qualify_gdn(definition, inputs, measure):
    sys.path.append(str(HISTORICAL))
    from tasks import check, independent

    namespace = {}
    exec(compile(definition['reference'], '<pinned-gdn-reference>', 'exec'), namespace)
    reference = namespace['run']
    actual = reference(*inputs)
    expected = independent('gdn_fwd', dict(zip(definition['inputs'], inputs)))
    checks = check(actual, expected)
    del actual, expected
    if not checks['all_pass']:
        return {'status': 'correctness_failed', 'original_reference_runnable': False, 'checks': checks}
    return {'status': 'pass', 'original_reference_runnable': True, 'checks': checks,
            'timing': measure(lambda: reference(*inputs))}


def on_gpu(operation):
    start = time.monotonic()
    with GPU_LOCK.open('r+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        entered = time.monotonic()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        try:
            with torch.no_grad():
                result = operation()
        except Exception as error:
            result = {'status': 'oom' if isinstance(error, torch.cuda.OutOfMemoryError) else 'error',
                      'original_reference_runnable': None, 'error': f'{type(error).__name__}: {error}'}
        result.update(gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, seed=SEED,
                      gpu_queue_seconds=round(entered - start, 4),
                      active_seconds=round(time.monotonic() - entered, 4),
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                      available_vram_mib=round(free / 2**20, 2), total_vram_mib=round(total / 2**20, 2))
    return result


def qualify_row(task, definition, row, paths):
    qualify = qualify_gdn if task == 'gdn' else importlib.import_module(task).qualify
    return on_gpu(lambda: qualify(definition, load_inputs(definition, row, paths), timing))


def write_result(path, result):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def qualify_fa4(args):
    from fa4 import CAPABILITY_SHAPES, capability_probe

    target = ROOT / 'results' / 'fa4'
    target.mkdir(parents=True, exist_ok=True)
    for shape in CAPABILITY_SHAPES:
        if args.uuid and shape not in args.uuid:
            continue
        output = target / f'{shape}.json'
        if output.is_file() and json.loads(output.read_text())['status'] not in args.retry_status:
            continue
        result = on_gpu(lambda: capability_probe(shape, timing))
        result.update(task='fa4', shape=shape, input_origin='synthetic_capability_probe')
        write_result(output, result)
        print('fa4', shape, result['status'], result['active_seconds'], result.get('error', ''), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', nargs='+', choices=('gdn', 'dsa', 'moe', 'fa4'))
    parser.add_argument('--uuid', action='append', help='Qualify selected UUIDs only.')
    parser.add_argument('--retry-status', action='append', default=[])
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for task in args.tasks:
        if task == 'fa4':
            qualify_fa4(args)
            continue
        source = ROOT / 'data' / task
        target = ROOT / 'results' / task
        target.mkdir(parents=True, exist_ok=True)
        definition = json.loads((source / 'definition.json').read_text())
        inventory = json.loads((source / 'inventory.json').read_text())
        all_paths = {path: ROOT / 'assets' / asset['sha256'] / Path(path).name
                     for path, asset in inventory['assets'].items()}
        missing = 0
        for line in (source / 'workloads.jsonl').read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)['workload']
            if args.uuid and row['uuid'] not in args.uuid:
                continue
            output = target / f'{row["uuid"]}.json'
            if output.is_file() and json.loads(output.read_text())['status'] not in args.retry_status:
                continue
            paths = {spec['path'].removeprefix('./') for spec in row['inputs'].values() if spec['type'] == 'safetensors'}
            if any(not all_paths[path].is_file() for path in paths):
                missing += 1
                continue
            result = qualify_row(task, definition, row, all_paths)
            result.update(task=task, uuid=row['uuid'], axes=row['axes'], dataset=inventory['dataset'],
                          revision=inventory['revision'])
            write_result(output, result)
            print(task, row['axes'], row['uuid'], result['status'], result['active_seconds'],
                  result.get('error', ''), flush=True)
        print(f'{task}: {missing} rows pending captured assets', flush=True)


if __name__ == '__main__':
    main()
