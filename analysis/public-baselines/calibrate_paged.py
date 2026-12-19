"""Interleave warmed complete Paged GQA calls on each original Shape."""

import argparse
import fcntl
import json
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import time


HERE = Path(__file__).resolve().parent
BATCH = HERE.parents[1] / 'prototype_v1/experiment/ada-paged'
sys.path.insert(0, str(BATCH))
from run import DEFAULT_DEPS, GLOBAL_GPU_LOCK, VENDOR
import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new receipt path')
    sys.path.insert(0, str(DEFAULT_DEPS))
    import torch

    torch.set_num_threads(2)
    published = HERE / 'paged-refresh/private-sources/deepseek_v4_flash/candidate.py'
    timer = (BATCH / 'wall_timing.py').read_text(encoding='utf-8')
    after_warmup = '    flush = torch.empty('
    if timer.count(after_warmup) != 1:
        raise ValueError('Original timer changed')
    timer = timer.replace(after_warmup, '''    deadline = time.perf_counter() + 0.5
    while time.perf_counter() < deadline:
        function(**inputs)
        torch.cuda.synchronize()
    flush = torch.empty(''')
    space = {'__name__': 'calibrated_paged_timing'}
    exec(compile(timer, 'calibrated_paged_timing.py', 'exec'), space)
    schedule = ('flashinfer', 'deepseek', 'deepseek', 'flashinfer', 'deepseek', 'flashinfer', 'flashinfer', 'deepseek')
    rows = {}
    started = time.monotonic()
    with TemporaryDirectory(prefix='paged-calibrated-') as temp, Path(GLOBAL_GPU_LOCK).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queued = time.monotonic() - started
        stage = Path(temp)
        (stage / 'wall_timing.py').write_text(timer, encoding='utf-8')
        evaluate.BATCH = stage
        expert = evaluate.Expert([VENDOR / 'flashinfer068', VENDOR / 'flashinfer-extras'], VENDOR, True)
        with evaluate.PagedWorker(published) as worker:
            for name, shape in evaluate.SHAPES.items():
                inputs = evaluate.inputs_for(shape, 0, False)
                gpu_inputs = {key: value.cuda() for key, value in inputs.items()}
                blocks = []
                for arm in schedule:
                    before = evaluate.telemetry()
                    if arm == 'flashinfer':
                        samples = space['measure'](expert.run, gpu_inputs, 20, torch)
                    else:
                        samples = worker.timing(inputs, 20)
                    blocks.append(dict(implementation=arm, samples_us=samples, median_us=statistics.median(samples),
                                       gpu_before=before, gpu_after=evaluate.telemetry()))
                rows[name] = dict(shape=shape, blocks=blocks)
                print(name, [(block['implementation'], block['median_us']) for block in blocks], flush=True)
                del gpu_inputs, inputs
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(dict(gpu=torch.cuda.get_device_name(), queue_seconds=queued, warmup_seconds=0.5,
                       timing_seed=0, schedule=schedule, shapes=rows), stream, indent=2)


if __name__ == '__main__':
    main()
