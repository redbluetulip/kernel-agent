"""Freeze source definitions, workloads and captured input digests for local qualification."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from inputs import ROOT


SOURCES = {
    'trace': ('flashinfer-trace', 'da915083d4c7c5e61aa3005e3d17ae488e0fc71c'),
    'contest': ('mlsys26-contest', '5e832ce88dd1013032b22a0e942979d7d2769cc3'),
}
DEFINITIONS = {
    'gdn': 'gdn/gdn_prefill_qk4_v8_d128_k_last',
    'dsa': 'dsa_paged/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64',
    'moe': 'moe/moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048',
}


def curl(url):
    return subprocess.check_output(['curl.exe', '-fsSL', '--max-time', '80', url])


def build_catalog(task, source):
    dataset, commit = SOURCES[source]
    base = f'https://huggingface.co/datasets/flashinfer-ai/{dataset}'
    resolve = f'{base}/resolve/{commit}'
    definition_path = DEFINITIONS[task]

    if source == 'trace':
        env = dict(os.environ)
        env['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = str(
            Path(os.environ['LOCALAPPDATA']) / 'Temp/flashinfer-trace-prep/.git/objects'
        )
        repository = ROOT.parents[1] / 'KernelAgent'

        def read(path):
            return subprocess.check_output(['git', '-C', str(repository), 'show', f'{commit}:{path}'], env=env)
    else:
        def read(path):
            return curl(f'{resolve}/{path}')

    definition = read(f'definitions/{definition_path}.json')
    workloads = read(f'workloads/{definition_path}.jsonl')
    rows = [json.loads(line)['workload'] for line in workloads.splitlines() if line]
    paths = sorted({spec['path'].removeprefix('./') for row in rows for spec in row['inputs'].values()
                    if spec['type'] == 'safetensors'})
    assets = {}
    if source == 'trace':
        for path in paths:
            pointer = dict(line.split(' ', 1) for line in read(path).decode().splitlines())
            assets[path] = {'sha256': pointer['oid'].removeprefix('sha256:'), 'size': int(pointer['size'])}
    else:
        parent_paths = {str(Path(path).parent.as_posix()) for path in paths}
        for parent in parent_paths:
            entries = json.loads(curl(f'{base.replace("/datasets/", "/api/datasets/")}/tree/{commit}/{parent}'))
            assets.update({entry['path']: {'sha256': entry['lfs']['oid'], 'size': entry['lfs']['size']}
                           for entry in entries if entry['path'] in paths})
    assert set(assets) == set(paths), set(paths) - set(assets)
    for path, asset in assets.items():
        asset.update(path=path, url=f'{resolve}/{path}')
    target = ROOT / 'data' / (task if source == 'contest' else f'{task}-trace')
    target.mkdir(parents=True, exist_ok=True)
    (target / 'definition.json').write_bytes(definition)
    (target / 'workloads.jsonl').write_bytes(workloads)
    (target / 'inventory.json').write_text(json.dumps({
        'dataset': dataset, 'revision': commit, 'definition_path': definition_path,
        'workload_rows': len(rows), 'distinct_axes': len({tuple(sorted(row['axes'].items())) for row in rows}),
        'assets': assets,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'{target.name}: {len(rows)} workloads, {len(assets)} files', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=SOURCES)
    parser.add_argument('tasks', nargs='+', choices=DEFINITIONS)
    args = parser.parse_args()
    for selected in args.tasks:
        build_catalog(selected, args.source)
