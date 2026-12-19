"""Export the checked workload IDs, grouped by the exact benchmark dimension axes."""

from collections import Counter, defaultdict
import json

from inputs import ROOT


TASKS = ('dsa', 'gdn', 'moe')
ADAPTED = {'pass_adapted_reference', 'pass_chunked_reference'}


def summarize(task):
    source = ROOT / 'data' / task
    inventory = json.loads((source / 'inventory.json').read_text())
    rows = [json.loads(line)['workload'] for line in (source / 'workloads.jsonl').read_text().splitlines() if line]
    assert len({row['uuid'] for row in rows}) == inventory['workload_rows']
    sets = defaultdict(list)
    row_status = Counter()
    for row in rows:
        uuid = row['uuid']
        path = ROOT / 'results' / task / f'{uuid}.json'
        status = 'pending'
        evidence = {'uuid': uuid}
        if path.is_file():
            result = json.loads(path.read_text())
            assert (result['uuid'], result['axes'], result['revision']) == (uuid, row['axes'], inventory['revision'])
            status = result['status']
            if status == 'pass':
                assert result['original_reference_runnable'] is True
            if status == 'pass' or status in ADAPTED:
                assert result['timing']['median_us'] > 0
                assert result.get('all_pass', result.get('checks', {}).get('all_pass')) is True
            evidence['result_file'] = path.relative_to(ROOT).as_posix()
        evidence['status'] = status
        sets[tuple(sorted(row['axes'].items()))].append(evidence)
        row_status[status] += 1

    strict, adapted, other = [], [], []
    for axes, workloads in sorted(sets.items()):
        statuses = {row['status'] for row in workloads}
        group = {'axes': dict(axes), 'workloads': workloads}
        if statuses == {'pass'}:
            strict.append(group)
        elif statuses <= ADAPTED | {'pass'}:
            adapted.append(group)
        else:
            other.append(group)

    assert len(sets) == inventory['distinct_axes']
    return {
        'dataset': inventory['dataset'], 'revision': inventory['revision'],
        'definition': inventory['definition_path'].split('/')[-1],
        'workload_count': len(rows), 'axis_group_count': len(sets), 'workload_status_counts': dict(row_status),
        'original_reference_runnable': strict, 'requires_reference_adaptation': adapted,
        'unqualified_or_pending': other,
    }


def main():
    results = {task: summarize(task) for task in TASKS}
    payload = {
        'device': 'NVIDIA GeForce RTX 4060 Laptop GPU, SM89, 8 GiB',
        'eligibility': 'Every original workload UUID in an axis group must pass reference correctness and GPU timing.',
        'qualification': {
            'gpu_lock': '/path/to/runtime/experiments/local-justgoal-fixed-eval-20261103/gpu.lock',
            'timing': 'Median of three CUDA event measurements of the reference after correctness checking.',
            'random_input_seed': 20261126,
        },
        'tasks': results,
        'excluded_task': {
            'task': 'FA4 Backward', 'source_shapes': ['gqa_b8_n4096_h16_kv2', 'mha_b8_n4096_h16', 'varlen_t32768_n13_h16'],
            'reason': 'FlashAttention-4 4.0.0b19 backward requires CUDA compute-capability major 9, 10, 11 or 12. SM89 has major 8.',
            'source': 'https://pypi.org/project/flash-attn-4/4.0.0b19/#files',
        },
    }
    target = ROOT / 'shape-sets.json'
    target.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    for name, result in results.items():
        print(name, result['workload_status_counts'],
              len(result['original_reference_runnable']), 'original groups,',
              len(result['requires_reference_adaptation']), 'adapted groups,',
              len(result['unqualified_or_pending']), 'other groups')


if __name__ == '__main__':
    main()
