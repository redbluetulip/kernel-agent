"""Publish Kernel Trace performance relative to qualified public GPU measurements."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent
TRACE = HERE.parents[1] / 'Kernel_Trace'
MEASUREMENTS = {
    'gdn_fwd': ('gdn_fwd.json',),
    'dsa_decode_fwd': ('dsa_decode_fwd.json',),
    'moe_fp8_fwd': ('moe-ksearch.json', 'moe_fp8_fwd.json', 'moe-shinka.json', 'moe-vllm.json', 'moe-vllm-ordered.json'),
}
START = '<!-- public-baselines:start -->'
END = '<!-- public-baselines:end -->'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def geom(values):
    return math.exp(statistics.mean(math.log(value) for value in values))


def latency(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def select():
    identity = read(TRACE / 'shared/source-identity.json')['tasks']
    frozen = read(TRACE / 'shared/shape-sets.json')['tasks']
    selections = {}
    for task, expected in identity.items():
        shapes = defaultdict(list)
        statuses = defaultdict(Counter)
        qualified = defaultdict(dict)
        evidence = {}
        expected_uuids = set(expected['workload_uuids'])
        source_group = 'requires_reference_adaptation' if task == 'moe_fp8_fwd' else 'original_reference_runnable'
        for group in frozen[task.split('_', 1)[0]][source_group]:
            axes = group['axes']
            if task == 'dsa_decode_fwd':
                shape = f"t{axes['num_tokens']}_p{axes['num_pages']}"
            elif task == 'gdn_fwd':
                shape = f"t{axes['total_seq_len']}_n{axes['num_seqs']}"
            else:
                shape = f"t{axes['seq_len']}"
            included = [row['uuid'] for row in group['workloads'] if row['uuid'] in expected_uuids]
            if included:
                shapes[shape].extend(included)
        if set(shapes) != set(expected['shape_ids']):
            raise ValueError(f'Frozen shape list differs from source identity: {task}')
        if {uuid for group in shapes.values() for uuid in group} != expected_uuids:
            raise ValueError(f'Frozen shape mapping differs from source identity: {task}')
        expected_by_uuid = {uuid: shape for shape, uuids in shapes.items() for uuid in uuids}
        for file in MEASUREMENTS[task]:
            source = HERE / file
            if not source.is_file():
                continue
            content = read(source)
            meta = content['metadata']
            if meta['task'] != task or meta['expected_coverage'] != len(expected_uuids):
                raise ValueError(f'Measurement scope mismatch: {file}')
            evidence[file] = {'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                              'workloads_recorded': len(content['rows']), 'load_errors': list(meta['load_errors'])}
            for uuid, row in content['rows'].items():
                shape = row['shape']
                if expected_by_uuid.get(uuid) != shape:
                    raise ValueError(f'Unexpected workload or shape in {file}: {shape}/{uuid}')
                for implementation, measurement in row['results'].items():
                    statuses[implementation][measurement['status']] += 1
                    if measurement['status'] != 'pass':
                        continue
                    if (meta.get('gpu_name') != 'NVIDIA GeForce RTX 4060 Laptop GPU'
                            or meta['timing_seed'] != 0
                            or [check['seed'] for check in measurement['checks']] != [0, 101, 102, 103]
                            or not all(check['all_pass'] and check['inputs_unchanged'] for check in measurement['checks'])):
                        raise ValueError(f'Invalid correctness or GPU provenance: {file}/{uuid}/{implementation}')
                    samples = [value for block in measurement['samples_us'] for value in block]
                    if (len(samples) != meta['blocks'] * meta['samples_per_block']
                            or not all(latency(value) for value in samples)
                            or measurement['median_us'] != statistics.median(samples)):
                        raise ValueError(f'Invalid timings: {file}/{uuid}/{implementation}')
                    key = (implementation, uuid)
                    if uuid in qualified[implementation]:
                        raise ValueError(f'A baseline has two qualified measurements for {key}')
                    qualified[implementation][uuid] = {'median_us': measurement['median_us'],
                                                        'receipt': file,
                                                        'block_medians_us': [statistics.median(b) for b in measurement['samples_us']]}
        chosen = {}
        for shape, uuids in shapes.items():
            scores = {implementation: geom(rows[uuid]['median_us'] for uuid in uuids)
                      for implementation, rows in qualified.items() if set(uuids) <= set(rows)}
            if scores:
                winner = min(scores, key=lambda implementation: (scores[implementation], implementation))
                chosen[shape] = {'implementation': winner, 'median_us': scores[winner], 'eligible_shape_medians_us': scores,
                                 'workloads': {uuid: qualified[winner][uuid] for uuid in uuids}}
        selections[task] = {'shapes': chosen, 'frozen_workloads': dict(shapes), 'missing_shapes': sorted(set(shapes) - set(chosen)),
                            'measurements': evidence, 'implementation_status_counts': dict(statuses)}
    return selections


def ratio_rows(phase, case, rows, selection):
    expected = selection['frozen_workloads']
    output = []
    ratios = defaultdict(list)
    seen = set()
    for shape, uuid, passed, old_reference, candidate in rows:
        if uuid in seen or uuid not in expected.get(shape, ()):
            raise ValueError(f'Unexpected or duplicate trace row: {phase}/{case}/{shape}/{uuid}')
        seen.add(uuid)
        ref = selection['shapes'].get(shape)
        baseline = ref['workloads'][uuid]['median_us'] if ref else None
        ratio = baseline / candidate if baseline and passed and latency(candidate) else None
        if ratio:
            ratios[shape].append(ratio)
        output.append(dict(phase=phase, case=case, shape=shape, workload_uuid=uuid, passed=passed,
                           frozen_reference_us=old_reference, candidate_us=candidate,
                           public_implementation=ref['implementation'] if ref else None,
                           public_reference_us=baseline, public_speedup=ratio))
    shape_speedups = {shape: geom(values) for shape, values in ratios.items() if len(values) == len(expected[shape])}
    complete = set(shape_speedups) == set(expected)
    return output, shape_speedups, geom(shape_speedups.values()) if complete else None


def csv_float(value):
    return float(value) if value else None


def search_rows(folder, row):
    path = folder / row['directory'] / 'evaluation/workloads.csv'
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return [(line['shape'], line['workload_uuid'], line['all_pass'] == 'True',
                 csv_float(line['reference_median_us']), csv_float(line['candidate_median_us']))
                for line in csv.DictReader(stream)]


def final_rows(receipt):
    for shape, record in receipt.get('shapes', {}).items():
        for uuid, workload in record.get('workloads', {}).items():
            yield (shape, uuid, workload.get('all_pass') is True,
                   (workload.get('reference') or {}).get('median_us'), (workload.get('candidate') or {}).get('median_us'))


def run_summary(folder, selection):
    run = read(folder / 'run.json')
    final = run['final']
    submissions = []
    ledger = []
    archived = [json.loads(line) for line in (folder / 'submissions.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    if len(archived) != run['submissions']:
        raise ValueError(f'Submission count differs from frozen metadata: {folder}')
    for row in archived:
        case = row['directory']
        rows, shape_scores, computed = ratio_rows('search', case, search_rows(folder, row), selection)
        ledger.extend(rows)
        if row['speedup'] is None:
            computed = None
        if row['speedup'] is not None and not selection['missing_shapes'] and computed is None:
            raise ValueError(f'Complete archived submission lacks complete rebased score: {folder}/{case}')
        submissions.append(dict(submission=row['submission'], directory=case, status=row['status'],
                                original_speedup=row['speedup'], public_speedup=computed,
                                public_shape_speedup=shape_scores, public_comparable_workloads=sum(bool(r['public_speedup']) for r in rows)))
    finals = []
    for file in sorted(folder.glob('final/measurements/*/evaluation.json')):
        receipt = read(file)
        attempt = file.parent.name
        rows, shape_scores, computed = ratio_rows('final', attempt, final_rows(receipt), selection)
        ledger.extend(rows)
        if receipt.get('all_pass') is not True or final['status'] != 'passed':
            computed = None
        if final['status'] == 'passed' and receipt.get('all_pass') is True and not selection['missing_shapes'] and computed is None:
            raise ValueError(f'Complete archive final lacks complete rebased score: {file}')
        finals.append(dict(attempt=attempt, all_pass=receipt.get('all_pass'),
                           original_speedup=receipt.get('speedup') if receipt.get('all_pass') is True else None,
                           public_speedup=computed, public_shape_speedup=shape_scores))
    valid = [r for r in submissions if r['public_speedup'] is not None]
    final_valid = [r['public_speedup'] for r in finals if r['public_speedup'] is not None]
    if final['status'] == 'passed' and len(final_valid) != len(final['independent_repetition_speedups']) and not selection['missing_shapes']:
        raise ValueError(f'Final repetition count differs from archive: {folder}')
    best = max(valid, key=lambda row: row['public_speedup']) if valid else None
    summary = dict(run=folder.name, task=run['task'], submissions=len(submissions), public_scored=len(valid),
                   public_coverage_shapes=len(selection['shapes']), expected_shapes=run['shape_count'],
                   public_coverage_workloads=sum(len(s['workloads']) for s in selection['shapes'].values()),
                   expected_workloads=run['workload_count'], original_best_search_speedup=run['best_search_speedup'],
                   original_final_speedup=final['final_geomean_speedup'], final_status=final['status'],
                   selected_submission=final['selected_submission'], best_public_submission=best['submission'] if best else None,
                   best_public_search_speedup=best['public_speedup'] if best else None,
                   public_final_speedup=geom(final_valid) if final_valid else None)
    return summary, submissions, finals, ledger


def fmt(value):
    return f'{value:.2f}×' if value is not None else '—'


def plot(folder, summary, rows, finals):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams['font.family'] = ['Microsoft YaHei', 'DejaVu Sans'] if os.name == 'nt' else ['DejaVu Sans']
    figure, axis = plt.subplots(figsize=(10, 3.6), layout='constrained')
    numbers = [row['submission'] for row in rows]
    speed = [row['public_speedup'] if row['public_speedup'] is not None else math.nan for row in rows]
    axis.plot(numbers, speed, marker='o', markersize=3, linewidth=1.2, color='#156c85', label='Search measurement')
    axis.axhline(1, linewidth=1, color='#697989', linestyle='--', label='Public baseline')
    values = [row['public_speedup'] for row in finals if row['public_speedup'] is not None]
    if values:
        y = geom(values)
        axis.errorbar(summary['selected_submission'], y, yerr=[[max(0, y - min(values))], [max(0, max(values) - y)]],
                      fmt='D', capsize=4, color='#59358b', label='Independent verification')
    axis.set(xlabel='Submission', ylabel='Public baseline / candidate', title=folder.name,
             xlim=(.5, max(numbers, default=1) + .5), ylim=(0, None))
    axis.grid(axis='y', alpha=.23)
    axis.legend(loc='best', fontsize=8)
    figure.savefig(folder / 'public-baseline-optimization.png', dpi=150)
    plt.close(figure)


def update_block(path, section, indexed=False):
    original = path.read_text(encoding='utf-8-sig')
    marker = f'{START}\n{section}\n{END}\n\n'
    if START in original:
        before, remainder = original.split(START, 1)
        _, after = remainder.split(END + '\n\n', 1)
        new = before + marker + after
    else:
        head, body = original.split('\n\n', 1)
        historical_heading = '## 冻结参考成绩与原始记录\n\n' if indexed else ''
        new = head + '\n\n' + marker + historical_heading + body
    if new != original:
        path.write_text(new, encoding='utf-8')


def publish_task_index(summaries):
    lines = ['## RTX 4060 Laptop 公开基线复算', '',
             '公开实现实测延迟除以归档候选延迟。两者按相同的 Shape 和 Workload UUID 对齐。冻结参考成绩在下方。', '',
             '| 运行 | 可比较 Shape | 搜索最高 | 独立终验 | 原终验参考成绩 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for summary in summaries:
        name = summary['run']
        cover = f"{summary['public_coverage_shapes']}/{summary['expected_shapes']}"
        lines.append(f"| [{name}]({name}/README.md) | {cover} | {fmt(summary['best_public_search_speedup'])} | "
                     f"{fmt(summary['public_final_speedup'])} | {fmt(summary['original_final_speedup'])} |")
    lines.extend(['', 'TopK 和 Paged GQA 的公开参照在同机复测，逐 Shape 延迟见基线页。当前档案没有这两题的 Agent 搜索轨迹。', '',
                  '[公开基线与实际延迟](shared/public-baselines/README.md) · '
                  '[全运行复算索引](shared/public-baselines/trace-summary.json) · '
                  '[逐 Workload 分母](shared/public-baselines/workloads.csv)'])
    update_block(TRACE / 'README.md', '\n'.join(lines), indexed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true', help='Update the Kernel Trace index and per-run derived files')
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    selections = select()
    summaries = []
    for folder in sorted(TRACE.glob('20*')):
        if not (folder / 'run.json').is_file():
            continue
        run = read(folder / 'run.json')
        summary, rows, finals, ledger = run_summary(folder, selections[run['task']])
        summaries.append(summary)
        if not args.publish:
            continue
        write_json(folder / 'public-baseline.json', {**summary, 'search': rows, 'final': finals})
        write_csv(folder / 'public-baseline-workloads.csv', ledger,
                  ('phase', 'case', 'shape', 'workload_uuid', 'passed', 'frozen_reference_us', 'candidate_us',
                   'public_implementation', 'public_reference_us', 'public_speedup'))
        section = ['## 公开基线复算', '',
                   f"已匹配 {summary['public_coverage_workloads']}/{summary['expected_workloads']} 个 Workload。"
                   f"公开基线口径下搜索最高 **{fmt(summary['best_public_search_speedup'])}**，"
                   f"独立终验 **{fmt(summary['public_final_speedup'])}**。", '',
                   '[逐提交和终验复算](public-baseline.json) · [逐 Workload 的实际时延](public-baseline-workloads.csv) · '
                   '[公开实现测评记录](../shared/public-baselines/README.md)', '']
        if args.plots and summary['public_scored']:
            plot(folder, summary, rows, finals)
        if (folder / 'public-baseline-optimization.png').is_file():
            section.extend(['![按公开基线复算的逐提交加速比](public-baseline-optimization.png)', ''])
        section.append('下方为搜索当时记录的冻结参考成绩。')
        update_block(folder / 'README.md', '\n'.join(section))
    if args.publish:
        write_json(HERE / 'selection.json', selections)
        write_json(HERE / 'trace-summary.json', dict(runs=summaries))
        workloads = [dict(task=task, shape=shape, workload_uuid=uuid, implementation=data['implementation'],
                          public_median_us=result['median_us'], receipt=result['receipt'])
                     for task, selection in selections.items() for shape, data in selection['shapes'].items()
                     for uuid, result in data['workloads'].items()]
        write_csv(HERE / 'workloads.csv', workloads, ('task', 'shape', 'workload_uuid', 'implementation', 'public_median_us', 'receipt'))
        publish_task_index(summaries)
    print(json.dumps(dict(coverage={task: (len(s['shapes']), len(s['frozen_workloads'])) for task, s in selections.items()},
                          runs=len(summaries), submissions=sum(run['submissions'] for run in summaries),
                          rebased=sum(run['public_scored'] for run in summaries)), ensure_ascii=False))


if __name__ == '__main__':
    main()
