"""Build compact evidence packets. Run from the repository root, Python 3.10+."""

import hashlib
import json
from pathlib import Path


OUT = Path(__file__).resolve().parent / 'data'
JUST = Path('experiments/local-justgoal-fixed-eval-20261103')
ATREX = Path('analysis/luna-medium-20261021')


def read(path):
    return path.read_text(encoding='utf-8-sig')


def obj(path):
    return json.loads(read(path))


def rows(path):
    return [json.loads(line) for line in read(path).splitlines() if line.strip()]


def write(name, packet):
    (OUT / f'{name}.json').write_text(json.dumps(packet, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def public_message(event):
    p = event.get('payload', {})
    if p.get('type') == 'message' and p.get('role') == 'assistant':
        return ' '.join(x.get('text', '') for x in p.get('content', []) if isinstance(x, dict))
    return ''


def compact_receipt(record):
    result = {k: record[k] for k in ('id', 'mode', 'all_pass', 'source_sha256', 'returncode', 'score', 'speedup') if k in record}
    result['checks'] = record.get('checks', [])
    if record.get('error'):
        result['error_tail'] = record['error'][-1300:]
    for shape, data in record.get('shapes', {}).items():
        result.setdefault('shapes', {})[shape] = {
            k: v for k, v in data.items() if k in ('all_pass', 'speedup', 'median_us', 'speedup_vs_baseline')
        }
        for key in ('candidate', 'reference'):
            if isinstance(data.get(key), dict):
                result['shapes'][shape][key + '_median_us'] = data[key].get('median_us')
    for key in ('candidate', 'reference'):
        if isinstance(record.get(key), dict):
            result[key + '_median_us'] = record[key].get('median_us')
    return result


def astra():
    slug = 'gdn_fwd-single-t8192_n20-rep3'
    base = JUST / 'trajectory-attempts-full-20261104/sessions' / f'astra--{slug}'
    campaign = JUST / 'campaigns/strong-multishape-astra-medium-20261104/runs' / slug
    roller = base / 'raw/native-rollout.jsonl'
    rollout = rows(roller)
    sources = sorted((base / 'raw').glob('F*-candidate.py'))
    versions = rows(base / 'attempts.jsonl')
    assert len(sources) == len(versions) == 23
    measurements = obj(base / 'measurements.json')
    packet = {'case': 'astra', 'scope': 'All 23 evaluated candidate versions of one completed JustGoal session, plus interleaved profile metadata. Public trace excerpts and complete measured candidate.py; backups are referenced, not bundled.', 'task': read(campaign / 'prompt.txt'), 'items': []}
    previous = 0
    for attempt, source in zip(versions, sources, strict=True):
        evaluation = next(r for r in attempt['measurements'] if r['mode'] == 'evaluate')
        receipt_path = base / evaluation['record']['copy']
        cutoff = evaluation['output_event']['line']
        assert cutoff > previous
        assert hashlib.sha256(source.read_bytes()).hexdigest() == attempt['entry_sha256'], str(source)
        traces = []
        for index, event in enumerate(rollout[previous:cutoff], previous + 1):
            message = public_message(event)
            if message:
                traces.append({'line': index, 'public_worker_statement': message[:950]})
        for ref in attempt['edit_references']:
            index = ref['line']
            if previous < index <= cutoff:
                p = rollout[index - 1].get('payload', {})
                action = p.get('input') or p.get('arguments') or ''
                if isinstance(action, str) and action:
                    traces.append({'line': index, 'edit_command_excerpt': action[:800], 'clipped': len(action) > 800})
        diff = base / attempt['actual_code_change']['diff']['copy']
        item = {'id': attempt['version'], 'cutoff_rollout_line': cutoff, 'receipt': compact_receipt(obj(receipt_path)),
                'source_sha256': attempt['source_sha256'], 'entry_sha256': attempt['entry_sha256'],
                'source': read(source), 'trace': sorted(traces, key=lambda event: event['line']),
                'refs': {'entry': source.as_posix(), 'receipt': receipt_path.as_posix(), 'rollout': roller.as_posix(),
                         'diff_vs_previous_measured_snapshot': diff.as_posix()}}
        profiles = [r for r in measurements if r['mode'] == 'profile' and previous < (r.get('output_event') or -1) <= cutoff]
        if profiles:
            item['intervening_profile_receipts'] = [
                {'version': r['version'], 'id': r['id'], 'returned_line': r['output_event'], 'raw_ref': r['record']['copy'],
                 'result': compact_receipt(obj(base / r['record']['copy']))} for r in profiles]
        packet['items'].append(item)
        previous = cutoff
    final = campaign / 'final-validation/result.json'
    packet['closing'] = {'final_validation': compact_receipt(obj(final)), 'final_validation_ref': final.as_posix(),
                         'worker_messages': [{'line': index, 'message': public_message(event)}
                                             for index, event in enumerate(rollout[previous:], previous + 1) if public_message(event)]}
    return packet


def atrex():
    task = 'linear_sigmoid_mul'
    leaf = 'kernel_opt_linear_sigmoid_mul_triton_a800'
    root = ATREX / 'batch2/runs/atrex_fast' / task / leaf
    template = ATREX / 'batch2/templates' / task / leaf
    snap = ATREX / 'git-history/batch2/runs/atrex_fast' / task / leaf / 'candidates'
    episode = root / '.atrex_long_horizon/episodes/e0001'
    runtime = episode / 'episode_runtime'
    eval_file = runtime / 'evaluations.jsonl'
    journal_path = runtime / 'journal.json'
    journal = obj(journal_path)
    brief = episode / 'BRIEF.md'
    commits = ['ee28ff1e8848ee669b726c7960b2ebf3b9787b8f', '4f13b29f0f0746c188323a105e13f270926050c3', 'e4525982cc382859c7700d63d9529c7876a132f5']
    evals = rows(eval_file)
    assert len(evals) == len(commits) == 3
    packet = {'case': 'atrex', 'scope': 'All three formal trials of one completed Atrex fast Episode. Worker journal entries appear at their recorded time.',
              'task': '\n'.join(line for i, line in enumerate(read(brief).splitlines(), 1) if i in (5, 18, 23, 43, 47)),
              'task_ref': brief.as_posix(), 'items': []}
    base = template / 'kernel.py'
    if not base.is_file():
        base = snap / journal['base_commit'] / 'kernel.py'
    baseline = template.parent / 'ready.json'
    packet['seed'] = {'source': read(base), 'ref': base.as_posix(), 'ready': obj(baseline), 'baseline_ref': baseline.as_posix()}
    current_notes = []
    for index, (commit, event) in enumerate(zip(commits, evals, strict=True), 1):
        source = snap / commit / 'kernel.py'
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert digest == event['kernel_sha256']
        public = {k: v for k, v in event['result'].items() if k != 'actionable_diagnostics'}
        prior_notes = [x for x in journal['experiments'] if str(x['timestamp']) <= str(event['timestamp'])]
        assert len(prior_notes) >= len(current_notes)
        trace = [{k: x[k] for k in ('timestamp', 'name', 'hypothesis', 'change', 'result', 'decision') if k in x}
                 for x in prior_notes[len(current_notes):]]
        current_notes = prior_notes
        plan = episode / 'archive/worktree_files/plans' / f'v1_trial{index}_plan.md'
        if plan.is_file():
            trace.append({'stated_plan': read(plan)[:5000], 'ref': plan.as_posix()})
        packet['items'].append({'id': f't{index}', 'source_sha256': digest, 'commit': commit, 'cutoff': event['timestamp'],
                                'receipt': public, 'source': read(source), 'trace': trace,
                                'refs': {'entry': source.as_posix(), 'receipt': eval_file.as_posix() + f':{index}',
                                         'journal': journal_path.as_posix()}})
    memory = root / 'memory/v1.json'
    packet['closing'] = {'worker_journal': journal, 'journal_ref': journal_path.as_posix(), 'worker_memory': obj(memory),
                         'memory_ref': memory.as_posix(), 'brief_ref': brief.as_posix()}
    return packet


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for builder in (astra, atrex):
        case = builder()
        write(case['case'], case)
