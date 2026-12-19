"""Summarize real usage and prepare condition-blind packets for two graders."""

import hashlib
import json
from pathlib import Path
import random
import statistics


HERE = Path(__file__).resolve().parent
CALLS = HERE / 'calls'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def summarize(paths):
    runs = [read(path) for path in paths]
    metered = [x for x in runs if x.get('usage')]
    if not metered:
        return {'calls': len(runs), 'ok': 0, 'usage_unavailable': len(runs)}
    totals = {key: sum(r['usage'].get(key, 0) for r in metered)
              for key in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens')}
    totals['uncached_plus_output'] = totals['input_tokens'] - totals['cached_input_tokens'] + totals['output_tokens']
    elapsed = [r['elapsed_seconds'] for r in metered]
    return {'calls': len(runs), 'ok': sum(x.get('status') == 'ok' for x in runs), 'usage_unavailable': len(runs) - len(metered),
            **totals, 'process_seconds_sum': round(sum(elapsed), 2), 'process_seconds_median': round(statistics.median(elapsed), 2),
            'process_seconds_max': round(max(elapsed), 2), 'inline_bytes': sum(x['input_bytes'] for x in metered)}


def load_answers(case, ids):
    early = [read(CALLS / f'{case}-B-{ident}' / 'answer.json') for ident in ids]
    return {'B': {'rows': [row for answer in early for row in answer['rows']],
                  'relations': [row for answer in early for row in answer['relations']]},
            **{condition: read(CALLS / f'{case}-{condition}/answer.json') for condition in 'CD'}}


def main():
    cases = ('astra', 'atrex', 'gdn')
    summaries = {'by_case': {}, 'observer': {}, 'downstream': {}}
    all_paths = sorted(CALLS.glob('*/run.json'))
    summaries['total'] = summarize(all_paths)
    for case in cases:
        summaries['by_case'][case] = {}
        for arm in 'BCD':
            if arm == 'B':
                paths = sorted(CALLS.glob(f'{case}-B-*/run.json'))
            elif arm == 'C':
                paths = sorted(CALLS.glob(f'{case}-C/run.json'))
            else:
                paths = sorted(CALLS.glob(f'{case}-B-*/run.json')) + sorted(CALLS.glob(f'{case}-D/run.json'))
            summaries['by_case'][case][arm] = {'observer': summarize(paths)}
        for arm in 'ABCD':
            summaries['by_case'][case].setdefault(arm, {})['analyzer'] = summarize(sorted(CALLS.glob(f'{case}-KA-{arm}/run.json')))
    for arm in 'ABCD':
        early = sorted(CALLS.glob('*-B-*/run.json')) if arm in 'BD' else []
        close = [CALLS / f'{case}-{arm}' / 'run.json' for case in cases if (CALLS / f'{case}-{arm}' / 'run.json').exists()] if arm in 'CD' else []
        summaries['observer'][arm] = summarize(early + close)
        summaries['downstream'][arm] = summarize(sorted(CALLS.glob(f'*-KA-{arm}/run.json')))
    save(HERE / 'usage.json', summaries)
    key = {}
    questions = read(HERE / 'prompts/questions.json')
    for case in cases:
        packet = read(HERE / 'data' / f'{case}.json')
        ids = [row['id'] for row in packet['items']]
        expected = [f'{case}-B-{ident}' for ident in ids] + [f'{case}-{arm}' for arm in 'CD'] + [f'{case}-KA-{arm}' for arm in 'ABCD']
        if not all((CALLS / job / 'answer.json').exists() for job in expected):
            continue
        for index, ident in enumerate(ids):
            source = CALLS / f'{case}-B-{ident}' / 'input.txt'
            prefix = json.loads(source.read_text(encoding='utf-8').split('\nEVIDENCE JSON\n', 1)[1])
            assert 'closing' not in prefix
            assert [item['id'] for item in prefix['items']] == ids[:index + 1]
        rng = random.Random(f'20261208-{case}')
        obs = list('BCD')
        ka = list('ABCD')
        rng.shuffle(obs)
        rng.shuffle(ka)
        extracted = load_answers(case, ids)
        key[case] = {'observer': {f'O{i}': arm for i, arm in enumerate(obs, 1)},
                     'analyzer': {f'K{i}': arm for i, arm in enumerate(ka, 1)}}
        save(HERE / f'blind-{case}.json', {'case': case, 'scope': packet['scope'], 'questions': questions[case],
             'observer': {label: extracted[arm] for label, arm in key[case]['observer'].items()},
             'analyzer': {label: read(CALLS / f'{case}-KA-{arm}/answer.json') for label, arm in key[case]['analyzer'].items()}})
    save(HERE / 'blind-key.json', key)
    evidence = sorted((HERE / 'data').glob('*.json')) + sorted((HERE / 'prompts').glob('*'))
    manifest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}
    save(HERE / 'materials.sha256.json', manifest)
    scores = {}
    for case, labels in key.items():
        path = HERE / f'grade-{case}.json'
        if not path.exists():
            continue
        marks = read(path)
        scores[case] = {'observer': {}, 'analyzer': {}}
        for role in scores[case]:
            assert set(marks[role]) == set(labels[role]), (case, role)
            points = 'claims' if role == 'observer' else 'questions'
            scale = 1 if role == 'observer' else 3
            for label, arm in labels[role].items():
                row = marks[role][label][points]
                assert all(0 <= value <= scale for value in row.values()), (case, role, label)
                scores[case][role][arm] = {'points': sum(row.values()), 'possible': len(row) * scale,
                                          points: row, 'notes': marks[role][label].get('notes', [])}
    save(HERE / 'scores.json', scores)


if __name__ == '__main__':
    main()
