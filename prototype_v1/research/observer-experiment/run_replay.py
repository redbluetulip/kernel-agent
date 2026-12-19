"""Replay frozen GPU-kernel evidence with an existing Codex login. No GPU/tools."""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")


import argparse
import concurrent.futures as futures
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


HERE = Path(__file__).resolve().parent
CALLS = HERE / 'calls'
MODELS = {'model': 'gpt-6.2-sol', 'effort': 'low', 'uncached_budget': 1_650_000, 'max_unique_calls': 50}
CASES = ('atrex', 'astra', 'gdn')


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def inline(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def strings(*fields):
    return {key: {'type': 'string'} for key in fields}


def structure(fields):
    return {'type': 'object', 'additionalProperties': False, 'properties': fields, 'required': list(fields)}


def array(items):
    return {'type': 'array', 'items': items}


LINKS = {'links': array({'type': 'string'})}
OBSERVER_SCHEMA = structure({'rows': array(structure({**strings('id', 'intent', 'actual_change', 'result', 'interpretation'), **LINKS})),
                             'relations': array(structure({**strings('claim', 'evidence_timing'), **LINKS}))})
ANALYZER_SCHEMA = structure({'answers': array(structure({**strings('id', 'decision', 'evidence', 'limit_or_next_test'), **LINKS}))})


def normalize(packet):
    packet = {**packet, 'items': [dict(x) for x in packet['items']]}
    previous = packet.get('seed', {}).get('source')
    previous_id = 'seed'
    for row in packet['items']:
        source = row.get('source')
        row.pop('refs', None)
        if isinstance(source, str):
            if isinstance(previous, str):
                row['source'] = ''.join(difflib.unified_diff(previous.splitlines(keepends=True), source.splitlines(keepends=True),
                                                             fromfile=previous_id, tofile=row['id'], n=2)) or '<identical text>'
                row['source_format'] = f'diff against preceding supplied measured snapshot {previous_id}, which need not be the edit base'
            previous, previous_id = source, row['id']
    return packet


def prompt(template, text, data):
    return (HERE / 'prompts' / f'{template}.txt').read_text(encoding='utf-8') + '\n' + text + '\nEVIDENCE JSON\n' + inline(data) + '\n'


def incremental(case, packet):
    prefix = {key: value for key, value in packet.items() if key not in ('items', 'closing')}
    for index, row in enumerate(packet['items']):
        ident = row['id']
        evidence = {**prefix, 'items': packet['items'][:index + 1]}
        instruction = f'This is a submission-time analysis. TARGET is [{ident}]. Use only the supplied prefix. Earlier rows are context only.'
        yield f'{case}-B-{ident}', prompt('observer', instruction, evidence), OBSERVER_SCHEMA, [ident]


def closing(case, packet, condition):
    ids = [x['id'] for x in packet['items']]
    instruction = f'TARGET is {inline(ids)}. This is a closing analysis of the supplied evidence scope. Cover all targets.'
    evidence = packet
    if condition == 'D':
        notes = [load(CALLS / f'{case}-B-{ident}' / 'answer.json') for ident in ids]
        evidence = {**packet, 'untrusted_earlier_observer_extractions': notes}
        instruction += ' Check the earlier extractions against raw evidence, correct errors, and incorporate later evidence as a revision. Earlier extractions are working notes.'
    return f'{case}-{condition}', prompt('observer', instruction, evidence), OBSERVER_SCHEMA, ids


def analyzer(case, packet, condition, questions):
    ids = [x['id'] for x in packet['items']]
    if condition == 'A':
        evidence = packet
    elif condition == 'B':
        outputs = [load(CALLS / f'{case}-B-{ident}' / 'answer.json') for ident in ids]
        evidence = {'scope': packet['scope'], 'task': packet['task'], 'rows': [v for x in outputs for v in x['rows']],
                    'relations': [v for x in outputs for v in x['relations']]}
    else:
        evidence = {'scope': packet['scope'], 'task': packet['task'], **load(CALLS / f'{case}-{condition}' / 'answer.json')}
    return f'{case}-KA-{condition}', prompt('analyzer', 'QUESTIONS\n' + inline(questions), evidence), ANALYZER_SCHEMA, [x['id'] for x in questions]


def new_dir(name):
    folder = CALLS / name
    if folder.exists():
        raise RuntimeError(f'existing call without usable answer: {name}; inspect before retry')
    folder.mkdir(parents=True)
    return folder


def run(job):
    name, request, schema, expected = job
    folder = new_dir(name)
    (folder / 'input.txt').write_bytes(request.encode('utf-8'))
    dump(folder / 'schema.json', schema)
    workspace = folder / 'empty-workspace'
    workspace.mkdir()
    configs = ['model_reasoning_effort="low"', 'approval_policy="never"', 'project_doc_max_bytes=0', 'web_search="disabled"',
               'features.multi_agent=false', 'features.memories=false', 'features.apps=false', 'features.plugins=false',
               'features.hooks=false', 'skills.include_instructions=false']
    argv = ['codex', '-a', 'never', 'exec', '--ignore-user-config', '--ignore-rules', '--ephemeral', '--skip-git-repo-check',
            '--sandbox', 'read-only', '--json', '-m', MODELS['model'], '-C', str(workspace), '--output-schema', str(folder / 'schema.json')]
    for config in configs:
        argv.extend(('-c', config))
    argv.append('-')
    exe = shutil.which(argv[0])
    if exe is None:
        raise RuntimeError('Codex CLI unavailable')
    start = datetime.now(timezone.utc)
    tick = time.monotonic()
    report = {'job': name, 'start_utc': start.isoformat(), 'requested_model': MODELS['model'], 'effort': MODELS['effort'],
              'argv': argv, 'input_sha256': hashlib.sha256(request.encode()).hexdigest(), 'input_bytes': len(request.encode())}
    dump(folder / 'run.json', report)
    with (folder / 'stdout.jsonl').open('wb') as out, (folder / 'stderr.log').open('wb') as err:
        try:
            proc = subprocess.run([exe, *argv[1:]], input=request.encode(), stdout=out, stderr=err, env=os.environ,
                                  timeout=240, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            report['returncode'] = proc.returncode
        except subprocess.TimeoutExpired:
            report['returncode'] = 'timeout'
    events = []
    for line in (folder / 'stdout.jsonl').read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    completed = [x for x in events if x.get('type') == 'turn.completed']
    report['usage'] = completed[-1].get('usage') if completed else None
    report['thread_id'] = next((x['thread_id'] for x in events if x.get('type') == 'thread.started'), None)
    report['elapsed_seconds'] = time.monotonic() - tick
    items = [x['item'] for x in events if x.get('type') == 'item.completed']
    report['item_types'] = [x.get('type') for x in items]
    report['status'] = 'failed'
    try:
        if report['returncode'] != 0 or not report['usage']:
            raise ValueError('failed transport or missing usage')
        if set(report['item_types']) - {'agent_message', 'reasoning'}:
            raise ValueError('non-text tool/item activity')
        answer = json.loads(next(x['text'] for x in reversed(items) if x['type'] == 'agent_message'))
        output = answer['rows'] if 'rows' in answer else answer['answers']
        actual = [x['id'] for x in output]
        if sorted(actual) != sorted(expected):
            raise ValueError(f'expected IDs {expected}, got {actual}')
        dump(folder / 'answer.json', answer)
        report['status'] = 'ok'
    except (KeyError, ValueError, StopIteration) as error:
        report['error'] = str(error)
    dump(folder / 'run.json', report)
    print(name, report['status'], f"{report['elapsed_seconds']:.1f}s", report['usage'], flush=True)
    return report


def usage():
    known = [load(path) for path in CALLS.glob('*/run.json')]
    tokens = sum(x['usage']['input_tokens'] - x['usage']['cached_input_tokens'] + x['usage']['output_tokens']
                 for x in known if x.get('usage'))
    return len(known), tokens


def schedule(jobs, parallel):
    pending = (job for job in jobs if not (CALLS / job[0] / 'answer.json').exists())
    with futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        active = set()
        while True:
            count, cost = usage()
            while (len(active) < parallel and count + len(active) < MODELS['max_unique_calls']
                   and cost < MODELS['uncached_budget']):
                job = next(pending, None)
                if job is None:
                    break
                active.add(pool.submit(run, job))
            if not active:
                break
            done, active = futures.wait(active, return_when=futures.FIRST_COMPLETED)
            for future in done:
                future.result()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('probe', 'initial', 'closing', 'analyzer'))
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--parallel', type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    packets = {case: normalize(load(HERE / 'data' / f'{case}.json')) for case in args.cases}
    if args.phase == 'probe':
        jobs = [next(incremental(case, p)) for case, p in packets.items()]
    elif args.phase == 'initial':
        jobs = [closing(case, p, 'C') for case, p in packets.items()]
        jobs.extend(job for case, p in packets.items() for job in incremental(case, p))
    elif args.phase == 'closing':
        jobs = [closing(case, p, 'D') for case, p in packets.items()]
    else:
        questions = load(HERE / 'prompts/questions.json')
        jobs = [analyzer(case, p, condition, questions[case]) for case, p in packets.items() for condition in 'ACBD']
    schedule(jobs, args.parallel)
    missing = [job[0] for job in jobs if not (CALLS / job[0] / 'answer.json').exists()]
    if missing:
        raise SystemExit('No observed answer: ' + ', '.join(missing))


if __name__ == '__main__':
    main()
