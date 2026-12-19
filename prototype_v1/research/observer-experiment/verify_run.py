"""Verify offline replay completeness and all serialized prompts, receipts and outputs."""

from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    spans = []
    threads = set()
    for folder in sorted((ROOT / 'calls').iterdir()):
        run = read(folder / 'run.json')
        assert run['status'] == 'ok' and run['requested_model'] == 'gpt-6.2-sol' and run['effort'] == 'low', folder
        assert hashlib.sha256((folder / 'input.txt').read_bytes()).hexdigest() == run['input_sha256'], folder
        events = [json.loads(line) for line in (folder / 'stdout.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        turns = [event['usage'] for event in events if event['type'] == 'turn.completed']
        messages = [event['item'] for event in events if event['type'] == 'item.completed']
        assert len(turns) == 1 and turns[0] == run['usage'], folder
        assert all(item['type'] in ('agent_message', 'reasoning') for item in messages), folder
        last = next(item['text'] for item in reversed(messages) if item['type'] == 'agent_message')
        assert json.loads(last) == read(folder / 'answer.json'), folder
        assert run['thread_id'] and run['thread_id'] not in threads, folder
        threads.add(run['thread_id'])
        start = datetime.fromisoformat(run['start_utc'])
        spans.append((start, start + timedelta(seconds=run['elapsed_seconds'])))
    assert len(spans) == 50
    for case in ('astra', 'atrex', 'gdn'):
        def evidence(suffix):
            prompt = (ROOT / 'calls' / f'{case}-{suffix}' / 'input.txt').read_text(encoding='utf-8')
            return json.loads(prompt.split('\nEVIDENCE JSON\n', 1)[1])

        closing = evidence('C')
        assert closing == evidence('KA-A'), case
        revision = evidence('D')
        drafts = revision.pop('untrusted_earlier_observer_extractions')
        assert revision == closing, case
        assert drafts == [read(ROOT / 'calls' / f"{case}-B-{item['id']}" / 'answer.json') for item in closing['items']], case
        for index, item in enumerate(closing['items']):
            assert evidence(f"B-{item['id']}") == {**{k: v for k, v in closing.items() if k not in ('items', 'closing')},
                                                     'items': closing['items'][:index + 1]}, case
    boundaries = sorted(((point, delta) for start, end in spans for point, delta in ((start, 1), (end, -1))), key=lambda x: x)
    active = peak = 0
    for _, delta in boundaries:
        active += delta
        peak = max(active, peak)
    assert active == 0 and peak <= 3
    result = {'verified_calls': len(spans), 'distinct_threads': len(threads), 'cross_arm_evidence_checks': True,
              'observed_cli_parallelism_peak': peak,
              'start_utc': min(s[0] for s in spans).isoformat(), 'end_utc': max(s[1] for s in spans).isoformat()}
    result['observed_batch_span_seconds'] = round((max(s[1] for s in spans) - min(s[0] for s in spans)).total_seconds(), 2)
    (ROOT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
