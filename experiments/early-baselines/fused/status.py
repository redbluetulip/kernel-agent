from pathlib import Path
import json
r=Path('/path/to/runtime/experiments/local-full-fused-luna-medium-20261022')
for name in ['status.json','finished.json','failure.json']:
    p=r/name
    if p.exists():print(name,p.read_text())
for p in (r/'runs/atrex_full').glob('kernel_opt_*/memory/live.json'):
    try:v=json.loads(p.read_text())
    except ValueError:continue
    print('Atrex live:',json.dumps({k:v.get(k) for k in ['version','episode','phase','journal_state','experiment_count','accepted','updated_at']},ensure_ascii=False))
q=r/'runs/simple_loop/progress.json'
if q.exists():
    v=json.loads(q.read_text());print('Simple completed trials:',len(v),'last cumulative budget:',v[-1].get('cumulative_budget_tokens') if v else 0)
for name in ['atrex.log','atrex.stderr']:
    p=r/'runs/atrex_full'/name
    if p.exists():
        print('\nRecent '+name+':')
        for line in p.read_text(errors='replace').splitlines()[-4:]:
            print(line[:700])
for arm in ['atrex_full','simple_loop']:
    print(arm+' archived native sessions:',len(list((r/'traces'/arm).glob('*.jsonl'))))
print('A running service is not proof of completion. Completion requires finished.json and comparison.md.')
