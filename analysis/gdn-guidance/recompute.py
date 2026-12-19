"""Historical report builder. Requires full runs. Use analysis/recompute.py for the public data."""
from pathlib import Path
import csv, math, hashlib, json, statistics as st
from collections import Counter, defaultdict
root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
goal=root/'experiments/shape-harness-vs-serial/prepared-gdn-six-hour-20261128/runs/gdn_fwd-serial-r1'
pair=root/'experiments/gdn-0019-guidance/runs'
archive=root/'Kernel_Trace/20261128-gdn-codex-goal-6h'
base=root/'Kernel_Trace/shared/public-baselines'
seven=root/'experiments/expert-baseline-comparison/seven-final'
def read(p):return p.read_text(encoding='utf-8-sig')
def load(p):return json.loads(read(p))
def verify(x,y):assert math.isclose(x,y,rel_tol=1e-9),(x,y)
def events(p):return [json.loads(x) for x in read(p/'events.jsonl').splitlines()]
def write(name, data):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
gm=st.geometric_mean
med=st.median
raw=load(base/'gdn_fwd.json')
ref=load(base/'selection.json')['gdn_fwd']['shapes']
fla={}
blocks=defaultdict(list)
for shape,rr in ref.items():
    ids=rr['workloads']
    valid={}
    for impl in raw['metadata']['implementations']:
        data=[raw['rows'][u]['results'][impl] for u in ids]
        if not all(v['status']=='pass' for v in data):continue
        for v in data:
            assert all(c['all_pass'] and c['inputs_unchanged'] for c in v['checks'])
            assert [c['seed'] for c in v['checks']]==[0,101,102,103]
            assert [len(a) for a in v['samples_us']]==[20,20]
            verify(med(sum(v['samples_us'],[])),v['median_us'])
        valid[impl]=gm(v['median_us'] for v in data)
    chosen=min(valid,key=valid.get)
    assert chosen==rr['implementation']
    for u in ids:
        assert raw['rows'][u]['shape']==shape
        v=raw['rows'][u]['results'][chosen]
        fla[shape,u]=v['median_us']
        verify(fla[shape,u],ids[u]['median_us'])
        blocks[shape].append([med(a) for a in v['samples_us']])
assert len(ref)==77 and len(fla)==100
print('FLA',Counter(x['implementation'] for x in ref.values()),gm(gm(fla[s,u] for u in r['workloads']) for s,r in ref.items()))
def source(p):
    m=load(p/'source-manifest.json')
    for fn,h in m['files'].items():
        assert hashlib.sha256((p/'source'/fn).read_bytes()).hexdigest()==h
    return m['sha256']
def score(p,final):
    e=load(p/'evaluation.json')
    assert e['all_pass'] and e['candidate_timing_source']=='worker_cuda_events'
    ss={}; frozen={}; ids=set()
    for s,r in e['shapes'].items():
        a=[];b=[]
        for u,v in r['workloads'].items():
            ids.add((s,u))
            assert v['all_pass'] and all(y['all_pass'] and y['inputs_unchanged'] for y in v['checks'])
            assert [y['seed'] for y in v['checks']]==([101,102,103] if final else [0,1,2])
            z=v['candidate']['samples_us']
            assert len(z)==20
            us=med(z);verify(us,v['candidate']['median_us'])
            a.append(fla[s,u]/us);b.append(v['reference']['median_us']/us)
        ss[s]=gm(a);frozen[s]=gm(b)
    assert ids==set(fla)
    verify(gm(frozen.values()),e['speedup'])
    return gm(ss.values()),ss
rebased=load(archive/'public-baseline.json')
points=[];best=0;historical=[];digest={}
for d in events(goal):
    if d['type']!='evaluation':continue
    i=int(d['id'][1:]);p=goal/d['record']
    h=source(p);assert h==d['source_sha256']
    if d['phase']=='final':
        assert h==digest['0043']
        historical.append(score(p,True)[0]);continue
    digest[f'{i:04}']=h
    rec=load(archive/f'{i:04}'/'submission.json')
    assert rec['status']==d['status'] and rec['source_sha256']==h
    verify(d['search_active_seconds'],rec['search_active_seconds_at_receipt'])
    val='';record=False
    if d['status']=='ok':
        val,ss=score(p,False)
        verify(val,rebased['search'][i-1]['public_speedup'])
        record=val>best
        best=max(best,val)
    points.append(dict(submission=i,active_min=d['search_active_seconds']/60,status=d['status'],speedup_vs_FLA=val,best_so_far=best,new_record=record,receipt=str(p.relative_to(root).as_posix()),source_sha256=h))
assert len(points)==52 and sum(x['status']=='ok' for x in points)==49
assert [x['submission'] for x in points[19:] if x['new_record']]==[43]
verify(gm(historical),rebased['public_final_speedup'])
print('Goal',[(x['submission'],x['active_min'],x['best_so_far']) for x in points if x['new_record']])
print('Final',historical,gm(historical))
print('Active/queued (s)',*[load(goal/'state.json')[x] for x in ('search_active_seconds','search_queue_seconds')])
plan=load(pair/'campaign.json')
for label in 'AB':
    r=pair/label; es=events(r);state=load(r/'state.json')
    call=r/'agent_calls/a000001'
    assert load(call/'decision.json')['parent_id']=='c-'+digest['0019']
    msg=plan['prompts'][label]
    assert [e['message_sha256'] for e in es if e['type']=='checkpoint_prompt_dispatch']==[hashlib.sha256(msg.encode()).hexdigest()]
    turns=[]
    for line,txt in enumerate((call/'trace/protocol.jsonl').open(encoding='utf-8'),1):
        if '"turn/start"' in txt[:220]:
            turns.append(line)
            assert json.loads(txt)['message']['params']['input'][0]['text']==msg
    assert len(turns)==1
    digest[label]=state['selected_id'][2:]
    print(label,turns,Counter(e['status'] for e in es if e['type']=='evaluation'), state['search_active_seconds']/60,state['search_queue_seconds']/60)
assert digest['A']==source(pair/'A/evaluations/e000034') and digest['B']==digest['0019']
final=[]; values=defaultdict(list)
names={'A':'Goal GDN A','B':'Goal GDN B','0019':'GDN 0019','0043':'GDN 0043'}
for p in sorted((pair/'validation/evaluations').glob('b*')):
    block,attempt,order,label=p.name.split('-')
    h=source(p);assert digest[label]==h
    val,ss=score(p,True)
    values[label].append(val)
    final.append(dict(block=int(block[1:]),order=int(order),arm=label,speedup_vs_FLA=val,source_sha256=h,receipt=p.relative_to(root).as_posix()))
assert len(final)==12
for k,vs in values.items():
    verify(gm(vs),load(seven/'scores.json')[names[k]]['speedup'])
    print(k,vs,gm(vs))
for k in ['B','0019','0043']:
    z=[x/y for x,y in zip(values['A'],values[k])]
    verify(gm(z),load(pair/'validation/summary.json')['paired_ratios']['A/'+k]['geomean_ratio'])
    print('A/'+k,z,gm(z))
write('goal_search.csv',points)
write('prompt_validation.csv',final)
