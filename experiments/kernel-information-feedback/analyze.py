"""Session-level descriptive analysis. No trial pseudoreplication or claims of power."""
import json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def main():
    config=read(ROOT/'study.json');rows=[];pending=[]
    for job in config['jobs']:
        path=ROOT/'final-validation'/job['id']/'agent_selected'
        files=sorted(path.glob('*/result.json'))
        if len(files)!=3:pending.append(job['id']);continue
        results=[read(p) for p in files]
        if any(r.get('failure_classification_required') for r in results):pending.append(job['id']);continue
        correct=all(r.get('all_pass',False) for r in results)
        speed=statistics.median(r['speedup'] for r in results) if correct else None
        rows.append({**job,'correct':correct,'measured_candidate_speedup':speed,'deployment_utility_with_baseline_fallback':speed if correct else 1.0})
    contrasts=[]
    for treatment,control in [('raw_metrics','feedback_only'),('grouped_metrics','raw_metrics')]:
        values=[]
        for block in sorted({j['block'] for j in rows}):
            byarm={j['arm']:j for j in rows if j['block']==block}
            if len(byarm)!=3:continue
            d=math.log(byarm[treatment]['deployment_utility_with_baseline_fallback'])-math.log(byarm[control]['deployment_utility_with_baseline_fallback'])
            values.append({'block':block,'log_ratio':d,'ratio':math.exp(d)})
        contrasts.append({'treatment':treatment,'control':control,'paired_blocks':values,'geomean_ratio':math.exp(statistics.mean(v['log_ratio'] for v in values)) if values else None})
    report={'status':'no_results' if not rows else 'descriptive_partial' if pending else 'descriptive_complete','rows':rows,'pending':pending,'contrasts':contrasts,'independent_unit':'session; repeated trials are nested observations','interpretation':'1x fallback is deployment utility, not performance of incorrect code; correctness reported separately. No universal necessity claim.'}
    out=ROOT/'analysis';out.mkdir(exist_ok=True);(out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'status':report['status'],'completed_sessions':len(rows),'pending_sessions':len(pending)}))
if __name__=='__main__':main()
