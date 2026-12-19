"""Read-only experiment summarization, apart from its own report outputs."""
from pathlib import Path
import argparse, json, math

def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default

def summarize(root):
    rows=[]
    for op in ['rms_norm','layer_norm','fused_add_rms_norm']:
        template=root/'templates'/op/f'kernel_opt_{op}_triton_a800'
        baseline=read(template/'memory/v0.json',{})
        base_perf=baseline.get('performance',{})
        for method in ['simple_loop','atrex_fast']:
            out=root/'runs'/method/op
            result=read(out/'result.json',{})
            row={'operator':op,'method':method,'status':result.get('status','pending'),
                 'baseline_geomean_us':base_perf.get('latency_us_geomean'),
                 'baseline_official_score':base_perf.get('performance_score')}
            perf={};usage={};contexts=[]
            if method=='simple_loop':
                trials=result.get('trials',read(out/'progress.json',[]))
                row['trials_with_evaluation']=sum('evaluation' in t for t in trials)
                row['passing_trials']=sum(bool((t.get('evaluation',{}).get('result') or {}).get('all_pass')) for t in trials)
                row['selected_source']=result.get('best_candidate_dir') or 'original_v0'
                row['elapsed_seconds']=result.get('elapsed_seconds')
                selected=[t for t in trials if t.get('keep_as_best')]
                perf=selected[-1]['evaluation']['result'] if selected else base_perf
                trace=result.get('trace') or (trials[-1].get('trace') if trials else {}) or {}
                usage=trace.get('usage') or {};contexts=trace.get('contexts') or []
            else:
                workspace=out/f'kernel_opt_{op}_triton_a800'
                episodes=result.get('episodes',[])
                row['episode_outcomes']=[{'status':e['attempt'].get('status'),'accepted':e['attempt'].get('accepted'),
                                          'summary':e['attempt'].get('summary')} for e in episodes]
                row['elapsed_seconds']=result.get('process',{}).get('elapsed_seconds')
                memories=sorted(workspace.glob('memory/v[0-9]*.json'),key=lambda p:int(p.stem[1:]))
                memory=read(memories[-1],{}) if memories else baseline
                row['selected_source']=memory.get('version','v0')
                perf=memory.get('performance',{})
                row['selected_correctness']=memory.get('correctness',{}).get('status')
                for e in episodes:
                    trace=e.get('trace') or {}
                    contexts.extend(trace.get('contexts',[]))
                    for k,v in (trace.get('usage') or {}).items():
                        if isinstance(v,(int,float)):usage[k]=usage.get(k,0)+v
            row['selected_official_score']=perf.get('performance_score')
            row['selected_geomean_us']=perf.get('latency_us_geomean')
            b=row['baseline_geomean_us'];v=row['selected_geomean_us']
            row['same_v0_geomean_speedup']=b/v if b and v and v>0 else None
            row['token_usage']=usage
            row['archived_context_count']=len(contexts)
            row['archived_model_effort_verified']=bool(contexts) and all(c=={'model':'gpt-6-luna','effort':'medium'} for c in contexts)
            rows.append(row)
    return {'pilot_finished':(root/'finished.json').exists(),'rows':rows,
            'caveats':['One replicate per condition: no statistically reliable ranking.',
                       'Official score uses metadata reference latencies; same-V0 speedup is separate.',
                       'Atrex reports its promoted incumbent, not every transient candidate.',
                       'Two controllers share one FIFO GPU worker; elapsed time includes queue wait.',
                       'Archive verification is incomplete until a run saves its final trace.',
                       'Native trace compliance and evaluation-count audit are still required.']}

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    report=summarize(args.root)
    (args.root/'comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    def f(v):return f'{v:.3f}' if isinstance(v,(int,float)) else '-'
    lines=['# Pilot status','',f"All runs returned: {report['pilot_finished']}",'',
           '| Operator | Method | Status | Selected source | Official score | Same-V0 geomean speedup |',
           '|---|---|---|---|---:|---:|']
    for r in report['rows']:
        source=r.get('selected_source','-')
        if source.startswith('/'):source=Path(source).name
        lines.append(f"| {r['operator']} | {r['method']} | {r['status']} | {source} | {f(r['selected_official_score'])} | {f(r['same_v0_geomean_speedup'])} |")
    lines.extend(['','Caveats:','']+['- '+c for c in report['caveats']])
    (args.root/'comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
