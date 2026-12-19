"""Exploratory, outcome-blind task construction and independent validation."""
import sys,json,itertools,math,random,hashlib,datetime
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis'

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False))

def matrix(phase,configs,rows):
    result=np.full((len(configs),len(rows),3),np.nan);excluded=[]
    for m,c in enumerate(configs):
        for i,s in enumerate(rows):
            p=ROOT/'records'/phase/s['id']/(c['id']+'.json')
            if p.exists():
                r=json.loads(p.read_text())
                if r['status']=='complete':
                    result[m,i]=[x['median_us'] for x in r['rounds']]
                else:excluded.append(dict(candidate=c['id'],shape=s['id'],reason=r.get('error',r['status'])))
            else:excluded.append(dict(candidate=c['id'],shape=s['id'],reason='missing'))
    good=np.isfinite(result).all(axis=(1,2))
    return result[good],[c for c,g in zip(configs,good) if g],excluded

def ranks(x):
    result=np.empty_like(x)
    for j in range(x.shape[1]):
        _,inv,counts=np.unique(x[:,j],return_inverse=True,return_counts=True)
        ends=np.cumsum(counts)
        result[:,j]=(ends-(counts+1)/2)[inv]
    return result

def distance(t,tie_log=None):
    x=np.log(t)
    if tie_log:x=np.round(x/tie_log)
    r=ranks(x);r-=r.mean(axis=0)
    norm=np.sqrt((r*r).sum(axis=0));z=np.divide(r,norm,out=np.zeros_like(r),where=norm>0)
    d=(1-z.T@z)/2
    # Constant ranks carry no preference evidence; these pairs are unknown, not conflict .5.
    d[norm==0,:]=np.nan;d[:,norm==0]=np.nan
    return d

def D(d,indices):
    n=len(indices);sub=d[np.ix_(indices,indices)]
    return float(np.nanmean(sub[np.triu_indices(n,1)]))

def portfolios(t):
    r=np.log(t/t.min(axis=0));m=len(r)
    # Dominated candidates cannot improve exact portfolio minima.
    keep=[i for i in range(m) if not any(np.all(r[j]<=r[i]) and (np.any(r[j]<r[i]) or j<i) for j in range(m) if j!=i)]
    z=r[keep];out={}
    for k in (1,2,4):
        kk=min(k,len(keep));cs=np.array(list(itertools.combinations(range(len(keep)),kk)))
        losses=z[cs].min(axis=1).mean(axis=1);best=int(losses.argmin())
        out[str(k)]=dict(log_regret=float(losses[best]),geometric_slowdown=float(np.exp(losses[best])),
                       candidate_indices=[keep[int(a)] for a in cs[best]])
    return out

def metrics(t,ids,configs):
    z=t[:,ids];p=portfolios(z)
    for row in p.values():row['candidate_ids']=[configs[i]['id'] for i in row.pop('candidate_indices')]
    return dict(D=D(distance(t),ids),D_2percent_ties=D(distance(t,.02),ids),portfolio=p)

def select():
    from workloads import shapes
    from candidates import pool
    rows=shapes();configs=[c for c in pool() if c['partition']=='discovery']
    samples,configs,excluded=matrix('discovery',configs,rows)
    if len(configs)<8:raise RuntimeError('Too few common passing candidates')
    t=np.median(samples,axis=2);d=distance(t);r=np.log(t/t.min(axis=0))
    baseid=[c['id'] for c in configs].index('rec_bv8_w1_fused')
    feature=np.array([[math.log(s['total_seq_len']),math.log(s['num_seqs']),math.log(s['seq_len']),math.log(t[baseid,i]),r[baseid,i]] for i,s in enumerate(rows)])
    write('matrix.json',dict(unit='microseconds',shape_ids=[s['id'] for s in rows],candidates=configs,
        round_median_us=samples.tolist(),median_us=t.tolist(),excluded=excluded,
        shape_rank_distance=d.tolist(),baseline='rec_bv8_w1_fused'))
    rules=dict(frozen_before_selection=True,counts=[2,8],seed=110507,random_eight_shape_sets=16000,
        discovery_min_D_gap=.10,discovery_min_C1_gap=math.log(1.05),
        max_mean_log_differences=[math.log(1.5)]*4+[math.log(1.25)],
        max_std_log_differences=[math.log(2)]*4+[math.log(1.5)],
        validation_min_D_gap=.08,validation_min_C1_gap=math.log(1.03),
        selection='disjoint low/high within each count; same operator; bounded feature mean/std differences; maximize D gap + C1 gap among matching candidates',
        fallback='closest exploratory contrast, flagged not matched; never call it a qualified low/high design',
        features=['log total tokens','log num sequences','log sequence length','log baseline latency','log baseline/oracle headroom'])
    # Rules are also persisted by the preparatory host before discovery completes.
    rulepath=OUT/'selection-rules.json'
    if rulepath.exists():rules=json.loads(rulepath.read_text())
    else:write('selection-rules.json',rules)
    limits=np.array(rules['max_mean_log_differences']+rules['max_std_log_differences'])
    rng=random.Random(rules['seed']);sets=[];search=[]
    for count in (2,8):
        subsets=set(itertools.combinations(range(32),2)) if count==2 else set()
        if count==8:
            for _ in range(rules['random_eight_shape_sets']):subsets.add(tuple(sorted(rng.sample(range(32),8))))
            for n in (1,2,4,8):subsets.add(tuple(i for i,s in enumerate(rows) if s['num_seqs']==n))
        subsets=sorted(subsets);ix=np.array(subsets)
        ds=np.array([D(d,list(s)) for s in subsets]);cs=r[:,ix].mean(axis=2).min(axis=0)
        feat=np.concatenate((feature[ix].mean(axis=1),feature[ix].std(axis=1)),axis=1)
        # Full pair search for 2; bounded contrasting tails for 8, no claim of globally optimal selection.
        nside=len(subsets) if count==2 else 2500
        lows=np.argsort(ds)[:nside];highs=np.argsort(ds)[-nside:]
        best=None;fallback=None;eligible=0
        for hi in highs:
            delta=np.abs(feat[lows]-feat[hi])/limits
            disjoint=np.array([not set(subsets[lo]).intersection(subsets[hi]) for lo in lows])
            gaps=ds[hi]-ds[lows];cgaps=cs[hi]-cs[lows]
            contrast=(gaps>=rules['discovery_min_D_gap'])&(cgaps>=rules['discovery_min_C1_gap'])&disjoint
            ok=contrast&(delta<=1).all(axis=1);eligible+=int(ok.sum())
            for j in np.flatnonzero(ok):
                score=gaps[j]+cgaps[j]-.03*delta[j].mean()
                if best is None or score>best[0]:best=(float(score),int(lows[j]),int(hi))
            cand=np.flatnonzero((gaps>0)&(cgaps>0)&disjoint)
            if len(cand):
                vals=delta[cand].max(axis=1)-.2*(gaps[cand]+cgaps[cand]);j=int(cand[vals.argmin()]);score=float(vals.min())
                if fallback is None or score<fallback[0]:fallback=(score,int(lows[j]),int(hi))
        if best is None and fallback is None:raise RuntimeError('No directional contrast for '+str(count))
        picked=best or fallback;_,lo,hi=picked
        search.append(dict(count=count,subsets=len(subsets),eligible_pairs=eligible,matched=best is not None,
            D_gap=float(ds[hi]-ds[lo]),C1_gap=float(cs[hi]-cs[lo]),
            mean_std_feature_differences=np.abs(feat[hi]-feat[lo]).tolist(),normalized_matching_differences=(np.abs(feat[hi]-feat[lo])/limits).tolist()))
        for label,idx in [('low',lo),('high',hi)]:
            selected=list(subsets[idx]);sets.append(dict(id=f'n{count}_{label}',count=count,provisional_conflict=label,
                matched_discovery=best is not None,shape_ids=[rows[i]['id'] for i in selected],
                shapes=[rows[i] for i in selected],features_mean=feat[idx,:5].tolist(),features_std=feat[idx,5:].tolist(),
                discovery=metrics(t,selected,configs)))
    write('proposed-sets.json',dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status='frozen_for_independent_validation',sets=sets,search=search,agent_outcomes_used=False,
        matrix_sha256=hashlib.sha256((OUT/'matrix.json').read_bytes()).hexdigest()))
    print(json.dumps(search,indent=2))

def validate():
    from workloads import shapes
    from candidates import pool
    proposed=json.loads((OUT/'proposed-sets.json').read_text());rules=json.loads((OUT/'selection-rules.json').read_text())
    ids=set(s for group in proposed['sets'] for s in group['shape_ids']);rows=[s for s in shapes() if s['id'] in ids]
    frozen_ids={c['id'] for c in json.loads((OUT/'matrix.json').read_text())['candidates']}
    eligible=[c for c in pool() if c['id'] in frozen_ids or c['partition']!='discovery']
    samples,configs,excluded=matrix('validation',eligible,rows);all_t=np.median(samples,axis=2)
    discovery=[i for i,c in enumerate(configs) if c['partition']=='discovery'];heldout=[i for i,c in enumerate(configs) if c['partition']!='discovery']
    results=[]
    for group in proposed['sets']:
        ix=[i for i,s in enumerate(rows) if s['id'] in group['shape_ids']]
        g=dict(group);g['validation']={}
        for name,ci in [('discovery_pool',discovery),('heldout_configs',heldout),('expanded_pool',list(range(len(configs))))]:
            if len(ci)<2:continue
            g['validation'][name]=metrics(all_t[ci],ix,[configs[i] for i in ci])
            g['validation'][name]['rounds']=[metrics(samples[ci,:,r],ix,[configs[i] for i in ci]) for r in range(3)]
        # Sensitivity to implementation family; weights of many recurrent configs can dominate rank D.
        g['leave_family_out']={}
        for family in sorted(set(c['family'] for c in configs)):
            ci=[i for i in discovery if configs[i]['family']!=family]
            if len(ci)>1:g['leave_family_out'][family]=metrics(all_t[ci],ix,[configs[i] for i in ci])
        results.append(g)
    contrasts=[]
    for count in (2,8):
        lo,hi=[next(g for g in results if g['id']==f'n{count}_{label}') for label in ['low','high']]
        a,b=lo['validation']['discovery_pool'],hi['validation']['discovery_pool']
        dg=b['D']-a['D'];cg=b['portfolio']['1']['log_regret']-a['portfolio']['1']['log_regret']
        stable=all(y['D']>x['D'] and y['portfolio']['1']['log_regret']>x['portfolio']['1']['log_regret'] for x,y in zip(a['rounds'],b['rounds']))
        hdg=hi['validation']['heldout_configs']['D']-lo['validation']['heldout_configs']['D'] if heldout else None
        hcg=hi['validation']['heldout_configs']['portfolio']['1']['log_regret']-lo['validation']['heldout_configs']['portfolio']['1']['log_regret'] if heldout else None
        passed=bool(lo['matched_discovery'] and dg>=rules['validation_min_D_gap'] and cg>=rules['validation_min_C1_gap'] and stable)
        contrasts.append(dict(count=count,discovery_pool_validation_pass=passed,D_gap=dg,C1_gap=cg,all_three_rounds_same_direction=stable,
            heldout_D_gap=hdg,heldout_C1_gap=hcg,heldout_direction_pass=bool(hdg is not None and hdg>0 and hcg>0)))
    # Raw timing dispersion; descriptive, not a confidence interval with only 3 rounds.
    cv=np.std(samples,axis=2)/np.mean(samples,axis=2)
    report=dict(status='qualified_candidate_pool_pilot' if all(c['discovery_pool_validation_pass'] and c['heldout_direction_pass'] for c in contrasts) else 'exploratory_only_not_full_E1_ready',
        sets=results,contrasts=contrasts,excluded=excluded,common_candidates=[c['id'] for c in configs],
        round_cv_median=float(np.median(cv)),round_cv_p95=float(np.quantile(cv,.95)),
        warning='Rank and portfolio conflict are conditional on this pool. Shape dispatch can eliminate remaining regret. No formal Agent outcomes.',
        formal_agent_runs_started=False)
    write('validated-sets.json',report)
    print(json.dumps(dict(status=report['status'],contrasts=contrasts,cv_median=report['round_cv_median'],cv_p95=report['round_cv_p95']),indent=2))

if __name__=='__main__':
    select() if len(sys.argv)<2 or sys.argv[1]=='select' else validate()
