"""Historical E1 statistics for NumPy arrays. No GPU input generator required."""
import numpy as np
import math, itertools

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
