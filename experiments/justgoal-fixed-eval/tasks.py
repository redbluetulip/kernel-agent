"""Evaluator-owned task loading. Do not distribute references to agent workspaces."""
from pathlib import Path
import json, math
import hashlib
from functools import lru_cache
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
TASKS=('gdn_fwd','dsa_decode_fwd')

@lru_cache(None)
def verify_frozen_data(task):
    meta=json.loads((ROOT/'data/provenance.json').read_text())['tasks'][task]
    for name,digest in meta['files'].items():
        if hashlib.sha256((ROOT/'data'/task/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Frozen benchmark data changed: '+task+'/'+name)

def shape_ids(task):
    path=ROOT/'data'/task/'shapes.json'
    return list(json.loads(path.read_text())) if path.exists() else ['t2_topk2048' if task=='dsa_decode_fwd' else 't30_n1']

def workloads(task,shape=None):
    folder=ROOT/'data'/task
    if shape is not None and (folder/'shapes.json').exists():
        return json.loads((folder/'shapes.json').read_text())[shape]
    if shape is not None and shape not in shape_ids(task):raise ValueError('Unknown shape: '+shape)
    return json.loads((folder/'workloads.json').read_text())

def inputs(task,seed=0,shape=None):
    verify_frozen_data(task)
    folder=ROOT/'data'/task
    definition=json.loads((folder/'definition.json').read_text())
    rows=workloads(task,shape)
    row=rows[seed%len(rows)]
    axes={k:v['value'] for k,v in definition['axes'].items() if v['type']=='const'}
    axes.update(row['axes'])
    gen=torch.Generator(device='cuda').manual_seed(20261103+seed)
    tensors={};out={}
    for name,spec in definition['inputs'].items():
        value=row['inputs'][name]
        if value['type']=='scalar':out[name]=value['value']
        elif value['type']=='safetensors':
            file=value['local_file']
            if file not in tensors:tensors[file]=load_file(str(folder/file),device='cuda')
            out[name]=tensors[file][value['tensor_key']]
        else:
            shape=[axes[x] if isinstance(x,str) else x for x in spec['shape']]
            out[name]=torch.randn(shape,device='cuda',dtype=getattr(torch,spec['dtype']),generator=gen)
    # Beyond the three captured GDN inputs: deterministic perturbations for held-out checking.
    if task=='gdn_fwd' and seed>=len(rows):
        for key in ('q','v','state','a','b'):
            noise=torch.randn(out[key].shape,device='cuda',dtype=torch.float32,generator=gen)*0.01
            out[key]=(out[key].float()+noise).to(out[key].dtype)
    return out

def official(task):
    definition=json.loads((ROOT/'data'/task/'definition.json').read_text())
    ns={};exec(compile(definition['reference'],f'<official-{task}>','exec'),ns)
    return ns['run']

@torch.no_grad()
def independent(task,x):
    """Alternate algebra with fp64 accumulation; used to validate the evaluator itself."""
    if task=='gdn_fwd':
        q=x['q'].double().repeat_interleave(2,1);k=x['k'].double().repeat_interleave(2,1)
        v=x['v'].double()
        decay=torch.exp(-x['A_log'].double().exp()*F.softplus(x['a'].double()+x['dt_bias'].double()))
        beta=x['b'].double().sigmoid();ys=[];states=[]
        offsets=x['cu_seqlens'].cpu().tolist()
        for seq,(start,end) in enumerate(zip(offsets,offsets[1:])):
            s=x['state'][seq].double().clone()
            for t in range(start,end):
                s=s*decay[t,:,None,None]
                delta=beta[t,:,None]*(v[t]-torch.einsum('hvk,hk->hv',s,k[t]))
                s=s+delta[:,:,None]*k[t,:,None,:]
                ys.append(torch.einsum('hvk,hk->hv',s,q[t])*x['scale'])
            states.append(s)
        return torch.stack(ys).to(torch.bfloat16),torch.stack(states).float()
    index=x['sparse_indices'].long();valid=index!=-1;idx=index.clamp(min=0)
    kc=x['ckv_cache'].reshape(-1,512)[idx].double()
    kp=x['kpe_cache'].reshape(-1,64)[idx].double()
    q=torch.cat([x['q_nope'],x['q_pe']],dim=-1).double()
    keys=torch.cat([kc,kp],dim=-1)
    logits=torch.einsum('thd,tkd->thk',q,keys)*x['sm_scale']
    logits=logits.masked_fill(~valid[:,None,:],-float('inf'))
    probs=logits.softmax(-1)
    return (torch.einsum('thk,tkd->thd',probs,kc).bfloat16(),(logits.logsumexp(-1)/math.log(2)).float())

def check(actual,expected):
    if not isinstance(actual,(tuple,list)) or len(actual)!=len(expected):
        return {'all_pass':False,'reason':'Expected two output tensors'}
    details=[]
    for got,want in zip(actual,expected):
        if not isinstance(got,torch.Tensor) or got.shape!=want.shape or got.dtype!=want.dtype or got.device!=want.device:
            return {'all_pass':False,'reason':'output shape/dtype/device mismatch'}
        err=(got.float()-want.float()).abs()
        # Local criterion, explicitly not claimed to be the paper's exact evaluator.
        atol,rtol=(0.01,0.02) if want.dtype==torch.bfloat16 else (0.0002,0.002)
        ok=bool(torch.isfinite(got).all() and (err<=atol+rtol*want.float().abs()).all())
        details.append({'pass':ok,'max_abs_error':err.max().item(),'atol':atol,'rtol':rtol})
    return {'all_pass':all(d['pass'] for d in details),'outputs':details}

def clone(x):return {k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in x.items()}

def public_spec(task,shapes=None):
    d=json.loads((ROOT/'data'/task/'definition.json').read_text())
    d.pop('reference',None)
    d['fixed_axes']=json.loads((ROOT/'data'/task/'workloads.json').read_text())[0]['axes']
    if shapes:
        d['shape_set']={s:workloads(task,s)[0]['axes'] for s in shapes}
        if len(shapes)>1:d.pop('fixed_axes',None)
        else:d['fixed_axes']=workloads(task,shapes[0])[0]['axes']
    if task=='gdn_fwd':
        d['semantics']='For each token and value head h, use query/key head floor(h/2). S is [V,K]. g=exp(-exp(A_log)*softplus(a+dt_bias)); beta=sigmoid(b); S=g*S; delta=beta*(v-S@k); S=S+outer(delta,k); output=scale*(S@q). Return all token outputs and final state. No q/k normalization inside this operator.'
    else:
        d['semantics']='Flatten each paged cache over pages and page_size. sparse_indices holds global token indices; -1 entries are masked. logits=(q_nope@ckv.T + q_pe@kpe.T)*sm_scale. Return softmax(logits)@ckv in BF16 and logsumexp(logits)/ln(2) in FP32.'
        d['fixed_workload_index_layout']='For this captured workload, valid sparse indices form a prefix followed by -1 padding in each row. Arbitrary holes are outside this fixed-workload experiment.'
    return d
