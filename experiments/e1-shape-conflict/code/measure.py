import os,sys,json,time,random,hashlib,traceback,fcntl,subprocess,argparse,datetime,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'frozen'),str(ROOT/'frozen/vendor/fla'),'/path/to/runtime/experiments/local-kernel-information-astra-medium-20261104/deps']
import torch,numpy as np
from workloads import shapes,inputs,oracle
from candidates import pool,make
from tasks import check

def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def log(obj):
    with (ROOT/'records/events.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')
def telemetry():
    return subprocess.getoutput('nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used --format=csv,noheader,nounits')
def state(status,**kw):
    write(ROOT/'status.json',dict(status=status,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),**kw))

from timing_v2 import graph,warm

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','pilot','discovery','validation'],default='discovery');args=ap.parse_args()
    phase=args.phase
    protocol=json.loads((ROOT/'protocol.json').read_text())
    lock=open(protocol['gpu_lock'],'a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    write(ROOT/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),gpu=subprocess.getoutput('nvidia-smi'),python=sys.version))
    configs=pool()
    rows=shapes()
    if phase=='smoke':
        rows=[rows[0],rows[-1]];configs=[c for c in configs if c['id'] in ['rec_bv8_w1_fused','rec_bv32_w4_pregate','chunk_fp32']]
    elif phase=='pilot':
        rows=[s for s in rows if s['id'] in ['gdn_n1_l8','gdn_n1_l32','gdn_n2_l32','gdn_n8_l1024']]
        configs=[c for c in configs if c['id'] in ['rec_bv4_w1_fused','rec_bv8_w1_fused','rec_bv16_w1_fused','rec_bv64_w2_fused']]
    elif phase=='discovery':configs=[c for c in configs if c['partition']=='discovery']
    else:
        selected=json.loads((ROOT/'analysis/proposed-sets.json').read_text())
        ids=set(s for group in selected['sets'] for s in group['shape_ids'])
        rows=[r for r in rows if r['id'] in ids]
    rng=random.Random(1106 if phase=='validation' else 1105)
    rng.shuffle(rows)
    manifest=json.loads((ROOT/'source-manifest.json').read_text())
    for rel,digest in manifest.items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:raise RuntimeError('source changed: '+rel)
    seeds=[17] if phase=='validation' else [0,1]
    official_ns={};exec(json.loads((ROOT/'frozen/definition.json').read_text())['reference'],official_ns)
    for si,shape in enumerate(rows):
        sid=shape['id'];folder=ROOT/'records'/phase/sid;folder.mkdir(parents=True,exist_ok=True)
        if all((folder/(c['id']+'.json')).exists() for c in configs):continue
        state('running',phase=phase,shape=sid,shape_index=si,total_shapes=len(rows),stage='oracle')
        xs=[inputs(shape,seed) for seed in seeds];expects=[oracle(x,shape) for x in xs]
        snapshots=[{k:v.clone() for k,v in x.items() if isinstance(v,torch.Tensor)} for x in xs]
        if phase=='smoke' or (phase=='discovery' and sid in ['gdn_n1_l8','gdn_n1_l1024','gdn_n8_l8','gdn_n8_l1024']):
            result=check(official_ns['run'](**xs[0]),expects[0]);write(ROOT/'qualification'/f'{phase}-{sid}-official.json',result)
            if not result['all_pass']:raise RuntimeError('Official/reference disagreement '+sid)
        order=configs.copy();rng.shuffle(order);pending={};graphs={}
        for c in order:
            cid=c['id'];path=folder/(cid+'.json')
            if path.exists():continue
            state('running',phase=phase,shape=sid,shape_index=si,total_shapes=len(rows),candidate=cid,stage='qualification')
            rec=dict(phase=phase,shape=sid,candidate=cid,config=c,seeds=seeds,correctness=[],rounds=[],status='pending')
            started=time.time()
            try:
                fn=make(c)
                for x,expected,snapshot in zip(xs,expects,snapshots):
                    got=fn(**x);torch.cuda.synchronize();r=check(got,expected)
                    r['input_unchanged']=all(torch.equal(x[k],v) for k,v in snapshot.items())
                    r['all_pass']=r['all_pass'] and r['input_unchanged'];rec['correctness'].append(r)
                    if not r['all_pass']:raise ValueError('correctness or input mutation failure')
                graphs[cid]=graph(fn,xs[0]);rec['status']='qualified';pending[cid]=rec
            except Exception:
                rec['status']='failed';rec['error']=traceback.format_exc();write(path,rec);log(rec)
                print(phase,sid,cid,'FAILED',rec['error'][-350:],flush=True)
            rec['qualification_seconds']=time.time()-started
        for ri in range(1 if phase=='smoke' else 3):
            ids=list(pending);rng.shuffle(ids)
            for order_idx,cid in enumerate(ids):
                state('running',phase=phase,shape=sid,shape_index=si,total_shapes=len(rows),candidate=cid,stage='timing',round=ri)
                g,_,calls=graphs[cid];warmup=warm(g,.10);samples=[]
                for _ in range(9):
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record();g.replay();end.record();end.synchronize()
                    samples.append(start.elapsed_time(end)*1000/calls)
                r=dict(round=ri,order=order_idx,graph_calls=calls,warmup=warmup,samples_us=samples,median_us=float(np.median(samples)),telemetry=telemetry())
                pending[cid]['rounds'].append(r)
                log(dict(event='timing',phase=phase,shape=sid,candidate=cid,**r))
        for cid,rec in pending.items():
            rec['status']='complete';rec['median_us']=float(np.median([r['median_us'] for r in rec['rounds']]))
            write(folder/(cid+'.json'),rec)
        print(phase,si+1,'/',len(rows),sid,'complete',len(pending),'failed',len(configs)-len(pending),flush=True)
        del graphs,pending,xs,expects,snapshots;gc.collect();torch.cuda.empty_cache()
    state('complete',phase=phase,total_shapes=len(rows),total_configs=len(configs))

if __name__=='__main__':
    try:main()
    except BaseException:
        state('failed',error=traceback.format_exc());raise
