"""Reviewable task-pack evaluator. No agent calls, no model/harness launch."""
import sys,argparse,json,importlib.util,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'frozen'),str(ROOT/'frozen/vendor/fla'),'/path/to/runtime/experiments/local-kernel-information-astra-medium-20261104/deps']
import torch,numpy as np
from workloads import inputs,oracle
from tasks import check
from measure import graph,write
from timing_v2 import warm

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--candidate',required=True);p.add_argument('--seeds',default='23,29');p.add_argument('--output',required=True);args=p.parse_args()
    task=json.loads((ROOT/'task-packs'/args.task/'task.json').read_text())
    lock=open(json.loads((ROOT/'protocol.json').read_text())['gpu_lock'],'a+');fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    spec=importlib.util.spec_from_file_location('e1_submitted_candidate',args.candidate);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    records=[]
    for shape in task['shapes']:
        checks=[]
        for seed in map(int,args.seeds.split(',')):
            x=inputs(shape,seed);expected=oracle(x,shape)
            snapshot={k:v.clone() for k,v in x.items() if isinstance(v,torch.Tensor)}
            got=mod.run(**x);r=check(got,expected);r['seed']=seed
            r['input_unchanged']=all(torch.equal(x[k],v) for k,v in snapshot.items())
            r['all_pass']=r['all_pass'] and r['input_unchanged'];checks.append(r)
        rec=dict(shape=shape['id'],correctness=checks)
        if all(c['all_pass'] for c in checks):
            g,y,calls=graph(mod.run,x);warm(g,.10);samples=[]
            for _ in range(9):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record();g.replay();b.record();b.synchronize();samples.append(a.elapsed_time(b)*1000/calls)
            rec.update(samples_us=samples,median_us=float(np.median(samples)));del g,y
        records.append(rec)
    out=dict(task=args.task,candidate=str(Path(args.candidate).resolve()),all_pass=all(c['all_pass'] for r in records for c in r['correctness']),records=records,
        evaluation_kind='task-pack qualification, not formal agent run')
    dst=Path(args.output);dst.parent.mkdir(parents=True,exist_ok=True);write(dst,out);print(json.dumps(dict(task=args.task,all_pass=out['all_pass'],shapes=len(records))))
    if not out['all_pass']:raise SystemExit(1)

if __name__=='__main__':main()
