"""Evaluator child: correctness oracle and qualified performance baseline are separate."""
import argparse,hashlib,importlib.util,json,math,statistics,sys,time,subprocess
from pathlib import Path
import torch
from tasks import ROOT,inputs,official,independent,check,clone,shape_ids

torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def load_candidate(path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('candidate',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.run

def timing(fn,x,count=15):
    for _ in range(3):fn(**x)
    torch.cuda.synchronize()
    flush=torch.empty(64*1024*1024,dtype=torch.uint8,device='cuda')
    values=[]
    for _ in range(count):
        flush.zero_();torch.cuda.synchronize()
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record();result=fn(**x);end.record();end.synchronize()
        values.append(start.elapsed_time(end)*1000)
    return {'median_us':statistics.median(values),'samples_us':values,'method':'CUDA events; 64 MiB eviction before each sample; host launch gaps included'}

def oracle(task,shape,seed,x):
    fingerprint=hashlib.sha256((ROOT/'tasks.py').read_bytes()+(ROOT/'data/provenance.json').read_bytes()).hexdigest()[:20]
    file=ROOT/'oracle-cache'/fingerprint/f'{task}-{shape}-{seed}.pt'
    if file.exists():return tuple(torch.load(file,map_location='cuda',weights_only=True))
    result=official(task)(**clone(x));torch.cuda.synchronize()
    file.parent.mkdir(parents=True,exist_ok=True);torch.save(tuple(y.cpu() for y in result),file)
    return result

def evaluate_shape(task,shape,fn,seeds,mode):
    from baselines import select
    results=[]
    for seed in seeds:
        x=inputs(task,seed,shape);original=clone(x)
        expected=independent(task,x) if mode=='selfcheck' else oracle(task,shape,seed,x)
        actual=fn(**x);torch.cuda.synchronize();result=check(actual,expected)
        result['seed']=seed
        result['inputs_unchanged']=all(torch.equal(v,original[k]) for k,v in x.items() if isinstance(v,torch.Tensor))
        result['all_pass'] &= result['inputs_unchanged'];results.append(result)
        del x,original,actual,expected
        if not result['all_pass']:break
    out={'shape':shape,'checks':results,'all_pass':all(r['all_pass'] for r in results)}
    if out['all_pass']:
        x=inputs(task,0,shape)
        if mode=='profile':
            for _ in range(3):fn(**x)
            torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
            fn(**x);torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
        elif mode=='selfcheck':out['candidate']=timing(fn,x)
        else:
            ref,entry=select(task,shape);out['baseline']=entry
            a1=timing(ref,x,10);b1=timing(fn,x,10);b2=timing(fn,x,10);a2=timing(ref,x,10)
            def combine(u,v):
                samples=u['samples_us']+v['samples_us']
                return {'median_us':statistics.median(samples),'samples_us':samples,'method':u['method'],'windows':'A-B-B-A'}
            out['reference']=combine(a1,a2);out['candidate']=combine(b1,b2)
            out['speedup']=out['reference']['median_us']/out['candidate']['median_us']
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--candidate',type=Path)
    p.add_argument('--mode',choices=['evaluate','profile','selfcheck'],default='evaluate')
    p.add_argument('--shapes');p.add_argument('--seeds',default='0,1,2');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    shapes=a.shapes.split(',') if a.shapes else [shape_ids(a.task)[0]]
    if len(shapes)!=len(set(shapes)) or not set(shapes)<=set(shape_ids(a.task)):raise ValueError('Invalid shape set')
    if a.mode=='profile' and len(shapes)!=1:raise ValueError('Profile one explicit shape per request')
    fn=load_candidate(a.candidate) if a.candidate else official(a.task)
    def telemetry():
        try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,stderr=subprocess.STDOUT,timeout=5).strip()
        except Exception as exc:return 'unavailable: '+str(exc)
    hardware_before=telemetry();start=time.time();rows={}
    for shape in shapes:
        rows[shape]=evaluate_shape(a.task,shape,fn,list(map(int,a.seeds.split(','))),a.mode)
        torch.cuda.empty_cache()
    out={'task':a.task,'mode':a.mode,'shapes':rows,'all_pass':all(r['all_pass'] for r in rows.values()),'aggregation':'equal-weight geometric mean of per-shape speedups; score absent unless every shape passes'}
    if out['all_pass'] and a.mode=='evaluate':
        out['speedup']=math.exp(sum(math.log(r['speedup']) for r in rows.values())/len(rows))
        out['min_shape_speedup']=min(r['speedup'] for r in rows.values())
        out['goal_reached']=out['speedup']>=1.2 and out['min_shape_speedup']>=1.0
    if len(rows)==1:
        for key in ('checks','reference','candidate','baseline'):
            if key in rows[shapes[0]]:out[key]=rows[shapes[0]][key]
    out['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20;out['elapsed_s']=time.time()-start
    out['gpu_telemetry']={'columns':'name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent','before':hardware_before,'after':telemetry()}
    a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':main()
