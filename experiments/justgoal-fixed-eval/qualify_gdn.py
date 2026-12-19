"""Qualify mature-library baselines, with all GPU work under the common lock."""
from pathlib import Path
import fcntl,json,subprocess,time,traceback
ROOT=Path(__file__).resolve().parent
def main():
    with open(ROOT/'gpu.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import torch
        from tasks import shape_ids,inputs,official,clone,check
        from baselines_gdn import BASELINES
        from evaluate import timing
        dest=ROOT/'baseline-qualification';dest.mkdir(exist_ok=True)
        file=dest/'gdn.json'
        report=json.loads(file.read_text()) if file.exists() else {'task':'gdn_fwd','library':'FLA','commit':subprocess.check_output(['git','-C',str(ROOT/'vendor/fla'),'rev-parse','HEAD'],text=True).strip(),'shapes':{}}
        for shape in shape_ids('gdn_fwd'):
            row=report['shapes'].setdefault(shape,{'candidates':{}})
            x=inputs('gdn_fwd',0,shape);expected=official('gdn_fwd')(**clone(x))
            for name,fn in BASELINES.items():
                if name in row['candidates']:continue
                start=time.time()
                try:
                    actual=fn(**clone(x));torch.cuda.synchronize();res=check(actual,expected)
                    checks=[res]
                    for seed in (1,101):
                        other=inputs('gdn_fwd',seed,shape);want=official('gdn_fwd')(**clone(other))
                        got=fn(**other);torch.cuda.synchronize();checks.append(check(got,want))
                        del other,want,got
                    passed=all(r['all_pass'] for r in checks)
                    row['candidates'][name]={'all_pass':passed,'checks':checks,'qualification_seconds':time.time()-start}
                    if passed:
                        row['candidates'][name]['timing']=timing(fn,x,count=25)
                        row['candidates'][name]['confirmation_timing']=timing(fn,x,count=25)
                    del actual
                except Exception:
                    row['candidates'][name]={'all_pass':False,'error':traceback.format_exc()}
                print(shape,name,json.dumps(row['candidates'][name]),flush=True)
                (dest/'gdn.json').write_text(json.dumps(report,indent=2))
            qualified={n:r for n,r in row['candidates'].items() if r.get('all_pass')}
            if qualified:row['selected']=min(qualified,key=lambda n:qualified[n]['confirmation_timing']['median_us'])
            else:row['selected']=None
            row['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
            del x,expected;torch.cuda.empty_cache()
            (dest/'gdn.json').write_text(json.dumps(report,indent=2))
        print('QUALIFICATION_COMPLETE',flush=True)
if __name__=='__main__':main()
