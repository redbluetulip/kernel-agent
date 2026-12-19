"""Validate selected library/public references on extra seeds before freezing the plan."""
from pathlib import Path
import fcntl,hashlib,json
ROOT=Path(__file__).resolve().parent
def main():
    with (ROOT/'gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import torch
        from tasks import inputs,official,independent,clone,check
        from baselines_gdn import BASELINES
        report=json.loads((ROOT/'baseline-qualification/gdn.json').read_text())
        selection={'description':'Fastest locally measured passing candidate in the declared candidate pool, not a global SOTA claim','tasks':{'gdn_fwd':{},'dsa_decode_fwd':{}}}
        for shape,row in report['shapes'].items():
            for name,candidate in row['candidates'].items():
                if not candidate['all_pass']:continue
                extra=[]
                for seed in (2,102,103):
                    x=inputs('gdn_fwd',seed,shape);original=clone(x);want=official('gdn_fwd')(**clone(x));got=BASELINES[name](**x)
                    result=check(got,want);result['seed']=seed
                    result['inputs_unchanged']=all(torch.equal(v,original[k]) for k,v in x.items() if isinstance(v,torch.Tensor))
                    result['all_pass'] &= result['inputs_unchanged'];extra.append(result)
                    del x,original,want,got
                candidate['extra_checks']=extra;candidate['all_pass'] &= all(v['all_pass'] for v in extra)
            valid={n:v for n,v in row['candidates'].items() if v['all_pass']}
            assert valid,shape
            name=min(valid,key=lambda n:valid[n]['confirmation_timing']['median_us']);row['selected']=name
            x=inputs('gdn_fwd',0,shape);cross=check(official('gdn_fwd')(**clone(x)),independent('gdn_fwd',x));assert cross['all_pass'],cross
            row['independent_fp64_crosscheck']=cross
            selection['tasks']['gdn_fwd'][shape]={'name':name,'kind':'mature_library','library':'FLA','commit':report['commit'],'qualification_median_us':valid[name]['confirmation_timing']['median_us']}
            del x;torch.cuda.empty_cache()
        selection['tasks']['dsa_decode_fwd']['t2_topk2048']={'name':'public_dsa_final','kind':'public_agent_generated_kernel','repository':'Dogacel/auto-gpu-kernel','commit':'db02153a64f0edf9d428f91a241d5cca2ddef9dd','qualification':'verification/dsa_baselines','scope':'T=2; original captured valid-prefix index layout'}
        selection['wrapper_sha256']={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('baselines.py','baselines_gdn.py','baselines_dsa.py')}
        (ROOT/'baseline-qualification/gdn.json').write_text(json.dumps(report,indent=2))
        (ROOT/'baseline-selection.json').write_text(json.dumps(selection,indent=2));print(json.dumps(selection,indent=2))
if __name__=='__main__':main()
