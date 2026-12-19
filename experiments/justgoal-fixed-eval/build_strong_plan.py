"""Freeze an exploratory single-vs-multi-shape design; does not launch agents."""
from pathlib import Path
import json
from tasks import ROOT,public_spec,shape_ids

BASE='''Optimize the operator in task.json from scratch for NVIDIA RTX 4060 Laptop, sm_89, 8 GiB. Implement candidate/candidate.py with run(**named_inputs) returning both specified tensors. You choose the implementation, optimization workflow, number of trials, and when to finish. Use Triton or custom CUDA for the main computation; PyTorch allocation and host-side launch setup are allowed. Do not delegate the main computation to a library operator.

Use `python client.py evaluate candidate` for correctness and performance. It always tests the entire assigned shape set. The evaluator compares against a frozen qualified performance baseline, separately from its PyTorch correctness oracle. Inputs may vary; do not mutate them. Return the exact required output shapes and dtypes. BF16 atol=0.01, rtol=0.02; FP32 atol=0.0002, rtol=0.002. All shapes and outputs must pass. The score is the equal-weight geometric mean of per-shape baseline/candidate latency ratios. Aim for score >=1.2 with no shape slower than its baseline (minimum ratio >=1.0). Shape-based dispatch in your single implementation is permitted.

Use `python client.py profile candidate --shape SHAPE_ID` if you choose to inspect NCU. This collects basic metrics for up to the first 8 kernel launches after warmup. It is optional. A profile checks only the requested shape; it is not a full-set acceptance result. Normal timing uses CUDA events, cold-cache eviction outside the measured region, and A-B-B-A baseline/candidate windows. These are full-call measurements and may include host launch gaps.

Your shell has no direct GPU access; the external evaluator performs CUDA compilation, execution, and profiling. A false torch.cuda.is_available() in your shell is expected. GPU requests are queued across independent sessions. Submit at most one pending evaluator request from your session and wait for its result. Do not bypass the GPU service. Torch 2.9.1+cu126, Triton 3.5.1 and CUDA 12.6 are available in the evaluator.

Do not read reference/baseline source, previous experiments, other sessions, credentials, or published optimized solutions. Do not fetch existing solutions from the network. Hardware/library API documentation is allowed. Do not modify the evaluator, fabricate results, change assigned shapes, or rely on custom source outside candidate/. Leave the implementation you select in candidate/ and report its latest full evaluation ID and whether the target was met. There is no prescribed plan/review/repair workflow and no automatic continuation after your final answer. The controller independently re-evaluates your selected implementation on additional inputs.
'''

def main():
    dest=ROOT/'plans/strong-multishape-v1';dest.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((ROOT/'baseline-selection.json').read_text())
    jobs=[]
    for repeat in (1,2,3):
        items=[('gdn_fwd','single',['t30_n1']),('gdn_fwd','multi',shape_ids('gdn_fwd')),
               ('gdn_fwd','single',['t5709_n2']),('gdn_fwd','single',['t8192_n20']),
               ('dsa_decode_fwd','single',['t2_topk2048'])]
        # Alternate scope ordering across repetitions to reduce a fixed time-of-day order.
        if repeat==2:items[0],items[1]=items[1],items[0]
        for task,scope,shapes in items:
            suffix='all3' if scope=='multi' else shapes[0]
            ident=f'{task}-{scope}-{suffix}-rep{repeat}'
            budget=len(shapes)*1000000;seconds=len(shapes)*7200
            spec=public_spec(task,shapes)
            spec['performance_baselines']={s:baseline['tasks'][task][s] for s in shapes}
            # Source identifiers remain private: task sees baseline family, not code paths/commits.
            spec['performance_baselines']={s:{'kind':v['kind'],'name':v['name']} for s,v in spec['performance_baselines'].items()}
            prompt=BASE+f'\nAssigned shape IDs: {", ".join(shapes)}. Session ceiling: {seconds/3600:g} active hours excluding GPU queue wait, {budget:,} uncached-input-plus-output tokens (soft cap), and 24 hours absolute wall time. Trials are unlimited. A final answer ends this session, including if the target was not reached.\n'
            (dest/f'{ident}.prompt.txt').write_text(prompt)
            (dest/f'{ident}.task.json').write_text(json.dumps(spec,indent=2))
            jobs.append({'id':ident,'task':task,'scope':scope,'shape_ids':shapes,'repeat':repeat,
                'max_active_seconds':seconds,'max_budget_tokens':budget,'max_wall_seconds':86400,
                'prompt_file':f'{ident}.prompt.txt','task_spec_file':f'{ident}.task.json'})
    plan={'study':'qualified-baselines-single-vs-multi','model':'gpt-6-luna','effort':'medium','max_parallel':2,
        'max_active_seconds':7200,'max_budget_tokens':1000000,'max_wall_seconds':86400,
        'allocation':'GDN each repetition: three independent single-shape sessions vs one shared-context multi-shape session; total budgets matched at 6 active hours/3M tokens per arm',
        'formal_runs_started':False,'jobs':jobs}
    (dest/'plan.json').write_text(json.dumps(plan,indent=2))
    pilot={**plan,'study':plan['study']+'-pilot-rep1','jobs':[j for j in jobs if j['repeat']==1]}
    (dest/'pilot-plan.json').write_text(json.dumps(pilot,indent=2))
    print('prepared',len(jobs),'sessions;',sum(j['max_budget_tokens'] for j in jobs),'budget tokens;',sum(j['max_active_seconds'] for j in jobs)/3600,'active hours maximum')
if __name__=='__main__':main()
