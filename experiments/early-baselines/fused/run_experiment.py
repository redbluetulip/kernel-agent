"""Local production/full vs simple-loop pilot, with audited matched model usage."""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")

from pathlib import Path
import collections, datetime, fcntl, hashlib, json, math, os, shutil, statistics
import subprocess, sys, tarfile, time, traceback, urllib.request, urllib.error

B=Path('/path/to/runtime')
NAME='local-full-fused-luna-medium-20261022'
ROOT=B/'experiments'/NAME
DELIVERY=Path('/path/to/project/experiments')/NAME
PY=str(B/'venv/bin/python'); CODEX=str(B/'bin/codex'); AKA=str(B/'venv/bin/aka')
REPO=B/'atrex-kernel-agent'; OP='fused_add_rms_norm'; MODEL='gpt-6-luna'
URL='http://127.0.0.1:18081'
WSNAME=f'kernel_opt_{OP}_triton_rtx4060laptop_production'
PRIVATE=B/'private-auth'/NAME
CONFIG={'name':NAME,'operator':OP,'model':MODEL,'reasoning_effort':'medium','hardware':'RTX4060Laptop sm_89 8GB WSL2','framework':'Triton','full_episodes_max':10,'atrex_max_version':11,'atrex_token_budget':0,'episode_wall_timeout_seconds':None,'simple_turn_wall_timeout_seconds':None,'mode':'production','fast_episodes':0,'framework_baseline':'auto','optional_reviewers':False,'production_policy_review':True,'convert_after':0,'max_stall':0,'verify_repeats':2,'review_trace_mode':'all','simple_budget':'sum over every Atrex native session of uncached input + output, including V1 and policy reviews; check only after whole Simple turn and evaluation','simple_feedback':'official correctness + per-shape timing, no NCU/wiki/reviewer during search, matching prior simple-loop definition','starting_point':'same newly measured official PyTorch V0; no use of prior smoke optimized kernel','scheduling':'Atrex then Simple, one GPU worker; order and thermal confounding remain','repeats':1,'final_common_validation':'five extra correctness seeds; two paired V0,A,B,B,A,V0 schedules','scope':'whole-system exploratory comparison, not an isolated causal estimate of NCU or orchestration','gpu_command_timeouts':'retain official bounded per-command execution; these are not episode limits'}
CONFIG.update(public_information='Same generalized agent_problem.json and reference.py in both arms; detailed shapes/input/metadata kept in controller evaluator only',shared_preparation='Original production V0 preparation and its rejected PyTorch packaging review are retained separately; no optimization candidates were produced in that setup attempt',trace_capture='Transparent CLI wrapper archives temporary native rollouts before upstream cleanup; no prompt or algorithm change')
NOTES=('Local NVIDIA GeForce RTX 4060 Laptop GPU, 8GB, sm_89, WSL2. '
       'Use self-authored Triton for all main GPU computation. CUDA C++/Gluon/framework escalation is disabled for this controlled cohort. '
       'NCU is verified operational. Use the official sandbox boundary for all GPU execution. '
       'Do not read other experimental arms, prior runs, deployment-smoke kernels, or external optimized implementations. '
       'Do not install dependencies or change services/driver/permissions. Preserve reference, shapes, metadata and evaluator. '
       'Use all 19 original shapes. Metadata reference scores are not speedups against this laptop; record per-shape latency. '
       'There is no per-episode token or wall-clock cap. Complete a coherent full engineering direction and publish the official handoff. '
       'Hardware peak specifications must be measured or sourced for this exact GPU; do not borrow A800 peaks.')

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def event(stage,**data):
    item={'time':now(),'stage':stage,**data}
    write(ROOT/'status.json',item)
    with (ROOT/'events.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
    print(json.dumps(item),flush=True)
def env_for(arm):
    env=os.environ.copy();env['CODEX_HOME']=str(PRIVATE/arm)
    env['PATH']=str(ROOT/'capture-bin')+':'+env.get('PATH','')
    env['PILOT_TRACE_DIRECTORY']=str(ROOT/'traces'/arm)
    env['ATREX_CODEX_SESSION_SETTINGS']=json.dumps({'model':MODEL,'model_reasoning_effort':'medium'})
    env['ATREX_REVIEW_TRACE_MODE']='all'
    env['ATREX_SANDBOX_GPU']='local';env['ATREX_SANDBOX_URL']=URL
    env.pop('ATREX_SANDBOX_SSH',None);env.pop('ATREX_SANDBOX_PROFILE',None)
    env['ATREX_SANDBOX_TIMEOUT']='600'
    return env
def wait_network():
    raise RuntimeError("Historical live transport omitted from the public archive")
def run(cmd,cwd,log,arm,stdin=None,network=False):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    if network:wait_network()
    write(log.with_suffix('.command.json'),{'argv':cmd,'cwd':str(cwd),'started_at':now(),'timeout':None,'arm':arm})
    start=time.monotonic()
    with log.open('w') as out,log.with_suffix('.stderr').open('w') as err:
        p=subprocess.Popen(cmd,cwd=cwd,env=env_for(arm),stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,stdout=out,stderr=err,text=True)
        write(ROOT/'active-process.json',{'pid':p.pid,'arm':arm,'log':str(log),'started_at':now()})
        p.communicate(stdin)
    record={'exit_code':p.returncode,'elapsed_seconds':time.monotonic()-start,'finished_at':now()}
    write(log.with_suffix('.process.json'),record)
    return record
def command(parent,max_version,baseline='auto'):
    return [AKA,'optimize','--repo-root',str(REPO),'--','--op-dir',str(B/'atrex-bench/data'/OP),'--platform','RTX4060Laptop','--framework','Triton','--agent-cli','codex','--sandbox-hardware','local','--sandbox-url',URL,'--workspace',str(parent),'--optimization-mode','production','--framework-baseline',baseline,'--fast-episodes','0','--max-iters',str(max_version),'--token-budget','0','--max-stall','0','--convert-after','0','--review-trace-mode','all','--verify-repeats','2','--no-v1-ask-codex','--no-v1-ask-qoder','--no-fast-episode-ask-codex','--no-fast-episode-ask-qoder','--no-full-episode-ask-codex','--no-full-episode-ask-qoder','--notes',NOTES]
def usage(arm,archive=True):
    records=[]
    sources={p.name:p for p in (ROOT/'traces'/arm).glob('*.jsonl')}
    sources.update({p.name:p for p in (PRIVATE/arm/'sessions').rglob('*.jsonl')})
    for path in sorted(sources.values()):
        total=None;contexts=[];sid=None
        for line in path.open():
            try:r=json.loads(line)
            except ValueError:continue
            v=r.get('payload',{})
            if r.get('type')=='session_meta':sid=v.get('id')
            if r.get('type')=='turn_context':contexts.append({'model':v.get('model'),'effort':v.get('effort')})
            if v.get('type')=='token_count' and v.get('info'):total=v['info'].get('total_token_usage') or total
        if not contexts:continue
        if any(c!={'model':MODEL,'effort':'medium'} for c in contexts):raise RuntimeError('Model/effort mismatch: '+str(contexts))
        if total is None:raise RuntimeError('Missing native token usage: '+str(path))
        if archive:
            dest=ROOT/'traces'/arm/path.name;dest.parent.mkdir(parents=True,exist_ok=True)
            if path.resolve()!=dest.resolve():shutil.copyfile(path,dest)
        uncached=int(total.get('input_tokens',0))-int(total.get('cached_input_tokens',0))
        records.append({'session_id':sid,'trace':path.name,'sha256':sha(path),'contexts':contexts,'usage':total,'budget_tokens':uncached+int(total.get('output_tokens',0))})
    result={'sessions':records,'budget_tokens':sum(r['budget_tokens'] for r in records),'input_tokens':sum(r['usage'].get('input_tokens',0) for r in records),'cached_input_tokens':sum(r['usage'].get('cached_input_tokens',0) for r in records),'output_tokens':sum(r['usage'].get('output_tokens',0) for r in records)}
    write(ROOT/'usage'/f'{arm}.json',result);return result
def parse_result(text):
    rows=[]
    for line in text.splitlines():
        if line.startswith('[test_kernel] RESULT_JSON='):
            rows.append(json.loads(line.split('=',1)[1]))
    return rows[-1] if rows else None
def evaluate(workspace,log,label,extra=None):
    cmd=[PY,'-m','aka.legacy.execution.cli','--workspace',str(workspace),'--kind','run','--hardware','local','--url',URL,'--timeout','600','--no-sync','--','python','test_kernel.py','--version',label,'--no-memory',*(extra or [])]
    process=run(cmd,workspace,log,'simple_loop')
    result=parse_result(Path(log).read_text())
    record={**process,'result':result,'kernel_sha256':sha(workspace/'kernel.py')}
    write(Path(log).with_suffix('.result.json'),record)
    return record
def init_git(workspace):
    for args in [['init','-q'],['config','user.email','local-pilot@localhost'],['config','user.name','Local Pilot'],['add','.'],['commit','-qm','Common official V0 and evaluator']]:subprocess.run(['git',*args],cwd=workspace,check=True)
def copy_source(source,target):
    target.mkdir(parents=True,exist_ok=True)
    for name in ['kernel.py','solution.json']:
        if (source/name).is_file():shutil.copyfile(source/name,target/name)
        elif (target/name).exists():(target/name).unlink()
def simple(template,budget,eval_workspace):
    out=ROOT/'runs/simple_loop';ws=out/'workspace'
    if ws.exists():raise RuntimeError('Simple workspace already exists; inspect before resuming a partial model turn')
    ws.mkdir(parents=True)
    protected_names=['reference.py','agent_problem.json']
    for name in ['kernel.py',*protected_names]:
        if (template/name).is_file():shutil.copyfile(template/name,ws/name)
    baseline=json.loads((template/'memory/v0.json').read_text());write(ws/'baseline.json',baseline)
    init_git(ws)
    protected={n:sha(ws/n) for n in [*protected_names,'baseline.json'] if (ws/n).exists()}
    best_score=baseline['performance']['performance_score'];best=None;trials=[];sid=None;spent=0
    prompt=f'''Optimize {OP} for NVIDIA RTX 4060 Laptop, 8GB, sm_89, using self-authored Triton.
You are the coding component of a simple generate-test-modify loop. Each turn produces one candidate.
Read reference.py, agent_problem.json and baseline.json for the public contract and baseline feedback.
Exact test inputs and shape specifications are evaluator-private, as in the Atrex production arm.
Edit only kernel.py and optionally solution.json. Preserve constructor, forward arguments, return structure,
dtypes, mutation semantics and correctness for arbitrary inputs of all 19 supported shapes.
The objective is the official evaluator performance_score: arithmetic mean of metadata reference latency
divided by candidate latency over all shapes, subject to correctness. Those reference scores are not laptop
speedups; baseline.json provides this laptop's measured V0 latency.
Use Triton for all main GPU computation. torch is allowed only for allocation, metadata and nn.Module plumbing.
No reference fallback, output caches, benchmark detection, precomputed shape answers, or third-party operator calls.
Do not change evaluator/reference/metadata or access other runs, experiment arms or previous optimized solutions.
Do not use skills, reviewers, subagents, GPU Wiki, internet research, dependency installation, profiling or extra benchmarks.
Do not run GPU code, import torch/triton, or invoke the evaluator. The controller runs the official full-shape
evaluator once after your turn and returns correctness plus per-shape timing. Static syntax checks are allowed.
Report your implementation change and finish the turn. No planning documents or Git operations are required.
The controller restores the best passing source if a trial regresses or fails.
There is no per-turn token or wall-clock limit. The whole-loop budget is {budget} uncached input plus output
tokens, matched to the preceding Atrex run; the controller checks it only after a complete turn and evaluation.
This is candidate 1. Implement one candidate now.'''
    while spent<budget:
        n=len(trials)+1;trial=out/'trials'/f't{n:03}';trial.mkdir(parents=True)
        event('simple_generate',trial=n,spent_budget_tokens=spent,target_budget_tokens=budget)
        (trial/'prompt.txt').write_text(prompt)
        if sid:cmd=[CODEX,'exec','resume','--json','--dangerously-bypass-approvals-and-sandbox','-m',MODEL,'-c','model_reasoning_effort="medium"',sid,'-']
        else:cmd=[CODEX,'exec','--json','--color','never','--dangerously-bypass-approvals-and-sandbox','-m',MODEL,'-c','model_reasoning_effort="medium"','-C',str(ws),'-']
        process=run(cmd,ws,trial/'codex.jsonl','simple_loop',stdin=prompt,network=True)
        for line in (trial/'codex.jsonl').read_text().splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('type')=='thread.started':sid=r['thread_id']
        tokens=usage('simple_loop');spent=tokens['budget_tokens']
        if process['exit_code']:raise RuntimeError('Simple generation failed; raw partial turn retained at '+str(trial))
        changed=[n for n,h in protected.items() if not (ws/n).is_file() or sha(ws/n)!=h]
        if changed:raise RuntimeError('Protected file modification: '+repr(changed))
        copy_source(ws,trial)
        event('simple_evaluate',trial=n,spent_budget_tokens=spent,target_budget_tokens=budget)
        copy_source(ws,eval_workspace)
        assessment=evaluate(eval_workspace,trial/'eval.log',f'v{n}')
        r=assessment['result']
        if r is None:raise RuntimeError('Evaluator returned no structured result; preserve candidate '+str(trial))
        keep=bool(assessment['exit_code']==0 and r.get('all_pass') and r.get('performance_score',0)>best_score)
        if keep:best=trial;best_score=r['performance_score']
        item={'trial':n,'generation':process,'evaluation':assessment,'keep_as_best':keep,'cumulative_budget_tokens':spent}
        trials.append(item);write(out/'progress.json',trials)
        copy_source(best or template,ws)
        prompt=f'Candidate {n} official full-shape result:\n'+json.dumps(r,indent=2)+f'\nKept: {keep}. Best score: {best_score}. kernel.py now contains the best passing source. Cumulative uncached input plus output: {spent}; target: {budget}. Implement candidate {n+1}; all initial constraints remain. Finish after the edit; the controller will test it.'
    copy_source(best or template,out/'best')
    result={'status':'completed','trial_count':len(trials),'budget_target':budget,'budget_spent':spent,'whole_turn_overshoot':spent-budget,'best_candidate_dir':str(best) if best else None,'best_score':best_score,'trials':trials,'trace_usage':tokens}
    write(out/'result.json',result);return ws

def final_validation(template,full,simple_ws):
    event('final_common_validation')
    audit=ROOT/'final-validation';audit.mkdir(exist_ok=True)
    selected={'v0':template,'atrex_full':full,'simple_loop':simple_ws}
    correctness={}
    for name,ws in selected.items():
        if name=='v0':continue
        correctness[name]=evaluate(ws,audit/f'{name}-six-seeds.log','v_audit',['--multi-seed','5','--correctness-only'])
    write(audit/'correctness.json',correctness)
    schedule=['v0','atrex_full','simple_loop','simple_loop','atrex_full','v0']*2
    measurements=[]
    for i,name in enumerate(schedule):
        event('final_paired_timing',index=i+1,total=len(schedule),method=name)
        assessment=evaluate(selected[name],audit/f'{i+1:02}-{name}.log','v_timing')
        measurements.append({'index':i+1,'method':name,'assessment':assessment})
        write(audit/'measurements.json',measurements)
    medians={}
    for name in selected:
        good=[m['assessment']['result'] for m in measurements if m['method']==name and m['assessment']['exit_code']==0 and m['assessment']['result'] and m['assessment']['result'].get('all_pass')]
        if len(good)!=4:raise RuntimeError('Final paired timing failed for '+name)
        medians[name]={sid:statistics.median(r['latency_us_by_shape'][sid] for r in good) for sid in good[0]['latency_us_by_shape']}
    summary={}
    for name in ['atrex_full','simple_loop']:
        ratios={s:medians['v0'][s]/medians[name][s] for s in medians['v0']}
        seed_result=correctness[name].get('result') or {}
        summary[name]={'all_extra_seeds_pass':correctness[name]['exit_code']==0 and seed_result.get('all_pass') is True,'speedup_vs_same_local_v0_arithmetic_mean':statistics.mean(ratios.values()),'speedup_vs_same_local_v0_geometric_mean':statistics.geometric_mean(ratios.values()),'latency_us_by_shape_median':medians[name],'speedup_by_shape':ratios,'usage':usage(name)}
    write(ROOT/'comparison.json',summary)
    lines=['# Local full Atrex vs Simple Loop','',f'Operator: {OP}; model: {MODEL} / medium; RTX 4060 Laptop; all 19 official shapes.','', '| Method | Extra seeds pass | Geomean speedup vs local V0 | Arithmetic speedup | Uncached input + output |','|---|---|---:|---:|---:|']
    for name,v in summary.items():lines.append(f'| {name} | {v["all_extra_seeds_pass"]} | {v["speedup_vs_same_local_v0_geometric_mean"]:.4f} | {v["speedup_vs_same_local_v0_arithmetic_mean"]:.4f} | {v["usage"]["budget_tokens"]} |')
    lines+=['','This is one sequential replicate. Final timing uses two V0,A,B,B,A,V0 schedules; no claim of statistical superiority.','Atrex uses production policy review, framework bring-up, NCU, Wiki and full verification; Simple uses only generate-test-modify feedback. This compares whole systems.','Model budget includes all Atrex native sessions (V1, primary agent and reviews); Simple may exceed the target by its final whole turn.','Simple final output has common runtime correctness checks, but has not yet received the same independent source-policy audit; do not equate evaluator PASS with framework-policy compliance.','Canonical Atrex incumbent and Simple best passing candidate are compared; every failed candidate remains in raw artifacts.']
    (ROOT/'comparison.md').write_text('\n'.join(lines)+'\n')

def export():
    DELIVERY.mkdir(parents=True,exist_ok=True)
    linkmap=[];archive=B/f'{NAME}-artifacts.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        def add(p,n):
            if p.name in {'auth.json','credentials.json','.env','id_rsa','id_ed25519'}:return
            if p.is_symlink():
                target=p.resolve();linkmap.append({'path':n,'target':str(target)})
                if target.is_file():tar.add(target,arcname=n,recursive=False)
                return
            if p.is_dir():
                tar.add(p,arcname=n,recursive=False)
                for q in sorted(p.iterdir()):add(q,n+'/'+q.name)
            elif p.is_file():tar.add(p,arcname=n,recursive=False)
        for p in sorted(ROOT.iterdir()):add(p,p.name)
    shutil.copyfile(archive,DELIVERY/'artifacts.tar.gz')
    write(DELIVERY/'archive-manifest.json',{'sha256':sha(archive),'bytes':archive.stat().st_size,'source':str(ROOT),'created_at':now(),'links':linkmap,'shared_resources':'Same pinned local deployment; canonical resource bundle in local-wsl/results/shared-resources.tar.gz'})
    for name in ['experiment.json','status.json','finished.json','failure.json','comparison.json','comparison.md']:
        if (ROOT/name).exists():shutil.copy2(ROOT/name,DELIVERY/name)

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'finished.json').exists():raise RuntimeError('Already completed')
    if (ROOT/'runs').exists():raise RuntimeError('Existing run state: inspect before resuming; no automatic partial-turn replay')
    write(ROOT/'experiment.json',CONFIG)
    try:
        event('preflight')
        for arm in ['atrex_full','simple_loop']:
            home=PRIVATE/arm;home.mkdir(parents=True,exist_ok=True,mode=0o700)
            raise RuntimeError("Historical live transport omitted from the public archive")
            (home/'config.toml').write_text('model = "gpt-6-luna"\nmodel_reasoning_effort = "medium"\n')
        subprocess.run([str(B/'bin/atrex-agent'),'gateway-start'],check=True)
        subprocess.run([str(B/'bin/ncu-check')],check=True,stdout=(ROOT/'ncu-preflight.log').open('w'),stderr=subprocess.STDOUT)
        provenance={'at':now(),'hardware':subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True)}
        for name in ['atrex-kernel-agent','atrex-bench']:provenance[name]=subprocess.check_output(['git','rev-parse','HEAD'],cwd=B/name,text=True).strip()
        write(ROOT/'provenance.json',provenance)
        event('prepare_common_v0')
        parent=ROOT/'templates';template=parent/WSNAME
        if (template/'memory/v0.json').exists():
            result=json.loads((parent/'prepare.process.json').read_text())
        else:result=run(command(parent,0,'never'),REPO,parent/'prepare.log','atrex_full')
        # Production refuses to package pure-PyTorch V0, even though its official
        # full-shape correctness/timing is valid. Preserve that setup receipt;
        # the actual production campaign proceeds to mandatory Triton V1.
        if result['exit_code'] and 'candidate uses PyTorch for the full operator computation' not in (parent/'prepare.log').read_text():raise RuntimeError('Common V0 failed')
        v0=json.loads((template/'memory/v0.json').read_text())
        assert v0['correctness']['status']=='PASS' and v0['performance']['measured_shape_count']==19
        assert (template/'kernel.py').read_bytes()==(B/'atrex-bench/data'/OP/'reference.py').read_bytes()
        write(ROOT/'common-v0.json',{'kernel_sha256':sha(template/'kernel.py'),'baseline':v0,'setup_process':result,'setup_note':'V0 correctness/timing passed; production final packaging rejected PyTorch as expected. Shared public-contract preparation is reported separately from search budget.'})
        if (ROOT/'failure.json').exists():(ROOT/'failure.json').rename(ROOT/'setup-failure-preserved.json')
        private_eval=ROOT/'controller-evaluation';private_eval.mkdir(exist_ok=True)
        for arm in ['v0','atrex_full','simple_loop']:
            target=private_eval/arm;target.mkdir(exist_ok=True)
            for name in ['reference.py','input.py','shapes.json','metadata.json','roofline.json']:
                shutil.copyfile(B/'atrex-bench/data'/OP/name,target/name)
            shutil.copyfile(template/'test_kernel.py',target/'test_kernel.py')
            shutil.copyfile(template/'kernel.py',target/'kernel.py')
        out=ROOT/'runs/atrex_full';out.mkdir(parents=True)
        workspace=out/WSNAME
        subprocess.run(['git','clone','-q','--no-hardlinks',str(template),str(workspace)],check=True)
        subprocess.run(['git','config','user.name','Local Pilot'],cwd=workspace,check=True)
        subprocess.run(['git','config','user.email','local-pilot@localhost'],cwd=workspace,check=True)
        event('atrex_full_running',full_episode_limit=10,token_cap=None,episode_time_cap=None)
        full=run(command(out,11),REPO,out/'atrex.log','atrex_full',network=True)
        full_usage=usage('atrex_full')
        write(out/'result.json',{'process':full,'usage':full_usage})
        if full['exit_code']:raise RuntimeError('Atrex exited abnormally; inspect before spending matched Simple budget')
        if not (workspace/'memory/v1.json').exists():raise RuntimeError('Framework bring-up missing')
        budget=full_usage['budget_tokens']
        if budget<=0:raise RuntimeError('Cannot match empty model usage')
        event('atrex_finished',simple_budget_tokens=budget)
        simple_ws=simple(template,budget,private_eval/'simple_loop')
        copy_source(workspace,private_eval/'atrex_full')
        copy_source(simple_ws,private_eval/'simple_loop')
        final_validation(private_eval/'v0',private_eval/'atrex_full',private_eval/'simple_loop')
        write(ROOT/'finished.json',{'time':now(),'status':'completed','both_arms_finished':True})
        event('completed')
    except BaseException as exc:
        write(ROOT/'failure.json',{'time':now(),'error':repr(exc),'traceback':traceback.format_exc()})
        for arm in ['atrex_full','simple_loop']:
            try:usage(arm)
            except Exception:pass
        event('failed',error=repr(exc));raise
    finally:export()

if __name__=='__main__':main()
