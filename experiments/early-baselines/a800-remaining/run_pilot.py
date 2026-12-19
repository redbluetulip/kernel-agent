"""Run a bounded same-model Atrex vs simple-loop pilot on the remote A800."""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")

from pathlib import Path
import argparse, datetime, hashlib, json, math, os, shutil, signal, subprocess, time, traceback

ROOT=Path('/path/to/remote/atrex-experiments/luna-medium-remaining-20261022-retry1')
BASE=Path('/path/to/remote'); PY=str(BASE/'atrex-env/bin/python')
REPO=BASE/'atrex-kernel-agent'; CODEX='/path/to/bin/codex'
OPS=['attention_forward', 'block_scaled_mm', 'causal_conv1d', 'chunk_delta_rule_output', 'chunk_gated_delta_rule_state', 'fp8_blockscale_fused_moe', 'fp8_dynamic_per_token_quant', 'fused_moe', 'fused_qk_rmsnorm', 'fused_qkv_rope', 'fused_rmsnorm_quant', 'gated_delta_rule_update', 'gated_rms_norm', 'l2_norm', 'mla_decode_attention', 'moe_align_block_size', 'moe_count_and_sort', 'moe_sum_reduce', 'mrope', 'per_token_group_quant_fp8', 'reshape_and_cache', 'silu_and_mul', 'topk_filter', 'unified_attention']
MODEL='gpt-6-luna'; EFFORT='medium'; TRIALS=3
STATE=ROOT
ENV=os.environ.copy()
ENV['PATH']=str(BASE/'atrex-env/bin')+':/path/to/bin:/usr/local/cuda/bin:'+ENV.get('PATH','')
ENV['ATREX_CODEX_SESSION_SETTINGS']=json.dumps({'model':MODEL,'model_reasoning_effort':EFFORT})
ENV['ATREX_REVIEW_TRACE_MODE']='all'
NOTES=('Runtime is NVIDIA A800 80GB PCIe sm_80. NVIDIA performance counters are unavailable '
       '(ERR_NVGPUCTRPERM); do not profile or retry NCU, change driver permissions, install dependencies, '
       'or change shared gateway services. Use only self-contained Triton GPU computation. '
       'Do not access other optimization runs, previous candidate solutions, or other experiment arms. '
       'All GPU execution must use the official sandbox evaluator. Preserve reference, inputs, metadata, '
       'shapes and evaluator files. Do not fabricate evidence. This pilot allows exactly 3 candidate trials.')

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def event(kind,**data):
    value={'time':now(),'event':kind,**data}
    with (STATE/'events.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
    write(STATE/'status.json',value);print(json.dumps(value),flush=True)

def _run_once(cmd,cwd,log,timeout=1800,env=None,stdin=None):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    write(log.with_suffix('.command.json'),{'argv':cmd,'cwd':str(cwd),'started_at':now(),'timeout_seconds':timeout})
    begin=time.monotonic()
    with log.open('w') as out,log.with_suffix('.stderr').open('w') as err:
        proc=subprocess.Popen(cmd,cwd=cwd,env=env or ENV,stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                              stdout=out,stderr=err,text=True,start_new_session=True)
        write(STATE/'active-process.json',{'pid':proc.pid,'command':cmd[:8],'cwd':str(cwd),'log':str(log),'started_at':now()})
        timed_out=False
        try:proc.communicate(input=stdin,timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    result={'exit_code':proc.returncode,'timed_out':timed_out,'elapsed_seconds':time.monotonic()-begin}
    write(log.with_suffix('.process.json'),result)
    return result

def run(cmd,cwd,log,timeout=1800,env=None,stdin=None):
    from network_guard import guarded_run
    return guarded_run(_run_once,event,cmd,cwd,log,timeout,env,stdin)


def atrex_command(op,parent,iters):
    return ['/path/to/bin/atrex-agent',op,'--workspace',str(parent),'--max-iters',str(iters),
            '--fast-episodes','1','--fast-trials',str(TRIALS),'--framework-baseline','never',
            '--token-budget','1500000','--convert-after','0','--handoff-resumes','1',
            '--review-trace-mode','all','--no-v1-ask-codex','--no-v1-ask-qoder',
            '--no-fast-episode-ask-codex','--no-fast-episode-ask-qoder',
            '--no-full-episode-ask-codex','--no-full-episode-ask-qoder','--notes',NOTES]

def evaluation_env(workspace):
    from aka.legacy.agent.native import NativeSession
    from aka.legacy.execution.environment import session_environment
    previous=os.environ.copy();os.environ.update(ENV)
    try:
        s=NativeSession('codex',workspace,'offline-pilot-eval',lambda *a:None,
                        environment_overrides=session_environment(hardware='local',url='http://127.0.0.1:18080'))
    finally:os.environ.clear();os.environ.update(previous)
    assert {k for k in ['ATREX_SANDBOX_SSH','ATREX_SANDBOX_URL','ATREX_SANDBOX_PROFILE'] if s.environment.get(k)}=={'ATREX_SANDBOX_URL'}
    return s.environment

def parse_result(text):
    results=[]
    for line in text.splitlines():
        if line.startswith('[test_kernel] RESULT_JSON='):
            try:results.append(json.loads(line.split('=',1)[1]))
            except ValueError:pass
    return results[-1] if results else None

def evaluate(workspace,out,label):
    cmd=[PY,'-m','aka.legacy.execution.cli','--workspace',str(workspace),'--kind','run','--hardware','local','--no-sync',
         '--','python','test_kernel.py','--version',label,'--no-memory']
    process=run(cmd,workspace,out,timeout=900,env=evaluation_env(workspace))
    result=parse_result(Path(out).read_text())
    summary={**process,'result':result,'kernel_sha256':sha(workspace/'kernel.py')}
    write(Path(out).with_suffix('.result.json'),summary)
    return summary

def prepare(op):
    parent=ROOT/'templates'/op;workspace=parent/f'kernel_opt_{op}_triton_a800'
    if (parent/'ready.json').exists():return workspace
    event('prepare_v0',operator=op)
    outcome=run(atrex_command(op,parent,0),REPO,parent/'setup.log',timeout=900)
    v0=workspace/'memory/v0.json'
    if outcome['exit_code'] or not v0.exists():raise RuntimeError(f'{op} V0 setup failed: {outcome}')
    mem=json.loads(v0.read_text())
    assert mem.get('correctness',{}).get('status')=='PASS', 'V0 correctness failed'
    assert mem.get('performance',{}).get('measured_shape_count')==len(json.loads((workspace/'shapes.json').read_text())), 'V0 shape coverage incomplete'
    assert (workspace/'kernel.py').read_bytes()==(BASE/'atrex-bench/data'/op/'reference.py').read_bytes()
    assert not list((workspace/'.atrex_long_horizon/episodes').glob('*/attempt.json'))
    write(parent/'ready.json',{'kernel_sha256':sha(workspace/'kernel.py'),'baseline':mem,'process':outcome})
    return workspace

def archive_native(session_id,dest):
    if not session_id:return None
    found=list(Path('/path/to/sessions').rglob('*'+session_id+'*.jsonl'))
    if len(found)!=1:raise RuntimeError('Cannot unambiguously locate native rollout '+session_id)
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(found[0],dest)
    contexts=[];usage=None
    for line in dest.read_text().splitlines():
        r=json.loads(line);p=r.get('payload',{})
        if r['type']=='turn_context':contexts.append({'model':p.get('model'),'effort':p.get('effort')})
        if r['type']=='token_usage_record':usage=p.get('thread_token_usage')
    if not contexts or any(c!={'model':MODEL,'effort':EFFORT} for c in contexts):raise RuntimeError('MODEL/EFFORT MISMATCH: '+repr(contexts))
    return {'session_id':session_id,'source':str(found[0]),'archived_path':str(dest),'sha256':sha(dest),'contexts':contexts,'usage':usage}

def simple(op,template):
    out=ROOT/'runs'/'simple_loop'/op;workspace=out/'workspace'
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    if workspace.exists():raise RuntimeError('Refusing to overwrite incomplete simple run '+op)
    workspace.mkdir(parents=True)
    names=['kernel.py','reference.py','input.py','shapes.json','metadata.json','test_kernel.py','roofline.json']
    for name in names:
        if (template/name).is_file():shutil.copyfile(template/name,workspace/name)
    baseline=json.loads((template/'memory/v0.json').read_text())
    write(workspace/'baseline.json',baseline)
    subprocess.run(['git','init','-q'],cwd=workspace,check=True)
    subprocess.run(['git','config','user.email','pilot@local'],cwd=workspace,check=True)
    subprocess.run(['git','config','user.name','Atrex Pilot'],cwd=workspace,check=True)
    subprocess.run(['git','add','.'],cwd=workspace,check=True)
    subprocess.run(['git','commit','-qm','Initial immutable V0 and evaluator'],cwd=workspace,check=True)
    protected={n:sha(workspace/n) for n in names if n!='kernel.py' and (workspace/n).exists()}
    protected['baseline.json']=sha(workspace/'baseline.json')
    best_score=baseline['performance']['performance_score'];best=None;trials=[];sid=None
    begin=time.monotonic()
    base_prompt=f'''Optimize {op} for NVIDIA A800 sm_80 with self-contained Triton.
You are the coding component of a simple generate-test-modify loop. There are three candidate proposals total.
Read reference.py, input.py, shapes.json, metadata.json and baseline.json to understand the contract and measurements.
Edit only kernel.py and optionally solution.json. Preserve Model constructor, forward arguments, return structure,
dtypes, mutation semantics and numerical correctness for arbitrary inputs of the supported shapes.
The objective, identical to Atrex, is the official evaluator performance_score:
arithmetic mean over shapes of metadata reference latency divided by candidate latency, subject to all shapes passing.
Metadata reference scores are not same-hardware speedups; baseline.json provides measured local V0 latency.
Keep the math self-contained in Triton; torch is allowed for allocation, metadata and nn.Module plumbing only.
Do not use reference computation as a fallback, input/output caches, benchmark detection, or shape-specific answers.
Do not edit evaluator/metadata/reference files or access other run directories or previous optimized solutions.
Do not use skills, reviewers, subagents, GPU Wiki, internet research, dependency installation, profilers, or extra benchmarks.
Do not run GPU code, import torch/triton, or invoke the evaluator yourself. The controller runs the same official
full-shape evaluator once after your turn and returns the result. Static Python syntax checks are allowed.
Report a short description of your change and finish. No planning documents or Git operations are required.
If performance regresses or correctness fails, the controller restores the best passing source before the next turn.
{NOTES}
This is candidate 1 of 3. Implement one candidate now.'''
    prompt=base_prompt
    for n in range(1,TRIALS+1):
        event('simple_generate',operator=op,trial=n)
        trialdir=out/'trials'/f't{n:02}';trialdir.mkdir(parents=True)
        (trialdir/'prompt.txt').write_text(prompt)
        if sid:
            cmd=[CODEX,'exec','resume','--json','--dangerously-bypass-approvals-and-sandbox',
                 '-m',MODEL,'-c','model_reasoning_effort="medium"',sid,'-']
        else:
            cmd=[CODEX,'exec','--json','--color','never','--dangerously-bypass-approvals-and-sandbox',
                 '-m',MODEL,'-c','model_reasoning_effort="medium"','-C',str(workspace),'-']
        process=run(cmd,workspace,trialdir/'codex.jsonl',timeout=max(30,int(1800-(time.monotonic()-begin))),stdin=prompt)
        for line in (trialdir/'codex.jsonl').read_text().splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('type')=='thread.started':sid=r['thread_id']
        trace=archive_native(sid,trialdir/'native-rollout.jsonl')
        if process['exit_code'] or process['timed_out']:
            trials.append({'trial':n,'generation':process,'trace':trace,'status':'generation_failed'});break
        changed=[p for p,h in protected.items() if not (workspace/p).exists() or sha(workspace/p)!=h]
        if changed:
            trials.append({'trial':n,'status':'protected_file_violation','paths':changed,'trace':trace});break
        for name in ['kernel.py','solution.json']:
            if (workspace/name).exists():shutil.copyfile(workspace/name,trialdir/name)
        event('simple_evaluate',operator=op,trial=n)
        assessment=evaluate(workspace,trialdir/'eval.log',f'v{n}')
        r=assessment['result'];keep=bool(assessment['exit_code']==0 and not assessment['timed_out'] and r and r.get('all_pass') and r.get('performance_score',0)>best_score)
        if keep:best=trialdir;best_score=r['performance_score']
        entry={'trial':n,'generation':process,'evaluation':assessment,'trace':trace,'keep_as_best':keep}
        trials.append(entry);write(out/'progress.json',trials)
        if r is None:break
        if not keep:
            source=best or template
            shutil.copyfile(source/'kernel.py',workspace/'kernel.py')
            if (source/'solution.json').exists():shutil.copyfile(source/'solution.json',workspace/'solution.json')
            elif (workspace/'solution.json').exists():(workspace/'solution.json').unlink()
        prompt=(f'Candidate {n} official full-workload result:\n'+json.dumps(r,indent=2)+
                f'\nKept as best: {keep}. Current best score: {best_score}. The current kernel.py is the best passing source. '
                f'Propose candidate {n+1} of 3. Use this feedback, edit the implementation, and finish; the controller will test it. '
                'All previous constraints remain in force.')
        if time.monotonic()-begin>1800:break
    result={'operator':op,'method':'simple_loop','model':MODEL,'effort':EFFORT,'trials':trials,'best_score':best_score,
            'best_candidate_dir':str(best) if best else None,'elapsed_seconds':time.monotonic()-begin,
            'status':'completed' if len(trials)==TRIALS and all('evaluation' in t for t in trials) else 'incomplete',
            'trace':archive_native(sid,out/'native-rollout.jsonl')}
    final=out/'best';final.mkdir(exist_ok=True)
    source=best or template
    for name in ['kernel.py','solution.json']:
        if (source/name).exists():shutil.copyfile(source/name,final/name)
    write(out/'result.json',result);return result

def atrex(op,template):
    out=ROOT/'runs'/'atrex_fast'/op;workspace=out/f'kernel_opt_{op}_triton_a800'
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    if workspace.exists():raise RuntimeError('Refusing to overwrite incomplete Atrex run '+op)
    out.mkdir(parents=True)
    subprocess.run(['git','clone','-q','--no-hardlinks',str(template),str(workspace)],check=True)
    subprocess.run(['git','config','user.email','pilot@local'],cwd=workspace,check=True)
    subprocess.run(['git','config','user.name','Atrex Pilot'],cwd=workspace,check=True)
    assert (workspace/'memory/v0.json').exists()
    event('atrex_start',operator=op)
    process=run(atrex_command(op,out,1),REPO,out/'atrex.log',timeout=1800)
    episodes=[]
    for p in sorted((workspace/'.atrex_long_horizon/episodes').glob('*/attempt.json')):
        a=json.loads(p.read_text());trace=archive_native(a.get('session_id'),p.parent/'native-rollout.jsonl')
        episodes.append({'attempt':a,'trace':trace})
    result={'operator':op,'method':'atrex_fast','model':MODEL,'effort':EFFORT,'process':process,
            'episodes':episodes,'status':'completed' if process['exit_code']==0 and episodes else 'incomplete'}
    write(out/'result.json',result);return result

def worker(op,method,template):
    global STATE
    STATE=ROOT/'workers'/f'{method}-{op}'
    STATE.mkdir(parents=True,exist_ok=True)
    try:
        result=(simple if method=='simple_loop' else atrex)(op,template)
        event('run_finished',operator=op,method=method,status=result['status'])
        return result
    except BaseException as exc:
        write(STATE/'failure.json',{'error':repr(exc),'traceback':traceback.format_exc()})
        event('run_error',operator=op,method=method,error=repr(exc))
        result={'operator':op,'method':method,'status':'harness_error','error':repr(exc)}
        write(ROOT/'runs'/method/op/'result.json',result)
        return result

def main():
    if (ROOT/'finished.json').exists():raise SystemExit('Pilot already finished')
    import fcntl
    lock=(ROOT/'pilot.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        event('preflight')
        check=run([PY,str(BASE/'atrex-deployment/endpoint-fix/test_native_environment.py')],REPO,ROOT/'preflight-regression.log',timeout=60)
        assert check['exit_code']==0
        evaluation_env(ROOT)
        templates={};results=[]
        for op in OPS:
            try:templates[op]=prepare(op)
            except Exception as exc:
                failure={'time':now(),'operator':op,'error':repr(exc),'traceback':traceback.format_exc()}
                write(ROOT/'templates'/op/'failure.json',failure)
                for method in ['simple_loop','atrex_fast']:
                    result={'operator':op,'method':method,'status':'blocked_v0','reason':repr(exc),'trials':[],'episodes':[]}
                    write(ROOT/'runs'/method/op/'result.json',result);results.append(result)
                write(ROOT/'results.json',results)
                event('v0_failed_continuing',operator=op,error=repr(exc))
        # Preserve alternating per-task submission order; exactly two controllers.
        order=[]
        for i,op in enumerate(OPS):
            if op in templates:
                methods=['simple_loop','atrex_fast'] if i%2==0 else ['atrex_fast','simple_loop']
                order.extend((op,m) for m in methods)
        write(ROOT/'run-order.json',order)
        write(ROOT/'preparation-complete.json',{'time':now(),'ready_operators':list(templates),'blocked_operators':[op for op in OPS if op not in templates]})
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(worker,op,method,templates[op]) for op,method in order]
            for future in as_completed(futures):
                result=future.result();results.append(result)
                event('run_finished',operator=result['operator'],method=result['method'],status=result['status'])
                write(ROOT/'results.json',results)
        write(ROOT/'finished.json',{'finished_at':now(),'run_count':len(results),'all_runs_returned':True})
        event('pilot_finished',run_count=len(results))
    except BaseException as exc:
        write(ROOT/'failure.json',{'time':now(),'error':repr(exc),'traceback':traceback.format_exc()})
        event('pilot_error',error=repr(exc));raise

if __name__=='__main__':main()
