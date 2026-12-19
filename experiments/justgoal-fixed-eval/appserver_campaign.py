"""One Codex app-server, <=2 independent threads, externally serialized GPU tools.

Default is preparation only. --launch executes a prepared plan; --smoke runs two
short infrastructure checks, never kernel optimization. No auth is stored in logs.
"""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")

from pathlib import Path
import argparse, concurrent.futures, contextlib, fcntl, hashlib, json, os, queue, re
import shutil, signal, subprocess, sys, threading, time, urllib.request
from process_control import run_group,install_cleanup

ROOT=Path(__file__).resolve().parent
DEFAULT_AUTH=None

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def read_json(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {} if default is None else default

def queued_seconds(path,now=None):
    value=read_json(path);wait=float(value.get('cumulative_wait_s',0))
    if value.get('queued_at') is not None:wait+=max(0,(now or time.time())-float(value['queued_at']))
    return wait

def resource_limits(plan,job):
    """A multi-shape job may match the total resource budget of several singles."""
    defaults={'max_active_seconds':7200,'max_budget_tokens':1000000,'max_wall_seconds':86400}
    limits={key:job.get(key,plan.get(key,value)) for key,value in defaults.items()}
    if any(not isinstance(value,(int,float)) or isinstance(value,bool) or value<=0 for value in limits.values()):
        raise ValueError('Resource limits must be positive numbers')
    return limits

def reconcile_usage(state):
    """Use the persisted thread's last cumulative count, never another thread's log."""
    if not state.get('rollout_path'):return
    path=Path(state['rollout_path'])
    if not path.is_file():return
    latest=None
    for line in path.read_text(errors='replace').splitlines():
        try:
            row=json.loads(line);payload=row.get('payload',{})
            if payload.get('type')=='token_count':
                current=(payload.get('info') or {}).get('total_token_usage')
                if current:latest=current
        except (ValueError,TypeError):continue
    if latest is not None:
        names={'input_tokens':'inputTokens','cached_input_tokens':'cachedInputTokens','cache_write_input_tokens':'cacheWriteInputTokens','output_tokens':'outputTokens','reasoning_output_tokens':'reasoningOutputTokens','total_tokens':'totalTokens'}
        native={new:latest.get(old,0) for old,new in names.items()}
        if native['totalTokens']>=state.get('usage',{}).get('totalTokens',0):
            state['usage']=native;state['usage_source']='native_thread_cumulative'
    total=state.get('usage',{})
    state['budget_tokens']=max(0,total.get('inputTokens',0)-total.get('cachedInputTokens',0))+total.get('outputTokens',0)

def stop(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()

class AppServer:
    def __init__(self,folder,auth):
        raise RuntimeError("Historical live transport omitted from the public archive")

    def send(self,message):
        with self.lock:
            self.log.write(json.dumps({'direction':'client','time':time.time(),'message':message})+'\n');self.log.flush()
            self.proc.stdin.write(json.dumps(message)+'\n');self.proc.stdin.flush()

    def call(self,method,params,timeout=120):
        with self.lock:self.counter+=1;ident=self.counter;result=queue.Queue();self.pending[ident]=result
        self.send({'id':ident,'method':method,'params':params})
        try:response=result.get(timeout=timeout)
        except queue.Empty:raise TimeoutError(f'app-server request timed out: {method}')
        finally:
            with self.lock:self.pending.pop(ident,None)
        if 'error' in response:raise RuntimeError(f'{method}: {response["error"]}')
        return response['result']

    def _read(self):
        for line in self.proc.stdout:
            try:message=json.loads(line)
            except ValueError:continue
            with self.lock:
                self.log.write(json.dumps({'direction':'server','time':time.time(),'message':message})+'\n');self.log.flush()
                pending=self.pending.get(message.get('id'))
            if 'method' not in message and pending is not None:pending.put(message)
            elif 'method' in message and 'id' in message:
                # A fixed unattended experiment must not silently approve an escalation.
                self.send({'id':message['id'],'error':{'code':-32601,'message':'Interactive approval/input is unavailable in this fixed experiment.'}})
                self.events.put(message)
            else:self.events.put(message)

    def close(self,auth):
        try:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:stop(self.proc)
            self.reader.join(timeout=5)
        finally:self.stderr.close();self.log.close()

def load_plan(path):
    plan=read_json(path)
    if not plan or not plan.get('jobs'):raise ValueError('Plan must contain nonempty jobs')
    if plan.get('max_parallel',2) not in (1,2):raise ValueError('max_parallel must be 1 or 2')
    ids=set()
    for job in plan['jobs']:
        ident=job['id']
        if not re.fullmatch(r'[a-zA-Z0-9_-]+',ident) or ident in ids:raise ValueError('Invalid or duplicate job id')
        ids.add(ident)
        if job['scope'] not in ('single','multi'):raise ValueError('scope must be single or multi')
        if not job.get('shape_ids'):raise ValueError('Explicit nonempty shape_ids required')
        if job['scope']=='single' and len(job['shape_ids'])!=1:raise ValueError('Single task must have exactly one shape')
        for key in ('prompt_file','task_spec_file'):
            file=(path.parent/job[key]).resolve()
            if not file.is_file():raise ValueError(f'Missing {key}: {file}')
            job[key]=str(file)
    return plan

def prepare(plan,campaign):
    campaign.mkdir(parents=True,exist_ok=True)
    normalized={k:v for k,v in plan.items() if k!='jobs'}
    normalized['jobs']=[]
    for job in plan['jobs']:
        folder=campaign/'runs'/job['id'];work=folder/'workspace'
        frozen={**job,'prompt_sha256':hashlib.sha256(Path(job['prompt_file']).read_bytes()).hexdigest(),'task_spec_sha256':hashlib.sha256(Path(job['task_spec_file']).read_bytes()).hexdigest()}
        if (folder/'manifest.json').exists():
            if read_json(folder/'manifest.json')!=frozen:raise RuntimeError(f'Refusing changed manifest: {job["id"]}')
        else:
            work.mkdir(parents=True,exist_ok=True);(work/'candidate').mkdir(exist_ok=True)
            shutil.copy2(ROOT/'client.py',work/'client.py')
            shutil.copy2(job['task_spec_file'],work/'task.json')
            shutil.copy2(job['prompt_file'],folder/'prompt.txt')
            write_json(folder/'manifest.json',frozen)
        normalized['jobs'].append(frozen)
    frozenpath=campaign/'plan.json'
    if frozenpath.exists() and read_json(frozenpath)!=normalized:raise RuntimeError('Campaign plan is immutable; use a new campaign directory')
    write_json(frozenpath,normalized)
    return normalized

def start_gateway(job,folder):
    work=folder/'workspace';port=work/'evaluator-port.txt';port.unlink(missing_ok=True)
    cmd=[sys.executable,str(ROOT/'gateway.py'),'--workspace',str(work),'--records',str(folder/'evaluations'),'--task',job['task'],'--port-file',str(port),'--shapes',','.join(job['shape_ids'])]
    log=(folder/'gateway.log').open('w');proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    began=time.time()
    while not port.exists():
        if proc.poll() is not None:log.close();raise RuntimeError(f'Gateway exited: {job["id"]}')
        if time.time()-began>30:stop(proc);log.close();raise TimeoutError('Gateway startup timeout')
        time.sleep(.1)
    return proc,log

def final_validate(job,folder):
    from gateway import snapshot
    candidate=folder/'workspace/candidate'
    if not (candidate/'candidate.py').exists():return {'selected_correct':False,'reason':'no_final_candidate'}
    out=folder/'final-validation';out.mkdir(exist_ok=True)
    digest=snapshot(candidate,out/'source')
    cmd=[sys.executable,str(ROOT/'evaluate.py'),'--task',job['task'],'--shapes',','.join(job['shape_ids']),'--candidate',str(out/'source/candidate.py'),'--seeds','101,102,103','--output',str(out/'result.json')]
    # Same lock as the interactive gateway, profiling and baseline jobs.
    with (ROOT/'gpu.lock').open('a') as lock,(out/'process.log').open('w') as log:
        fcntl.flock(lock,fcntl.LOCK_EX)
        code=run_group(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    result=read_json(out/'result.json')
    return {'selected_source_sha256':digest,'validation_returncode':code,'selected_correct':code==0 and result.get('all_pass',False),'validation':result}

def run_campaign(plan,campaign,auth,smoke=False):
    jobs=[]
    for job in plan['jobs']:
        folder=campaign/'runs'/job['id']
        if (folder/'final.json').exists():continue
        if (folder/'started.json').exists():raise RuntimeError(f'Interrupted job retained: {job["id"]}. Do not silently start a replacement; use a new campaign ID.')
        jobs.append(job)
    if not jobs:return
    app=AppServer(campaign,auth);active={};completed=[];pending=list(jobs);gateways={}
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=2);validations={}
    try:
        while pending or active or validations:
            while pending and len(active)<plan.get('max_parallel',2):
                job=pending.pop(0);folder=campaign/'runs'/job['id'];work=folder/'workspace'
                if not smoke:gateways[job['id']]=start_gateway(job,folder)
                result=app.call('thread/start',{'model':plan.get('model','gpt-6-luna'),'cwd':str(work),'sandbox':'workspace-write','approvalPolicy':'never','ephemeral':False,'config':{'model_reasoning_effort':plan.get('effort','medium'),'project_doc_max_bytes':0,'sandbox_workspace_write.network_access':True}})
                thread=result['thread'];ident=thread['id']
                state={'job':job,'folder':folder,'thread_id':ident,'rollout_path':thread.get('path'),'started_at':time.time(),'usage':{},'stop_reason':None}
                active[ident]=state
                write_json(folder/'started.json',{'thread_id':ident,'started_at':state['started_at'],'rollout_path':thread.get('path'),'smoke':smoke,'config':result})
                turn=app.call('turn/start',{'threadId':ident,'model':plan.get('model','gpt-6-luna'),'effort':plan.get('effort','medium'),'input':[{'type':'text','text':(folder/'prompt.txt').read_text()}]})
                state['turn_id']=turn['turn']['id']
            try:event=app.events.get(timeout=.25)
            except queue.Empty:event={}
            params=event.get('params',{});ident=params.get('threadId');state=active.get(ident)
            if state:
                with (state['folder']/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                if event.get('method')=='thread/tokenUsage/updated':state['usage']=params['tokenUsage']['total']
                if event.get('method')=='turn/completed':
                    state['turn_status']=params['turn']['status'];state['turn_error']=params['turn'].get('error')
                    state['finished_at']=time.time();state['stop_reason']=state['stop_reason'] or ('agent_final' if state['turn_status']=='completed' else state['turn_status'])
                    state['wall_elapsed_s']=state['finished_at']-state['started_at']
                    state['gpu_queue_wait_s']=queued_seconds(state['folder']/'evaluations/queue.json',state['finished_at'])
                    state['active_elapsed_s']=max(0,state['wall_elapsed_s']-state['gpu_queue_wait_s'])
                    total=state['usage'];state['budget_tokens']=max(0,total.get('inputTokens',0)-total.get('cachedInputTokens',0))+total.get('outputTokens',0)
                    reconcile_usage(state)
                    active.pop(ident);completed.append(state)
                    if smoke:write_json(state['folder']/'final.json',{k:v for k,v in state.items() if k not in ('folder','job')})
                    else:validations[pool.submit(final_validate,state['job'],state['folder'])]=state
            now=time.time()
            for state in list(active.values()):
                wall=now-state['started_at'];waiting=queued_seconds(state['folder']/'evaluations/queue.json',now)
                active_time=max(0,wall-waiting);u=state['usage'];tokens=max(0,u.get('inputTokens',0)-u.get('cachedInputTokens',0))+u.get('outputTokens',0)
                state.update(wall_elapsed_s=wall,gpu_queue_wait_s=waiting,active_elapsed_s=active_time,budget_tokens=tokens)
                write_json(state['folder']/'status.json',{k:v for k,v in state.items() if k not in ('folder','job')})
                reason=None
                limits=resource_limits(plan,state['job'])
                if active_time>limits['max_active_seconds']:reason='active_time_cap'
                if tokens>=limits['max_budget_tokens']:reason='token_cap'
                if wall>limits['max_wall_seconds']:reason='absolute_wall_cap'
                if reason and not state['stop_reason']:
                    state['stop_reason']=reason;state['interrupt_at']=now
                    app.call('turn/interrupt',{'threadId':state['thread_id'],'turnId':state['turn_id']})
                if state.get('interrupt_at') and now-state['interrupt_at']>60:raise RuntimeError('Thread did not acknowledge interrupt within 60 seconds')
            for future,state in list(validations.items()):
                if not future.done():continue
                try:state.update(future.result())
                except Exception as exc:state['validation_error']=str(exc)
                write_json(state['folder']/'final.json',{k:v for k,v in state.items() if k not in ('folder','job')})
                validations.pop(future)
                proc,log=gateways.pop(state['job']['id']);stop(proc);log.close()
            if app.proc.poll() is not None and active:raise RuntimeError('app-server exited while threads were active')
            write_json(campaign/'status.json',{'active':[{k:s.get(k) for k in ('thread_id','turn_id','active_elapsed_s','gpu_queue_wait_s','budget_tokens')} for s in active.values()],'pending':[j['id'] for j in pending],'completed':[s['job']['id'] for s in completed],'validating':[s['job']['id'] for s in validations.values()],'smoke':smoke})
    finally:
        for state in active.values():
            try:app.call('turn/interrupt',{'threadId':state['thread_id'],'turnId':state['turn_id']},timeout=10)
            except Exception:pass
        for proc,log in gateways.values():stop(proc);log.close()
        pool.shutdown(wait=True,cancel_futures=True);app.close(auth)
        # Keep a per-job copy so trace analysis never combines unrelated token counts.
        for state in completed:
            path=Path(state['rollout_path']) if state.get('rollout_path') else None
            if path and path.is_file():shutil.copy2(path,state['folder']/'native-rollout.jsonl')
            reconcile_usage(state)
            write_json(state['folder']/'final.json',{k:v for k,v in state.items() if k not in ('folder','job')})
    write_json(campaign/'completed.json',{'smoke':smoke,'completed':[s['job']['id'] for s in completed],'finished_at':time.time()})

def make_smoke(root):
    root.mkdir(parents=True,exist_ok=True);jobs=[]
    for i in (1,2):
        prompt=root/f'smoke-{i}.txt';prompt.write_text('Infrastructure check only. Run exactly `python -c "import time; time.sleep(2); print(42)"`. Do not inspect any files or optimize kernels. Then respond PARALLEL_CHECK_OK.')
        spec=root/f'smoke-{i}.json';write_json(spec,{'infrastructure_only':True})
        jobs.append({'id':f'smoke-{i}','task':'gdn_fwd','scope':'single','shape_ids':['t30_n1'],'repeat':i,'prompt_file':str(prompt),'task_spec_file':str(spec)})
    return {'model':'gpt-6-luna','effort':'medium','max_parallel':2,'max_active_seconds':180,'max_wall_seconds':240,'max_budget_tokens':30000,'jobs':jobs}

if __name__=='__main__':
    install_cleanup()
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path);parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--auth',type=Path,default=DEFAULT_AUTH);parser.add_argument('--launch',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    campaign=args.campaign.resolve();campaign.mkdir(parents=True,exist_ok=True)
    with (ROOT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=make_smoke(campaign/'smoke-inputs') if args.smoke else load_plan(args.plan.resolve())
        plan=prepare(plan,campaign)
        if args.launch or args.smoke:run_campaign(plan,campaign,args.auth,smoke=args.smoke)
        else:print(json.dumps({'prepared_jobs':len(plan['jobs']),'campaign':str(campaign),'formal_runs_started':False}))
