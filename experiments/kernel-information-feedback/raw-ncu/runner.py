"""Historical runner. Live launch is disabled in the public archive.

Import, --describe and --simulate use no credentials, model requests, or GPU.
"""
from pathlib import Path
import argparse,hashlib,json,os,queue,shutil,subprocess,sys,time
from controller import Session
ROOT=Path(__file__).resolve().parent
def read(p,default=None):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return {} if default is None else default
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2),encoding='utf8');tmp.replace(p)
def launch_gates(root):
    config=read(root/'study.json');activation=read(root/'activation.json');preflight=read(root/'preflight.json')
    if activation.get('authorized') is not True or config.get('launch_enabled') is not True:raise RuntimeError('Experiment sealed: user requested preparation only')
    required=('offline_verified','gpu_verified','ncu_sections_verified','filesystem_isolation_verified','network_boundary_verified','model_and_auth_verified','ready_to_launch')
    missing=[key for key in required if preflight.get(key) is not True]
    if missing:raise RuntimeError('Unverified live prerequisites: '+', '.join(missing))
    frozen=read(root/'frozen-manifest.json')['files']
    for name,digest in frozen.items():
        if hashlib.sha256((root.resolve().parents[1]/'justgoal-fixed-eval'/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen evaluator changed: '+name)
    for name,digest in config['inputs_sha256'].items():
        if hashlib.sha256((root/'inputs'/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen input changed: '+name)
    return config
def queue_time(records):
    q=read(records/'queue.json');return q.get('cumulative_wait_s',0)+max(0,time.monotonic()-q['queued_monotonic']) if q.get('queued_monotonic') is not None else q.get('cumulative_wait_s',0)
def events(records):
    p=records/'events.jsonl'
    if not p.exists():return []
    out=[]
    for line in p.read_text().splitlines():
        try:out.append(json.loads(line))
        except ValueError:pass
    return out

def simulate():
    session=Session('simulated-one-thread',{'active_seconds':100,'budget_tokens':1000,'wall_seconds':200},0)
    for number in (1,2,3):
        session.turn_id=f'turn-{number}';session.update_usage({'inputTokens':100*number,'cachedInputTokens':20*number,'outputTokens':10*number})
        action,_=session.finish_turn(10*number,0,number,'completed');assert action=='continue_same_session'
    assert session.tokens==270 and len({h['thread_id'] for h in session.history})==1
    action,_,_=session.decide(120,5);assert action=='active_time_cap'
    return {'passed':True,'thread_start_count':1,'completed_turns':3,'same_thread_preserved':True,'cumulative_tokens':session.tokens,'budget_action':action,'model_calls':0,'gpu_calls':0}

def run_job(config,job,auth):
    from transport import AppServer,stop
    from gateway import snapshot
    from sandbox import command_prefix
    folder=ROOT/'runs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'started.json').exists():raise RuntimeError('Existing session retained; no silent replacement')
    opaque='session-'+hashlib.sha256(job['id'].encode()).hexdigest()[:16]
    work=ROOT/'visible'/opaque;work.mkdir(parents=True);(work/'candidate').mkdir()
    shutil.copy2(ROOT/'client.py',work/'client.py');shutil.copy2(ROOT/job['task_spec'],work/'task.json')
    write(folder/'manifest.json',{'job':job,'limits':config['limits'],'model':config['model'],'effort':config['effort'],'study_sha256':hashlib.sha256((ROOT/'study.json').read_bytes()).hexdigest()})
    records=folder/'evaluations';gateway_log=(folder/'gateway.log').open('w')
    gateway=subprocess.Popen([sys.executable,str(ROOT/'gateway.py'),'--job',job['id'],'--workspace',str(work),'--records',str(records)],stdout=gateway_log,stderr=gateway_log,start_new_session=True)
    app=None;state=None;usage={}
    try:
        began=time.monotonic()
        while not (work/'.evaluator.json').exists():
            if gateway.poll() is not None or time.monotonic()-began>30:raise RuntimeError('Gateway startup failed')
            time.sleep(.1)
        # A clean private HOME shared only with this app-server. No old workspaces mounted.
        private=folder/'private-home';private.mkdir()
        runtime=read(ROOT/'runtime-env.json')
        prefix=command_prefix(work,private,runtime)
        app=AppServer(private,auth,command_prefix=prefix)
        result=app.call('thread/start',{'model':config['model'],'cwd':str(work),'sandbox':'workspace-write','approvalPolicy':'never','ephemeral':False,'config':{'model_reasoning_effort':config['effort'],'project_doc_max_bytes':0,'sandbox_workspace_write.network_access':False,'web_search':'disabled'}})
        if result.get('model')!=config['model']:raise RuntimeError('Model mismatch; no fallback allowed')
        thread=result['thread'];state=Session(thread['id'],config['limits'],time.monotonic())
        write(folder/'started.json',{'thread_id':state.thread_id,'rollout_path':thread.get('path'),'started_at':time.time(),'model':result.get('model'),'effort':config['effort']})
        prompt=(ROOT/job['prompt']).read_text(encoding='utf8')
        def turn(text):
            answer=app.call('turn/start',{'threadId':state.thread_id,'model':config['model'],'effort':config['effort'],'input':[{'type':'text','text':text}]})
            state.turn_id=answer['turn']['id']
        turn(prompt);interrupt_at=None
        while state.stop_reason is None or interrupt_at is not None:
            try:event=app.events.get(timeout=.25)
            except queue.Empty:event={}
            params=event.get('params',{})
            if params.get('threadId')==state.thread_id:
                with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                if event.get('method')=='thread/tokenUsage/updated':usage=params['tokenUsage']['total'];state.update_usage(usage)
                if event.get('method')=='turn/completed' and params.get('turn',{}).get('id')==state.turn_id:
                    count=len({e['source_sha256'] for e in events(records)})
                    action,next_prompt=state.finish_turn(time.monotonic(),queue_time(records),count,params['turn']['status'])
                    write(folder/'turns.json',state.history)
                    if interrupt_at is not None:interrupt_at=None;break
                    if action=='continue_same_session':turn(next_prompt)
                    else:break
            action,active,wall=state.decide(time.monotonic(),queue_time(records))
            write(folder/'status.json',{'thread_id':state.thread_id,'turn_id':state.turn_id,'turns':state.completed_turns,'tokens':state.tokens,'active_seconds':active,'wall_seconds':wall,'queue_seconds':queue_time(records),'stop_reason':state.stop_reason})
            if action!='continue_same_session' and interrupt_at is None:
                state.stop_reason=action;app.call('turn/interrupt',{'threadId':state.thread_id,'turnId':state.turn_id});interrupt_at=time.monotonic()
            if interrupt_at is not None and time.monotonic()-interrupt_at>60:raise RuntimeError('Interrupt not acknowledged')
            if app.proc.poll() is not None:raise RuntimeError('Model transport exited')
        # Close the model/tool transport before freezing files: turn completion
        # alone does not establish that background shell writers have stopped.
        app.close(auth);app=None
        trace_files=[]
        for p in sorted((private/'codex-home/sessions').rglob('*'+state.thread_id+'*.jsonl')):
            (folder/'traces').mkdir(exist_ok=True);shutil.copy2(p,folder/'traces'/p.name);trace_files.append('traces/'+p.name)
            for line in p.read_text(errors='replace').splitlines():
                try:
                    event=json.loads(line);total=(event.get('payload',{}).get('info') or {}).get('total_token_usage')
                    if event.get('payload',{}).get('type')=='token_count' and total:
                        state.update_usage({'inputTokens':total.get('input_tokens',0),'cachedInputTokens':total.get('cached_input_tokens',0),'outputTokens':total.get('output_tokens',0)})
                except ValueError:pass
        write(folder/'trace-index.json',trace_files)
        stop(gateway);gateway=None
        selected=None
        if (work/'candidate/candidate.py').exists():selected=snapshot(work/'candidate',folder/'selection/agent_selected')
        good=[e for e in events(records) if e.get('all_pass') and isinstance(e.get('speedup'),(int,float))]
        best=max(good,key=lambda e:e['speedup']) if good else None
        if best:shutil.copytree(records/best['id']/'source',folder/'selection/best_search_measured')
        write(folder/'selection.json',{'agent_selected_sha256':selected,'best_search_measured':best,'selection_rule':'max search speedup; earliest tie; no held-out selection','hidden_validation_complete':False})
        write(folder/'final.json',{'thread_id':state.thread_id,'stop_reason':state.stop_reason,'completed_turns':state.completed_turns,'usage':usage,'budget_tokens':state.tokens,'finished_at':time.time(),'selection':read(folder/'selection.json')})
    except Exception as exc:
        write(folder/'failure.json',{'error':str(exc),'time':time.time(),'session':state.thread_id if state else None,'not_silently_retried':True})
        raise
    finally:
        if app:
            app.close(auth)
            if state:
                for p in (private/'codex-home/sessions').rglob('*'+state.thread_id+'*.jsonl'):
                    (folder/'traces').mkdir(exist_ok=True);shutil.copy2(p,folder/'traces'/p.name)
        if gateway is not None:stop(gateway)
        gateway_log.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--simulate',action='store_true');p.add_argument('--describe',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--phase',choices=['pilot','all'],default='pilot');a=p.parse_args()
    if a.simulate:print(json.dumps(simulate(),indent=2));return
    if not a.launch:
        config=read(ROOT/'study.json');print(json.dumps({'prepared_only':True,'model':config.get('model'),'sessions_planned':len(config.get('jobs',[])),'launch_enabled':config.get('launch_enabled',False)},indent=2));return
    raise RuntimeError('Experiment sealed in the public archive')
if __name__=='__main__':main()
