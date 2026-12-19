"""Three inherited-history Atrex campaigns, each capped at 30 full episodes."""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")

import collections, fcntl, hashlib, json, os, shutil, statistics, subprocess, threading, time, traceback
from pathlib import Path
from common import B, OLD, PREV, ROOT, OPS, core
LOCK=threading.RLock()

def workspace(op):return ROOT/'runs'/op/core.wsname(op)
def template(op):return ROOT/'templates'/op/core.wsname(op)
def collect(op,persist=True):
    records={}
    expected=set(core.read(ROOT/'shape-manifest.json')[op]['selected_shape_ids'])
    for path in sorted((ROOT/'captures'/op).glob('*/request.json')):
        req=core.read(path,{})
        n=req.get('episode_number')
        if not n or not req.get('episode_worker'):continue
        episode=records.setdefault(int(n),dict(episode=int(n),base_commit=req.get('episode_base_commit'),
            base_snapshot=req.get('episode_base_snapshot'),base_identity=req.get('episode_base_identity'),trials=[],profiles=[]))
        if req.get('kind')=='profile':
            r=core.read(path.parent/'result.json',{})
            txt=''.join((path.parent/f).read_text(errors='replace') for f in ['stdout.log','stderr.log'] if (path.parent/f).exists())
            episode['profiles'].append(dict(capture=str(path.parent),exit_code=r.get('exit_code'),
                private_case_failure='requires a sandbox-injected real shape' in txt))
        if not req.get('is_evaluation') or 'verification_runtime' in req.get('workspace',''):continue
        sid=req['source_identity']
        if sid==episode['base_identity']:continue
        trial=next((v for v in episode['trials'] if v['source_identity']==sid),None)
        if trial is None:
            trial=dict(trial=len(episode['trials'])+1,source_identity=sid,first_capture=str(path.parent),
                first_submitted_at=req['started_at'],measurements=[],development_scores=[])
            episode['trials'].append(trial)
        r=core.read(path.parent/'result.json',{})
        result=r.get('result') or {}
        trial['measurements'].append(dict(capture=str(path.parent),exit_code=r.get('exit_code'),
            source_unchanged=r.get('source_unchanged_during_command'),result=result))
        if r.get('exit_code')==0 and result.get('all_pass') and set(result.get('latency_us_by_shape',{}))==expected and not req.get('correctness_only'):
            score=result.get('performance_score')
            if isinstance(score,(int,float)):trial['development_scores'].append(score)
    for n,record in records.items():
        passing=[t for t in record['trials'] if t['development_scores']]
        record['development_best_trial']=max(passing,key=lambda t:statistics.median(t['development_scores']))['trial'] if passing else None
        if persist:core.write(ROOT/'episode-statistics'/op/f'e{n:04}.json',record)
    return records

def report():
    with LOCK:
        rows=[]
        for op in OPS:
            state=core.read(workspace(op)/'.atrex_long_horizon/state.json',{})
            attempts={int(a['episode']):a for a in state.get('attempts',[])}
            captures=collect(op)
            for n in range(1,31):
                attempt=attempts.get(n,{})
                record=captures.get(n,{})
                post=core.read(ROOT/'post-validation'/op/f'rep{n}/summary.json')
                rows.append(dict(operator=op,episode=n,status=attempt.get('status','running' if record else 'pending'),
                    version=attempt.get('version'),accepted=attempt.get('accepted',False),
                    trial_count=len(record.get('trials',[])),base_commit=attempt.get('base_commit',record.get('base_commit')),
                    development_best_trial=record.get('development_best_trial'),post_validation=post))
        p=dict(updated_at=core.now(),episode_limit_per_task=30,operators=OPS,total_limit=90,
            parallel_task_agents=3,gpu_workers=1,
            task_statuses={op:core.read(ROOT/'task-statuses'/f'{op}.json',{}) for op in OPS},
            episodes_finished=sum(r['status'] not in ['pending','running'] for r in rows),
            accepted_episodes=sum(r['accepted'] for r in rows),rows=rows)
        core.write(ROOT/'progress.json',p)
        lines=['# 连续 30 episode 优化实验','',f'更新时间：{core.now()}','',
            '3 个算子，每个从固定 V1 连续优化最多 30 个 full episode；跨轮继承最佳实现和 canonical memory。',
            '三个任务的 agent 并行；同一任务 episode 顺序执行；所有 GPU 测评和 NCU 经单 worker 网关串行排队。',
            '每轮 trial 编号从 1 重新计数，该轮 incumbent 为 trial 0；开发阶段最佳与统一复测最佳分别保存。', '',
            '| 算子 | episode | 状态 | trial 数 | 被接受 | 开发测评最佳 trial | 复测最佳 trial | 相对本轮起点评分比 |',
            '|---|---:|---|---:|---|---:|---:|---:|']
        for r in rows:
            if r['status']=='pending':continue
            v=r['post_validation'] or {}
            lines.append(f'| {r["operator"]} | {r["episode"]} | {r["status"]} | {r["trial_count"]} | {r["accepted"]} | {r["development_best_trial"]} | {v.get("raw_best_trial","—")} | {v.get("score_ratio_vs_start","—")} |')
        lines+=['','逐轮详情：episode-statistics/<task>/eNNNN.json；完整源码与测评：captures/；官方历史：runs/；模型轨迹：traces/。',
            '同一候选的复测不增加 trial 数；失败的新候选计数；只有一次尝试时“第一次最佳”不能证明继续搜索无用。',
            '每个任务的 30 个 episode 结束后再统一复测全部候选，避免复测结果反馈给后续 episode。',
            '复测的 repN 文件夹表示本任务 episode N，沿用底层验证器路径命名，并非独立重复。']
        (ROOT/'实验进度.md').write_text('\n'.join(lines)+'\n')
        return p

def monitor(stop):
    while not stop.wait(30):
        try:
            report();core.sync()
            # Stop at an episode boundary if physical storage is becoming scarce.
            free=min(shutil.disk_usage(p).free for p in [B,Path('/path/to/system'),Path('/path/to/data')])
            if free<5*1024**3:
                for op in OPS:
                    runtime=workspace(op)/'.atrex_long_horizon'
                    if runtime.is_dir():(runtime/'pause-requested').touch()
                core.write(ROOT/'storage-attention.json',dict(at=core.now(),free_bytes=free,action='requested safe episode-boundary stop'))
        except Exception as exc:print('Monitor warning:',repr(exc),flush=True)

def prepare(op):
    source=OLD/'templates'/op/core.wsname(op)
    target=template(op);target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['git','clone','-q','--no-hardlinks',str(source),str(target)],check=True)
    for name,value in [('user.name','Continuous Trial Study'),('user.email','continuous-study@localhost')]:
        subprocess.run(['git','config',name,value],cwd=target,check=True)
    # Keep identical V1 compute but update the infrastructure resource before the new campaign.
    shutil.copyfile(core.REPO/'src/aka/legacy/execution/profiling/profile_driver.py',target/'profile_driver.py')
    subprocess.run(['git','add','profile_driver.py'],cwd=target,check=True)
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=target).returncode:
        subprocess.run(['git','commit','-qm','Use validated NCU capture range; preserve original V1 kernel'],cwd=target,check=True)
    assert (target/'kernel.py').read_bytes()==(source/'kernel.py').read_bytes()
    ws=ROOT/'reference-preflight'/op/'workspace';ws.mkdir(parents=True,exist_ok=True)
    for name in ['reference.py','input.py','shapes.json','metadata.json','roofline.json']:
        shutil.copyfile(ROOT/'benchmark/data'/op/name,ws/name)
    shutil.copyfile(target/'test_kernel.py',ws/'test_kernel.py');core.copy_candidate(target,ws)
    core.event('validate_fixed_start',operator=op)
    assessment=core.evaluate(op,ws,ws.parent,'same-v1-check')
    if not assessment['valid']:raise RuntimeError('Fixed V1/shape check failed: '+op)
    core.write(target.parent/'starting-point.json',dict(source=str(source),kernel_sha256=hashlib.sha256((target/'kernel.py').read_bytes()).hexdigest(),
        shape_ids=core.read(ROOT/'shape-manifest.json')[op]['selected_shape_ids'],fresh_assessment=assessment,
        inherited_memory='Original canonical V0/V1 retained; no previous optimization episodes copied'))

def base_snapshot(op,n,attempt,record):
    dest=Path(record['base_snapshot']) if record.get('base_snapshot') else ROOT/'episode-bases'/op/f'e{n:04}'
    dest.mkdir(parents=True,exist_ok=True)
    commit=attempt['base_commit']
    for name in ['kernel.py','solution.json']:
        if (dest/name).exists():continue
        result=subprocess.run(['git','show',f'{commit}:{name}'],cwd=workspace(op),capture_output=True)
        if result.returncode==0:(dest/name).write_bytes(result.stdout)
    shutil.copyfile(template(op)/'test_kernel.py',dest/'test_kernel.py')
    return dest

def configure_task_process(op):
    """Each process owns one task's status, model home, and subprocess ledger."""
    def task_event(stage,**kw):
        row=dict(at=core.now(),operator=op,stage=stage,**{k:v for k,v in kw.items() if k!='operator'})
        core.write(ROOT/'task-statuses'/f'{op}.json',row)
        with (ROOT/'task-statuses'/f'{op}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def task_run(cmd,cwd,log,lane):
        lane=lane if lane==op or lane.startswith(op+'/') else op+'/'+lane
        log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
        core.write(log.with_suffix('.command.json'),dict(argv=cmd,cwd=str(cwd),lane=lane,started_at=core.now()))
        e=core.env(lane);e['ATREX_SANDBOX_QUEUE_WAIT_GRACE']='14400'
        with log.open('w') as out,log.with_suffix('.stderr').open('w') as err:
            p=subprocess.Popen(cmd,cwd=cwd,env=e,stdin=subprocess.DEVNULL,stdout=out,stderr=err)
            core.write(ROOT/'active-processes'/f'{op}.json',dict(pid=p.pid,lane=lane,log=str(log),started_at=core.now(),running=True))
            code=p.wait()
        core.write(log.with_suffix('.process.json'),dict(exit_code=code,finished_at=core.now()))
        core.write(ROOT/'active-processes'/f'{op}.json',dict(pid=p.pid,lane=lane,log=str(log),finished_at=core.now(),running=False,exit_code=code))
        return code
    core.event=task_event;core.run=task_run

def run_task(op):
    if op not in OPS:raise ValueError(op)
    configure_task_process(op)
    try:
        prepare(op)
        parent=ROOT/'runs'/op;parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','-q','--no-hardlinks',str(template(op)),str(workspace(op))],check=True)
        for name,value in [('user.name','Continuous Trial Study'),('user.email','continuous-study@localhost')]:
            subprocess.run(['git','config',name,value],cwd=workspace(op),check=True)
        assert not (workspace(op)/'.atrex_long_horizon/state.json').exists()
        cmd=core.command(op,parent,31)
        index=cmd.index('--notes')+1
        cmd[index]=cmd[index].replace('Independent local','Continuous local')+' This campaign runs up to 30 consecutive full episodes. Read and use your own canonical memory and prior episode records; each accepted candidate becomes the next incumbent. Do not access other campaigns. Other task agents share this GPU gateway. All GPU execution must use the serial gateway; queueing time is not kernel latency.'
        core.event('continuous_campaign_running',operator=op,episode_limit=30)
        code=core.run(cmd,core.REPO,parent/'atrex.log',op)
        state=core.read(workspace(op)/'.atrex_long_horizon/state.json',{})
        core.write(parent/'search-finished.json',dict(at=core.now(),exit_code=code,episodes=state.get('episodes'),accepted=state.get('accepted')))
        if code or state.get('episodes')!=30:raise RuntimeError(f'Campaign stopped before 30 complete episodes: {op}; inspect saved state')
        captures=collect(op,persist=False)
        for attempt in state['attempts']:
            n=int(attempt['episode']);record=captures.get(n,{})
            base=base_snapshot(op,n,attempt,record)
            core.template=lambda ignored,base=base:base
            core.postvalidate(op,n,record.get('trials',[]))
        core.template=lambda task:template(task)
        final_source=ROOT/'final-selected'/op;final_source.mkdir(parents=True,exist_ok=True)
        core.copy_candidate(workspace(op),final_source)
        core.postvalidate(op,31,[dict(trial=1,first_capture=str(final_source))])
        core.write(parent/'finished.json',dict(at=core.now(),episodes=30,accepted=state.get('accepted'),
            final_vs_initial_validation=f'post-validation/{op}/rep31/summary.json'))
        core.event('completed',episodes=30)
    except BaseException as exc:
        core.write(ROOT/'task-failures'/f'{op}.json',dict(at=core.now(),error=repr(exc),traceback=traceback.format_exc()))
        core.event('failed',error=repr(exc));raise

def main():
    lock=(ROOT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (ROOT/'transition.json').exists():raise RuntimeError('Ten-task handoff has not occurred')
    if (ROOT/'started.json').exists():raise RuntimeError('Existing continuous run: audit before resuming')
    core.write(ROOT/'started.json',dict(at=core.now(),pid=os.getpid()))
    core.write(ROOT/'experiment.json',dict(operators=OPS,episodes_per_operator=30,total_episode_limit=90,
        model='gpt-6-luna',effort='medium',mode='production',episode_mode='full',trial_limit=None,
        episode_token_limit=None,episode_wall_limit=None,max_version=31,start_version=1,
        independent_repeats=False,inherit_incumbent=True,inherit_canonical_memory=True,
        parallel_task_agents=3,gpu_workers=1,episode_order='sequential within each task',
        same_kernel_start_as_original_independent_study=True,shape_counts=[8,8,7],
        profiling='validated full/source wrapper and target-only capture',
        post_validation='after each task campaign, all per-episode candidates vs their own starting incumbent',
        comparability='NCU repaired vs original 3-task batch; not a clean causal ablation of episode continuity'))
    stop=threading.Event();thread=threading.Thread(target=monitor,args=(stop,),daemon=True);thread.start()
    try:
        core.gateway()
        children={}
        for op in OPS:
            logdir=ROOT/'workers';logdir.mkdir(exist_ok=True)
            with (logdir/f'{op}.log').open('ab') as f:
                p=subprocess.Popen([core.PY,'-u',str(ROOT/'task_worker.py'),op],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
            children[op]=p
        core.write(ROOT/'worker-processes.json',{op:dict(pid=p.pid) for op,p in children.items()})
        core.event('parallel_campaigns_running',operators=OPS,agent_workers=3,gpu_workers=1)
        while any(p.poll() is None for p in children.values()):time.sleep(2)
        exits={op:p.returncode for op,p in children.items()}
        core.write(ROOT/'worker-exits.json',exits)
        if any(exits.values()):raise RuntimeError('One or more task agents failed; completed tasks retained: '+repr(exits))
        core.write(ROOT/'finished.json',dict(at=core.now(),status='completed',episodes=90));core.event('completed',episodes=90)
    except BaseException as exc:
        core.write(ROOT/'failure.json',dict(at=core.now(),error=repr(exc),traceback=traceback.format_exc()))
        core.event('failed',error=repr(exc));raise
    finally:stop.set();thread.join(timeout=2);report();core.sync()

if __name__=='__main__':main()
