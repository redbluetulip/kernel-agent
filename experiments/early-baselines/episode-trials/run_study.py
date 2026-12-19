"""Nine independent full episodes, passive candidate capture, common post-validation."""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")

from pathlib import Path
import collections, datetime, fcntl, hashlib, json, os, random, shutil
import statistics, subprocess, sys, threading, time, traceback, urllib.request
from atrex_trial_capture import identity, write

B=Path('/path/to/runtime')
ROOT=B/'experiments/local-episode-trials-20261028'
DELIVERY=Path('/path/to/project/experiments/local-episode-trials-20261028')
REPO=ROOT/'source/atrex-kernel-agent'
PY=str(B/'venv/bin/python'); AKA=str(B/'venv/bin/aka')
URL='http://127.0.0.1:18082'
OPS=['silu_and_mul','fused_add_rms_norm','linear_sigmoid_mul']
PRIVATE=B/'private-auth'/ROOT.name
MODEL='gpt-6-luna'
REPORT_LOCK=threading.RLock()
SYNC_LOCK=threading.Lock()

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p,default=None):
    try:return json.loads(Path(p).read_text())
    except (OSError,ValueError):return default
def event(stage,**kw):
    row=dict(time=now(),stage=stage,**kw); write(ROOT/'status.json',row)
    with (ROOT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
def wsname(op):return f'kernel_opt_{op}_triton_rtx4060laptop_production'
def template(op):return ROOT/'templates'/op/wsname(op)
def env(lane):
    e=os.environ.copy()
    home=PRIVATE/lane;home.mkdir(parents=True,exist_ok=True,mode=0o700)
    if not (home/'auth.json').exists():
        raise RuntimeError("Historical live transport omitted from the public archive")
        (home/'config.toml').write_text('model = "gpt-6-luna"\nmodel_reasoning_effort = "medium"\n')
    e.update(CODEX_HOME=str(home),PATH=str(ROOT/'capture-bin')+':'+e.get('PATH',''),
             PYTHONPATH=str(ROOT)+':'+str(REPO/'src'),
             PILOT_TRACE_DIRECTORY=str(ROOT/'traces'/lane),ATREX_TRIAL_AUDIT_ROOT=str(ROOT),
             ATREX_TRIAL_AUDIT_LANE=lane,ATREX_REVIEW_TRACE_MODE='all',
             ATREX_SANDBOX_GPU='local',ATREX_SANDBOX_URL=URL,ATREX_SANDBOX_TIMEOUT='600',
             ATREX_CODEX_SESSION_SETTINGS=json.dumps(dict(model=MODEL,model_reasoning_effort='medium')))
    for key in ['ATREX_SANDBOX_SSH','ATREX_SANDBOX_PROFILE']:e.pop(key,None)
    return e
def run(cmd,cwd,log,lane):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    write(log.with_suffix('.command.json'),dict(argv=cmd,cwd=str(cwd),lane=lane,started_at=now()))
    with log.open('w') as out,log.with_suffix('.stderr').open('w') as err:
        p=subprocess.Popen(cmd,cwd=cwd,env=env(lane),stdin=subprocess.DEVNULL,stdout=out,stderr=err)
        write(ROOT/'active-process.json',dict(pid=p.pid,lane=lane,log=str(log),started_at=now()))
        code=p.wait()
    write(log.with_suffix('.process.json'),dict(exit_code=code,finished_at=now()))
    return code
def command(op,parent,version):
    n=len(read(ROOT/'shape-manifest.json')[op]['selected_shape_ids'])
    notes=(f'Independent local RTX 4060 Laptop 8GB sm_89 experiment; {n} fixed evaluator shapes. '
      'Use self-authored Triton for all main GPU computation; keep candidate implementation in kernel.py '
      'and optional solution.json so submitted code is reproducible. No framework or language escalation. '
      'Use the official sandbox for all GPU execution, including NCU. Do not execute GPU programs directly. '
      'Do not read other independent runs, prior experiment solutions or private controller audit files. '
      'Do not change services, dependencies, drivers, reference, shapes, metadata or evaluator. '
      'There is no trial count, per-episode token or wall-clock limit. Follow the official full episode '
      'terminal contract; do not stop merely because a first candidate was measured. '
      'Metadata reference scores are not local baseline speedups. Use measured evidence for this exact GPU.')
    return [AKA,'optimize','--repo-root',str(REPO),'--','--op-dir',str(ROOT/'benchmark/data'/op),
       '--platform','RTX4060Laptop','--framework','Triton','--agent-cli','codex',
       '--sandbox-hardware','local','--sandbox-url',URL,'--workspace',str(parent),
       '--optimization-mode','production','--framework-baseline','auto','--fast-episodes','0',
       '--max-iters',str(version),'--token-budget','0','--max-stall','0','--convert-after','0',
       '--review-trace-mode','all','--verify-repeats','2',
       '--no-v1-ask-codex','--no-v1-ask-qoder','--no-fast-episode-ask-codex','--no-fast-episode-ask-qoder',
       '--no-full-episode-ask-codex','--no-full-episode-ask-qoder','--notes',notes]

def gateway():
    try:
        with urllib.request.urlopen(URL+'/healthz',timeout=2) as r:
            if r.read().strip()==b'ok':return
    except Exception:pass
    e=env('gateway'); e.pop('ATREX_TRIAL_AUDIT_ROOT',None)
    with (ROOT/'gateway.log').open('ab') as f:
        p=subprocess.Popen([PY,'-m','aka.legacy.execution.runtime_tools.local_gateway','serve',
          '--host','127.0.0.1','--port','18082','--workers','1','--gpu-alias','RTX4060Laptop',
          '--state-dir',str(ROOT/'gateway-state'),'--atrex-bench-root',str(B/'atrex-bench')],
          cwd=REPO,env=e,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    write(ROOT/'gateway-process.json',dict(pid=p.pid))
    for _ in range(40):
        try:
            with urllib.request.urlopen(URL+'/healthz',timeout=2) as r:
                if r.read().strip()==b'ok':return
        except Exception:time.sleep(.5)
    raise RuntimeError('Study gateway did not start')

def sync():
    with SYNC_LOCK:return _sync()
def _sync():
    DELIVERY.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'failure.json').exists() and (DELIVERY/'failure.json').exists():
        (DELIVERY/'failure.json').replace(DELIVERY/'previous-startup-failure.json')
    # Archive raw evidence incrementally; exclude credentials, caches and live service database.
    subprocess.run(['rsync','-a','--exclude=source/','--exclude=gateway-state/','--exclude=__pycache__/',
       '--exclude=.git/','--exclude=.agents/','--exclude=.claude/','--exclude=.qoder/',
       '--exclude=.atrex_plugins/','--exclude=gpu-wiki','--exclude=atrex-bench/',
       '--exclude=auth.json','--exclude=*.lock',str(ROOT)+'/',str(DELIVERY)+'/'],
       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
def mirror_loop(stop):
    while not stop.wait(30):
        try:report();sync()
        except Exception as exc:print('Mirror warning: '+repr(exc),flush=True)

def collect(op,rep):
    lane=f'{op}/rep{rep}'
    base=identity(template(op)/'kernel.py')
    trials=[];byid={base:0}
    for p in sorted((ROOT/'captures'/lane).glob('*/request.json')):
        row=read(p,{})
        # Formal supervisor checks are outside the worker journal. Include only worker evaluation.
        ws=Path(row.get('workspace',''))
        if not row.get('is_evaluation'):continue
        if 'verification_runtime' in str(ws):continue
        if not row.get('episode_worker',False):continue
        sid=row['source_identity']
        if sid not in byid:
            byid[sid]=len(trials)+1
            trials.append(dict(trial=len(trials)+1,source_identity=sid,first_capture=str(p.parent),
                               first_submitted_at=row['started_at'],measurements=[]))
        n=byid[sid]
        if n:
            result=read(p.parent/'result.json',row)
            trials[n-1]['measurements'].append(dict(capture=str(p.parent),exit_code=result.get('exit_code'),
                correctness_only=row.get('correctness_only'),result=result.get('result')))
    return trials

def evaluate(op,ws,folder,tag,extra=None):
    folder.mkdir(parents=True,exist_ok=True)
    log=folder/(tag+'.log')
    code=run([PY,'-m','aka.legacy.execution.cli','--workspace',str(ws),'--kind','run',
        '--hardware','local','--url',URL,'--timeout','600','--no-sync','--','python','test_kernel.py',
        '--version','v_audit','--no-memory',*(extra or [])],ws,log,'post-validation')
    results=[]
    for line in log.read_text().splitlines():
        if line.startswith('[test_kernel] RESULT_JSON='):
            results.append(json.loads(line.split('=',1)[1]))
    result=results[-1] if results else None
    expected=set(read(ROOT/'shape-manifest.json')[op]['selected_shape_ids'])
    valid=code==0 and result and result.get('all_pass') is True
    if not extra: valid=valid and set(result.get('latency_us_by_shape',{}))==expected
    row=dict(exit_code=code,result=result,valid=bool(valid));write(folder/(tag+'.json'),row);return row

def copy_candidate(source,ws):
    shutil.copyfile(Path(source)/'kernel.py',ws/'kernel.py')
    if (Path(source)/'solution.json').is_file():shutil.copyfile(Path(source)/'solution.json',ws/'solution.json')
    elif (ws/'solution.json').exists():(ws/'solution.json').unlink()

def postvalidate(op,rep,trials):
    out=ROOT/'post-validation'/op/f'rep{rep}'
    ws=out/'workspace';ws.mkdir(parents=True,exist_ok=True)
    for name in ['reference.py','input.py','shapes.json','metadata.json','roofline.json']:
        shutil.copyfile(ROOT/'benchmark/data'/op/name,ws/name)
    shutil.copyfile(template(op)/'test_kernel.py',ws/'test_kernel.py')
    candidates=[dict(trial=0,source=str(template(op)))]+[dict(trial=t['trial'],source=t['first_capture']) for t in trials]
    scores={};valid=[]
    for c in candidates:
        event('post_validation_correctness',operator=op,replicate=rep,trial=c['trial'])
        copy_candidate(c['source'],ws)
        check=evaluate(op,ws,out/f't{c["trial"]:03}','correctness',['--multi-seed','5','--correctness-only'])
        c['correctness']=check
        if check['valid']:valid.append(c);scores[c['trial']]=[]
    # Three seeded shuffled timing rounds; every candidate uses exactly the same frozen shapes.
    schedule=[]
    for repeat in range(3):
        order=list(valid);random.Random(20261028+rep*10+repeat).shuffle(order)
        for c in order:
            event('post_validation_timing',operator=op,replicate=rep,trial=c['trial'],repeat=repeat+1)
            copy_candidate(c['source'],ws)
            row=evaluate(op,ws,out/f't{c["trial"]:03}',f'timing-{repeat+1}')
            schedule.append(dict(trial=c['trial'],repeat=repeat+1,assessment=row))
            if row['valid']:scores[c['trial']].append(row['result']['performance_score'])
            write(out/'measurements.json',schedule)
    summary=[]
    for c in candidates:
        values=scores.get(c['trial'],[])
        summary.append(dict(trial=c['trial'],correctness_pass=c['correctness']['valid'],scores=values,
                            median_score=statistics.median(values) if len(values)==3 else None))
    passing=[v for v in summary if v['median_score'] is not None]
    new=[v for v in passing if v['trial']>0]
    result=dict(operator=op,replicate=rep,trial_count=len(trials),candidates=summary,
                valid_new_candidates=len(new),raw_best_trial=None,tied_best_trials=[],improvement='unresolved')
    if new:
        best=max(new,key=lambda v:v['median_score'])
        ties=[v['trial'] for v in new if v['median_score']>=best['median_score']*.99 or max(v['scores'])>=min(best['scores'])]
        result.update(raw_best_trial=best['trial'],tied_best_trials=ties,earliest_tied_best_trial=min(ties),
                      unique_best_trial=ties[0] if len(ties)==1 else None)
        baseline=next((v for v in passing if v['trial']==0),None)
        if baseline:
            ratio=best['median_score']/baseline['median_score']
            result['score_ratio_vs_start']=ratio
            result['improvement']=('confirmed_under_operational_rule' if ratio>1.01 and min(best['scores'])>max(baseline['scores'])
                else 'no_improvement' if ratio<.99 and max(best['scores'])<min(baseline['scores']) else 'within_noise_or_tied')
    elif passing:result['improvement']='no_valid_new_candidate'
    write(out/'summary.json',result)
    return result

def report():
    with REPORT_LOCK:return _report()
def _report():
    rows=[]
    for op in OPS:
        for rep in range(1,4):
            parent=ROOT/'runs'/op/f'rep{rep}'; ws=parent/wsname(op)
            state=read(ws/'.atrex_long_horizon/state.json',{})
            done=read(parent/'finished.json',{})
            trials=collect(op,rep) if (template(op)/'kernel.py').exists() else []
            if trials:write(parent/'trials.json',trials)
            rows.append(dict(operator=op,replicate=rep,status=done.get('status','running' if ws.exists() else 'pending'),
                trial_count=len(trials),episodes=state.get('episodes',0),accepted=state.get('accepted',0),
                terminal=(state.get('attempts') or [{}])[-1].get('status'),
                post_validation=read(ROOT/'post-validation'/op/f'rep{rep}/summary.json')))
    histogram=collections.Counter(r['post_validation']['raw_best_trial'] for r in rows if r['post_validation'] and r['post_validation']['raw_best_trial'] is not None)
    write(ROOT/'progress.json',dict(updated_at=now(),rows=rows,raw_best_trial_histogram=dict(histogram)))
    lines=['# 单 episode 最佳候选位置实验','',f'更新时间：{now()}','',
      '3 个算子 × 3 次独立 full episode；Luna medium；每任务同一 V1 起点；候选数不限。',
      'trial 按首次提交正式测评的新 kernel AST 编号；原始源文件哈希同时保留。复测、注释变化、恢复旧代码不新增编号。',
      'trial 0 是共同起点；初始化 V1 不计入 episode 内搜索。失败候选也计数。',
      '统计只适用于此 shape 子集和此初始化起点，不代表完整 benchmark。', '',
      '| 算子 | 独立重复 | 状态 | 新候选 | 终态 | 复测最高分 trial | 并列最佳 |',
      '|---|---:|---|---:|---|---:|---|']
    for r in rows:
        v=r['post_validation'] or {}
        lines.append(f'| {r["operator"]} | {r["replicate"]} | {r["status"]} | {r["trial_count"]} | {r["terminal"] or "—"} | {v.get("raw_best_trial", "—")} | {v.get("tied_best_trials", "—")} |')
    lines+=['','复测：所有候选（包括搜索期失败候选）重新做 5 个额外 seed 的正确性检查；通过者进行 3 次随机顺序计时。',
      '并列规则预先固定：中位数相差不超过 1%，或三次计时评分范围重叠。此规则为操作性噪声筛查，不是显著性检验。',
      '最高分位置、并列集合、最早并列位置、是否超过起点分别保留；中断和 blocked 不算正常完成。',
      '候选统计只采集 worker 工作区的正式 test_kernel 请求；NCU/辅助诊断代码不视为新候选。',
      '原始请求、stdout/stderr、源代码在 captures/；native 会话在 traces/；官方日志和 journal 在 runs/。',
      '当前进度请读取 status.json 和 progress.json。旧 Simple Loop 保持暂停。']
    (ROOT/'实验进度.md').write_text('\n'.join(lines)+'\n')
    return rows

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'finished.json').exists():raise RuntimeError('Already finished')
    if (ROOT/'started.json').exists():raise RuntimeError('Interrupted campaign: inspect before retry; no silent replay')
    write(ROOT/'started.json',dict(time=now(),pid=os.getpid()))
    write(ROOT/'experiment.json',dict(model=MODEL,effort='medium',operators=OPS,independent_replicates=3,
        mode='production',episode_mode='full',episodes_per_rep=1,trial_limit=None,episode_token_limit=None,
        episode_wall_limit=None,start='per-task shared newly prepared V1 Triton implementation',
        initialization_excluded=True,shape_manifest='shape-manifest.json',gpu_workers=1,
        trial_identity='kernel Python AST; first submission to worker test_kernel; raw SHA retained',
        post_validation_seed_count=5,post_validation_timing_repeats=3,tie_relative_band=.01,
        tie_also_if_measurement_ranges_overlap=True,optional_reviewers=False,production_review=True,
        notes='Independent fresh homes/workspaces; ordinary model randomness, not seeded model sampling. Observational small cohort.'))
    stop=threading.Event();thread=threading.Thread(target=mirror_loop,args=(stop,),daemon=True);thread.start()
    try:
        event('preflight');gateway()
        code=run([str(B/'bin/ncu-check')],ROOT,ROOT/'ncu-preflight.log','preflight')
        if code:raise RuntimeError('NCU preflight failed')
        for op in OPS:
            event('prepare_common_v1',operator=op)
            parent=ROOT/'templates'/op
            code=run(command(op,parent,1),REPO,parent/'prepare.log',f'initialization/{op}')
            ws=template(op)
            if code or not (ws/'memory/v1.json').exists():raise RuntimeError('Common V1 failed: '+op)
            assert not list((ws/'.atrex_long_horizon/episodes').glob('e*/attempt.json')), 'Initialization unexpectedly ran an episode'
            base=read(ws/'memory/v1.json')
            if base.get('correctness',{}).get('status')!='PASS':raise RuntimeError('Invalid starting candidate')
            write(parent/'starting-point.json',dict(source_identity=identity(ws/'kernel.py'),
                kernel_sha256=hashlib.sha256((ws/'kernel.py').read_bytes()).hexdigest(),
                commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ws,text=True).strip(),memory=base))
        for rep in range(1,4):
            for op in OPS:
                lane=f'{op}/rep{rep}';parent=ROOT/'runs'/lane;ws=parent/wsname(op)
                parent.mkdir(parents=True,exist_ok=True)
                subprocess.run(['git','clone','-q','--no-hardlinks',str(template(op)),str(ws)],check=True)
                for name,value in [('user.name','Local Trial Study'),('user.email','trial-study@localhost')]:
                    subprocess.run(['git','config',name,value],cwd=ws,check=True)
                assert identity(ws/'kernel.py')==identity(template(op)/'kernel.py')
                assert not (ws/'.atrex_long_horizon/state.json').exists()
                event('episode_running',operator=op,replicate=rep,completed=(rep-1)*3+OPS.index(op),total=9)
                code=run(command(op,parent,2),REPO,parent/'atrex.log',lane)
                state=read(ws/'.atrex_long_horizon/state.json',{})
                if state.get('episodes')!=1:raise RuntimeError(f'Expected exactly one episode: {lane}, state={state.get("episodes")} exit={code}')
                status=(state.get('attempts') or [{}])[-1].get('status')
                trials=collect(op,rep);write(parent/'trials.json',trials)
                worker_requests=[read(p,{}) for p in (ROOT/'captures'/lane).glob('*/request.json')]
                if not trials and status!='blocked' and not any(r.get('episode_worker') for r in worker_requests):
                    raise RuntimeError('No worker requests captured; audit required: '+lane)
                write(parent/'finished.json',dict(time=now(),status='completed' if code==0 and status!='blocked' else 'blocked_or_failed',exit_code=code))
                report();sync()
                postvalidate(op,rep,trials)
                report();sync()
        rows=report()
        write(ROOT/'finished.json',dict(time=now(),status='completed',episodes=len(rows)))
        event('completed',episodes=9)
    except BaseException as exc:
        write(ROOT/'failure.json',dict(time=now(),error=repr(exc),traceback=traceback.format_exc()))
        event('failed',error=repr(exc));raise
    finally:
        stop.set();thread.join(timeout=2);report();sync()

if __name__=='__main__':main()
