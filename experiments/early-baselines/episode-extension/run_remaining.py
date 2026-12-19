"""Authorized remaining-operator cohort: 3 independent full episodes per eligible task."""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")

import collections, fcntl, hashlib, json, os, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path
from common import B, OLD, ROOT, OPS, core
from screen_shapes import screen

PRIORITY=['rms_norm','layer_norm','l2_norm','gated_rms_norm','moe_sum_reduce','fused_qk_rmsnorm',
          'fused_rmsnorm_quant','fp8_dynamic_per_token_quant','moe_topk_gating_softmax','topk_filter',
          'reshape_and_cache','mrope','fused_qkv_rope','causal_conv1d']
ORDER=[x for x in PRIORITY if x in OPS]+[x for x in OPS if x not in PRIORITY]
REPORT_LOCK=threading.RLock()

def task_path(op):return ROOT/'tasks'/op
def task_state(op):return core.read(task_path(op)/'state.json',{})
def set_task(op,status,**kw):core.write(task_path(op)/'state.json',dict(operator=op,status=status,updated_at=core.now(),**kw))

def profile_audit(lane):
    rows=[]
    for p in sorted((ROOT/'captures'/lane).glob('*/request.json')):
        row=core.read(p,{})
        args=row.get('argv',[])
        if row.get('kind')!='profile' and not any('profile_nvidia' in a or 'profile_driver.py' in a for a in args):continue
        result=core.read(p.parent/'result.json',{})
        out=(p.parent/'stdout.log').read_text(errors='replace') if (p.parent/'stdout.log').exists() else ''
        err=(p.parent/'stderr.log').read_text(errors='replace') if (p.parent/'stderr.log').exists() else ''
        rows.append(dict(capture=str(p.parent),exit_code=result.get('exit_code'),
            private_case_failure='requires a sandbox-injected real shape' in out+err,
            profiling_target_lines=[line for line in out.splitlines() if '==PROF== Profiling' in line]))
    return rows

def report():
    with REPORT_LOCK:
        rows=[];manifest=core.read(ROOT/'shape-manifest.json',{})
        for op in ORDER:
            task=task_state(op)
            for rep in range(1,4):
                parent=ROOT/'runs'/op/f'rep{rep}';ws=parent/core.wsname(op)
                state=core.read(ws/'.atrex_long_horizon/state.json',{})
                done=core.read(parent/'finished.json',{})
                trials=core.collect(op,rep) if (core.template(op)/'kernel.py').exists() else []
                if parent.exists():core.write(parent/'trials.json',trials)
                terminal=(state.get('attempts') or [{}])[-1]
                status=done.get('status','running' if ws.exists() else
                    'not_run_'+task.get('status','') if task.get('status') in ['incompatible','initialization_failed','reference_failed'] else 'pending')
                post=core.read(ROOT/'post-validation'/op/f'rep{rep}/summary.json')
                row=dict(operator=op,replicate=rep,status=status,task_status=task.get('status','pending'),
                    shape_count=len(manifest.get(op,{}).get('selected_shape_ids',[])),
                    trial_count=len(trials),terminal=terminal.get('status'),accepted=terminal.get('accepted',False),
                    post_validation=post,profile_audit=profile_audit(f'{op}/rep{rep}') if parent.exists() else [])
                rows.append(row)
        completed=[r for r in rows if r['status']=='completed' and r['post_validation']]
        raw=collections.Counter(r['post_validation']['raw_best_trial'] for r in completed if r['post_validation']['raw_best_trial'] is not None)
        unique=collections.Counter(r['post_validation']['unique_best_trial'] for r in completed if r['post_validation'].get('unique_best_trial') is not None)
        payload=dict(updated_at=core.now(),tasks_total=len(ORDER),potential_episodes=len(ORDER)*3,
            episodes_search_finished=sum(r['status'] in ['completed','blocked_or_failed'] for r in rows),
            episodes_with_post_validation=len(completed),rows=rows,
            raw_best_trial_histogram=dict(raw),unique_best_trial_histogram=dict(unique),
            one_trial_episode_count=sum(r['trial_count']==1 for r in completed),
            no_valid_new_candidate_count=sum(r['post_validation']['valid_new_candidates']==0 for r in completed))
        core.write(ROOT/'progress.json',payload)
        lines=['# 剩余算子：单 episode 内 trial 统计','',f'更新时间：{core.now()}','',
            f'剩余 {len(ORDER)} 个算子进入兼容性筛选；每个可运行任务 3 个独立 full episode。',
            'GPT-6 Luna / medium；同任务共享一个新初始化的 V1；trial/episode token/episode 时长不限。',
            '初始化和复测不计 trial；失败新候选计入；相同源码 AST 复测不新增编号。', '',
            '| 算子 | shape 数 | 独立重复 | 状态 | trial 总数 | episode 终态 | 外层接受 | 复测最高分 trial | 并列最佳 |',
            '|---|---:|---:|---|---:|---|---|---:|---|']
        for r in rows:
            p=r['post_validation'] or {}
            lines.append(f'| {r["operator"]} | {r["shape_count"]} | {r["replicate"]} | {r["status"]} | {r["trial_count"]} | {r["terminal"] or "—"} | {r["accepted"]} | {p.get("raw_best_trial","—")} | {p.get("tied_best_trials","—")} |')
        lines+=['','仅统计实际运行的 episode；不兼容任务不算零 trial 成功实验。只有一个候选时“第一轮最佳”是必然事件，单独保留此类数量。',
            '原始请求/代码/结果：captures；官方 journal/状态/每 episode trials.json：runs；统一复测：post-validation；不兼容原因：tasks 和 shape-manifest.json。',
            '状态字段：pending 等待，running 搜索中，completed 搜索结束（复测结果可能尚未生成），blocked_or_failed 受阻，not_run_* 未运行。']
        (ROOT/'实验进度.md').write_text('\n'.join(lines)+'\n')
        return payload

def background(stop):
    while not stop.wait(30):
        try:report();core.sync()
        except Exception as exc:print('Progress sync:',repr(exc),flush=True)

def check_environment():
    if shutil.disk_usage(B).free<5*1024**3:raise RuntimeError('Less than 5GiB free on WSL disk; queue stopped before next task')
    import urllib.request, urllib.error
    try:
        with urllib.request.urlopen('https://api.openai.com/v1/models',timeout=20):pass
    except urllib.error.HTTPError as exc:
        if exc.code!=401:raise
    core.gateway()

def reference_check(op):
    ws=ROOT/'reference-preflight'/op/'workspace';ws.mkdir(parents=True,exist_ok=True)
    for name in ['reference.py','input.py','shapes.json','metadata.json','roofline.json']:
        shutil.copyfile(ROOT/'benchmark/data'/op/name,ws/name)
    shutil.copyfile(ws/'reference.py',ws/'kernel.py')
    shutil.copyfile(OLD/'templates/silu_and_mul/kernel_opt_silu_and_mul_triton_rtx4060laptop_production/test_kernel.py',ws/'test_kernel.py')
    return core.evaluate(op,ws,ws.parent,'reference-check')

def initialize(op):
    parent=ROOT/'templates'/op;ws=core.template(op)
    if (parent/'starting-point.json').exists():return True
    if (parent/'prepare.command.json').exists():raise RuntimeError('Partial initialization requires audit before replay: '+op)
    set_task(op,'initializing');core.event('prepare_common_v1',operator=op)
    code=core.run(core.command(op,parent,1),core.REPO,parent/'prepare.log',f'initialization/{op}')
    if code or not (ws/'memory/v1.json').exists():
        text=(parent/'prepare.log').read_text()+(parent/'prepare.stderr').read_text()
        if any(k in text.lower() for k in ['usage limit','usage_limit','rate_limit','authentication failed','401 unauthorized','stream disconnected','connection refused']):
            raise RuntimeError('Model/network interruption during initialization: '+op)
        set_task(op,'initialization_failed',exit_code=code,evidence=str(parent/'prepare.log'));return False
    assert not list((ws/'.atrex_long_horizon/episodes').glob('e*/attempt.json'))
    v1=core.read(ws/'memory/v1.json',{})
    if v1.get('correctness',{}).get('status')!='PASS':
        set_task(op,'initialization_failed',reason='V1 correctness not PASS');return False
    core.write(parent/'starting-point.json',dict(source_identity=core.identity(ws/'kernel.py'),
        kernel_sha256=hashlib.sha256((ws/'kernel.py').read_bytes()).hexdigest(),memory=v1,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ws,text=True).strip()))
    return True

def episode(op,rep):
    lane=f'{op}/rep{rep}';parent=ROOT/'runs'/lane;ws=parent/core.wsname(op)
    if (parent/'finished.json').exists() and (ROOT/'post-validation'/op/f'rep{rep}/summary.json').exists():
        return
    if (parent/'finished.json').exists():
        trials=core.collect(op,rep)
    else:
        if ws.exists():raise RuntimeError('Partial episode requires recovery audit; no silent replay: '+lane)
        parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','-q','--no-hardlinks',str(core.template(op)),str(ws)],check=True)
        for name,value in [('user.name','Local Trial Study'),('user.email','trial-study@localhost')]:
            subprocess.run(['git','config',name,value],cwd=ws,check=True)
        assert core.identity(ws/'kernel.py')==core.identity(core.template(op)/'kernel.py')
        assert not (ws/'.atrex_long_horizon/state.json').exists()
        core.event('episode_running',operator=op,replicate=rep,total_tasks=len(ORDER))
        code=core.run(core.command(op,parent,2),core.REPO,parent/'atrex.log',lane)
        state=core.read(ws/'.atrex_long_horizon/state.json',{})
        if state.get('episodes')!=1:raise RuntimeError('Expected one completed episode: '+lane)
        terminal=(state.get('attempts') or [{}])[-1]
        trials=core.collect(op,rep);core.write(parent/'trials.json',trials)
        # Zero new candidates is valid if the worker genuinely only measured its starting point.
        requests=[core.read(p,{}) for p in (ROOT/'captures'/lane).glob('*/request.json')]
        if not trials and terminal.get('status')!='blocked' and not any(r.get('episode_worker') for r in requests):
            raise RuntimeError('Worker capture missing: '+lane)
        audit=profile_audit(lane)
        core.write(parent/'profile-audit.json',audit)
        core.write(parent/'finished.json',dict(at=core.now(),status='completed' if code==0 and terminal.get('status')!='blocked' else 'blocked_or_failed',
            exit_code=code,trial_count=len(trials),terminal=terminal.get('status'),accepted=terminal.get('accepted',False)))
        if any(r['private_case_failure'] for r in audit):raise RuntimeError('Private profile case regression: '+lane)
    report();core.sync()
    summary=ROOT/'post-validation'/op/f'rep{rep}/summary.json'
    if not summary.exists():core.postvalidate(op,rep,trials)
    report();core.sync()

def main():
    lock=(ROOT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'finished.json').exists():raise RuntimeError('Campaign already finished')
    resume='--resume' in sys.argv
    if (ROOT/'started.json').exists() and not resume:raise RuntimeError('Existing campaign: inspect then use --resume')
    if not core.read(ROOT/'profiling-fix-validation.json',{}).get('passed'):raise RuntimeError('Real wrapper regression not passed')
    if (ROOT/'failure.json').exists():
        old=ROOT/'incidents'/('failure-'+str(time.time_ns())+'.json');old.parent.mkdir(exist_ok=True);(ROOT/'failure.json').rename(old)
    core.write(ROOT/'started.json',dict(at=core.now(),pid=os.getpid(),resume=resume))
    core.write(ROOT/'experiment.json',dict(name=ROOT.name,model=core.MODEL,effort='medium',operators=ORDER,
        operators_remaining=27,independent_episodes_per_eligible_operator=3,trial_limit=None,
        episode_token_limit=None,episode_wall_limit=None,optimization_mode='production',episode_mode='full',
        framework='Triton',optional_reviewers=False,initialization_excluded=True,
        trial_definition='First formal worker test_kernel submission of a new kernel AST; failures included; repeats deduplicated; start=trial0',
        post_validation_extra_seeds=5,post_validation_timing_repeats=3,tie_relative_band=.01,
        tie_also_if_measurement_ranges_overlap=True,shape_limit=8,reference_peak_limit_mib=512,
        scheduling='Serial task-by-task, each task three independent repeats; one GPU worker',
        profiling_fix='Private single-case replay for multiple NCU subprocesses; capture starts after input generation/JIT/warmup',
        comparability='Separate repaired-profiling cohort; do not pool blindly with previous profiling-failure cohort'))
    stop=threading.Event();thread=threading.Thread(target=background,args=(stop,),daemon=True);thread.start()
    try:
        check_environment()
        for op in ORDER:
            previous=task_state(op)
            if previous.get('status') in ['completed','incompatible','reference_failed','initialization_failed']:continue
            check_environment();set_task(op,'screening')
            selection=screen(op)
            if not selection['selected_shape_ids']:
                set_task(op,'incompatible',reason='No original shape passed local compatibility screen',evidence='shape-manifest.json')
                report();core.sync();continue
            set_task(op,'reference_preflight',shape_count=len(selection['selected_shape_ids']))
            reference=reference_check(op)
            if not reference['valid']:
                set_task(op,'reference_failed',reason='Official reference evaluation did not pass frozen shapes',evidence=str(ROOT/'reference-preflight'/op))
                report();core.sync();continue
            if not initialize(op):report();core.sync();continue
            set_task(op,'running',shape_count=len(selection['selected_shape_ids']))
            for rep in range(1,4):check_environment();episode(op,rep)
            set_task(op,'completed',shape_count=len(selection['selected_shape_ids']))
            report();core.sync()
        progress=report()
        core.write(ROOT/'finished.json',dict(at=core.now(),status='queue_finished',tasks=len(ORDER),
            episodes_search_finished=progress['episodes_search_finished'],episodes_with_post_validation=progress['episodes_with_post_validation']))
        core.event('queue_finished',tasks=len(ORDER),episodes=progress['episodes_search_finished'])
    except BaseException as exc:
        core.write(ROOT/'failure.json',dict(at=core.now(),error=repr(exc),traceback=traceback.format_exc()))
        core.event('failed',error=repr(exc));raise
    finally:stop.set();thread.join(timeout=2);report();core.sync()

if __name__=='__main__':main()
