"""Linux scheduler from the feedback pilot. Private worker and launch logic omitted."""
from pathlib import Path
import datetime,fcntl,json,os,signal,subprocess,sys,time

def read(p):return json.loads(p.read_text())
def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.parallel-tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)
def now():return datetime.datetime.now().astimezone().isoformat()
def complete(root,job):
    run=root/'runs'/job['id']
    return (run/'final.json').exists() and (run/'selection.json').exists() and not (run/'failure.json').exists()
def plan(root,selected):
    config=read(root/'study.json');byid={j['id']:j for j in config['jobs']}
    ids=selected or config['pilot_job_ids']
    if len(set(ids))!=len(ids) or any(j not in byid for j in ids):raise ValueError('Invalid or duplicate job IDs')
    pending=[];done=[]
    for ident in ids:
        job=byid[ident]
        if complete(root,job):done.append(ident);continue
        run=root/'runs'/ident
        if (run/'started.json').exists() or (run/'failure.json').exists():raise RuntimeError('Partial/failed session requires explicit recovery: '+ident)
        pending.append(job)
    return config,pending,done
def slot(root,workers):
    folder=root.parent.parent/'locks/parallel-model-slots';folder.mkdir(parents=True,exist_ok=True)
    while True:
        if (root/'PAUSE').exists():raise RuntimeError('Paused by user')
        for index in range(workers):
            handle=(folder/f'{index}.lock').open('a')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);return handle,index
            except BlockingIOError:handle.close()
        time.sleep(.5)
def drain(processes):
    for p in processes.values():
        if p.poll() is None:p.send_signal(signal.SIGINT)
    limit=time.monotonic()+35
    while any(p.poll() is None for p in processes.values()) and time.monotonic()<limit:time.sleep(.2)
    for p in processes.values():
        if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
def execute(root,jobs,workers,worker_command):
    """worker_command(root, job_id, workers) supplies a trusted argv list."""
    pending=list(jobs);active={};finished={};failed={};logs={}
    status={'pid':os.getpid(),'status':'optimizing','workers':workers,'gpu_workers':1,'started_at':now()}
    def update():
        status.update(updated_at=now(),running={k:p.pid for k,p in active.items()},pending=[j['id'] for j in pending],finished=finished,failed=failed)
        write(root/'parallel-status.json',status)
    try:
        while pending or active:
            if (root/'PAUSE').exists():raise KeyboardInterrupt
            while pending and len(active)<workers and not failed:
                job=pending.pop(0);ident=job['id'];logs[ident]=(root/'parallel-logs'/f'{ident}.log').open('a')
                active[ident]=subprocess.Popen(worker_command(root,ident,workers),cwd=root,stdin=subprocess.DEVNULL,stdout=logs[ident],stderr=logs[ident],start_new_session=True)
            for ident,p in list(active.items()):
                rc=p.poll()
                if rc is None:continue
                (finished if rc==0 else failed)[ident]={'returncode':rc,'finished_at':now()}
                logs.pop(ident).close();del active[ident]
            update()
            if failed and not active:break
            time.sleep(1)
        status['status']='failed' if failed else 'optimization_complete';update()
        return not failed
    except BaseException:
        drain(active);status['status']='interrupted';update();raise
    finally:
        for log in logs.values():log.close()
if __name__ == "__main__":
    raise SystemExit("Study-specific launcher not distributed. Run test_parallel_runner.py on Linux.")
