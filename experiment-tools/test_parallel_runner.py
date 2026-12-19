"""Model/GPU-free scheduler checks using real subprocesses and a shared lock."""
from pathlib import Path
import tempfile,json,sys,time
import parallel_runner as scheduler

with tempfile.TemporaryDirectory() as folder:
    root=Path(folder)
    for name in ['parallel-logs','runs']:(root/name).mkdir()
    jobs=[{'id':str(i)} for i in range(3)]
    (root/'study.json').write_text(json.dumps({'jobs':jobs,'pilot_job_ids':['0','1','2']}))
    assert len(scheduler.plan(root,None)[1])==3
    (root/'runs/0').mkdir();(root/'runs/0/started.json').write_text('{}')
    try:scheduler.plan(root,None)
    except RuntimeError:pass
    else:raise AssertionError('Partial sessions must be blocked')
    (root/'runs/0/started.json').unlink()
    fixture=root/'fixture.py'
    fixture.write_text('''from pathlib import Path
import sys,time,json,fcntl
r=Path(sys.argv[1]);ident=sys.argv[2]
(r/(ident+'.ready')).write_text(str(time.monotonic()))
deadline=time.monotonic()+10
while len(list(r.glob('*.ready')))<3:
 if time.monotonic()>deadline:raise RuntimeError('Model workers were not concurrent')
 time.sleep(.02)
with (r/'gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 start=time.monotonic();time.sleep(.15);end=time.monotonic()
(r/(ident+'.result')).write_text(json.dumps([start,end]))
''')
    def fake_worker(root, ident, workers):
        return [sys.executable, str(fixture), str(root), ident]
    assert scheduler.execute(root, jobs, 3, fake_worker)
    intervals=sorted(json.loads(p.read_text()) for p in root.glob('*.result'))
    assert len(intervals)==3 and all(intervals[i][1]<=intervals[i+1][0] for i in range(2))
    state=json.loads((root/'parallel-status.json').read_text());assert state['status']=='optimization_complete' and len(state['finished'])==3
print(json.dumps({'passed':True,'three_model_workers_overlap':True,'gpu_intervals_do_not_overlap':True,'partial_sessions_rejected':True,'model_calls':0,'gpu_calls':0}))
