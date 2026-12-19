from pathlib import Path
import subprocess, time, urllib.request
import study_core as core
B=Path('/path/to/runtime')
OLD=B/'experiments/local-episode-trials-20261028'
ROOT=B/'experiments/local-episode-trials-remaining-20261029'
core.ROOT=ROOT
core.DELIVERY=Path('/path/to/project/experiments')/ROOT.name
core.REPO=ROOT/'source/atrex-kernel-agent'
core.PRIVATE=B/'private-auth'/ROOT.name
core.URL='http://127.0.0.1:18083'
PREVIOUS={'silu_and_mul','fused_add_rms_norm','linear_sigmoid_mul'}
OPS=sorted(p.name for p in (B/'atrex-bench/data').iterdir() if (p/'reference.py').is_file() and p.name not in PREVIOUS)
core.OPS=OPS
def gateway():
    def healthy():
        try:
            with urllib.request.urlopen(core.URL+'/healthz',timeout=2) as r:return r.read().strip()==b'ok'
        except Exception:return False
    if healthy():return
    e=core.env('gateway');e.pop('ATREX_TRIAL_AUDIT_ROOT',None)
    with (ROOT/'gateway.log').open('ab') as f:
        p=subprocess.Popen([core.PY,'-m','aka.legacy.execution.runtime_tools.local_gateway','serve',
            '--host','127.0.0.1','--port','18083','--workers','1','--gpu-alias','RTX4060Laptop',
            '--state-dir',str(ROOT/'gateway-state'),'--atrex-bench-root',str(B/'atrex-bench')],
            cwd=core.REPO,env=e,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    core.write(ROOT/'gateway-process.json',dict(pid=p.pid))
    for _ in range(40):
        if healthy():return
        if p.poll() is not None:break
        time.sleep(.5)
    raise RuntimeError('Remaining-study gateway did not start')
core.gateway=gateway
