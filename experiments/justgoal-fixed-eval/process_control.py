"""Bound child process groups so NCU targets cannot survive evaluator timeouts."""
import os,signal,subprocess,threading
_active=set();_lock=threading.Lock()
def kill_group(proc):
    try:os.killpg(proc.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    proc.wait()
def terminate_all():
    with _lock:jobs=list(_active)
    for proc in jobs:kill_group(proc)
def run_group(cmd,*,stdout,stderr,timeout):
    proc=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,start_new_session=True)
    with _lock:_active.add(proc)
    try:
        try:return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:kill_group(proc);return 124
    finally:
        # Also reap any same-group children of a parent that exited early.
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        with _lock:_active.discard(proc)
def install_cleanup():
    def handler(signum,frame):
        terminate_all();raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,handler)
