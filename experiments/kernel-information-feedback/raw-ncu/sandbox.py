"""Prepare a minimal per-session filesystem; no host experiment roots mounted.

This is filesystem containment for the main agent, not adversarial candidate isolation.
Shared network is required for API/evaluator; external tool egress still needs qualification.
"""
from pathlib import Path
import json,shutil

def command_prefix(work,private_home,runtime):
    work=Path(work).resolve();private_home=Path(private_home).resolve()
    cmd=['bwrap','--die-with-parent','--new-session','--unshare-user','--unshare-pid','--unshare-ipc','--unshare-uts','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--tmpfs','/home','--tmpfs','/run','--dir','/root','--dir','/etc']
    for name in ('/usr','/bin','/sbin','/lib','/lib64'):
        if Path(name).exists():cmd+=['--ro-bind',name,name]
    for name in ('/etc/ssl','/etc/resolv.conf','/etc/hosts','/etc/nsswitch.conf','/etc/passwd','/etc/group','/etc/ld.so.cache'):
        if Path(name).exists():cmd+=['--ro-bind',name,name]
    for source in runtime['read_only_runtime_paths']:
        p=Path(source).resolve()
        if 'experiments' in p.parts or p==Path('/home'):raise ValueError('Cannot mount experiment roots or home wholesale')
        if not p.exists():raise ValueError('Missing runtime dependency: '+str(p))
        cmd+=['--ro-bind',str(p),str(p)]
    # Auth is used by the app-server; do not claim it is a secret-isolation boundary.
    cmd+=['--bind',str(work),str(work),'--bind',str(private_home),'/session-home',
        '--setenv','HOME','/session-home/home','--setenv','CODEX_HOME','/session-home/codex-home',
        '--setenv','PATH','/path/to/runtime/bin:/path/to/runtime/venv/bin:/usr/local/cuda-12.6/bin:/usr/bin:/bin',
        '--unsetenv','PYTHONPATH','--unsetenv','ATREX_CODEX_SESSION_SETTINGS','--unsetenv','ATREX_BENCH_ROOT',
        '--chdir',str(work),'--']
    return cmd
