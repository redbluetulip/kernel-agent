"""Fixed local evaluator, outside the agent's writable workspace."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse, fcntl, hashlib, json, os, shutil, subprocess, sys, threading, time, uuid
from process_control import run_group,install_cleanup

ROOT=Path(__file__).resolve().parent
EXT={'.py','.cu','.cuh','.h','.hpp','.cpp','.c','.json','.toml','.txt'}

def snapshot(source,dest):
    files=[]
    for p in sorted(source.rglob('*')):
        if p.is_symlink():raise ValueError('Symlinks are not allowed in candidate directory')
        if not p.is_file() or p.suffix not in EXT or '__pycache__' in p.parts:continue
        if p.stat().st_size>10*1024*1024:raise ValueError('Single source file exceeds 10 MiB')
        files.append((p,p.relative_to(source)))
    if sum(p.stat().st_size for p,_ in files)>30*1024*1024:raise ValueError('Source tree exceeds 30 MiB')
    h=hashlib.sha256()
    for p,rel in files:
        data=p.read_bytes();h.update(str(rel).encode()+b'\0'+data+b'\0')
        target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    if not (dest/'candidate.py').exists():raise ValueError('candidate/candidate.py must define run(**inputs)')
    return h.hexdigest()

class Gateway(ThreadingHTTPServer):
    def __init__(self,workspace,records,task,shapes=None):
        super().__init__(('127.0.0.1',0),Handler)
        self.workspace=workspace.resolve();self.records=records;records.mkdir(parents=True,exist_ok=True)
        self.task=task;self.shapes=shapes;self.lock=threading.Lock();self.identities={}

def queue_state(file,**updates):
    try:value=json.loads(file.read_text())
    except (OSError,ValueError):value={'cumulative_wait_s':0.0,'queued_at':None}
    value.update(updates);temp=file.with_suffix('.tmp');temp.write_text(json.dumps(value));temp.replace(file)
    return value

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        try:
            if self.path not in ('/evaluate','/profile'):raise ValueError('Unknown endpoint')
            n=int(self.headers.get('Content-Length','0'))
            if n>4096:raise ValueError('Request too large')
            req=json.loads(self.rfile.read(n));server=self.server
            source=(server.workspace/req.get('candidate','candidate')).resolve()
            if not source.is_relative_to(server.workspace) or not source.is_dir():raise ValueError('Invalid candidate path')
            mode=self.path[1:];shapes=server.shapes
            if mode=='profile':
                selected=req.get('shape') or (shapes[0] if shapes else None)
                if shapes and selected not in shapes:raise ValueError('Profile shape is outside this session task')
                shapes=[selected] if selected else None
            # One outstanding request per session. Freeze source before any GPU wait.
            if not server.lock.acquire(blocking=False):raise ValueError('One pending evaluator request per session; wait for its result before submitting again')
            try:
                stamp=f'{time.time_ns()}-{uuid.uuid4().hex[:8]}'
                record=server.records/stamp;record.mkdir()
                digest=snapshot(source,record/'source')
                if digest not in server.identities:server.identities[digest]=len(server.identities)+1
            except Exception:
                server.lock.release();raise
            try:
              with open(ROOT/'gpu.lock','a') as lock:
                queued_at=time.time();prior=queue_state(server.records/'queue.json',queued_at=queued_at)
                fcntl.flock(lock,fcntl.LOCK_EX)
                acquired=time.time();queue_wait=acquired-queued_at
                queue_state(server.records/'queue.json',queued_at=None,cumulative_wait_s=prior['cumulative_wait_s']+queue_wait)
                meta={'id':stamp,'mode':mode,'task':server.task,'source_sha256':digest,'candidate_index':server.identities[digest],'started_at':time.time(),'queued_at':queued_at,'gpu_acquired_at':acquired,'queue_wait_s':queue_wait}
                (record/'meta.json').write_text(json.dumps(meta,indent=2))
                cmd=[sys.executable,str(ROOT/'evaluate.py'),'--task',server.task,'--candidate',str(record/'source/candidate.py'),'--output',str(record/'result.json'),'--mode',mode]
                if shapes:cmd+=['--shapes',','.join(shapes)]
                if mode=='profile':
                    cmd=['ncu','--profile-from-start','off','--target-processes','all','--set','basic','--launch-count','8','--force-overwrite','--export',str(record/'profile')]+cmd
                with (record/'process.log').open('w') as log:
                    rc=run_group(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=600)
                result=json.loads((record/'result.json').read_text()) if (record/'result.json').exists() else {'all_pass':False,'error':(record/'process.log').read_text()[-5000:]}
                result.update(meta);result['returncode']=rc;result['finished_at']=time.time()
                if rc:result['all_pass']=False
                if mode=='profile' and (record/'profile.ncu-rep').exists():
                    with (record/'profile.csv').open('w') as f:subprocess.run(['ncu','--import',str(record/'profile.ncu-rep'),'--csv','--page','details'],stdout=f,stderr=subprocess.STDOUT,timeout=60)
                    # Agent sees the raw profiler outputs, reference source remains outside workspace.
                    visible=server.workspace/'profiles'/stamp;visible.mkdir(parents=True,exist_ok=True)
                    for name in ('profile.csv','profile.ncu-rep','process.log'):shutil.copy2(record/name,visible/name)
                    result['profile_directory']=str(visible.relative_to(server.workspace))
                (record/'record.json').write_text(json.dumps(result,indent=2))
                with (server.records/'events.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
            finally:
                server.lock.release()
            payload=json.dumps(result).encode();self.send_response(200)
        except Exception as exc:
            payload=json.dumps({'error':str(exc)}).encode();self.send_response(400)
        self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(payload)

if __name__=='__main__':
    install_cleanup()
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--records',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--shapes');p.add_argument('--port-file',type=Path,required=True);a=p.parse_args()
    server=Gateway(a.workspace,a.records,a.task,a.shapes.split(',') if a.shapes else None);a.port_file.write_text(str(server.server_port));server.serve_forever()
