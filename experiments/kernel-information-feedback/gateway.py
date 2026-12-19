"""Trusted evaluation service: same collection, controlled delivery. Linux only."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingMixIn,UnixStreamServer
import argparse,fcntl,hashlib,hmac,json,os,re,secrets,socket,stat,sys,threading,time,uuid
from client import UnixHTTPConnection,atomic_json_at,read_json_at
from policy import canonical_metrics,information_packet,public_evaluation,flatten_grouped,grouped_packet,raw_packet
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'justgoal-fixed-eval'))
from process_control import run_group,install_cleanup
EXT={'.py','.cu','.cuh','.h','.hpp','.cpp','.c','.json','.toml','.txt'}
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf8');tmp.replace(path)
def snapshot(source,dest):
    if source.is_symlink():raise ValueError('Symlink rejected')
    total=0;h=hashlib.sha256()
    for p in sorted(source.rglob('*')):
        if p.is_symlink():raise ValueError('Symlink rejected')
        if not p.is_file() or p.suffix not in EXT or '__pycache__' in p.parts:continue
        data=p.read_bytes();total+=len(data)
        if len(data)>10*1024**2 or total>30*1024**2:raise ValueError('Source exceeds limit')
        rel=p.relative_to(source);h.update(rel.as_posix().encode()+b'\0'+data+b'\0')
        target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    if not (dest/'candidate.py').exists():raise ValueError('candidate.py required')
    return h.hexdigest()

class Gateway(ThreadingMixIn,UnixStreamServer):
    daemon_threads=False
    def __init__(self,workspace,records,config,job):
        self.workspace=workspace.resolve();self.records=records;records.mkdir(parents=True,exist_ok=True)
        self.config=config;self.job=job;self.mutex=threading.Lock();self.capability=secrets.token_urlsafe(32)
        self.profile_cache={};self.source_ids={};self.queue_total=0.0;self.profile_total=0.0
        self.ipc_fd=None;self.bridge_stop=threading.Event();self.bridge_thread=None;self.bridge_connection=None
        self.socket_path=self.workspace/'.evaluator.sock'
        # Linux pathname sockets have a 108-byte address limit. Access the same
        # workspace socket through a short directory-fd path, without chdir.
        self.socket_dir_fd=os.open(self.workspace,os.O_RDONLY|os.O_DIRECTORY)
        if self.socket_path.exists() or self.socket_path.is_symlink():
            os.close(self.socket_dir_fd)
            raise RuntimeError('Evaluator socket already exists; inspect stale workspace')
        address=f'/proc/self/fd/{self.socket_dir_fd}/.evaluator.sock'
        try:
            super().__init__(address,Handler)
            os.chmod(self.socket_path,0o600)
            self.socket_inode=self.socket_path.stat().st_ino
            ipc=self.workspace/'.evaluator-ipc';ipc.mkdir(mode=0o700,exist_ok=True)
            self.ipc_fd=os.open(ipc,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            self.bridge_thread=threading.Thread(target=self.file_bridge,daemon=True,name='evaluator-file-bridge')
            self.bridge_thread.start()
        except Exception:
            if self.socket_dir_fd is not None:
                os.close(self.socket_dir_fd);self.socket_dir_fd=None
            raise
    def file_bridge(self):
        handled=set()
        while not self.bridge_stop.is_set():
            for name in sorted(os.listdir(self.ipc_fd)):
                if not re.fullmatch(r'[0-9a-f]{32}\.request\.json',name) or name in handled:continue
                if self.bridge_stop.is_set():break
                handled.add(name);connection=None
                try:
                    request=read_json_at(self.ipc_fd,name,4096)
                    if not isinstance(request,dict) or set(request)!={'candidate','capability'}:raise ValueError('Invalid request fields')
                    if not all(isinstance(request[key],str) for key in request):raise ValueError('Invalid request values')
                    connection=UnixHTTPConnection(self.socket_path)
                    self.bridge_connection=connection
                    connection.request('POST','/evaluate',body=json.dumps({'candidate':request['candidate']}).encode(),headers={'Content-Type':'application/json','X-Session-Capability':request['capability']})
                    response=connection.getresponse();result={'status':response.status,'body':json.loads(response.read())}
                except (ValueError,OSError):result={'status':400,'body':{'error':'Invalid IPC request'}}
                except Exception:result={'status':500,'body':{'error':'evaluator_internal_error'}}
                finally:
                    if connection is not None:connection.close()
                    self.bridge_connection=None
                if not self.bridge_stop.is_set():
                    atomic_json_at(self.ipc_fd,name.replace('.request.json','.response.json'),result)
                try:os.unlink(name,dir_fd=self.ipc_fd)
                except FileNotFoundError:pass
            self.bridge_stop.wait(.05)
    def stop_bridge(self):
        self.bridge_stop.set();connection=self.bridge_connection
        if connection is not None and connection.sock is not None:
            try:connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:pass
    def shutdown(self):
        self.stop_bridge();super().shutdown()
    def server_close(self):
        self.stop_bridge()
        super().server_close()
        if self.bridge_thread is not None:self.bridge_thread.join(timeout=5)
        if self.ipc_fd is not None:
            os.close(self.ipc_fd);self.ipc_fd=None
        try:
            current=self.socket_path.lstat()
            if stat.S_ISSOCK(current.st_mode) and current.st_ino==getattr(self,'socket_inode',None):
                self.socket_path.unlink()
        except FileNotFoundError:pass
        finally:
            if getattr(self,'socket_dir_fd',None) is not None:
                os.close(self.socket_dir_fd);self.socket_dir_fd=None
    def queue(self,start=None):write(self.records/'queue.json',{'queued_monotonic':start,'cumulative_wait_s':self.queue_total,'profile_seconds':self.profile_total})

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        s=self.server;locked=False
        try:
            if self.path!='/evaluate':raise ValueError('Endpoint not allowed')
            if not hmac.compare_digest(self.headers.get('X-Session-Capability',''),s.capability):raise ValueError('Unauthorized session')
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=4096:raise ValueError('Invalid request length')
            request=json.loads(self.rfile.read(n))
            if set(request)!={'candidate'}:raise ValueError('Only candidate path may be specified')
            requested=s.workspace/request['candidate']
            if requested.is_symlink():raise ValueError('Symlink rejected')
            source=requested.resolve()
            if not source.is_relative_to(s.workspace) or not source.is_dir():raise ValueError('Invalid candidate path')
            locked=s.mutex.acquire(blocking=False)
            if not locked:raise ValueError('One pending request per session')
            ident=str(time.time_ns())+'-'+uuid.uuid4().hex[:8];record=s.records/ident;record.mkdir()
            digest=snapshot(source,record/'source');s.source_ids.setdefault(digest,len(s.source_ids)+1)
            # Explicit global lock shared with the earlier evaluator, never ROOT/gpu.lock.
            with Path(s.config['global_gpu_lock']).open('a') as gpu:
                queued=time.monotonic();s.queue(queued);fcntl.flock(gpu,fcntl.LOCK_EX)
                acquired=time.monotonic();wait=acquired-queued;s.queue_total+=wait;s.queue()
                command=[sys.executable,str(ROOT.parent/'justgoal-fixed-eval/evaluate.py'),'--task',s.job['task'],'--shapes',s.job['shape'],'--candidate',str(record/'source/candidate.py'),'--output',str(record/'evaluation.json')]
                with (record/'evaluation.log').open('w') as log:rc=run_group(command,stdout=log,stderr=log,timeout=600)
                result=json.loads((record/'evaluation.json').read_text()) if (record/'evaluation.json').exists() else {'all_pass':False,'error':(record/'evaluation.log').read_text(errors='replace')[-16000:]}
                result.update(id=ident,source_sha256=digest,returncode=rc)
                if rc and rc!=124 and 'candidate.py' in result.get('error',''):result['error_kind']='candidate_execution'
                if rc:result['all_pass']=False
                profile={'status':'not_collected_incorrect','metrics':[]}
                if result.get('all_pass'):
                    if digest in s.profile_cache:profile=s.profile_cache[digest]
                    else:
                        begin=time.monotonic();settings=s.config['profiling']
                        ncu=['ncu','--profile-from-start','off','--target-processes','all','--launch-count',str(settings['launch_cap']),'--force-overwrite','--export',str(record/'profile')]
                        for section in settings['sections']:ncu+=['--section',section]
                        profile_command=command.copy();profile_command[-1]=str(record/'profile-evaluation.json');profile_command+=['--mode','profile']
                        with (record/'profile.log').open('w') as log:code=run_group(ncu+profile_command,stdout=log,stderr=log,timeout=settings['timeout_seconds'])
                        profile={'status':'collection_failed','metrics':[],'returncode':code,'launch_cap':settings['launch_cap'],'coverage':'at_most_launch_cap; pilot must establish adequacy'}
                        if code==0 and (record/'profile.ncu-rep').exists():
                            with (record/'profile.csv').open('w') as log:export=run_group(['ncu','--import',str(record/'profile.ncu-rep'),'--csv','--page','details'],stdout=log,stderr=log,timeout=60)
                            if export==0:
                                try:
                                    metrics=canonical_metrics((record/'profile.csv').read_text(errors='replace'))
                                    assert flatten_grouped(grouped_packet(metrics))==metrics
                                    if len(raw_packet(metrics).encode())>settings['canonical_csv_max_bytes']:
                                        profile.update(status='oversize_withheld',metrics=[],withheld_row_count=len(metrics))
                                    else:profile.update(status='collected' if metrics else 'empty_metrics',metrics=metrics)
                                except ValueError:profile['status']='invalid_metric_report'
                        elapsed=time.monotonic()-begin;s.profile_total+=elapsed;s.queue();profile['collection_seconds']=elapsed
                        s.profile_cache[digest]=profile
                write(record/'private.json',{'evaluation':result,'profile':profile,'arm':s.job['arm'],'queue_wait_s':wait,'gpu_acquired_monotonic':acquired,'finished_monotonic':time.monotonic()})
                visible=public_evaluation(result);visible['diagnostics']=information_packet(s.job['arm'],profile['metrics'],profile['status'])
                write(record/'visible.json',visible)
                event={'id':ident,'source_sha256':digest,'candidate_index':s.source_ids[digest],'all_pass':result.get('all_pass',False),'speedup':result.get('speedup'),'profile_status':profile['status'],'finished_at':time.time(),'queue_wait_s':wait}
                with (s.records/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            self.send_response(200);body=json.dumps(visible).encode()
        except (ValueError,KeyError,TypeError) as exc:
            self.send_response(400);body=json.dumps({'error':str(exc)}).encode()
        except Exception:
            # Internal exception paths and reports remain private.
            self.send_response(500);body=b'{"error":"evaluator_internal_error"}'
        finally:
            if locked:s.mutex.release()
        self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)

if __name__=='__main__':
    install_cleanup();p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--records',type=Path,required=True);a=p.parse_args()
    config=json.loads((ROOT/'study.json').read_text());job=next(j for j in config['jobs'] if j['id']==a.job)
    server=Gateway(a.workspace,a.records,config,job)
    write(a.workspace/'.evaluator.json',{'transport':'file','socket':'.evaluator.sock','capability':server.capability});os.chmod(a.workspace/'.evaluator.json',0o600)
    try:server.serve_forever()
    finally:server.server_close()
