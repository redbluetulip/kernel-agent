"""Only the evaluation endpoint is exposed in the controlled study."""
import argparse,http.client,json,os,socket,stat,time,uuid
from pathlib import Path

class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self,path,timeout=86400):
        super().__init__('localhost',timeout=timeout)
        self.path=Path(path)
    def connect(self):
        # Keep long experiment directory names out of the AF_UNIX sockaddr.
        directory=os.open(self.path.parent,os.O_RDONLY|os.O_DIRECTORY)
        connection=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        try:
            connection.settimeout(self.timeout)
            connection.connect(f'/proc/self/fd/{directory}/{self.path.name}')
            self.sock=connection
        except Exception:
            connection.close();raise
        finally:os.close(directory)

def atomic_json_at(directory,name,value):
    data=json.dumps(value).encode();temporary=uuid.uuid4().hex+'.tmp'
    fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=directory)
    try:
        with os.fdopen(fd,'wb') as file:file.write(data)
        os.replace(temporary,name,src_dir_fd=directory,dst_dir_fd=directory)
    finally:
        try:os.unlink(temporary,dir_fd=directory)
        except FileNotFoundError:pass

def read_json_at(directory,name,limit):
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=directory)
    with os.fdopen(fd,'rb') as file:
        metadata=os.fstat(file.fileno())
        if not stat.S_ISREG(metadata.st_mode) or not 0<metadata.st_size<=limit:raise ValueError('Invalid IPC file')
        data=file.read(limit+1)
        if len(data)>limit:raise ValueError('IPC message exceeds limit')
        return json.loads(data)

def file_evaluate(workspace,info,candidate):
    payload={'capability':info['capability'],'candidate':candidate}
    if len(json.dumps(payload).encode())>4096:raise ValueError('Request exceeds 4096 bytes')
    directory=os.open(workspace/'.evaluator-ipc',os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    ident=uuid.uuid4().hex;request=ident+'.request.json';response=ident+'.response.json'
    try:
        atomic_json_at(directory,request,payload);deadline=time.monotonic()+86400
        while time.monotonic()<deadline:
            try:result=read_json_at(directory,response,8000000)
            except FileNotFoundError:time.sleep(.1);continue
            os.unlink(response,dir_fd=directory)
            return result['status'],result['body']
        raise TimeoutError('Evaluator response timed out')
    finally:os.close(directory)

def emit_feedback(workspace,status,body):
    if status==200 and isinstance(body.get('id'),str):
        # Persist the complete public response when a shell tool truncates stdout.
        name='feedback-'+''.join(c for c in body['id'] if c.isalnum() or c=='-')+'.json'
        folder=os.open(workspace,os.O_RDONLY|os.O_DIRECTORY)
        try:atomic_json_at(folder,name,body)
        finally:os.close(folder)
        body={'full_feedback_file':name,**body}
    print(json.dumps(body,ensure_ascii=False,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['evaluate']);p.add_argument('candidate',nargs='?',default='candidate');a=p.parse_args()
    workspace=Path(__file__).resolve().parent
    info=json.loads((workspace/'.evaluator.json').read_text())
    if info.get('transport')=='file':
        status,body=file_evaluate(workspace,info,a.candidate)
        emit_feedback(workspace,status,body)
        if status!=200:raise SystemExit(1)
        return
    if info.get('transport','unix')!='unix':raise ValueError('Unexpected evaluator transport')
    if info['socket']!='.evaluator.sock':raise ValueError('Unexpected evaluator socket')
    connection=UnixHTTPConnection(workspace/info['socket'])
    try:
        connection.request('POST','/evaluate',body=json.dumps({'candidate':a.candidate}).encode(),headers={'Content-Type':'application/json','X-Session-Capability':info['capability']})
        response=connection.getresponse();body=json.loads(response.read())
        emit_feedback(workspace,response.status,body)
        if response.status!=200:raise SystemExit(1)
    finally:connection.close()
if __name__=='__main__':main()
