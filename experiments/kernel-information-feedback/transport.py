from pathlib import Path
import os,signal,subprocess,shutil,json,queue,threading,time

def stop(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()

class AppServer:
    def __init__(self,folder,auth,command_prefix=None):
        raise RuntimeError("Historical live transport omitted from the public archive")

    def send(self,message):
        with self.lock:
            self.log.write(json.dumps({'direction':'client','time':time.time(),'message':message})+'\n');self.log.flush()
            self.proc.stdin.write(json.dumps(message)+'\n');self.proc.stdin.flush()

    def call(self,method,params,timeout=120):
        with self.lock:self.counter+=1;ident=self.counter;result=queue.Queue();self.pending[ident]=result
        self.send({'id':ident,'method':method,'params':params})
        try:response=result.get(timeout=timeout)
        except queue.Empty:raise TimeoutError(f'app-server request timed out: {method}')
        finally:
            with self.lock:self.pending.pop(ident,None)
        if 'error' in response:raise RuntimeError(f'{method}: {response["error"]}')
        return response['result']

    def _read(self):
        for line in self.proc.stdout:
            try:message=json.loads(line)
            except ValueError:continue
            with self.lock:
                self.log.write(json.dumps({'direction':'server','time':time.time(),'message':message})+'\n');self.log.flush()
                pending=self.pending.get(message.get('id'))
            if 'method' not in message and pending is not None:pending.put(message)
            elif 'method' in message and 'id' in message:
                # A fixed unattended experiment must not silently approve an escalation.
                self.send({'id':message['id'],'error':{'code':-32601,'message':'Interactive approval/input is unavailable in this fixed experiment.'}})
                self.events.put(message)
            else:self.events.put(message)

    def close(self,auth):
        try:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:stop(self.proc)
            self.reader.join(timeout=5)
        finally:self.stderr.close();self.log.close()
