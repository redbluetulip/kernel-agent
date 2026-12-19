"""Passive sandbox-boundary recorder; never changes evaluator arguments/results."""
import ast, contextlib, datetime, hashlib, json, os, shutil, sys, time
from pathlib import Path

def identity(path):
    text = Path(path).read_text()
    try:
        text = ast.dump(ast.parse(text), include_attributes=False)
    except SyntaxError:
        pass
    return hashlib.sha256(text.encode()).hexdigest()

def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.replace(p)

class Tee:
    def __init__(self, stream, file): self.stream, self.file = stream, file
    def write(self, text): self.file.write(text); self.file.flush(); return self.stream.write(text)
    def flush(self): self.file.flush(); self.stream.flush()
    def __getattr__(self, key): return getattr(self.stream, key)

def run_capture(function, argv):
    root = os.environ.get('ATREX_TRIAL_AUDIT_ROOT')
    args = list(sys.argv[1:] if argv is None else argv)
    if not root:
        return function(argv)
    workspace_arg=next((a.split('=',1)[1] for a in args if a.startswith('--workspace=')),None)
    if '--workspace' in args:workspace_arg=args[args.index('--workspace')+1]
    ws = Path(workspace_arg or os.getcwd()).resolve()
    if not (ws/'kernel.py').is_file(): return function(argv)
    lane = os.environ.get('ATREX_TRIAL_AUDIT_LANE', 'unknown')
    out = Path(root)/'captures'/lane/f'{time.time_ns()}-{os.getpid()}'
    out.mkdir(parents=True)
    for name in ['kernel.py', 'solution.json']:
        if (ws/name).is_file(): shutil.copyfile(ws/name, out/name)
    kind = args[args.index('--kind')+1] if '--kind' in args else 'auto'
    row = dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               workspace=str(ws), argv=args, lane=lane, kind=kind,
               source_identity=identity(ws/'kernel.py'),
               kernel_sha256=hashlib.sha256((out/'kernel.py').read_bytes()).hexdigest(),
               is_evaluation=any('test_kernel.py' in arg for arg in args),
               episode_worker=(ws/'.atrex_long_horizon/journal.json').is_file(),
               correctness_only='--correctness-only' in args)
    journal_path=ws/'.atrex_long_horizon/journal.json'
    if journal_path.is_file():
        import subprocess
        journal=json.loads(journal_path.read_text())
        number=journal.get('episode');base=journal.get('base_commit')
        row['episode_number']=number
        row['episode_base_commit']=base
        if number is not None and base:
            snapshot=Path(root)/'episode-bases'/lane/f'e{int(number):04}'
            snapshot.mkdir(parents=True,exist_ok=True)
            for name in ['kernel.py','solution.json']:
                target=snapshot/name
                if target.exists():continue
                content=subprocess.run(['git','show',f'{base}:{name}'],cwd=ws,capture_output=True)
                if content.returncode==0:target.write_bytes(content.stdout)
            if (snapshot/'kernel.py').exists():
                row['episode_base_snapshot']=str(snapshot)
                row['episode_base_identity']=identity(snapshot/'kernel.py')
    write(out/'request.json', row)
    code = None
    try:
        with (out/'stdout.log').open('w') as stdout, (out/'stderr.log').open('w') as stderr:
            with contextlib.redirect_stdout(Tee(sys.stdout, stdout)), contextlib.redirect_stderr(Tee(sys.stderr, stderr)):
                code = function(argv)
        return code
    except BaseException as exc:
        row['exception'] = repr(exc)
        raise
    finally:
        row['exit_code'] = code
        row['finished_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        results = []
        for line in (out/'stdout.log').read_text().splitlines():
            if line.startswith('[test_kernel] RESULT_JSON='):
                try: results.append(json.loads(line.split('=', 1)[1]))
                except ValueError: pass
        row['result'] = results[-1] if results else None
        row['source_unchanged_during_command'] = row['kernel_sha256'] == hashlib.sha256((ws/'kernel.py').read_bytes()).hexdigest()
        write(out/'result.json', row)
