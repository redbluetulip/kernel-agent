"""Reference-only compatibility screen; retain original shapes and failure evidence."""
import gc, importlib.util, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
from common import B, ROOT, OPS, core

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

def worker(op,sid):
    # A user-requested phase switch is checked before touching the GPU. The
    # boundary guardian retires this idle worker and the old queue controller.
    handoff=core.read(ROOT/'handoff-request.json',{})
    if handoff:
        completed=[p for p in (ROOT/'tasks').glob('*/state.json') if core.read(p,{}).get('status')=='completed']
        if len(completed)>=handoff.get('completed_task_limit',10):
            core.write(ROOT/'handoff-worker-wait.json',dict(pid=os.getpid(),operator=op,shape_id=sid,at=core.now()))
            while True:time.sleep(2)
    import torch
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.manual_seed(12345)
    original=B/'atrex-bench/data'/op
    shape=json.loads((original/'shapes.json').read_text())[sid]
    row=dict(operator=op,shape_id=sid,shape=shape,passed=False)
    try:
        inp=module(original/'input.py','input_case');ref=module(original/'reference.py','reference_case')
        torch.cuda.reset_peak_memory_stats()
        inputs=inp._make_inputs(**(shape.get('input_kwargs') or {}))
        model=ref.Model(**(shape.get('init_kwargs') or {})).cuda().eval()
        start=time.monotonic()
        with torch.no_grad():output=model(**inputs)
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()
        row.update(passed=peak<=512*1024**2,peak_allocated_bytes=peak,elapsed_seconds=time.monotonic()-start)
        if not row['passed']:row['error']='Reference peak exceeds conservative 512 MiB subset threshold'
    except Exception as exc:row['error']=type(exc).__name__+': '+str(exc)
    print('SCREEN_RESULT='+json.dumps(row),flush=True)

def magnitude(value):
    if isinstance(value,dict):return sum(magnitude(v) for v in value.values())
    if isinstance(value,list):
        if all(isinstance(v,(int,float)) for v in value):return math.log1p(sum(abs(v) for v in value))
        return sum(magnitude(v) for v in value)
    if isinstance(value,(int,float)) and not isinstance(value,bool):return math.log1p(abs(value))
    return 0

def screen(op):
    manifest=core.read(ROOT/'shape-manifest.json',{})
    if op in manifest:return manifest[op]
    original=B/'atrex-bench/data'/op
    shapes=json.loads((original/'shapes.json').read_text())
    ids=sorted(shapes,key=lambda s:(magnitude(shapes[s]['input_kwargs']),int(s)))
    preferred=[ids[round(i*(len(ids)-1)/7)] for i in range(8)] if len(ids)>8 else ids
    order=list(dict.fromkeys(preferred+ids))
    rows=[];chosen=[]
    folder=ROOT/'compatibility'/op;folder.mkdir(parents=True,exist_ok=True)
    for sid in order:
        core.event('shape_screening',operator=op,shape_id=sid,selected=len(chosen),target_max=8)
        log=folder/f'shape-{sid}.log'
        try:
            with log.open('w') as f:
                p=subprocess.run([core.PY,str(Path(__file__).resolve()),'--worker',op,sid],
                    stdout=f,stderr=subprocess.STDOUT,timeout=60,env=os.environ.copy())
            results=[json.loads(line.split('=',1)[1]) for line in log.read_text().splitlines() if line.startswith('SCREEN_RESULT=')]
            row=results[-1] if results else dict(shape_id=sid,passed=False,error=f'Worker exit {p.returncode}; see raw log')
        except subprocess.TimeoutExpired:row=dict(shape_id=sid,passed=False,error='Reference preflight exceeded 60 seconds')
        rows.append(row)
        core.write(folder/'screen-progress.json',rows)
        if row['passed']:chosen.append(sid)
        if len(chosen)==8:break
        if 'ModuleNotFoundError:' in row.get('error','') or 'ImportError:' in row.get('error',''):
            break # Module availability is task-wide; retain the exact import error.
    record=dict(original_shape_count=len(shapes),selected_shape_ids=chosen,preflight=rows,
        status='eligible' if chosen else 'incompatible_with_local_subset',
        rule='At most 8 size-stratified original shapes, reference peak <=512MiB, per-process GPU allocator cap35%; omitted shapes are not all claimed incompatible')
    if chosen:
        dest=ROOT/'benchmark/data'/op;shutil.copytree(original,dest,dirs_exist_ok=True)
        (dest/'shapes.json').write_text(json.dumps({s:shapes[s] for s in chosen},indent=2))
        meta=json.loads((original/'metadata.json').read_text())
        if isinstance(meta.get('shapes'),dict):meta['shapes']={s:meta['shapes'][s] for s in chosen}
        (dest/'metadata.json').write_text(json.dumps(meta,indent=2))
    manifest[op]=record;core.write(ROOT/'shape-manifest.json',manifest)
    return record

if __name__=='__main__':
    if '--worker' in sys.argv:worker(sys.argv[-2],sys.argv[-1])
    else:
        for op in OPS:screen(op)
