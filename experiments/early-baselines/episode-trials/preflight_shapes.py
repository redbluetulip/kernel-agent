"""Select eight size-stratified original shapes per operator; verify reference on GPU."""
import gc, importlib.util, json, math, shutil, sys, time
from pathlib import Path
import torch

BASE = Path('/path/to/runtime')
ROOT = BASE/'experiments/local-episode-trials-20261028'
OPS = ['silu_and_mul', 'fused_add_rms_norm', 'linear_sigmoid_mul']

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value

def size(op, kwargs):
    if op == 'silu_and_mul': return math.prod(kwargs['shape'])*2*10
    t, h = kwargs['token_count'], kwargs['hidden_size']
    if op == 'linear_sigmoid_mul':
        o = kwargs['out_features']; return 2*(t*h+h*o+t*o*8)
    return t*h*2*12

def main():
    manifest = {}
    for op in OPS:
        original = BASE/'atrex-bench/data'/op
        shapes = json.loads((original/'shapes.json').read_text())
        # Conservative 512 MiB working-set estimate before executing; sample across sizes.
        eligible = sorted([k for k, v in shapes.items() if size(op, v['input_kwargs']) <= 512*1024**2], key=lambda k:(size(op, shapes[k]['input_kwargs']), int(k)))
        chosen = [eligible[round(i*(len(eligible)-1)/7)] for i in range(8)] if len(eligible)>8 else eligible
        ref = module(original/'reference.py', 'ref_'+op)
        inp = module(original/'input.py', 'inp_'+op)
        rows = []
        for sid in chosen:
            torch.manual_seed(12345)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            row = dict(shape_id=sid, shape=shapes[sid], estimated_working_bytes=size(op, shapes[sid]['input_kwargs']))
            try:
                inputs = inp._make_inputs(**shapes[sid]['input_kwargs'])
                model = ref.Model(**(shapes[sid].get('init_kwargs') or {})).cuda()
                start = time.monotonic()
                with torch.no_grad(): output = model(**inputs)
                torch.cuda.synchronize()
                row.update(passed=True, elapsed_seconds=time.monotonic()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
                def finite(x):
                    if isinstance(x, torch.Tensor): return bool(torch.isfinite(x).all())
                    if isinstance(x, (list,tuple)): return all(map(finite,x))
                    if isinstance(x,dict): return all(map(finite,x.values()))
                    return True
                row['finite'] = finite(output)
                row['passed'] = row['finite'] and row['peak_allocated_bytes'] < 2*1024**3
                del inputs, model, output
            except Exception as exc: row.update(passed=False,error=repr(exc))
            rows.append(row)
            print(json.dumps({'operator':op,**row}), flush=True)
        selected = [r['shape_id'] for r in rows if r['passed']]
        if len(selected)<4: raise RuntimeError('Insufficient compatible shapes: '+op)
        dest = ROOT/'benchmark/data'/op
        shutil.copytree(original, dest, dirs_exist_ok=True)
        (dest/'shapes.json').write_text(json.dumps({s:shapes[s] for s in selected},indent=2))
        meta = json.loads((original/'metadata.json').read_text())
        if isinstance(meta.get('shapes'),dict): meta['shapes']={s:meta['shapes'][s] for s in selected}
        (dest/'metadata.json').write_text(json.dumps(meta,indent=2))
        manifest[op] = dict(original_shape_count=len(shapes), eligible_under_memory_estimate=eligible,
                            selected_shape_ids=selected, preflight=rows,
                            excluded_reason='Conservative working-set filter and size-stratified subsampling to eight; omitted shapes are not claimed incompatible.')
    (ROOT/'shape-manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
