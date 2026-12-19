import json,shutil,hashlib,datetime
from pathlib import Path
BASE=Path('/path/to/runtime/experiments')
OLD=BASE/'e1-shape-conflict-construction-20261105'
ROOT=BASE/'e1-shape-conflict-construction-20261105-timing-v2'
SRC=Path(__file__).resolve().parent
ROOT.mkdir(exist_ok=True)
for directory in ['code','frozen','candidates']:
    shutil.copytree(OLD/directory,ROOT/directory,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for d in ['records','qualification','analysis']:(ROOT/d).mkdir(exist_ok=True)
shutil.copy2(SRC/'timing_v2.py',ROOT/'code/timing_v2.py')
shutil.copy2(SRC/'prepare_v2.py',ROOT/'code/prepare_v2.py')
text=(ROOT/'code/measure.py').read_text()
start=text.index('def graph(fn,x):');end=text.index('@torch.no_grad()',start)
text=text[:start]+'from timing_v2 import graph,warm\n\n'+text[end:]
text=text.replace("choices=['smoke','discovery','validation']","choices=['smoke','pilot','discovery','validation']")
text=text.replace("elif phase=='discovery':configs=", "elif phase=='pilot':\n        rows=[s for s in rows if s['id'] in ['gdn_n1_l8','gdn_n1_l32','gdn_n2_l32','gdn_n8_l1024']]\n        configs=[c for c in configs if c['id'] in ['rec_bv4_w1_fused','rec_bv8_w1_fused','rec_bv16_w1_fused','rec_bv64_w2_fused']]\n    elif phase=='discovery':configs=")
text=text.replace("g,_=graphs[cid];g.replay();torch.cuda.synchronize();samples=[]", "g,_,calls=graphs[cid];warmup=warm(g,.10);samples=[]")
text=text.replace('start.elapsed_time(end)*1000/8','start.elapsed_time(end)*1000/calls')
text=text.replace('r=dict(round=ri,order=order_idx,samples_us=samples,', 'r=dict(round=ri,order=order_idx,graph_calls=calls,warmup=warmup,samples_us=samples,')
(ROOT/'code/measure.py').write_text(text)
text=(ROOT/'code/evaluate_task.py').read_text().replace('from measure import graph,write','from measure import graph,write\nfrom timing_v2 import warm')
text=text.replace('g,y=graph(mod.run,x);samples=[]','g,y,calls=graph(mod.run,x);warm(g,.10);samples=[]')
text=text.replace('a.elapsed_time(b)*1000/8','a.elapsed_time(b)*1000/calls')
(ROOT/'code/evaluate_task.py').write_text(text)
text=(ROOT/'code/report.py').read_text().replace('每个样本8次CUDA Graph内完整算子调用','每个样本使用自适应次数CUDA Graph调用（目标约2ms，1–256次）；每个候选计时块前持续预热至少100ms')
text=text.replace("'## 测量协议','',", "'## 测量协议','', '- 本版为 timing-v2：原版因短kernel空闲降频、较大轮间CV而被拒绝用于正式冲突划分；原始目录与数据均保留。仅修正计时，不依据Agent结果更改候选或shape。',")
(ROOT/'code/report.py').write_text(text)
text=(ROOT/'code/finish.py').read_text().replace('e1-shape-conflict-construction-20261105','e1-shape-conflict-construction-20261105-timing-v2')
(ROOT/'code/finish.py').write_text(text)
protocol=json.loads((OLD/'protocol.json').read_text())
protocol.update(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),revision='timing-v2',
    previous_version=str(OLD),previous_version_rejected_reason='DVFS: short kernels measured at 240-900MHz vs long work at 2400MHz; validation median round CV16%, p95 55%; 2-shape performance contrast disappeared',
    timing='Adaptive CUDA graph ~2ms (1-256 full-operator calls), sustained warmup >=100ms per measured block, 80ms probe warmup; normalize by actual graph calls; steady-state not cold-cache or host overhead',
    graph_calls_per_sample='adaptive_1_to_256_target_2ms',warmup_seconds_per_block=.10,
    timing_quality_gate='Report round median CV and p95; investigate median CV >5% or p95 >15% before classifying tasks')
(ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
rules=json.loads((OLD/'analysis/selection-rules.json').read_text())
rules.update(timing_revision='same matching/contrast thresholds; new warmed matrix',frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(ROOT/'analysis/selection-rules.json').write_text(json.dumps(rules,indent=2))
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for d in ['code','frozen','candidates'] for p in (ROOT/d).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
(ROOT/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
(ROOT/'analysis-code-manifest.json').write_text(json.dumps({n:manifest['code/'+n] for n in ['analyze.py','report.py','evaluate_task.py','finish.py']},indent=2))
(OLD/'measurement-rejected.json').write_text(json.dumps(dict(status='rejected_for_task_classification',reason=protocol['previous_version_rejected_reason'],replacement=str(ROOT)),indent=2))
print(ROOT)
