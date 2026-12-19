import hashlib,json,shutil,datetime,sys
from pathlib import Path

BASE=Path('/path/to/runtime')
ROOT=BASE/'experiments/e1-shape-conflict-construction-20261105'
OLD=BASE/'experiments/local-kernel-information-astra-medium-20261104/frozen_evaluator'
SRC=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
ROOT.mkdir(exist_ok=True)
for d in ('code','frozen','records','analysis','qualification','candidates'):(ROOT/d).mkdir(exist_ok=True)
for p in SRC.glob('*.py'): shutil.copy2(p,ROOT/'code'/p.name)
if not (ROOT/'frozen/vendor/fla').exists():
    shutil.copytree(OLD/'vendor/fla',ROOT/'frozen/vendor/fla',ignore=shutil.ignore_patterns('__pycache__','.git'))
for name in ('baselines_gdn.py','tasks.py'):
    shutil.copy2(OLD/name,ROOT/'frozen'/name)
shutil.copy2(OLD/'data/gdn_fwd/definition.json',ROOT/'frozen/definition.json')
sys.path.insert(0,str(ROOT/'code'))
from workloads import shapes
from candidates import pool
protocol=dict(schema=1,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    purpose='E1 task construction only; no formal agent comparison',
    operator='gdn_prefill_qk4_v8_d128_k_last',device='RTX 4060 Laptop GPU 8GiB',
    data='32 synthetic equal-length shapes; same operator semantics, not captured JustGoal workloads',
    candidate_origin='Uniform FLA grid, independent of prior agent winners',
    fla_commit='cf9f520fcfef873534132e65e61e12d36b77ab62',
    candidates=pool(),shapes=shapes(),discovery_seeds=[0,1],validation_seed=17,
    discovery_rounds=3,validation_rounds=3,samples_per_round=9,graph_calls_per_sample=8,
    timing='CUDA graph steady-state full operator including gate preprocessing/casts; no host dispatch/allocation latency; no cold-cache claim',
    timing_randomization='randomized candidate order within randomized shape/round order; discovery seed 1105, validation 1106',
    correctness='All outputs and final states, finite, exact shapes/dtypes; BF16 atol .01 rtol .02; FP32 atol .0002 rtol .002; input mutation forbidden',
    oracle='FP64 batched alternate algebra; official reference crosscheck at four anchors',
    exclusions='Keep errors/timeouts/incorrect candidates in records; rank only common complete passing candidates, no infinity imputation',
    measures=['Spearman rank conflict D','best shared candidate log regret C1','exact portfolio regret C2/C4'],
    shape_counts=[2,8],dispatch_allowed=True,
    matching='within operator; match distributions of log(total tokens), log(sequence count), log(sequence length), baseline latency, headroom; report imbalance; no forced classification',
    baseline='FLA recurrent official default BV8/warps1/fused; chunk fp32 also qualified; reference is not a speed baseline',
    validation='Freeze proposed sets before new timings, seed17 correctness; heldout configurations excluded from discovery selection',
    limitations=['Candidate-conditioned proxy','One operator and synthetic input distribution','Overlapping sets not independent','No causal or harness-advantage inference at construction stage'],
    gpu_lock=str(BASE/'experiments/local-justgoal-fixed-eval-20261103/gpu.lock'),
    formal_agent_runs_started=False)
path=ROOT/'protocol.json'
if not path.exists():path.write_text(json.dumps(protocol,indent=2))
for c in pool():
    (ROOT/'candidates'/f"{c['id']}.py").write_text('from candidates import make\nCONFIG = '+repr(c)+'\nrun = make(CONFIG)\n')
manifest={str(p.relative_to(ROOT)):sha(p) for d in ['code','frozen','candidates'] for p in (ROOT/d).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
(ROOT/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
print(ROOT, 'sources',len(manifest),'shapes',len(shapes()),'candidates',len(pool()))
