"""Fetch pinned benchmark definitions and small captured inputs; no solution kernels."""
from pathlib import Path
import hashlib, json, shutil, subprocess, urllib.request

HERE=Path(__file__).resolve().parent
SRC=Path(r'/path/to/sources/flashinfer-trace-prep')
JUST=Path(r'/path/to/sources/justgoal-preparation-source')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=HERE/'data';dest.mkdir(exist_ok=True)
    commit=subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    tasks={
      'gdn_fwd':('gdn','gdn_prefill_qk4_v8_d128_k_last',lambda a:a['total_seq_len']==30 and a['num_seqs']==1,'t30_n1'),
      'dsa_decode_fwd':('dsa_paged','dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64',lambda a:a['num_tokens']==2,'t2_topk2048'),
    }
    manifest={'flashinfer_trace_commit':commit,'justgoal_commit':subprocess.check_output(['git','-C',str(JUST),'rev-parse','HEAD'],text=True).strip(),'tasks':{}}
    for task,(family,name,select,label) in tasks.items():
        folder=dest/task;folder.mkdir(exist_ok=True)
        definition=json.loads((SRC/'definitions'/family/(name+'.json')).read_text())
        rows=[json.loads(x)['workload'] for x in (SRC/'workloads'/family/(name+'.jsonl')).read_text().splitlines()]
        rows=[x for x in rows if select(x['axes'])]
        assert rows
        (folder/'definition.json').write_text(json.dumps(definition,indent=2),encoding='utf-8')
        for row in rows:
            for item in row['inputs'].values():
                if item['type']!='safetensors':continue
                rel=item['path'].removeprefix('./');target=folder/Path(rel).name
                if not target.exists():
                    url=f'https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/resolve/{commit}/{rel}'
                    with opener.open(url,timeout=90) as response:target.write_bytes(response.read())
                assert not target.read_bytes().startswith(b'version https://git-lfs')
                item['local_file']=target.name
        (folder/'workloads.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        manifest['tasks'][task]={'justgoal_shape':label,'definition':name,'axes':rows[0]['axes'],'workload_uuids':[r['uuid'] for r in rows],'files':{p.name:sha(p) for p in folder.iterdir()}}
        print(task,len(rows),'workloads',flush=True)
    (dest/'provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    shutil.copy2(SRC/'README.md',dest/'FlashInfer-Trace-README.md')
if __name__=='__main__':main()
