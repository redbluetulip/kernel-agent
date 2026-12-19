"""Extend GDN with the three original JustGoal single-shape workloads, without resizing."""
from pathlib import Path
import hashlib,json,urllib.request
from prepare_data import SRC,HERE

def main():
    root=HERE/'data';folder=root/'gdn_fwd'
    provenance=json.loads((root/'provenance.json').read_text())
    commit=provenance['flashinfer_trace_commit']
    name='gdn_prefill_qk4_v8_d128_k_last'
    rows=[json.loads(x)['workload'] for x in (SRC/'workloads/gdn'/f'{name}.jsonl').read_text().splitlines()]
    shapes={}
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for label,t,n in [('t30_n1',30,1),('t5709_n2',5709,2),('t8192_n20',8192,20)]:
        selected=[r for r in rows if r['axes']['total_seq_len']==t and r['axes']['num_seqs']==n]
        assert selected,label
        for row in selected:
            for item in row['inputs'].values():
                if item['type']!='safetensors':continue
                rel=item['path'].removeprefix('./');target=folder/Path(rel).name
                if not target.exists():
                    with opener.open(f'https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/resolve/{commit}/{rel}',timeout=180) as resp:target.write_bytes(resp.read())
                assert not target.read_bytes().startswith(b'version https://git-lfs')
                item['local_file']=target.name
        shapes[label]=selected;print(label,len(selected),flush=True)
    (folder/'shapes.json').write_text(json.dumps(shapes,indent=2))
    provenance['tasks']['gdn_fwd']['shapes']={s:{'axes':r[0]['axes'],'workload_uuids':[v['uuid'] for v in r]} for s,r in shapes.items()}
    provenance['tasks']['gdn_fwd']['files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}
    (root/'provenance.json').write_text(json.dumps(provenance,indent=2))
if __name__=='__main__':main()
