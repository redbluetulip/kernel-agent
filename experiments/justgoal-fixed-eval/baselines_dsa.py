"""Public agent-generated DSA baselines, NOT an official library/SOTA claim.

Unmodified upstream code in vendor/dsa_public, Apache-2.0:
https://github.com/Dogacel/auto-gpu-kernel
commit db02153a64f0edf9d428f91a241d5cca2ddef9dd.
Only output allocation/interface adaptation is done here. No tuned parameters.
The final implementation is restricted to T<=2 to avoid its cross-CTA spin barrier.
Both upstream versions assume valid sparse indices precede a suffix of -1 padding;
the probe verifies this property for the selected official workload.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parent
NAMES=('public_dsa_final','public_dsa_exp8')
SOURCE_COMMIT='db02153a64f0edf9d428f91a241d5cca2ddef9dd'

@lru_cache(None)
def _load(name):
    file={'public_dsa_final':'final.py','public_dsa_exp8':'exp8.py'}[name]
    spec=importlib.util.spec_from_file_location(name,ROOT/'vendor/dsa_public'/file)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def get(name='public_dsa_final'):
    if name not in NAMES:raise KeyError(name)
    mod=_load(name)
    @torch.no_grad()
    def fn(q_nope,q_pe,ckv_cache,kpe_cache,sparse_indices,sm_scale):
        if name=='public_dsa_final' and q_nope.shape[0]>2:
            raise ValueError('public_dsa_final is qualified only for T<=2 on this Ada host')
        output=torch.empty_like(q_nope)
        lse=torch.empty(q_nope.shape[:2],device=q_nope.device,dtype=torch.float32)
        mod.kernel(q_nope,q_pe,ckv_cache,kpe_cache,sparse_indices,sm_scale,output,lse)
        return output,lse
    return fn

def run(**inputs):
    return get('public_dsa_final')(**inputs)
