"""Thin full-operator wrappers around pinned, unmodified FLA kernels."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor/fla'))

@torch.no_grad()
def recurrent(q,k,v,state,A_log,a,dt_bias,b,cu_seqlens,scale):
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    y,s=fused_recurrent_gated_delta_rule(q=q[None],k=k[None],v=v[None],g=a[None],beta=b[None],
        scale=scale,initial_state=state,output_final_state=True,cu_seqlens=cu_seqlens,
        state_v_first=True,use_qk_l2norm_in_kernel=False,use_gate_in_kernel=True,
        A_log=A_log,dt_bias=dt_bias,use_beta_sigmoid_in_kernel=True)
    return y[0],s

@torch.no_grad()
def chunk(q,k,v,state,A_log,a,dt_bias,b,cu_seqlens,scale):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    g=-torch.exp(A_log.float())*F.softplus(a.float()+dt_bias.float())
    beta=b.float().sigmoid()
    y,s=chunk_gated_delta_rule(q=q[None],k=k[None],v=v[None],g=g[None],beta=beta[None],
        scale=scale,initial_state=state,output_final_state=True,cu_seqlens=cu_seqlens,
        state_v_first=True,use_qk_l2norm_in_kernel=False)
    return y[0],s

BASELINES={'fla_recurrent':recurrent,'fla_chunk':chunk}

@torch.no_grad()
def chunk_fp32(q,k,v,state,A_log,a,dt_bias,b,cu_seqlens,scale):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    g=-torch.exp(A_log.float())*F.softplus(a.float()+dt_bias.float())
    y,s=chunk_gated_delta_rule(q=q[None].float(),k=k[None].float(),v=v[None].float(),g=g[None],beta=b[None].float().sigmoid(),
        scale=scale,initial_state=state,output_final_state=True,cu_seqlens=cu_seqlens,state_v_first=True,
        use_qk_l2norm_in_kernel=False)
    return y[0].to(q.dtype),s

BASELINES['fla_chunk_fp32']=chunk_fp32
