"""Uniform candidate pool based on pinned FLA, independent of prior agent outcomes."""
import torch
import torch.nn.functional as F


def pool():
    configs = []
    for bv in (4, 8, 16, 32, 64):
        for warps in (1, 2, 4):
            for fused in (True, False):
                configs.append(dict(id=f'rec_bv{bv}_w{warps}_'+('fused' if fused else 'pregate'),
                    family='recurrent_fused' if fused else 'recurrent_pregate', bv=bv,
                    warps=warps, fused=fused, partition='discovery'))
    configs.append(dict(id='chunk_fp32', family='chunk', partition='discovery'))
    for bv, warps in ((128,4), (128,8), (16,8), (32,8)):
        for fused in (True, False):
            configs.append(dict(id=f'rec_bv{bv}_w{warps}_'+('fused' if fused else 'pregate'),
                family='recurrent_fused' if fused else 'recurrent_pregate', bv=bv,
                warps=warps, fused=fused, partition='heldout_configuration'))
    return configs


def make(config):
    if config['family'] == 'chunk':
        from baselines_gdn import chunk_fp32
        return chunk_fp32
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel
    @torch.no_grad()
    def run(q,k,v,state,A_log,a,dt_bias,b,cu_seqlens,scale):
        fused = config['fused']
        g = a if fused else -torch.exp(A_log.float()) * F.softplus(a.float()+dt_bias.float())
        beta = b if fused else b.float().sigmoid()
        o = torch.empty_like(v)
        ht = torch.empty_like(state)
        fused_recurrent_gated_delta_rule_fwd_kernel[(128//config['bv']*state.shape[0]*8,)](
            q=q,k=k,v=v,g=g,gk=None,gv=None,beta=beta,
            A_log=A_log if fused else None,dt_bias=dt_bias if fused else None,
            o=o,h0=state,ht=ht,cu_seqlens=cu_seqlens,scale=scale,T=q.shape[0],
            H=4,HV=8,K=128,V=128,BK=128,BV=config['bv'],IS_BETA_HEADWISE=True,
            USE_QK_L2NORM_IN_KERNEL=False,APPLY_BETA_SIGMOID=fused,ALLOW_NEG_EIGVAL=False,
            STATE_V_FIRST=True,num_warps=config['warps'],num_stages=3)
        return o,ht
    return run
