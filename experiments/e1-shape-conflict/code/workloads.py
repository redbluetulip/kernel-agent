"""Synthetic, equal-length GDN workloads; never labeled captured paper data."""
import math
import torch
import torch.nn.functional as F


def shapes():
    return [dict(id=f'gdn_n{n}_l{l}', num_seqs=n, seq_len=l, total_seq_len=n*l,
                 source='synthetic_equal_length', num_q_heads=4,num_v_heads=8,head_size=128)
            for n in (1,2,4,8) for l in (8,16,32,64,128,256,512,1024)]


def inputs(shape, seed):
    n,l=shape['num_seqs'],shape['seq_len'];t=n*l
    gen=torch.Generator(device='cuda').manual_seed(110500+seed)
    def rand(*dims): return torch.randn(dims,device='cuda',generator=gen)
    # Normalize the generated keys, not the operator. Prevent unstable random recurrences.
    return dict(q=F.normalize(rand(t,4,128),dim=-1).bfloat16(),
        k=F.normalize(rand(t,4,128),dim=-1).bfloat16(),v=rand(t,8,128).bfloat16(),
        state=rand(n,8,128,128)*0.1,A_log=rand(8)*0.2-2,
        a=(rand(t,8)*0.5).bfloat16(),dt_bias=rand(8)*0.2,b=rand(t,8).bfloat16(),
        cu_seqlens=torch.arange(n+1,device='cuda',dtype=torch.int64)*l,scale=1/math.sqrt(128))


@torch.no_grad()
def oracle(x,shape,dtype=torch.float64):
    """Batched across independent sequences, FP64 alternate delta algebra."""
    n,l=shape['num_seqs'],shape['seq_len']
    q=x['q'].to(dtype).reshape(n,l,4,128).repeat_interleave(2,2)
    k=x['k'].to(dtype).reshape(n,l,4,128).repeat_interleave(2,2)
    v=x['v'].to(dtype).reshape(n,l,8,128)
    g=torch.exp(-x['A_log'].to(dtype).exp()*F.softplus(x['a'].to(dtype)+x['dt_bias'].to(dtype))).reshape(n,l,8)
    beta=x['b'].to(dtype).sigmoid().reshape(n,l,8)
    s=x['state'].to(dtype).clone();ys=[]
    for t in range(l):
        s=s*g[:,t,:,None,None]
        delta=beta[:,t,:,None]*(v[:,t]-(s*k[:,t,:,None,:]).sum(-1))
        s=s+delta[:,:,:,None]*k[:,t,:,None,:]
        ys.append((s*q[:,t,:,None,:]).sum(-1)*x['scale'])
    return torch.stack(ys,dim=1).reshape(n*l,8,128).bfloat16(),s.float()
