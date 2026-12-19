"""Qualify causal attention backward using the two released JustGoal ABIs."""

import math

import torch


CAPABILITY_SHAPES = (
    'gqa_b8_n4096_h16_kv2',
    'mha_b8_n4096_h16',
    'varlen_t32768_n13_h16',
)

# The published varlen label gives the sequence count and total tokens, not the offsets.
_SYNTHETIC_LENGTHS = (512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 9728)


@torch.no_grad()
def capability_probe(shape: str, timing: callable, seed: int = 20261126) -> dict:
    """Measure the published dimensions with local synthetic values and a local reference."""
    if shape not in CAPABILITY_SHAPES:
        raise ValueError(f'unknown FA4 capability shape {shape}')
    device = torch.device('cuda')
    generator = torch.Generator(device=device).manual_seed(seed)
    scale = 1.0 / math.sqrt(128)

    def random(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)

    def forward(q, k, v):
        result = torch.ops.aten._scaled_dot_product_flash_attention(
            q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2),
            is_causal=True, scale=scale,
        )
        return result[0].transpose(-3, -2), result[1][..., :q.shape[-3]]

    lengths = None
    if shape == 'varlen_t32768_n13_h16':
        lengths = list(_SYNTHETIC_LENGTHS)
        q, k, v, dout = [random((sum(lengths), 16, 128)) for _ in range(4)]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        out = torch.empty_like(q)
        lse = torch.empty((16, q.shape[0]), device=device, dtype=torch.float32)
        for start, stop in zip(offsets, offsets[1:]):
            out_slice, lse_slice = forward(q[None, start:stop], k[None, start:stop], v[None, start:stop])
            out[start:stop], lse[:, start:stop] = out_slice[0], lse_slice[0]
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
        inputs = [q, k, v, out, dout, lse, cu_seqlens, max(lengths), scale]
    else:
        kv_heads = 2 if shape == 'gqa_b8_n4096_h16_kv2' else 16
        q, dout = [random((8, 4096, 16, 128)) for _ in range(2)]
        k, v = [random((8, 4096, kv_heads, 128)) for _ in range(2)]
        out, lse = forward(q, k, v)
        inputs = [q, k, v, out, dout, lse, scale]

    return {
        **qualify({}, inputs, timing),
        'shape': shape,
        'input_origin': 'synthetic_capability_probe',
        'seed': seed,
        'synthetic_sequence_lengths': lengths,
    }


def _segments(q, k, v, out, dout, lse, cu_seqlens=None, max_seqlen=None):
    if cu_seqlens is None:
        return [
            (batch, q[batch], k[batch], v[batch], out[batch], dout[batch], lse[batch])
            for batch in range(q.shape[0])
        ]

    offsets = cu_seqlens.tolist()
    if not offsets or offsets[0] != 0 or offsets[-1] != q.shape[0]:
        raise ValueError('invalid FA4 cumulative sequence offsets')
    segments = []
    for start, stop in zip(offsets, offsets[1:]):
        if not 0 <= stop - start <= int(max_seqlen):
            raise ValueError('FA4 sequence length exceeds the declared range')
        if start == stop:
            continue
        rows = slice(start, stop)
        segments.append((rows, q[rows], k[rows], v[rows], out[rows], dout[rows], lse[:, rows]))
    return segments


@torch.no_grad()
def _blocked_reference(inputs, segments, scale):
    dq, dk, dv = (torch.empty_like(tensor) for tensor in inputs[:3])
    for rows, q, k, v, out, dout, lse in segments:
        length, query_heads, head_dim = q.shape
        kv_heads = k.shape[1]
        group = query_heads // kv_heads
        query = q.transpose(0, 1).float()
        key = k.transpose(0, 1).float().repeat_interleave(group, dim=0)
        value = v.transpose(0, 1).float().repeat_interleave(group, dim=0)
        upstream = dout.transpose(0, 1).float()
        delta = (upstream * out.transpose(0, 1).float()).sum(-1, keepdim=True)
        key_grad = torch.zeros_like(key)
        value_grad = torch.zeros_like(value)
        positions = torch.arange(length, device=q.device)
        for start in range(0, length, 128):
            stop = min(start + 128, length)
            query_block = query[:, start:stop]
            upstream_block = upstream[:, start:stop]
            key_prefix = key[:, :stop]
            logits = (query_block @ key_prefix.transpose(-1, -2)) * scale
            logits -= lse[:, start:stop, None]
            mask = positions[:stop] > positions[start:stop, None]
            probabilities = logits.masked_fill_(mask, -math.inf).exp_()
            probability_grad = upstream_block @ value[:, :stop].transpose(-1, -2)
            score_grad = probabilities * (probability_grad - delta[:, start:stop])
            dq[rows][start:stop] = (score_grad @ key_prefix).transpose(0, 1) * scale
            key_grad[:, :stop] += (score_grad.transpose(-1, -2) @ query_block) * scale
            value_grad[:, :stop] += probabilities.transpose(-1, -2) @ upstream_block
        dk[rows] = key_grad.reshape(kv_heads, group, length, head_dim).sum(1).transpose(0, 1)
        dv[rows] = value_grad.reshape(kv_heads, group, length, head_dim).sum(1).transpose(0, 1)
    return dq, dk, dv


def _check_outputs(actual, inputs, segments, scale):
    checks = {}
    for name, got, source in zip(('dq', 'dk', 'dv'), actual, inputs[:3], strict=True):
        matches_metadata = (got.shape, got.dtype, got.device) == (
            source.shape, source.dtype, source.device
        )
        checks[name] = {
            'pass': matches_metadata and bool(torch.isfinite(got).all()),
            'atol': 0.01,
            'rtol': 0.02,
            'checked_elements': 0,
            'max_abs_error': 0.0,
        }
    if not all(check['pass'] for check in checks.values()):
        return checks

    def compare(name, got, want):
        check = checks[name]
        difference = (got.double() - want).abs()
        tolerance = check['atol'] + check['rtol'] * want.abs()
        check['pass'] &= bool((difference <= tolerance).all())
        check['checked_elements'] += got.numel()
        check['max_abs_error'] = max(check['max_abs_error'], difference.max().item())

    dq, dk, dv = actual
    # Direct FP64 dot products independently check query and key positions across the sequence.
    for rows, q, k, v, out, dout, lse in segments:
        length, query_heads, _ = q.shape
        kv_heads = k.shape[1]
        group = query_heads // kv_heads
        sample = torch.tensor(sorted({0, length // 2, length - 1}), device=q.device)
        positions = torch.arange(length, device=q.device)
        for kv_head in sorted({0, kv_heads // 2, kv_heads - 1}):
            heads = slice(kv_head * group, (kv_head + 1) * group)
            query = q[:, heads].double()
            key = k[:, kv_head].double()
            value = v[:, kv_head].double()
            gradient = dout[:, heads].double()
            delta = (gradient * out[:, heads].double()).sum(-1)

            q_scores = torch.einsum('shd,ld->shl', query[sample], key) * scale
            q_scores -= lse[heads, :].transpose(0, 1)[sample, :, None]
            q_scores.masked_fill_(positions > sample[:, None, None], -math.inf)
            q_probability_grad = torch.einsum('shd,ld->shl', gradient[sample], value)
            q_weights = q_scores.exp() * (q_probability_grad - delta[sample, :, None])
            q_grad = torch.einsum('shl,ld->shd', q_weights, key) * scale
            compare('dq', dq[rows][sample, heads], q_grad)

            k_scores = torch.einsum('lhd,sd->lhs', query, key[sample]) * scale
            k_scores -= lse[heads, :].transpose(0, 1)[:, :, None]
            k_scores.masked_fill_(sample > positions[:, None, None], -math.inf)
            k_weights = k_scores.exp()
            k_probability_grad = torch.einsum('lhd,sd->lhs', gradient, value[sample])
            k_score_grad = k_weights * (k_probability_grad - delta[:, :, None])
            k_grad = torch.einsum('lhs,lhd->sd', k_score_grad, query) * scale
            v_grad = torch.einsum('lhs,lhd->sd', k_weights, gradient)
            compare('dk', dk[rows][sample, kv_head], k_grad)
            compare('dv', dv[rows][sample, kv_head], v_grad)
    return checks


def qualify(definition: dict, inputs: list, timing: callable) -> dict:
    if len(inputs) == 7:
        segments = _segments(*inputs[:6])
    elif len(inputs) == 9:
        segments = _segments(*inputs[:8])
    else:
        raise ValueError('invalid number of FA4 backward inputs')
    scale = float(inputs[-1])

    original = definition.get('reference')
    if original:
        namespace = {}
        exec(compile(original, '<official-fa4-reference>', 'exec'), namespace)

        def reference():
            return namespace['run'](*inputs)
    else:

        def reference():
            return _blocked_reference(inputs, segments, scale)

    checks = _check_outputs(reference(), inputs, segments, scale)
    all_pass = all(check['pass'] for check in checks.values())
    result = {
        'all_pass': all_pass,
        'status': 'correctness_failed',
        'reference_mode': 'original' if original else 'local_blocked_fp32',
        'original_reference_runnable': False,
        'checks': checks,
    }
    if all_pass:
        result['timing'] = timing(reference)
        result['status'] = 'pass' if original else 'pass_local_reference'
        result['original_reference_runnable'] = bool(original)
    return result
