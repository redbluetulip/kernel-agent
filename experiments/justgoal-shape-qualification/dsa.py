"""Qualify one captured DSA paged attention workload on the local GPU."""

import math

import torch


@torch.no_grad()
def _chunked_reference(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_heads, _ = q_nope.shape
    ckv = ckv_cache.flatten(0, 1)
    kpe = kpe_cache.flatten(0, 1)
    output = torch.empty_like(q_nope)
    lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q_nope.device)
    for start in range(0, num_tokens, 16):
        rows = slice(start, start + 16)
        indices = sparse_indices[rows]
        invalid = indices == -1
        safe_indices = indices.masked_fill(invalid, 0).long()
        # Gathering before conversion is equivalent because the BF16-to-FP32 cast is exact.
        kc = ckv[safe_indices].float()
        kp = kpe[safe_indices].float()
        logits = q_nope[rows].float() @ kc.transpose(-1, -2)
        logits += q_pe[rows].float() @ kp.transpose(-1, -2)
        logits *= sm_scale
        logits.masked_fill_(invalid.unsqueeze(1), -math.inf)
        lse[rows] = logits.logsumexp(dim=-1) / math.log(2)
        weights = logits.softmax(dim=-1).masked_fill(invalid.unsqueeze(1), 0)
        output[rows] = (weights @ kc).to(output.dtype)
    return output, lse


@torch.no_grad()
def _independent_oracle(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_heads, compressed_dim = q_nope.shape
    queries = torch.cat((q_nope, q_pe), dim=-1).double()
    ckv = ckv_cache.flatten(0, 1)
    kpe = kpe_cache.flatten(0, 1)
    output = torch.empty_like(q_nope)
    lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q_nope.device)
    for start in range(0, num_tokens, 8):
        rows = slice(start, start + 8)
        indices = sparse_indices[rows]
        safe_indices = indices.clamp_min(0).long()
        keys = torch.cat((ckv[safe_indices], kpe[safe_indices]), dim=-1).double()
        scores = torch.einsum('thd,tkd->thk', queries[rows], keys) * sm_scale
        invalid = indices[:, None, :] == -1
        scores.masked_fill_(invalid, -math.inf)
        peak = scores.amax(dim=-1, keepdim=True)
        center = peak.masked_fill(invalid.all(dim=-1, keepdim=True), 0)
        weights = (scores - center).exp()
        normalizer = weights.sum(dim=-1, keepdim=True)
        values = keys[..., :compressed_dim]
        probabilities = weights / normalizer.masked_fill(normalizer == 0, 1)
        output[rows] = torch.einsum('thk,tkd->thd', probabilities, values).to(output.dtype)
        lse[rows] = ((peak + normalizer.log()).squeeze(-1) / math.log(2)).float()
    return output, lse


def _check_outputs(actual, expected):
    checks = {}
    for name, got, want, atol, rtol in (
        ('output', actual[0], expected[0], 0.01, 0.02),
        ('lse', actual[1], expected[1], 0.0002, 0.002),
    ):
        if (got.shape, got.dtype, got.device) != (want.shape, want.dtype, want.device):
            checks[name] = {'pass': False, 'reason': 'shape, dtype or device mismatch'}
            continue
        if name == 'lse':
            # The contest reference uses -inf for a query with no unmasked keys.
            empty_rows = torch.isneginf(got) & torch.isneginf(want)
            got = got.masked_fill(empty_rows, 0)
            want = want.masked_fill(empty_rows, 0)
        if not bool(torch.isfinite(got).all() and torch.isfinite(want).all()):
            checks[name] = {'pass': False, 'reason': 'nonfinite reference or oracle output'}
            continue
        difference = (got.float() - want.float()).abs()
        bound = atol + rtol * want.float().abs()
        checks[name] = {
            'pass': bool((difference <= bound).all()),
            'max_abs_error': difference.max().item(),
            'max_error_to_tolerance': (difference / bound).max().item(),
            'atol': atol,
            'rtol': rtol,
        }
    return checks


def qualify(definition: dict, inputs: list, timing: callable) -> dict:
    namespace = {}
    exec(compile(definition['reference'], '<official-dsa-reference>', 'exec'), namespace)
    reference = namespace['run']
    original_cuda_oom = None
    try:
        actual = reference(*inputs)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as error:
        original_cuda_oom = str(error)

    if original_cuda_oom is not None:
        torch.cuda.empty_cache()
        reference = _chunked_reference
        actual = reference(*inputs)
        torch.cuda.synchronize()

    expected = _independent_oracle(*inputs)
    checks = _check_outputs(actual, expected)
    del actual, expected
    all_pass = all(check['pass'] for check in checks.values())
    result = {
        'all_pass': all_pass,
        'status': 'correctness_failed',
        'reference_mode': 'chunked_fp32' if original_cuda_oom else 'original',
        'original_reference_runnable': False,
        'checks': checks,
    }
    if original_cuda_oom is not None:
        result['original_reference_cuda_oom'] = original_cuda_oom
    if not all_pass:
        return result

    try:
        result['timing'] = timing(lambda: reference(*inputs))
    except torch.cuda.OutOfMemoryError as error:
        result['timing_cuda_oom'] = str(error)
        result['all_pass'] = False
        result['status'] = 'timing_oom'
        return result

    result['original_reference_runnable'] = original_cuda_oom is None
    result['status'] = 'pass_chunked_reference' if original_cuda_oom else 'pass'
    return result
