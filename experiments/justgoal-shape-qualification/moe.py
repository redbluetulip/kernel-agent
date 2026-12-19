"""Check the upstream MoE workloads on a memory-constrained local GPU."""

import ast

import torch


def _dequantize_blocks(weight, scales, block):
    row_blocks, column_blocks = scales.shape
    values = weight.float().reshape(row_blocks, block, column_blocks, block)
    return values.mul_(scales[:, None, :, None]).view(weight.shape)


def _dequantize_expanded(weight, scales, block):
    expanded = scales.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    return weight.float() * expanded


class _ExpertWeights:
    def __init__(self, weights, scales, block, dequantize):
        self.weights = weights
        self.scales = scales
        self.block = block
        self.dequantize = dequantize

    def __getitem__(self, expert):
        return self.dequantize(self.weights[expert], self.scales[expert], self.block)


def _reference(definition, dequantize=None):
    source = definition['reference']
    namespace = {}
    if dequantize is not None:
        # Preserve the pinned routing and expert computation. Materialize weights only when indexed.
        tree = ast.parse(source)
        run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
        assignments = {
            node.targets[0].id: index
            for index, node in enumerate(run.body)
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        start = assignments['W13_fp32']
        stop = assignments['W2'] + 1
        expected = ['W13_fp32', 'S13', 'S13_expanded', 'S13_expanded', 'W13',
                    'W2_fp32', 'S2', 'S2_expanded', 'S2_expanded', 'W2']
        replaced = run.body[start:stop]
        if [node.targets[0].id for node in replaced] != expected:
            raise ValueError('The upstream MoE weight dequantization has changed')
        run.body[start:stop] = ast.parse(
            'W13 = _ExpertWeights(gemm1_weights, gemm1_weights_scale, BLOCK, _dequantize)\n'
            'W2 = _ExpertWeights(gemm2_weights, gemm2_weights_scale, BLOCK, _dequantize)'
        ).body
        source = ast.fix_missing_locations(tree)
        namespace = {'_ExpertWeights': _ExpertWeights, '_dequantize': dequantize}
    exec(compile(source, '<pinned-moe-reference>', 'exec'), namespace)
    return namespace['run']


def _minimum_upstream_bytes(definition, inputs):
    named_inputs = dict(zip(definition['inputs'], inputs, strict=True))
    first_weights = named_inputs['gemm1_weights']
    live_inputs = sum(tensor.nbytes for tensor in inputs if isinstance(tensor, torch.Tensor))
    # W13_fp32 and S13_expanded both remain live when the full FP32 W13 output is allocated.
    return live_inputs + 3 * first_weights.numel() * torch.float32.itemsize


def qualify(definition: dict, inputs: list, timing: callable) -> dict:
    hidden_states = inputs[list(definition['inputs']).index('hidden_states')]
    tokens, hidden_size = hidden_states.shape
    device = hidden_states.device
    minimum_bytes = _minimum_upstream_bytes(definition, inputs)
    device_bytes = torch.cuda.get_device_properties(device).total_memory
    upstream_fits_bound = minimum_bytes <= device_bytes
    result = {
        'all_pass': False,
        'status': 'correctness_failed',
        'reference_mode': 'original' if upstream_fits_bound else 'per_expert_fp32',
        'original_reference_runnable': False,
        'original_reference_memory_lower_bound_bytes': minimum_bytes,
        'device_memory_bytes': device_bytes,
    }
    if not upstream_fits_bound:
        result['original_reference_failure'] = 'FP32 weight dequantization alone exceeds device memory'

    reference = _reference(definition, None if upstream_fits_bound else _dequantize_blocks)
    oracle = _reference(definition, _dequantize_expanded)
    actual, expected = reference(*inputs), oracle(*inputs)
    output_signature = ((tokens, hidden_size), torch.bfloat16, device)
    if any((output.shape, output.dtype, output.device) != output_signature for output in (actual, expected)):
        result['checks'] = {'output': {'pass': False, 'reason': 'shape, dtype or device mismatch'}}
        return result
    if not bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        result['checks'] = {'output': {'pass': False, 'reason': 'nonfinite reference or comparison output'}}
        return result
    max_difference = (actual.float() - expected.float()).abs().max().item()
    result['checks'] = {'output': {'pass': max_difference == 0.0, 'max_abs_error': max_difference}}
    del actual, expected
    if max_difference != 0.0:
        return result

    try:
        result['timing'] = timing(lambda: reference(*inputs))
    except torch.cuda.OutOfMemoryError as error:
        result['timing_cuda_oom'] = str(error)
        result['status'] = 'timing_oom'
        return result
    result.update(
        all_pass=True,
        original_reference_runnable=upstream_fits_bound,
        status='pass' if upstream_fits_bound else 'pass_adapted_reference',
    )
    return result
