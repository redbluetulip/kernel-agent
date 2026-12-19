"""Adapt the existing two-output candidate worker to a same-storage check."""

import torch
from candidate import run as submitted


def pair(result):
    if not isinstance(result, (list, tuple)) or len(result) != 2:
        raise ValueError("Expected a pair of value and index tensors")
    return result


def run(x, k, replay_x=None):
    if replay_x is None:
        return submitted(x=x, k=k)

    original = x.clone()
    version = x._version
    first_values, first_indices = pair(submitted(x=x, k=k))
    if not torch.equal(x, original) or x._version != version:
        raise ValueError("Candidate changed the input on the first call")
    first_values, first_indices = first_values.clone(), first_indices.clone()
    # Keep both the device pointer and PyTorch's original version counter.
    x.data.copy_(replay_x)
    values, indices = pair(submitted(x=x, k=k))
    if not torch.equal(x, replay_x) or x._version != version:
        raise ValueError("Candidate changed the input on the second call")
    # Validate device and dtype before stacking, which could promote the dtype.
    for value in (first_values, values):
        if value.device != x.device or value.dtype != torch.float32:
            raise ValueError("Replay returned invalid values")
    for index in (first_indices, indices):
        if index.device != x.device or index.dtype != torch.int64:
            raise ValueError("Replay returned invalid indices")
    x.data.copy_(original)
    return torch.stack((first_values, values)), torch.stack((first_indices, indices))
