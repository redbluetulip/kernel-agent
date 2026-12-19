"""Explicit multi-shape contracts inspired by KernelBench, not its original scores."""


def reference(task_id, args):
    # Lazy import: static preparation and mocks must never import torch.
    import torch
    if task_id == "rmsnorm":
        x = args[0].float()
        return (x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + 1e-5)).to(args[0].dtype)
    if task_id == "matvec":
        return (args[0].float() @ args[1].float()).to(args[0].dtype)
    raise ValueError(task_id)


def reference_text(task_id):
    if task_id == "rmsnorm":
        return "xf = x.float(); y = (xf / torch.sqrt((xf*xf).mean(dim=1, keepdim=True) + 1e-5)).to(x.dtype)"
    return "y = (A.float() @ B.float()).to(A.dtype)"


def make_inputs(task_id, dims, seed, pattern, device):
    import torch
    generator = torch.Generator(device=device).manual_seed(seed)
    def make(shape):
        if pattern == "normal":
            x = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
        elif pattern == "uniform":
            x = torch.rand(shape, generator=generator, device=device, dtype=torch.float32) * 2 - 1
        elif pattern == "zero":
            x = torch.zeros(shape, device=device, dtype=torch.float32)
        elif pattern == "alternating":
            import math
            x = ((torch.arange(math.prod(shape), device=device) % 2) * 2 - 1).reshape(shape).float()
        else:
            raise ValueError(pattern)
        return x.to(torch.bfloat16).contiguous()
    if task_id == "rmsnorm":
        return [make(dims)]
    m, k = dims
    return [make([m, k]), make([k, 1])]
