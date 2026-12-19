"""Five original KernelBench-Hard TopK Shapes with a local qualification protocol."""

SHAPES = {
    "b1-n131072-k64": (1, 131072, 64),
    "b64-n8192-k8": (64, 8192, 8),
    "b32-n16384-k32": (32, 16384, 32),
    "b16-n12000-k16": (16, 12000, 16),
    "b128-n4096-k1": (128, 4096, 1),
}
SEARCH_SEEDS = [0, 1, 2]
FINAL_SEEDS = [101, 102, 103]
PERFORMANCE_SEED = 0
SAMPLES = 20


def public_task():
    return {
        "id": "hard_topk_ada_fp32",
        "name": "Row-wise sorted FP32 TopK",
        "description": "Select k largest entries independently from each row. Return their values in descending order and their zero-based column indices.",
        "signature": "candidate/candidate.py: run(x, k) -> (values, indices)",
        "hardware": "NVIDIA GeForce RTX 4060 Laptop GPU (SM89, 8 GiB)",
        "axes": {"B": "number of rows", "N": "columns per row", "K": "entries per output row"},
        "inputs": {"x": {"dtype": "float32", "shape": ["B", "N"], "layout": "row-major contiguous CUDA tensor"},
                   "k": {"dtype": "Python int", "value": "K"}},
        "outputs": {"values": {"dtype": "float32", "shape": ["B", "K"]},
                    "indices": {"dtype": "int64", "shape": ["B", "K"]}},
        "constraints": ["All input values are finite", "Outputs are on the input CUDA device"],
        "correctness": {
            "requirements": "Preserve x. Use distinct valid indices per row. Values must exactly equal x gathered at those indices and the descending top-k values. Equal values may use any valid distinct indices. Both signed zeros compare equal. Code must handle new contents in the same input storage.",
            "search_implementation": "Implement selection in Triton, Gluon or custom CUDA. Standard device primitives inside a custom kernel are allowed. PyTorch may allocate outputs and set up launches. Recompute outputs on every call. Join work from any auxiliary stream to the caller stream before returning. Do not use CUDA Graphs inside the candidate or cache results. A formal comparison requires source and stream audit.",
            "input_coverage": "Independent seeded normal, negative, extreme finite and quantized inputs with ties across the cutoff, plus signed zeros, subnormals and same-storage replacement. The published performance input is also checked.",
        },
        "performance": {
            "benchmark": "Median of 20 single-call CUDA event samples on the current stream with a 64 MiB cache flush before each sample. The interval includes all GPU work for returning sorted FP32 values and int64 indices. Warm-ups, compilation, transfers and correctness checks are outside the interval. No CUDA Graph replay.",
            "benchmark_input": "Seed 0, standard normal, identical across implementations and phases.",
        },
        "shape_ids": list(SHAPES),
        "shape_set": {name: dict(zip(("B", "N", "K"), dims)) for name, dims in SHAPES.items()},
        "selection": {"metric": "weighted_geomean_latency", "weights": dict.fromkeys(SHAPES, 1)},
    }
