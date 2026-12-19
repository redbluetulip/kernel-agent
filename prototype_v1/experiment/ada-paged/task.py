"""KernelBench-Hard 03 Paged Attention Decode, adapted to RTX 4060 Laptop."""

SHAPES = {
    "b8-h32-d128-l1024": (8, 32, 8, 128, 1024, 16),
    "b32-h32-d128-l2048": (32, 32, 8, 128, 2048, 16),
    "b4-h64-d128-l4096": (4, 64, 8, 128, 4096, 16),
    "b16-h32-d128-l1535": (16, 32, 8, 128, 1535, 16),
    "b8-h16-d64-l2000": (8, 16, 4, 64, 2000, 16),
}
SEARCH_SEEDS = [0, 1, 2]
FINAL_SEEDS = [101, 102, 103]
TIMING_SEED = 0
ABS_TOL = 0.005
REL_TOL = 0.01


def public_task():
    return {
        "id": "hard_paged_decode_ada_bf16",
        "name": "Paged GQA decode",
        "description": (
            "For each row b gather tokens 0 through seq_lens[b]-1 from the pages listed in its block_table row. "
            "Query head h uses KV head floor(h / (H/Hkv)). Return softmax(QK^T / sqrt(D)) @ V. "
            "Compute the reference in FP32 and convert its result to BF16. The last dimension of each page stores K followed by V."
        ),
        "signature": "candidate/candidate.py: run(query, kv_cache, block_table, seq_lens) -> output",
        "hardware": "NVIDIA GeForce RTX 4060 Laptop GPU (SM89, 8 GiB)",
        "axes": {"B": "batch size", "H": "query heads", "Hkv": "KV heads", "D": "head dimension",
                 "L": "maximum sequence length", "P": "page size"},
        "inputs": {"query": {"shape": ["B", "H", "D"], "dtype": "bfloat16"},
                   "kv_cache": {"shape": ["NumPages", "P", "Hkv", "2*D"], "dtype": "bfloat16"},
                   "block_table": {"shape": ["B", "ceil(L/P)"], "dtype": "int32"},
                   "seq_lens": {"shape": ["B"], "dtype": "int32"}},
        "outputs": {"output": {"shape": ["B", "H", "D"], "dtype": "bfloat16"}},
        "constraints": ["Inputs are contiguous CUDA tensors", "NumPages = B*ceil(L/P)+8",
                        "1 <= seq_lens[b] <= L", "Active page IDs are valid and may be reordered or shared",
                        "Ignore inactive block table entries and padding tokens in the last active page",
                        "Finite inputs with finite FP32 reference intermediate values"],
        "correctness": {"bfloat16": {"atol": ABS_TOL, "rtol": REL_TOL},
                        "requirements": "Match output dtype, shape and device, preserve all inputs. Check seeded equal-length and ragged page tables with poisoned padding.",
                        "search_implementation": "Implement attention in Triton, Gluon or custom CUDA. Recompute from the four inputs on every call. Join auxiliary-stream work before returning. Source audit checks delegation to attention libraries, internal CUDA Graphs and cached results."},
        "performance": {"benchmark": "Median of 20 cold-cache synchronized host-wall samples. From four inputs already on CUDA to the output ready, include all per-call planning, transfers, synchronization and execution. Cache flush, warm-up and compilation are outside the interval. Fixed equal-length timing fixture generated from seed 0."},
        "shape_ids": list(SHAPES),
        "shape_set": {name: dict(zip(("B", "H", "Hkv", "D", "L", "P"), shape)) for name, shape in SHAPES.items()},
        "selection": {"metric": "weighted_geomean_latency", "weights": dict.fromkeys(SHAPES, 1)},
    }
