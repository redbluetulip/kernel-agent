import json
from pathlib import Path
from bridge.evaluator import task_constants


def for_task(task_path):
    root = Path(__file__).resolve().parents[1]
    spec = task_constants(Path(task_path))
    metadata = json.loads((root/"atrex-bench"/"data"/spec["ATREX_OPERATOR"]/"metadata.json").read_text())
    config = json.loads((root/"config.json").read_text())
    contract = {k: metadata[k] for k in ("input_dtypes", "output_dtypes", "benchmark_contract") if k in metadata}
    return "\n\n" + (
        "ATREXBENCH ADAPTER CONTRACT (takes precedence over generic benchmark assumptions):\n"
        "Generate ModelNew with the same constructor keyword names and forward keyword names as Model.\n"
        "Preserve the complete output structure, dictionary keys, shapes and dtypes.\n"
        "Weights/bias supplied as forward arguments remain forward arguments. Do not introduce parameter holders or random parameters for a parameterless reference.\n"
        "The real target is an RTX 4060 Laptop (Ada, sm_89). Use TORCH_CUDA_ARCH_LIST=8.9; do not hardcode sm_80/A100 or require Hopper/Blackwell instructions.\n"
        f"Global numerical tolerance: atol={config['atol']}, rtol={config['rtol']}; per-output metadata overrides and mutation checks also apply.\n"
        "Timing uses AtrexBench eager mode on the local GPU; no external production timing enters the score.\n"
        f"Exact constructor arguments: {spec['ATREX_INIT_KWARGS']!r}\n"
        f"Exact input generator arguments: {spec['ATREX_INPUT_KWARGS']!r}\n"
        f"Forward argument names: {spec['ATREX_FORWARD_ORDER']!r}\n"
        f"Dtype/output contract: {json.dumps(contract, ensure_ascii=False)}\n"
        "Input generation is evaluator-owned. Never change get_inputs, _make_inputs, the reference, or evaluator settings.\n"
    )
