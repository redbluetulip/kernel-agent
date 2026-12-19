import json
from pathlib import Path


def gpu_specs():
    path = Path(__file__).resolve().parents[1]/"hardware.json"
    if not path.exists():
        raise RuntimeError("Run the non-experimental preflight to collect GPU properties first")
    hw = json.loads(path.read_text())
    return {hw["name"]: {
        "GPU Architecture": "Ada Lovelace",
        "Compute Capability": hw["compute_capability"],
        "CUDA target": "sm_"+hw["compute_capability"].replace(".", ""),
        "GPU Memory": f"{hw['total_memory_bytes']/1024**3:.2f} GiB",
        "Multiprocessors": hw["multiprocessors"],
        "Shared memory per block (bytes)": hw["shared_memory_per_block"],
        "Shared memory per block opt-in (bytes)": hw["shared_memory_per_block_optin"],
        "Note": "Laptop GPU with variable power and clocks; do not assume A100 throughput or sm_80.",
    }}
