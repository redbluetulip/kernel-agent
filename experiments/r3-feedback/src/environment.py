import importlib.metadata
import os
import platform
import subprocess
import sys

from .config import check_upstream
from .experiment_logger import digest


def gpu_environment():
    import torch
    import triton
    if platform.system() != "Linux":
        raise RuntimeError("Real evaluation is supported on Linux only")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES")
    device = torch.cuda.get_device_properties(0)
    if device.major < 8:
        raise RuntimeError("BF16 pilot requires compute capability >= 8.0")
    # CUDA-visible index may not equal the physical nvidia-smi index. Resolve UUID.
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader,nounits"], text=True)
    rows = [list(map(str.strip, line.split(","))) for line in raw.strip().splitlines()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    uuid = str(getattr(device, "uuid", ""))
    matches = [r for r in rows if r[1] == uuid or r[0] == visible or r[1] == visible]
    if len(matches) != 1:
        raise RuntimeError("Cannot resolve unique physical GPU UUID; use CUDA_VISIBLE_DEVICES=GPU-...")
    row = matches[0]
    result = {"python": platform.python_version(), "torch": torch.__version__, "triton": triton.__version__,
              "cuda_runtime": torch.version.cuda, "gpu_name": device.name, "gpu_uuid": row[1],
              "compute_capability": [device.major, device.minor], "total_memory": device.total_memory,
              "driver": row[3]}
    result["fingerprint"] = digest(result)
    return result


def exclusive_gpu_check(uuid):
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    others = []
    for line in raw.strip().splitlines():
        cols = [x.strip() for x in line.split(",")]
        if len(cols) == 2 and cols[0] == uuid and cols[1] != str(os.getpid()):
            others.append(cols[1])
    if others:
        raise RuntimeError("GPU has other compute processes: " + ",".join(others))


def mock_environment():
    return {"gpu_name": "SYNTHETIC_NO_GPU", "compute_capability": [0, 0],
            "fingerprint": "mock-environment-v1", "synthetic": True}


def check_environment(cfg, no_gpu):
    checks = {"python": sys.version, "platform": platform.platform(), "packages": {},
              "upstream": check_upstream(cfg), "api_key_present": bool(os.environ.get(cfg["model"]["api_key_env"])),
              "model": cfg["model"]["model"], "base_url": cfg["model"]["base_url"],
              "paid_request_performed": False, "gpu_compute_performed": False}
    for pkg in ("PyYAML", "numpy", "openai", "torch", "triton"):
        try:
            checks["packages"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            checks["packages"][pkg] = None
    checks["gpu"] = "skipped" if no_gpu else gpu_environment()
    checks["ready_for_real"] = bool(not no_gpu and checks["api_key_present"] and checks["model"] and
                                   all(checks["packages"].values()))
    return checks
