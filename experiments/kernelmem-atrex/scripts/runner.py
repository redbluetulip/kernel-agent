"""Explicit experiment launcher. The default/preflight path never calls a model."""
from __future__ import annotations
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")

import argparse
import ast
import importlib
import importlib.metadata
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"atrex-bench/src"),str(ROOT/"kernelmem")]


def config():
    return json.loads((ROOT/"config.json").read_text())


def configure_environment(c):
    nsys = Path((ROOT/"nsys_path.txt").read_text().strip())
    os.environ.update({"CUDA_HOME": c["cuda_home"], "TORCH_CUDA_ARCH_LIST": c["compute_capability"],
                       "MAX_JOBS":str(c["max_jobs"]), "NCU_BIN":c["ncu"],
                       "PYTHONPATH":os.pathsep.join([str(ROOT),str(ROOT/"atrex-bench/src"),str(ROOT/"kernelmem")]),
                       "TORCH_EXTENSIONS_DIR":str(ROOT/"cache/torch_extensions"),
                       "MPLCONFIGDIR":str(ROOT/"cache/matplotlib"), "PYTHONUNBUFFERED":"1"})
    os.environ["PATH"] = os.pathsep.join([str(ROOT/"venv/bin"),str(Path(c["cuda_home"])/"bin"),
                                         str(Path(c["ncu"]).parent),str(nsys.parent),os.environ.get("PATH","")])
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(Path(c["cuda_home"])/"lib64"),
                                                     "/usr/lib/wsl/lib",os.environ.get("LD_LIBRARY_PATH","")])
    for name in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):
        os.environ.pop(name,None)
    return nsys


def export_file(path):
    location = ROOT/"windows_source.txt"
    if location.exists():
        destination = Path(location.read_text().strip())/"reports"/path.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(path,destination)


def preflight():
    c = config()
    nsys = configure_environment(c)
    report = {"timestamp":datetime.now(timezone.utc).isoformat(),
              "experiments_started":False, "model_api_calls":0, "checks":{}}
    checks = report["checks"]
    versions = {}
    for name in ("torch","triton","openai","pandas","matplotlib","numpy","PyYAML","psutil"):
        versions[name] = importlib.metadata.version(name)
    report["packages"] = versions
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is not visible from the prepared WSL environment")
    prop = torch.cuda.get_device_properties(c["device"])
    hw = {"name":prop.name,"compute_capability":f"{prop.major}.{prop.minor}",
          "total_memory_bytes":prop.total_memory,"multiprocessors":prop.multi_processor_count,
          "shared_memory_per_block":prop.shared_memory_per_block,
          "shared_memory_per_block_optin":prop.shared_memory_per_block_optin,
          "torch_version":torch.__version__,"torch_cuda":torch.version.cuda}
    if hw["name"] != c["gpu_name"] or hw["compute_capability"] != c["compute_capability"]:
        raise RuntimeError("GPU differs from the task/config target; regenerate the local selection first")
    (ROOT/"hardware.json").write_text(json.dumps(hw,indent=2),encoding="utf-8")
    report["gpu"] = hw
    checks["gpu_properties_only_no_kernel_run"] = True
    host=urlparse(c["base_url"]).hostname
    with socket.create_connection((host,443),timeout=15) as connection:
        with ssl.create_default_context().wrap_socket(connection,server_hostname=host):
            checks["deepseek_dns_tcp_tls_no_http_or_model_request"] = True
    for name, command in (("nvcc",[str(Path(c["cuda_home"])/"bin/nvcc"),"--version"]),
                          ("ncu",[c["ncu"],"--version"]),("nsys",[str(nsys),"--version"]),
                          ("ninja",["ninja","--version"])):
        proc = subprocess.run(command,check=True,capture_output=True,text=True,timeout=30)
        checks[name] = proc.stdout.strip()
    for module in ("main_memory_latest","bridge.evaluator","atrex_bench.eval.correctness","atrex_bench.eval.performance"):
        imported=importlib.import_module(module)
        checks["import:"+module] = str(Path(imported.__file__).resolve())
    manifest = json.loads((ROOT/"task_manifest.json").read_text())
    from bridge.evaluator import task_constants
    from bridge.tasks import sha256
    from bridge.contract import for_task
    from prompts.generate_custom_cuda_memory import build_seed_prompt
    hashes = json.loads((ROOT/"source_manifest.json").read_text())
    for family,folder in (("kernelmem_adapted","kernelmem"),("atrexbench","atrex-bench")):
        for rel, expected in hashes[family].items():
            if sha256(ROOT/folder/rel) != expected:
                raise RuntimeError(f"Pinned source hash differs: {folder}/{rel}")
    for rel, expected in hashes["integration"].items():
        if sha256(ROOT/rel) != expected:
            raise RuntimeError(f"Integration source hash differs: {rel}")
    checks["pinned_source_hashes"] = True
    for entry in manifest["tasks"]:
        path = ROOT/"tasks"/(entry["task_name"]+".py")
        spec = task_constants(path)
        assert spec["ATREX_SHAPE_ID"] == entry["shape_id"]
        op = ROOT/"atrex-bench/data"/entry["operator"]
        for name,digest in entry["source_hashes"].items():
            assert sha256(op/name) == digest
        for name in ("reference.py","input.py"):
            ast.parse((op/name).read_text())
        prompt = build_seed_prompt(path,c["gpu_name"]) + for_task(path)
        assert "compute_89" in prompt and "ATREXBENCH ADAPTER CONTRACT" in prompt
    checks["all_selected_tasks_and_seed_prompts"] = len(manifest["tasks"])
    report["suites"] = {k:len(v) for k,v in manifest["suites"].items()}
    report["selection_counts"] = dict(Counter(row["status"] for row in manifest["inventory"]))
    report["not_tested"] = ["DeepSeek authentication/completion (key not supplied)",
                            "real candidate compilation/correctness/performance",
                            "fresh NCU/NSYS GPU capture", "measured peak memory"]
    reports = ROOT/"reports"
    reports.mkdir(exist_ok=True)
    path = reports/"preflight.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    lock = reports/"environment.freeze.txt"
    lock.write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True),encoding="utf-8")
    export_file(path)
    export_file(lock)
    export_file(ROOT/"hardware.json")
    print(json.dumps(report,indent=2))
    return report


def load_key():
    raise RuntimeError("Historical live transport omitted from the public archive")


def run(suite, execute=False, rounds=None):
    c = config()
    configure_environment(c)
    manifest = json.loads((ROOT/"task_manifest.json").read_text())
    tasks = manifest["suites"][suite]
    count = rounds or (c["smoke_rounds"] if suite == "smoke" else c["rounds"])
    if count < 1 or not tasks:
        raise ValueError("A nonempty suite and positive rounds are required")
    plan = {"suite":suite,"tasks":tasks,"rounds_per_task":count,"model":c["model"],
            "thinking":c["thinking"],"max_tokens_per_call":c["max_tokens"],
            "benchmark_mode":c["benchmark_mode"],"execute":execute}
    print(json.dumps(plan,indent=2))
    if not execute:
        print("Plan only: no API request, compilation, input generation or benchmark was performed.")
        return
    load_key()
    import torch
    free,_ = torch.cuda.mem_get_info(c["device"])
    if free < c["minimum_free_vram_mib"]*1024**2:
        raise RuntimeError("Less than 4 GiB free VRAM; close GPU-heavy apps before starting")
    import fcntl
    lock_file = (ROOT/"experiment.lock").open("w")
    fcntl.flock(lock_file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")+f"_{time.time_ns()%1000000:06d}"
    run_dir = ROOT/"runs"/(stamp+"_"+suite)
    run_dir.mkdir(parents=True)
    (run_dir/"run_config.json").write_text(json.dumps({**plan,"configuration":c},indent=2),encoding="utf-8")
    for name in ("task_manifest.json","source_manifest.json","hardware.json","compatibility.patch"):
        shutil.copy2(ROOT/name,run_dir/name)
    shutil.copy2(ROOT/"reports/environment.freeze.txt",run_dir/"environment.freeze.txt")
    outcomes=[]
    try:
        for task in tasks:
            free,_ = torch.cuda.mem_get_info(c["device"])
            if free < c["minimum_free_vram_mib"]*1024**2:
                raise RuntimeError("Free VRAM fell below the configured threshold")
            command=[sys.executable,str(ROOT/"kernelmem/main_memory_latest.py"),str(ROOT/"tasks"/(task+".py")),
                     "--gpu",c["gpu_name"],"--server_type","deepseek","--model_name",c["model"],
                     "--round",str(count),"--work_dir",str(run_dir/"results"),"--device",str(c["device"]),
                     "--warmup",str(c["warmup"]),"--repeat",str(c["repeat"]),"--max_tokens",str(c["max_tokens"]),
                     "--tol",str(c["atol"]),"--subproc_id","0"]
            print(f"Starting {task}; log: {run_dir/(task+'.log')}",flush=True)
            with (run_dir/(task+".log")).open("w") as log:
                proc=subprocess.run(command,cwd=ROOT/"kernelmem",stdout=log,stderr=subprocess.STDOUT)
            outcomes.append({"task":task,"exit_code":proc.returncode})
            (run_dir/"task_outcomes.json").write_text(json.dumps(outcomes,indent=2))
            if proc.returncode:
                raise RuntimeError(f"{task} exited with {proc.returncode}; inspect its log before continuing")
    finally:
        # Export artifacts even for a failed/interrupted task. Never copy .env.
        source=Path((ROOT/"windows_source.txt").read_text().strip())
        shutil.copytree(run_dir,source/"runs"/run_dir.name,dirs_exist_ok=True)
    print(f"Completed: {run_dir}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("preflight","plan","run"),default="preflight",nargs="?")
    p.add_argument("--suite",choices=("smoke","starter","local-small"),default="smoke")
    p.add_argument("--rounds",type=int)
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    if args.action=="preflight":
        preflight()
    else:
        run(args.suite,execute=args.action=="run" and args.execute,rounds=args.rounds)


if __name__=="__main__":
    main()
