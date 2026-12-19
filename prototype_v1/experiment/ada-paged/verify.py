"""Prove Paged Decode's normal task workflow without starting an Agent."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from run import PROTOTYPE, PUBLIC_SOURCE, VENDOR
from standalone import Bridge, Execution


SMOKE_SOURCE = '''import math
from pathlib import Path
import torch

def run(query, kv_cache, block_table, seq_lens):
    if any(Path(path).exists() for path in DENIED):
        raise RuntimeError("A host-only reference path is visible")
    _, heads, d = query.shape
    _, page, kv_heads, _ = kv_cache.shape
    grouped = heads // kv_heads
    rows = []
    for b, span in enumerate(seq_lens.tolist()):
        ids = block_table[b, :(span + page - 1) // page].long()
        kv = kv_cache.index_select(0, ids).reshape(-1, kv_heads, 2*d)[:span].float()
        k, v = kv.split(d, dim=-1)
        q = query[b].float().reshape(kv_heads, grouped, d)
        logits = torch.einsum("hgd,lhd->hgl", q, k) / math.sqrt(d)
        rows.append(torch.einsum("hgl,lhd->hgd", logits.softmax(-1), v).reshape(heads, d))
    return torch.stack(rows).to(query.dtype)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    receipt = (args.baselines / "baseline-summary.json").resolve(strict=True)
    summary = json.loads(receipt.read_text(encoding="utf-8"))
    private = [receipt, PUBLIC_SOURCE.resolve(strict=True)]
    private.extend((args.baselines / "private-sources" / name / "candidate.py").resolve(strict=True)
                   for name in summary["rounds"])
    if (VENDOR / "flashinfer068").is_dir():
        private.append(VENDOR / "flashinfer068")
    with TemporaryDirectory(prefix="prototype-paged-verify-") as directory:
        execution = Execution(config, Path(directory) / "execution", initial=None, refs=[], instruction=None)
        execution.write_help()
        execution.began = time.monotonic()
        bridge = Bridge(execution.workspace, lambda: execution.measure("evaluate")[0],
                        check=lambda shape, workload: execution.measure("check", shape, workload)[0],
                        archive=execution.archive_query)
        with bridge:
            command = [sys.executable, "-B", str(PROTOTYPE / "gpu_agent_launcher.py"), "--check"]
            for path in private:
                command.extend(("--expect-hidden", str(path)))
            mount = subprocess.run(command, cwd=execution.workspace, check=True, text=True, capture_output=True)
            source = execution.candidate / "candidate.py"
            source.write_text("def run(query, **inputs):\n    return query\n", encoding="utf-8")
            shape = execution.task["shape_ids"][0]
            incorrect, _ = execution.measure("check", shape)
            assert incorrect["status"] == "incorrect", incorrect
            source.write_text(f"DENIED = {list(map(str, private))!r}\n" + SMOKE_SOURCE, encoding="utf-8")
            search, _ = execution.measure("evaluate")
            assert search["status"] == "ok" and search["qualified"], search
            final = execution.finalize()
            assert final["status"] == "verified", final
            verification = final["independent_verification"]
            assert set(search["scope"]["seeds"]).isdisjoint(verification["scope"]["seeds"])
            result = {"kind": "workflow_proof_without_model", "final_status": final["status"],
                      "app_server_mount_probe": mount.stdout.strip(), "gpu_process_paths_hidden": True,
                      "private_paths_tested": list(map(str, private)), "incorrect_fixture": incorrect,
                      "search": search, "final": verification}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print("Paged Decode workflow verified")


if __name__ == "__main__":
    main()
