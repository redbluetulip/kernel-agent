"""Exercise the real GPU receipts and Worker mounts without login or a model turn."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from run import PROTOTYPE
from standalone import Bridge, Execution


def verify(config, baseline, root):
    execution = Execution(config, root, initial=None, refs=[], instruction=None)
    execution.write_help()
    execution.began = time.monotonic()
    hidden = [baseline / "baseline-summary.json", baseline / "private-sources/codex_gpt55/candidate.py",
              baseline / "private-sources/aten/candidate.py"]
    if not all(path.is_file() for path in hidden):
        raise ValueError("Expected actual baseline sources and receipts")
    bridge = Bridge(execution.workspace, lambda: execution.measure("evaluate")[0],
                    check=lambda shape, workload: execution.measure("check", shape, workload)[0],
                    archive=execution.archive_query)
    candidate = execution.candidate / "candidate.py"
    shape = execution.task["shape_ids"][0]
    with bridge:
        command = [sys.executable, "-B", str(PROTOTYPE / "gpu_agent_launcher.py"), "--check"]
        for path in hidden:
            command.extend(("--expect-hidden", str(path)))
        mount = subprocess.run(command, cwd=execution.workspace, check=True, text=True, capture_output=True)
        candidate.write_text("def run(x, k):\n    return x\n", encoding="utf-8")
        failed, _ = execution.measure("check", shape)
        assert failed["status"] == "incorrect" and not failed["qualified"], failed

        candidate.write_text(
            "from pathlib import Path\n\n"
            f"HIDDEN = {list(map(str, hidden))!r}\n"
            "def run(x, k):\n"
            "    if any(Path(name).exists() for name in HIDDEN):\n"
            "        raise RuntimeError('Host baseline visible to submitted GPU code')\n"
            "    values, indices = x.sort(dim=-1, descending=True)\n"
            "    return values[:, :k].contiguous(), indices[:, :k].contiguous()\n",
            encoding="utf-8",
        )
        passed, _ = execution.measure("check", shape)
        assert passed["all_pass"] and not passed["qualified"], passed
        search, _ = execution.measure("evaluate")
        assert search["status"] == "ok" and search["qualified"], search
        final = execution.finalize()
        assert final["status"] == "verified", final
        verification = final["independent_verification"]
        assert set(search["scope"]["seeds"]).isdisjoint(verification["scope"]["seeds"])
        assert not json.loads((execution.workspace / "inputs.json").read_text())["references"]
        result = {"kind": "workflow_proof_without_model", "app_server_mount_probe": mount.stdout.strip(),
                  "private_host_baseline_paths_tested": list(map(str, hidden)), "gpu_process_paths_hidden": True,
                  "negative_check": failed, "positive_check": passed, "search": search,
                  "final": verification, "final_status": final["status"]}
        if execution.engine.profile_config:
            report, _ = execution.measure("profile", shape)
            result["profile"] = report
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="prototype-topk-verify-") as directory:
        result = verify(config, args.baselines.resolve(strict=True), Path(directory) / "execution")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(f"Workflow verification {result['final_status']}")


if __name__ == "__main__":
    main()
