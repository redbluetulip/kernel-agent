"""Build a historical GDN checkpoint archive without running Codex or CUDA."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


REPO = Path(__file__).resolve().parents[2]
TRACE = REPO / "Kernel_Trace/20261128-gdn-codex-goal-6h"
STUDY = REPO / "experiments/shape-harness-vs-serial"
PREPARED = STUDY / "prepared-gdn-six-hour-20261128"
RUN = PREPARED / "runs/gdn_fwd-serial-r1"
WORK = RUN / "workspaces/a000001"
PROTOCOL = TRACE / "trace/agent_calls/a000001/trace/protocol.jsonl"
CUT_LINES = {18: 10902, 19: 11410}

sys.path.insert(0, str(REPO / "experiment-tools"))
from shape_harness.bridge import EvaluationBridge
from shape_harness.storage import bundle_hash


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def transcript_prefix(cut_line):
    records = []
    goal = None
    with PROTOCOL.open(encoding="utf-8") as stream:
        for line_number in range(1, cut_line + 1):
            row = json.loads(next(stream))
            message = row["message"]
            method = message.get("method")
            params = message.get("params", {})
            item = params.get("item", {})
            if method == "thread/goal/set":
                goal = params["objective"]
            if method == "item/completed" and item.get("type") in {"agentMessage", "commandExecution", "contextCompaction"}:
                fields = ("id", "type", "text", "command", "aggregatedOutput", "exitCode", "status")
                records.append({"line": line_number, "unix": row["time"], "turn": params["turnId"],
                                **{key: item[key] for key in fields if key in item}})
            if method == "item/commandExecution/outputDelta":
                records.append({"line": line_number, "unix": row["time"], "type": "commandOutputDelta",
                                "turn": params["turnId"], "item_id": params["itemId"], "delta": params["delta"]})
    if goal is None or records[-1]["line"] != cut_line:
        raise ValueError("Missing original Goal or checkpoint tool result")
    return records, goal


def add_worktree(files, transcript, cutoff):
    evidence = "\n".join(json.dumps(record, ensure_ascii=False) for record in transcript)
    retained = []
    for path in sorted(WORK.rglob("*")):
        rel = path.relative_to(WORK)
        if rel.parts[0] == "candidate" or any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if path.is_symlink() or not path.is_file() or path.stat().st_mtime > cutoff:
            continue
        if path.suffix not in {".py", ".cpp", ".cu", ".cuh", ".h", ".log", ".txt", ".md", ".json"}:
            continue
        if path.name not in evidence and rel.as_posix() not in {"task.json", "toolchain.md", "evaluate.py"}:
            continue
        data = path.read_bytes()
        if rel.as_posix() == "evaluate.py":
            # The original bridge recreates the client with exclusive creation.
            files["operator/original-evaluate.py"] = data
        else:
            files[f"workspace/{rel.as_posix()}"] = data
        retained.append({"path": rel.as_posix(), "mtime_unix": path.stat().st_mtime, "sha256": digest(data)})
    return retained


def add_receipts(files, checkpoint, cutoff):
    receipts = {}
    ipc = WORK / ".harness-ipc"
    records = sorted(ipc.glob("*.response.json"))
    for path in records:
        if path.stat().st_mtime > cutoff:
            continue
        response = read_json(path)
        ident = response.get("evaluation_id") or response.get("profile_id") or response.get("check_id")
        if not ident or ident in receipts:
            raise ValueError(f"Unexpected historical receipt {path.name}")
        root = f"workspace/checkpoint_history/receipts/{ident}"
        request_path = path.with_name(path.name.replace(".response.json", ".request.json"))
        if request_path.stat().st_mtime > cutoff:
            raise ValueError(f"Request beyond checkpoint for {ident}")
        files[f"{root}/request.json"] = request_path.read_bytes()
        files[f"{root}/response.json"] = path.read_bytes()
        if response.get("profile_csv"):
            relative = Path(response["profile_csv"])
            csv = ipc / relative.name
            if relative.parts != (".harness-ipc", relative.name) or csv.stat().st_mtime > cutoff:
                raise ValueError(f"Unverified profile CSV for {ident}")
            files[f"{root}/profile.csv"] = csv.read_bytes()
        receipts[ident] = response
    expected = {f"e{i:06d}" for i in range(1, checkpoint + 1)}
    if {ident for ident in receipts if ident.startswith("e")} != expected:
        raise ValueError("The historical full-evaluation receipts are incomplete")
    return receipts


def add_candidate_history(files, checkpoint, receipts):
    history = []
    for index in range(1, checkpoint + 1):
        record = TRACE / f"{index:04d}"
        submission = read_json(record / "submission.json")
        ident = submission["original_id"]
        ipc_response = read_json(record / "trace/response.json")
        if receipts[ident] != ipc_response:
            raise ValueError(f"IPC evidence disagrees for {ident}")
        manifest = read_json(record / "evaluation/source-manifest.json")
        source = record / "source"
        if set(manifest["files"]) != {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}:
            raise ValueError(f"Source manifest is incomplete for {ident}")
        if bundle_hash(source) != manifest["sha256"] or submission["source_sha256"] != manifest["sha256"]:
            raise ValueError(f"Source bundle mismatch for {ident}")
        for relative, expected in manifest["files"].items():
            data = (source / relative).read_bytes()
            if digest(data) != expected:
                raise ValueError(f"Source file mismatch for {ident}/{relative}")
            files[f"operator/candidate_history/{ident}/source/{relative}"] = data
            if index == checkpoint:
                files[f"workspace/candidate/{relative}"] = data
        history.append({"evaluation_id": ident, "source_sha256": manifest["sha256"],
                        "candidate_id": ipc_response.get("candidate_id"), "status": ipc_response["status"],
                        "log_score": ipc_response.get("log_score"),
                        "search_active_seconds_at_receipt": ipc_response["search_active_seconds"]})
    files["operator/candidate_history/index.json"] = json_bytes(history)
    return history


def build(checkpoint, destination):
    cut_line = CUT_LINES[checkpoint]
    transcript, goal = transcript_prefix(cut_line)
    cutoff = transcript[-1]["unix"]
    ident = f"e{checkpoint:06d}"
    if ident not in (transcript[-1].get("aggregatedOutput") or ""):
        raise ValueError("Final tool result does not contain the selected evaluation")
    files = {}
    retained = add_worktree(files, transcript, cutoff)
    receipts = add_receipts(files, checkpoint, cutoff)
    history = add_candidate_history(files, checkpoint, receipts)
    config = read_json(TRACE / "trace/config.json")
    active = history[-1]["search_active_seconds_at_receipt"]
    remaining = config["limits"]["max_active_seconds"] - active
    files["workspace/checkpoint_history/original_goal.txt"] = (goal + "\n").encode("utf-8")
    files["workspace/checkpoint_history/protocol-visible.jsonl"] = b"".join(
        (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8") for record in transcript)
    files["workspace/STATUS.md"] = (
        f"# 恢复时的工作区\n\n"
        f"`candidate/` 是 {ident} 的全量提交源码。回执为 `{receipts[ident]['status']}`，"
        f"全量分数为 {read_json(TRACE / f'{checkpoint:04d}/submission.json')['speedup']:.6f}×。"
        f"回执时已用原预算 {active:.3f} 秒。\n\n"
        "`checkpoint_history/original_goal.txt` 保存原目标与评测规则。"
        "`checkpoint_history/receipts/` 保存已返回的原工具回执，历史 profile CSV 与对应回执放在同一目录。"
        "`checkpoint_history/protocol-visible.jsonl` 保存截止该次读回评测的可见消息和命令。"
        "该 STATUS 由归档重建。原 STATUS 和 notes 的精确文件内容及临时终端状态未恢复。\n"
    ).encode("utf-8")
    for path in [TRACE / "trace/config.json", TRACE / "trace/implementation.json",
                 PREPARED / "source-identity.json", PREPARED / "reference-workload-us.json"]:
        files[f"operator/{path.name}"] = path.read_bytes()
    files["operator/original_prompt.txt"] = (TRACE / "trace/agent_calls/a000001/prompt.txt").read_bytes()
    metadata = {"checkpoint": ident, "protocol_cut_line": cut_line, "protocol_cut_unix": cutoff,
                "cut_turn_id": transcript[-1]["turn"], "bundle_sha256": history[-1]["source_sha256"],
                "active_seconds_at_receipt": active, "remaining_original_seconds_at_receipt": remaining,
                "receipts": sorted(receipts), "candidate_snapshots": len(history),
                "retained_worktree_files": retained,
                "sha256": {path: digest(data) for path, data in sorted(files.items())}}
    files["manifest.json"] = json_bytes(metadata)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return metadata


def validate_development_fork(destination):
    with tempfile.TemporaryDirectory(prefix="gdn-checkpoint-", dir=destination.parent) as temporary:
        root = Path(temporary)
        archive_path = root / "0018.zip"
        metadata = build(18, archive_path)
        branch_a, branch_b = root / "a", root / "b"
        calls = []
        with ZipFile(archive_path) as archive:
            for branch in (branch_a, branch_b):
                for name in archive.namelist():
                    if name.startswith("workspace/"):
                        archive.extract(name, branch)
            for name, expected in metadata["sha256"].items():
                if digest(archive.read(name)) != expected:
                    raise ValueError(f"Manifest mismatch {name}")
            clients = archive.read("operator/original-evaluate.py")
        work_a, work_b = (branch / "workspace" for branch in (branch_a, branch_b))
        if any(bundle_hash(work / "candidate") != metadata["bundle_sha256"] for work in (work_a, work_b)):
            raise ValueError("Development fork changed candidate SHA")
        for work in (work_a, work_b):
            for name, expected in metadata["sha256"].items():
                if name.startswith("workspace/") and digest((work.parent / name).read_bytes()) != expected:
                    raise ValueError(f"Branch extraction changed {name}")
        if "e000019" in metadata["receipts"] or (work_a / "eval_projection_rows32_cpp.log").exists():
            raise ValueError("Development fork included a future evaluation")
        baseline = (work_b / "candidate/candidate.py").read_bytes()
        (work_a / "candidate/candidate.py").write_bytes(baseline + b"\n# offline isolation probe\n")
        if (work_b / "candidate/candidate.py").read_bytes() != baseline:
            raise ValueError("Branch worktrees share writable data")
        for work in (work_a, work_b):
            def reply(workspace=work):
                calls.append(workspace.parent.name)
                return {"status": "ok", "all_pass": True, "fixture": workspace.parent.name}

            bridge = EvaluationBridge(work, reply, time_only=True).start()
            try:
                generated = (work / "evaluate.py").read_bytes()
                if generated.replace(b"\r\n", b"\n") != clients.replace(b"\r\n", b"\n"):
                    raise ValueError("Bridge generated a different evaluation client")
                if list((work / ".harness-ipc").glob("*.request.json")):
                    raise ValueError("Historical requests leaked into the live bridge")
                result = subprocess.run([sys.executable, "evaluate.py", "--timeout", "5"], check=True,
                                        cwd=work, capture_output=True, text=True, timeout=10)
                if json.loads(result.stdout)["fixture"] != work.parent.name:
                    raise ValueError("Branch received a response from the wrong bridge")
            finally:
                bridge.close()
        if calls != ["a", "b"]:
            raise ValueError(f"Unexpected callbacks {calls}")
        report = {"status": "passed", "checkpoint": metadata["checkpoint"],
                  "cut_line": metadata["protocol_cut_line"], "bundle_sha256": metadata["bundle_sha256"],
                  "historical_receipts": len(metadata["receipts"]), "identical_workspace_extraction": True,
                  "future_receipt_excluded": True, "branch_edits_isolated": True, "cpu_bridge_callbacks": calls,
                  "models_launched": 0, "gpu_calls": 0}
    with destination.open("xb") as stream:
        stream.write(json_bytes(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=CUT_LINES, type=int, default=19)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-development-fork", action="store_true")
    args = parser.parse_args()
    if args.validate_development_fork:
        validate_development_fork(args.output)
    else:
        build(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
