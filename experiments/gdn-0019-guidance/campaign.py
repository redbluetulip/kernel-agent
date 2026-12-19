"""Prepare and run the two GDN checkpoint continuations and interleaved final evaluations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time
from zipfile import ZipFile

from build_checkpoint import REPO, RUN, STUDY, TRACE, digest

from shape_harness.batch import verify_search_complete
from shape_harness.codex_backend import CodexBackend
from shape_harness.config import validate_config
from shape_harness.controller import Controller
from shape_harness.evaluation import CommandEvaluator
from shape_harness.storage import RunLock, atomic_json, bundle_hash, read_json, snapshot


HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "0019-common-checkpoint.zip"
ORACLE_ROOT = RUN / ".oracle-cache"
ORACLE_MANIFEST = HERE / "oracle-cache-manifest.json"
PREFLIGHT_REPORT = HERE / "preflight-sol-high.json"
MODEL = "gpt-6.1-sol"
EFFORT = "high"
CAP_SECONDS = 14400
HISTORICAL_SECONDS = 13505
ORDER_SEED = 20261211
PROMPTS = {
    "A": "请继续优化，沿用当前的优化目标、正确性要求和全量评测流程。请选择一个下一步尝试，可以大胆采用一种与当前实现不同的设计。请用实际全量评测判断是否保留。",
    "B": "请继续优化，沿用当前的优化目标、正确性要求和全量评测流程。请审视当前设计有哪些尚未验证的假设，选择一个可能改变下一步判断的尝试。请用实际全量评测判断是否保留。",
}
COMMON = (
    "从已恢复的 candidate/ 继续优化。STATUS.md 记录你刚收到的全量评测结果。"
    "此前可见的回执和工作记录位于 checkpoint_history/。"
    "本次从收到下一条用户消息起有 4 有效小时，GPU 锁等待时间另计。"
    "请由单一 Agent 执行，按原工具和全量评测规则持续改进到时限。"
)


class Checkpoint:
    def __init__(self, path=CHECKPOINT):
        with ZipFile(path) as archive:
            self.manifest = json.loads(archive.read("manifest.json"))
            expected = self.manifest["sha256"]
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != set(expected) | {"manifest.json"}:
                raise ValueError("Checkpoint archive entries do not match its manifest")
            self.files = {}
            for name, checksum in expected.items():
                if any(part in {"", ".", ".."} or "\\" in part or ":" in part for part in name.split("/")):
                    raise ValueError(f"Invalid checkpoint path: {name}")
                data = archive.read(name)
                if digest(data) != checksum:
                    raise ValueError(f"Checkpoint file changed: {name}")
                self.files[name] = data
        self.ident = self.manifest["checkpoint"]
        self.parent = "c-" + self.manifest["bundle_sha256"]
        self.history = self.read("operator/candidate_history/index.json")
        self.original = self.read("operator/config.json")
        self.sha256 = digest(path.read_bytes())

    def read(self, name):
        return json.loads(self.files[name])

    def restore_workspace(self, workspace):
        for name, data in self.files.items():
            if name.startswith("workspace/"):
                target = workspace / name.removeprefix("workspace/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        if bundle_hash(workspace / "candidate") != self.manifest["bundle_sha256"]:
            raise ValueError("The restored candidate does not match the checkpoint")

    def seed_controller(self, controller):
        state = controller.state
        for row in self.history:
            ident = row["evaluation_id"]
            checksum = row["source_sha256"]
            receipt = self.read(f"workspace/checkpoint_history/receipts/{ident}/response.json")
            archive = f"archive/{checksum}"
            record = f"evaluations/{ident}"
            path = controller.root / record
            path.mkdir(parents=True, exist_ok=False)
            prefix = f"operator/candidate_history/{ident}/source/"
            for name, data in self.files.items():
                if name.startswith(prefix):
                    target = path / "source" / name.removeprefix(prefix)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            # Archive the same immutable candidates the original controller admitted.
            manifest = snapshot(path / "source", controller.root / archive, implementation_only=True) if receipt["all_pass"] else None
            if (bundle_hash(path / "source") != checksum or
                    (manifest is not None and (manifest["sha256"] != checksum or row["candidate_id"] != "c-" + checksum))):
                raise ValueError(f"Historical candidate hash mismatch: {ident}")
            if manifest is not None:
                candidate = {"id": row["candidate_id"], "source_sha256": checksum, "source_dir": archive,
                             "parent_id": None, "family_id": "historical-0019", "historical": True,
                             "created_index": len(state["candidates"]), "latencies_us": receipt["latencies_us"],
                             "evaluation_id": ident, "log_score": receipt["log_score"]}
                if not math.isclose(controller._score(candidate), candidate["log_score"], abs_tol=1e-10):
                    raise ValueError(f"Historical candidate score mismatch: {ident}")
                state["candidates"].append(candidate)
            atomic_json(path / "historical-receipt.json", receipt)
            state["evaluations"].append({"id": ident, "record": record, **receipt,
                                         "source_sha256": checksum, "historical": True})
        for operation, key, counter in (("k", "checks", "quick_check_calls"), ("p", "profiles", "profile_calls")):
            ids = [ident for ident in self.manifest["receipts"] if ident.startswith(operation)]
            state[key] = [{"id": ident, "historical": True,
                           **self.read(f"workspace/checkpoint_history/receipts/{ident}/response.json")} for ident in ids]
            state["used"][counter] = len(ids)
        state["used"]["evaluations"] = len(state["evaluations"])
        state["initial_parent_id"] = self.parent
        if controller._best()["id"] != self.parent:
            raise ValueError("The checkpoint is not the historical search winner")
        controller._save()
        controller._event({"type": "checkpoint_restored", "checkpoint": self.ident, "sha256": self.sha256})


def file_digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def checkpoint_oracle_manifest(checkpoint, previous=None):
    expected = {f"{uuid}-{seed}.pt"
                for workloads in checkpoint.original["task"]["workloads"].values()
                for uuid in workloads for seed in checkpoint.original["evaluator"]["search_seeds"]}
    entries = {}
    prior_files = previous["files"] if previous else {}
    for path in sorted((ORACLE_ROOT / "gdn_fwd").glob("*/*.pt")):
        timestamp = path.stat().st_mtime
        if path.name not in expected or timestamp > checkpoint.manifest["protocol_cut_unix"]:
            continue
        if path.is_symlink():
            raise ValueError(f"Oracle cache contains an unexpected symlink: {path}")
        name = path.relative_to(ORACLE_ROOT).as_posix()
        size = path.stat().st_size
        old = prior_files.get(name)
        if old and old["size"] == size and old["mtime_unix"] == timestamp:
            entries[name] = old  # All copied bytes are independently verified before dispatch.
        else:
            entries[name] = {"size": size, "mtime_unix": timestamp, "sha256": file_digest(path)}
    if {Path(name).name for name in entries} != expected or len(entries) != len(expected):
        raise ValueError("The checkpoint does not have exactly one reference output per search seed and workload")
    return {"checkpoint": checkpoint.ident, "cut_unix": checkpoint.manifest["protocol_cut_unix"], "files": entries}


def restore_oracle(manifest_file, destination, *, seed_zero_only=False):
    manifest = read_json(Path(manifest_file))
    for name, metadata in manifest["files"].items():
        parts = name.split("/")
        if (len(parts) != 3 or parts[0] != "gdn_fwd" or
                any(part in {"", ".", ".."} or "\\" in part or ":" in part for part in parts)):
            raise ValueError(f"Invalid reference-cache entry: {name}")
        if seed_zero_only and not name.endswith("-0.pt"):
            continue
        source = ORACLE_ROOT / name
        target = destination / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            pending = target.with_suffix(".copying")
            try:
                shutil.copyfile(source, pending)
                if pending.stat().st_size != metadata["size"] or file_digest(pending) != metadata["sha256"]:
                    raise ValueError(f"Oracle cache bytes changed: {name}")
                os.replace(pending, target)
            finally:
                pending.unlink(missing_ok=True)
        elif target.stat().st_size != metadata["size"] or file_digest(target) != metadata["sha256"]:
            raise ValueError(f"Copied reference output changed: {name}")


class CheckpointController(Controller):
    def __init__(self, config, root, backend, evaluator, checkpoint, message, cancel):
        super().__init__(config, root, backend, evaluator)
        self.checkpoint = checkpoint
        self.message = message
        self.cancel = cancel

    def _prepare(self, resume):
        if resume:
            raise ValueError("A partially exposed checkpoint branch requires explicit evidence recovery")
        if not super()._prepare(False):
            return False
        self.start = None
        self.base_active = self.base_queue = 0.0
        self.state.update(active_seconds=0.0, search_active_seconds=0.0,
                          queue_seconds=0.0, search_queue_seconds=0.0)
        self.checkpoint.seed_controller(self)
        if self.config.get("checkpoint_oracle_manifest"):
            restore_oracle(self.config["checkpoint_oracle_manifest"], self.root / ".oracle-cache")
        return True

    def _implementation_hashes(self):
        return {**super()._implementation_hashes(), "campaign.py": digest(Path(__file__).read_bytes())}

    def _episode_decision(self, candidates, active, generated_index, draw_seed):
        parent = self.checkpoint.parent
        return {"parent_id": parent, "policy": "frozen_checkpoint", "probabilities": {parent: 1.0}}

    def _prepare_episode_workspace(self, workspace):
        self.checkpoint.restore_workspace(workspace)

    def _prompt(self, parent, generated_index):
        # The archived prompt predates the checkpoint and instructed a scratch start.
        text = self.checkpoint.files["operator/original_prompt.txt"].decode("utf-8").strip()
        for old, new in {
            "The search has six effective hours, excluding GPU lock queue time.": "The continuation has four effective hours, excluding GPU lock queue time.",
            "Start from scratch in the empty candidate/ directory and implement candidate.py.": "Continue from the restored candidate/ directory.",
            "Subagents may work in this workspace. Coordinate edits and submit GPU requests sequentially.": "Work in this workspace as one agent and submit GPU requests sequentially.",
        }.items():
            if text.count(old) != 1:
                raise ValueError(f"Checkpoint prompt differs from the archived starter: {old}")
            text = text.replace(old, new)
        return text + "\n\n" + COMMON

    def begin_search(self, monotonic):
        with self.mutex:
            if self.start is not None:
                raise RuntimeError("Checkpoint search clock already started")
            self.evaluator_start_queue = self.evaluator.queue_seconds()
            self.start = monotonic
            self._event({"type": "checkpoint_prompt_dispatch", "message_sha256": digest(self.message.encode("utf-8"))})


class CheckpointBackend(CodexBackend):
    def generate(self, request):
        return super().generate({**request, "first_user_message": self.controller.message,
                                 "on_first_user_message": self.controller.begin_search,
                                 "should_cancel": self.controller.cancel.is_set})


def make_config(checkpoint):
    frozen = checkpoint.original
    config = copy.deepcopy(frozen)
    config["limits"]["max_active_seconds"] = CAP_SECONDS
    config["agent"]["allow_subagents"] = False
    config["agent"].update(model=MODEL, effort=EFFORT)
    old = "under the six-hour effective search budget"
    if config["agent"]["native_goal"].count(old) != 1:
        raise ValueError("Unexpected historical Goal budget")
    config["agent"]["native_goal"] = config["agent"]["native_goal"].replace(old, "under the four-hour effective continuation budget")
    config["checkpoint_sha256"] = checkpoint.sha256
    return config


def campaign_plan(checkpoint):
    rng = random.Random(ORDER_SEED)
    assignment = list(PROMPTS)
    rng.shuffle(assignment)
    blocks = []
    for _ in range(checkpoint.original["validation"]["repetitions"]):
        order = ["A", "B", "0019", "0043"]
        rng.shuffle(order)
        blocks.append(order)
    harness = REPO / "experiment-tools/shape_harness"
    historical = checkpoint.read("operator/implementation.json")["files_sha256"]
    implementation = {name: digest((harness / name).read_bytes()) for name in historical}
    return {"checkpoint": checkpoint.ident, "checkpoint_sha256": checkpoint.sha256,
            "max_active_seconds_per_branch": CAP_SECONDS, "historical_comparison_seconds": HISTORICAL_SECONDS,
            "model": MODEL, "effort": EFFORT,
            "model_workers": 2, "gpu_workers": 1, "global_gpu_lock": checkpoint.original["evaluator"]["global_gpu_lock"],
            "search_seeds": checkpoint.original["evaluator"]["search_seeds"],
            "final_seeds": checkpoint.original["evaluator"]["final_seeds"], "seed": ORDER_SEED,
            "slot_order": assignment, "prompts": PROMPTS, "common_instructions": COMMON,
            "validation_order": blocks, "historic_implementation_sha256": historical,
            "launch_implementation_sha256": implementation,
            "oracle_manifest_sha256": file_digest(ORACLE_MANIFEST) if ORACLE_MANIFEST.is_file() else None,
            "campaign_sha256": digest(Path(__file__).read_bytes())}


def transport_status():
    return {"ready": False, "reason": "Historical transport not distributed"}


def run_branch(label, root, checkpoint, config, cancel):
    evaluator = CommandEvaluator(config["evaluator"], config["task"]["shape_ids"])
    backend = CheckpointBackend(config["agent"]["command"])
    controller = CheckpointController(config, root / label, backend, evaluator, checkpoint, PROMPTS[label], cancel)
    backend.controller = controller
    return controller.run(phase="search")


def collect_search(root, config):
    sources = {}
    windows = {}
    for label in PROMPTS:
        branch = root / label
        state = read_json(branch / "state.json")
        verify_search_complete(branch, config, state)
        selected = read_json(branch / "selection.json")["candidate"]
        sources[label] = (branch / "selected/source", selected["source_sha256"])
        records = [r for r in state["evaluations"] if not r.get("historical") and r["phase"] == "search"]
        before_cutoff = [r for r in records if r["search_active_seconds"] <= HISTORICAL_SECONDS]
        ids = {r["id"] for r in before_cutoff}
        eligible = [c for c in state["candidates"] if c.get("historical") or c["evaluation_id"] in ids]
        winner = min(eligible, key=lambda c: (-c["log_score"], c["created_index"], c["id"]))
        windows[label] = {"evaluation_ids": [r["id"] for r in before_cutoff],
                          "selected_at_historical_horizon": winner["id"],
                          "selected_at_branch_deadline": selected["id"],
                          "search_active_seconds": state["search_active_seconds"],
                          "search_queue_seconds": state["search_queue_seconds"]}
    for label in ("0019", "0043"):
        source = TRACE / label / "source"
        sources[label] = (source, read_json(TRACE / label / "submission.json")["source_sha256"])
    atomic_json(root / "search-windows.json", windows)
    return sources


def final_evaluations(root, config, order, sources, retry_block=None, reason=None):
    evaluator = CommandEvaluator(config["evaluator"], config["task"]["shape_ids"])
    task = config["task"]
    root = root / "validation"
    root.mkdir(exist_ok=True)
    if config.get("checkpoint_oracle_manifest"):
        restore_oracle(config["checkpoint_oracle_manifest"], root / ".oracle-cache", seed_zero_only=True)
    results = []
    if retry_block is not None:
        block = root / f"block-{retry_block:02d}"
        if not block.is_dir() or (block / "retry").exists() or not reason:
            raise ValueError("A validation block can be repeated once with a documented infrastructure cause")
        if (block / "block-result.json").exists() and not any(
                r["status"] in {"error", "timeout"} for r in read_json(block / "block-result.json")):
            raise ValueError("A completed block with no infrastructure error cannot be repeated")
        (block / "retry").mkdir()
        atomic_json(block / "retry/reason.json", {"infrastructure_cause": reason})
    for number, labels in enumerate(order, 1):
        base = root / f"block-{number:02d}"
        block = base / "retry" if (base / "retry").exists() else base
        record = block / "block-result.json"
        if record.exists():
            results.append(read_json(record))
            continue
        if block.exists() and any(p.name != "reason.json" for p in block.iterdir()):
            raise RuntimeError(f"Incomplete validation block {number}; inspect the recorded failure before any retry")
        block.mkdir(exist_ok=True)
        rows = []
        for index, label in enumerate(labels, 1):
            source, checksum = sources[label]
            attempt = 2 if block.name == "retry" else 1
            destination = root / "evaluations" / f"b{number:02d}-a{attempt}-{index:02d}-{label}"
            # Keep block-local evidence for retry detection and audit.
            destination.mkdir(parents=True, exist_ok=False)
            atomic_json(block / f"{index:02d}-{label}.json", {"record": str(destination.relative_to(root))})
            manifest = snapshot(source, destination / "source", implementation_only=True)
            atomic_json(destination / "source-manifest.json", manifest)
            if manifest["sha256"] != checksum:
                raise ValueError(f"Frozen validation source changed for {label}")
            result = evaluator.evaluate(destination / "source", destination, phase="final")
            if bundle_hash(destination / "source") != checksum:
                raise RuntimeError(f"Validation changed the frozen source for {label}")
            score = None
            if result["status"] == "ok" and result["all_pass"]:
                score = math.fsum(task["weights"][shape] * (math.log(task["reference_us"][shape])
                                  - math.log(result["latencies_us"][shape])) for shape in task["shape_ids"])
            row = {"label": label, "source_sha256": checksum, "status": result["status"], "log_score": score,
                   "gpu_seconds": result["gpu_seconds"], "queue_seconds": result["queue_seconds"],
                   "error": result["error"]}
            atomic_json(destination / "receipt.json", row)
            rows.append(row)
        atomic_json(record, rows)
        results.append(rows)
    atomic_json(root / "summary.json", validation_summary(results, sources))


def validation_summary(blocks, sources):
    indexed = [{r["label"]: r for r in rows} for rows in blocks]
    summary = {"blocks": blocks, "scores": {}, "paired_ratios": {}}
    for label in sources:
        logs = [block[label]["log_score"] for block in indexed]
        summary["scores"][label] = math.exp(math.fsum(logs) / len(logs)) if None not in logs else None
    for label, reference in (("A", "B"), ("A", "0019"), ("B", "0019"), ("A", "0043"), ("B", "0043")):
        matched = [math.exp(block[label]["log_score"] - block[reference]["log_score"])
                   if None not in (block[label]["log_score"], block[reference]["log_score"]) else None for block in indexed]
        geometric = math.exp(math.fsum(map(math.log, matched)) / len(matched)) if None not in matched else None
        same_source = sources[label][1] == sources[reference][1]
        summary["paired_ratios"][f"{label}/{reference}"] = {
            "ratios": matched, "geomean_ratio": geometric, "same_source": same_source,
            "implementation_gain": 0 if same_source else geometric - 1 if geometric is not None else None,
            "passes_improvement_threshold": (not same_source and geometric is not None and geometric >= 1.05
                                             and all(ratio > 1 for ratio in matched)),
        }
    return summary


def launch(root, checkpoint, plan, *, finalize_only=False, retry_block=None, reason=None):
    if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        raise RuntimeError("Launch in HISTORICAL_WSL with the historical runtime environment")
    config = validate_config(make_config(checkpoint), HERE)
    if config["evaluator"]["source_files_sha256"] != checkpoint.original["evaluator"]["source_files_sha256"]:
        raise RuntimeError("A frozen evaluator dependency changed")
    if not finalize_only and not transport_status()["ready"]:
        raise RuntimeError("Live model transport is not distributed")
    if not plan["oracle_manifest_sha256"] or file_digest(ORACLE_MANIFEST) != plan["oracle_manifest_sha256"]:
        raise RuntimeError("The private checkpoint oracle inventory has not been frozen")
    if not finalize_only:
        report = read_json(PREFLIGHT_REPORT)
        if report["status"] != "ready" or report["plan"] != plan:
            raise RuntimeError("Run the HISTORICAL_WSL preflight for this exact campaign before launch")
    config["checkpoint_oracle_manifest"] = str(ORACLE_MANIFEST)
    config["checkpoint_oracle_sha256"] = plan["oracle_manifest_sha256"]
    root.mkdir(parents=True, exist_ok=True)
    with RunLock(root / "campaign.lock"):
        manifest = root / "campaign.json"
        if finalize_only:
            if read_json(manifest) != plan:
                raise RuntimeError("The frozen campaign plan changed")
        else:
            if manifest.exists() or any((root / label).exists() for label in PROMPTS):
                raise RuntimeError("A campaign already ran here; inspect its durable evidence")
            atomic_json(manifest, plan)
            cancel = threading.Event()
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="gdn-checkpoint") as workers:
                jobs = [workers.submit(run_branch, label, root, checkpoint, config, cancel)
                        for label in plan["slot_order"]]
                try:
                    for job in jobs:
                        job.result()
                except KeyboardInterrupt:
                    cancel.set()
                    raise
                except Exception:
                    # Let the other authorized and independent branch keep its own evidence.
                    for job in jobs:
                        try:
                            job.result()
                        except Exception:
                            pass
                    raise
        sources = collect_search(root, config)
        final_evaluations(root, config, plan["validation_order"], sources, retry_block, reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "runs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--finalize", action="store_true")
    parser.add_argument("--retry-block", type=int, choices=(1, 2, 3))
    parser.add_argument("--infrastructure-cause")
    args = parser.parse_args()
    if args.retry_block is not None and (not args.finalize or not args.infrastructure_cause):
        parser.error("--retry-block requires --finalize and --infrastructure-cause")
    checkpoint = Checkpoint()
    plan = campaign_plan(checkpoint)
    if args.execute or args.finalize:
        launch(args.root.resolve(), checkpoint, plan, finalize_only=args.finalize,
               retry_block=args.retry_block, reason=args.infrastructure_cause)
    else:
        print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
