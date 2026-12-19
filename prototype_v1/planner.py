"""Configuration and file contract for the P0 and P1 planning roles."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import stat

from shape_harness.storage import read_json


MAX_MODEL_SESSIONS = 3
MAX_RESULT_BYTES = 1024 * 1024
PROMPT_DESIGN = Path(__file__).resolve().parent / "prompts" / "planner"
DEFAULT_PROMPTS = {
    "single_planner": PROMPT_DESIGN / "Single_Planner.txt",
    "proposer": PROMPT_DESIGN / "Proposer.txt",
    "integrator": PROMPT_DESIGN / "Integrator.txt",
}


def configure_planner(config, base):
    settings = config["planner"]
    if not isinstance(settings, dict) or settings.get("mode") not in ("p0", "p1"):
        raise ValueError("planner.mode must be p0 or p1")
    for key, default in (("proposer_count", 2), ("max_workers", 2), ("max_rounds", 1)):
        value = settings.setdefault(key, default)
        if key == "max_rounds" and value is None and config["budget"].get("mode") == "time_only":
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"planner.{key} must be a positive integer")
    if config["budget"].get("mode") == "time_only":
        slices = settings.setdefault("time_only", {"planning_seconds": 300, "worker_seconds": 3600})
        if (not isinstance(slices, dict) or set(slices) != {"planning_seconds", "worker_seconds"}
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                       for value in slices.values())):
            raise ValueError("planner.time_only needs positive planning_seconds and worker_seconds")
    if settings["mode"] == "p1" and settings["proposer_count"] < 2:
        raise ValueError("P1 requires at least two independent Proposers")
    if "command" in settings:
        command = settings["command"]
        if not isinstance(command, list) or not command or any(not isinstance(part, str) or not part for part in command):
            raise ValueError("planner.command must be a nonempty app-server argv list")

    prompts = settings.setdefault("prompts", {})
    if not isinstance(prompts, dict) or set(prompts) - DEFAULT_PROMPTS.keys():
        raise ValueError("Use planner.prompts with single_planner, proposer and integrator keys")
    files = {}
    for role, default in DEFAULT_PROMPTS.items():
        files[role] = prompts[role] = checked_path(base, prompts.get(role, str(default)))
    for key in ("context_file", "knowledge_file"):
        if key in settings:
            files[key] = settings[key] = checked_path(base, settings[key])
            if not isinstance(read_json(Path(files[key])), dict):
                raise ValueError(f"planner.{key} must contain a JSON object")
    settings["file_sha256"] = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                               for name, path in files.items()}
    from extension import configure_extension
    configure_extension(config, base)


def checked_path(base, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Planner inputs must be configured as file paths")
    path = (base / value).resolve(strict=True)
    if not path.is_file() or not path.read_text(encoding="utf-8-sig").strip():
        raise ValueError(f"Expected a nonempty UTF-8 file: {path}")
    return str(path)


def frozen_text(settings, name):
    path = settings["prompts"][name] if name in DEFAULT_PROMPTS else settings.get(name)
    if path is None:
        return None
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != settings["file_sha256"][name]:
        raise RuntimeError(f"Planner input changed after configuration freeze: {name}")
    return data.decode("utf-8-sig")


def role_instructions(role):
    collection = "proposals" if role == "proposer" else "tasks"
    lines = [
        "# Planning workspace",
        "",
        "Read context.json for the task, frozen evidence paths and current resources. The Archive directory is read-only.",
        "Use file reads, search and diff to inspect existing evidence. Work requiring new measurements belongs in a task.",
        f'Write result.json with a top-level "{collection}" array and an optional text "reason". '
        "Include a reason when the array is empty.",
        'Each item has an "instruction" (nonempty text), optional "base_id" (a source ID or null for an empty start), '
        'and optional "reference_ids" (an array of IDs from context.json’s Archive index).',
    ]
    if role == "integrator":
        lines.append('Each task may include "proposal_ids" from context.json. Omit it or use [] for a new direction.')
    if role != "proposer":
        lines.append('The "tasks" array must fit the Worker limit in context.json.')
    return "\n".join(lines) + "\n"


def archive_output(workspace, record):
    path = workspace / "result.json"
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.is_symlink() or info.st_size > MAX_RESULT_BYTES:
        raise ValueError("result.json must be a regular file of at most 1 MiB")
    data = path.read_bytes()
    (record / "output.raw.json").write_bytes(data)
    return json.loads(data.decode("utf-8-sig"))


def validate_output(value, role, archive, *, worker_limit, proposal_ids=()):
    collection = "proposals" if role == "proposer" else "tasks"
    if not isinstance(value, dict) or set(value) - {collection, "reason"}:
        raise ValueError(f"Expected an object with {collection} and optional reason")
    rows, reason = value.get(collection), value.get("reason")
    if not isinstance(rows, list) or (role != "proposer" and len(rows) > worker_limit):
        raise ValueError(f"{collection} must be a list within the applicable limit")
    if (reason is not None or not rows) and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("An empty result requires a nonempty reason")
    normalized = []
    for row in rows:
        keys = {"instruction", "base_id", "reference_ids"}
        if role == "integrator":
            keys.add("proposal_ids")
        if not isinstance(row, dict) or set(row) - keys:
            raise ValueError(f"Invalid item in {collection}")
        instruction, base = row.get("instruction"), row.get("base_id")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Each item needs a nonempty instruction")
        if base is not None and (not isinstance(base, str) or not archive.get(base, {}).get("source")):
            raise ValueError("base_id must identify a visible archived source")
        refs = valid_ids(row.get("reference_ids", []), archive, "reference_ids")
        origins = valid_ids(row.get("proposal_ids", []), proposal_ids, "proposal_ids")
        normalized.append({"instruction": instruction, "base_id": base, "reference_ids": refs,
                           "proposal_ids": origins})
    return {collection: normalized, "reason": reason}


def valid_ids(values, allowed, field):
    if (not isinstance(values, list) or
            any(not isinstance(value, str) or value not in allowed for value in values) or
            len(set(values)) != len(values)):
        raise ValueError(f"{field} must be a list of distinct visible IDs")
    return values
