"""Freeze and render replaceable Worker templates without interpreting task text."""

import hashlib
import json
from pathlib import Path
from string import Template

from shape_harness.storage import atomic_json


PROMPTS = Path(__file__).resolve().parent / "prompts"


def worker_templates(config, base=None):
    settings = config.get("worker", {})
    if not isinstance(settings, dict) or set(settings) - {"prompts"}:
        raise ValueError("worker accepts a prompts object")
    paths = settings.get("prompts", {})
    if not isinstance(paths, dict) or set(paths) - {"fixed", "dynamic"}:
        raise ValueError("worker.prompts accepts fixed and dynamic UTF-8 file paths")
    templates = {}
    for name in ("fixed", "dynamic"):
        filename = paths.get(name, str(PROMPTS / f"worker_{name}.md"))
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"worker.prompts.{name} must be a file path")
        path = ((base or Path.cwd()) / filename).resolve(strict=True)
        data = path.read_bytes()
        text = data.decode("utf-8-sig")
        if not text.strip():
            raise ValueError(f"Empty Worker {name} template: {path}")
        templates[name] = {"file": str(path), "sha256": hashlib.sha256(data).hexdigest(), "text": text}
    return templates


def template_versions(templates):
    return {role: {name: template[name] for name in ("file", "sha256")}
            for role, template in templates.items()}


def write_worker_prompt(root, templates, inputs, instruction):
    assignment = inputs.get("assignment") or {}
    references = [item["candidate_id"] for item in inputs["references"]]
    values = {
        "task_file": "task.json", "inputs_file": "inputs.json", "workspace_file": "WORKSPACE.md",
        "knowledge_file": inputs.get("knowledge", "Unavailable"),
        "proposal_id": assignment.get("task_id") or inputs["execution_id"],
        "snapshot_id": assignment.get("snapshot_id") or "standalone",
        "instruction": instruction or "Use the optimization goal in task.json.",
        "objective": assignment.get("objective") or instruction or "Use the optimization goal in task.json.",
        "suggested_direction": assignment.get("suggested_direction") or "See the instruction in inputs.json.",
        "base_candidate_id": inputs["initial"]["candidate_id"] if inputs["initial"]["kind"] != "empty" else "Empty start",
        "reference_ids": json.dumps(references, ensure_ascii=False),
        "budget": json.dumps(inputs["budget"], ensure_ascii=False, sort_keys=True),
        "constraints": assignment.get("constraints") or "See the contract in task.json.",
    }
    try:
        dynamic = Template(templates["dynamic"]["text"]).substitute(values).strip()
    except (KeyError, ValueError) as error:
        raise ValueError(f"Invalid Worker dynamic template: {error}") from error
    fixed = templates["fixed"]["text"].strip()
    rendered = f"{fixed}\n\n{dynamic}"
    payload = rendered.encode("utf-8")
    (root / "prompt.txt").write_bytes(payload)
    (root / "prompt.fixed.txt").write_bytes(fixed.encode("utf-8"))
    (root / "prompt.dynamic.txt").write_bytes(dynamic.encode("utf-8"))
    atomic_json(root / "prompt-manifest.json", {"templates": template_versions(templates),
                                               "sha256": hashlib.sha256(payload).hexdigest()})
    return rendered
