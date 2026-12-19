"""Materialize explicitly selected, content-pinned skills for a model call."""

import hashlib
from pathlib import Path
import re


def validate_skills(skills):
    if not isinstance(skills, dict):
        raise ValueError("agent.skills must be a mapping")
    for name, item in skills.items():
        if (not re.fullmatch(r"[a-z][a-z0-9-]*", name) or not isinstance(item, dict)
                or set(item) != {"file", "sha256"} or not isinstance(item["file"], str)
                or not Path(item["file"]).is_absolute() or not isinstance(item["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
            raise ValueError("Each experiment skill needs a safe name, absolute path and SHA-256")


def materialize_skills(agent, workspace):
    paths = []
    for name, item in sorted(agent.get("skills", {}).items()):
        data = Path(item["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Experiment skill changed since configuration: {name}")
        relative = Path("skills") / name / "SKILL.md"
        target = workspace / relative
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        paths.append(relative.as_posix())
    if paths:
        return "\nFrozen experiment skills available for optional reading:\n" + "".join(f"- {path}\n" for path in paths)
    return ""
