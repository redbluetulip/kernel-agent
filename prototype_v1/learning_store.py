"""Immutable, independently versioned learning artifacts; only hosts write here."""
from pathlib import Path
import re

from shape_harness.storage import RunLock, atomic_json, canonical_hash, read_json


def verify_task_source(root, *, evidence_kind, group=None, split="development", seen=None):
    """Validate frozen split provenance, including imported historical receipts.

    Learning does not silently relabel imported measurements as a new task.
    Cross-run kernel history is confined to the same declared task family/split.
    """
    root = Path(root).resolve(strict=True)
    seen = set() if seen is None else seen
    config = read_json(root / "configuration.json")
    state = read_json(root / "execution.json")
    snapshot = read_json(root / "extension/snapshot.json")
    digest = snapshot.pop("sha256")
    ext = config.get("planner", {}).get("extension", {})
    if (canonical_hash(snapshot) != digest or snapshot["fingerprint"] != state["fingerprint"]
            or snapshot["split"] != ext.get("split") or snapshot["task_family"] != ext.get("task_family")):
        raise ValueError("Source frozen split/group or snapshot integrity mismatch")
    if not state.get("ended_at") or not (root / "final.json").is_file():
        raise ValueError("Source must be a completed task")
    if config["evidence_kind"] != evidence_kind or snapshot["split"] != split:
        raise ValueError("Source evidence kind or frozen split mismatch")
    if group is not None and snapshot["task_family"] != group:
        raise ValueError("Historical source task family mismatch")
    if root not in seen:
        seen.add(root)
        for path in (root / "archive/submissions").glob("*.json"):
            row = read_json(path)
            if row.get("imported_from"):
                verify_task_source(row["imported_from"], evidence_kind=evidence_kind,
                                   group=snapshot["task_family"], split=split, seen=seen)
    return snapshot


class LearningStore:
    def __init__(self, root, kind):
        if kind not in ("experience", "prompt"):
            raise ValueError("Unknown learning namespace")
        self.root = Path(root).resolve() / kind
        self.kind = kind

    def head(self):
        path = self.root / "HEAD.json"
        return read_json(path)["version"] if path.exists() else None

    def read(self, version=None):
        version = version or self.head()
        if version is None:
            return None
        if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{64}", version):
            raise ValueError("Invalid learning version")
        value = read_json(self.root / "versions" / (version + ".json"))
        if canonical_hash(value) != version or value.get("kind") != self.kind:
            raise ValueError("Learning artifact integrity mismatch")
        return {"version": version, **value}

    def publish(self, payload, *, parent, provenance):
        self.root.mkdir(parents=True, exist_ok=True)
        value = {"kind": self.kind, "parent": parent, "payload": payload, "provenance": provenance}
        version = canonical_hash(value)
        with RunLock(self.root / "publish.lock"):
            head = self.head()
            if head == version:
                self.read(version)
                return version
            if head != parent:
                raise ValueError("Learning HEAD changed; explicit rebase required")
            target = self.root / "versions" / (version + ".json")
            if target.exists():
                self.read(version)
            else:
                atomic_json(target, value)
            atomic_json(self.root / "HEAD.json", {"version": version})
        return version
