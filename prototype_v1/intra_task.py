"""Task-local, evidence-bound knowledge updates; no model or GPU execution."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import re
import shutil

from archive_store import Archive
from shape_harness.storage import atomic_json, canonical_hash, read_json


_ENTRY_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_STATUSES = {"observed", "hypothesis", "needs_review", "refuted"}
_CHANGE_KEYS = {"action", "id", "expected_revision", "statement", "status", "scope", "evidence_ids", "next_test"}
_RAW_FILES = ("prompt.txt", "prompt-manifest.json", "trace/protocol.jsonl", "trace/backend-result.json",
              "search-events.jsonl", "workspace/inputs.json")


def _text(value, label, maximum=8000, *, empty=False):
    if not isinstance(value, str) or len(value) > maximum or (not empty and not value.strip()):
        raise ValueError(f"{label} must be {'possibly empty' if empty else 'nonempty'} text of at most {maximum} characters")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def new_knowledge(task_id: str, run_id: str, seed: dict | None = None) -> dict:
    _text(task_id, "task_id")
    _text(run_id, "run_id")
    if seed is not None and not isinstance(seed, dict):
        raise ValueError("seed must be an object")
    return {"schema": 1, "task_id": task_id, "run_id": run_id, "version": 0,
            "seed": deepcopy(seed or {}), "entries": {}, "last_snapshot_id": None}


def _safe_path(root: Path, path: Path):
    """Reject links/junctions and escapes before copying or reading material."""
    root, path = Path(root).absolute(), Path(path).absolute()
    if not path.is_relative_to(root) or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Evidence path escapes its root")
    for current in (path, *path.parents):
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Evidence links are not allowed")
        if current == root:
            break
    return path


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(root):
    result = {}
    for path in sorted(root.rglob("*")):
        _safe_path(root, path)
        if path.is_file() and path != root / "manifest.json":
            result[path.relative_to(root).as_posix()] = _digest(path)
    return result


def _descriptor(destination, manifest):
    return {key: manifest[key] for key in ("schema", "task_id", "run_id", "round_id", "snapshot_id", "evidence_ids")} | {
        "root": str(destination), "index": str(destination / "index.json"),
        "manifest": str(destination / "manifest.json")}


def _round_number(value):
    if not isinstance(value, str) or not re.fullmatch(r"r[0-9]+", value):
        raise ValueError("Evidence round_id must be r followed by digits")
    return int(value[1:])


def build_evidence_view(archive, workers: list[dict], destination: Path,
                        *, task_id: str, run_id: str, round_id: str) -> dict:
    """Freeze public Archive plus actual closed Worker traces, never host mounts.

    An existing completed view is checked and reused, even if the source Archive
    has subsequently grown. A manifest is the completion marker.
    """
    for key, value in (("task_id", task_id), ("run_id", run_id), ("round_id", round_id)):
        _text(value, key)
    cutoff = _round_number(round_id)
    destination = Path(destination).absolute()
    _safe_path(destination.parent, destination)
    identity = {"schema": 1, "task_id": task_id, "run_id": run_id, "round_id": round_id}
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        _safe_path(destination, manifest_path)
        manifest = read_json(manifest_path)
        body = {key: value for key, value in manifest.items() if key != "snapshot_id"}
        if (any(manifest.get(key) != value for key, value in identity.items())
                or canonical_hash(body) != manifest.get("snapshot_id")
                or _files(destination) != manifest.get("files")):
            raise ValueError("Frozen analysis evidence changed or belongs to another task/round")
        return _descriptor(destination, manifest)

    state_path = archive.run / "execution.json"
    if state_path.exists():
        _safe_path(archive.run, state_path)
        state = read_json(state_path)
        if state.get("execution_id") != run_id or state.get("task_id") != task_id:
            raise ValueError("Archive identity differs from analysis task/run")
    view = Archive(destination)
    rows = view.copy_search_from(archive, public=True)
    index = {path.name: {"candidate_id": path.name, "source": path.relative_to(destination).as_posix()}
             for path in sorted(view.bundles.iterdir())}
    for row in rows:
        assignment = row.get("assignment", {})
        if assignment.get("run_id") == run_id and _round_number(assignment.get("round_id")) > cutoff:
            raise ValueError("Archive contains evidence from a future round")
        candidate = row.get("candidate_id")
        doc = {"candidate_id": candidate, "source": index.get(candidate, {}).get("source"),
               "receipt": f"archive/submissions/{row['submission_id']}.json", "status": row["status"]}
        index[row["submission_id"]] = doc
        if row.get("evaluation_id"):
            index[row["evaluation_id"]] = doc

    history, missing, execution_ids = [], [], set()
    if not isinstance(workers, list):
        raise ValueError("workers must contain settled Worker records")
    for worker in workers:
        ident = worker.get("task_id")
        if (not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ident)):
            raise ValueError("Worker task_id must be a safe identifier")
        worker_ref = f"worker:{ident}"
        if _round_number(worker.get("round_id")) > cutoff:
            raise ValueError("Worker is from a future round")
        if worker_ref in index:
            raise ValueError("Duplicate Worker task_id")
        entry = {key: deepcopy(worker[key]) for key in
                 ("task_id", "round_id", "execution_id", "status", "stop_reason", "task",
                  "submission_ids", "usage", "resources_used") if key in worker}
        entry["raw_files"] = {}
        index[worker_ref] = {"worker": f"worker-traces/{ident}/worker.json"}
        record = worker.get("record")
        if not isinstance(record, str) or not record or Path(record).is_absolute():
            raise ValueError("Worker record must be a relative run path")
        source = _safe_path(archive.run, archive.run / record)
        execution_id = worker.get("execution_id")
        if execution_id is None:
            if worker.get("status") != "setup_error":
                raise ValueError("Only a setup_error Worker may lack execution identity")
            missing.append({"id": worker_ref, "reason": "setup_error_no_episode"})
        else:
            execution = _safe_path(archive.run, source / "execution.json")
            state = read_json(execution)
            assignment = state.get("assignment", {})
            if (state.get("execution_id") != execution_id or not state.get("ended_at")
                    or state.get("task_id") != task_id
                    or assignment.get("run_id") != run_id
                    or assignment.get("task_id") != ident
                    or assignment.get("round_id") != worker.get("round_id")
                    or state.get("status") not in ("episode_complete", "interrupted")):
                raise ValueError("Worker is not a closed episode of this task")
            own_rows = [row for row in rows if row.get("execution_id") == execution_id]
            if set(worker.get("submission_ids", [])) != {row["submission_id"] for row in own_rows}:
                raise ValueError("Worker submissions do not match the frozen Archive")
            execution_ids.add(execution_id)
            names = list(_RAW_FILES)
            observations = _safe_path(archive.run, source / "observations")
            if observations.exists():
                for path in sorted(observations.rglob("*")):
                    _safe_path(archive.run, path)
                    if path.is_file() and path.suffix.lower() in (".txt", ".md"):
                        names.append(path.relative_to(source).as_posix())
            for name in names:
                path = _safe_path(archive.run, source / name)
                if not path.is_file():
                    missing.append({"id": worker_ref, "file": name, "reason": "not_recorded"})
                    continue
                target = destination / "worker-traces" / ident / name
                _safe_path(destination, target)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                entry["raw_files"][name] = target.relative_to(destination).as_posix()
        worker_path = destination / "worker-traces" / ident / "worker.json"
        _safe_path(destination, worker_path)
        atomic_json(worker_path, entry)
        history.append(entry)
    for row in rows:
        if row.get("execution_id") not in execution_ids:
            missing.append({"id": row["submission_id"], "reason": "external_or_unavailable_raw_episode"})
    atomic_json(destination / "index.json", index)
    atomic_json(destination / "worker-history.json", history)
    body = {**identity, "evidence_ids": sorted(index), "workers": history,
            "unavailable": missing, "files": _files(destination)}
    manifest = {**body, "snapshot_id": canonical_hash(body)}
    atomic_json(manifest_path, manifest)
    return _descriptor(destination, manifest)


def validate_delta(value: dict, knowledge: dict, evidence: dict) -> dict:
    if (not isinstance(value, dict) or set(value) != {"base_version", "changes", "reason"}):
        raise ValueError("Expected base_version, changes and reason")
    if (knowledge.get("schema") != 1 or evidence.get("schema") != 1
            or any(knowledge.get(key) != evidence.get(key) for key in ("task_id", "run_id"))):
        raise ValueError("Knowledge and evidence must belong to the same task/run")
    _text(evidence.get("snapshot_id"), "snapshot_id")
    _text(evidence.get("round_id"), "round_id")
    _integer(knowledge.get("version"), "knowledge version")
    if _integer(value.get("base_version"), "base_version") != knowledge["version"]:
        raise ValueError("Stale knowledge base_version")
    _text(value.get("reason"), "reason", 4000)
    changes, entries = value.get("changes"), knowledge.get("entries")
    if not isinstance(changes, list) or len(changes) > 64 or not isinstance(entries, dict):
        raise ValueError("Expected at most 64 changes and a knowledge entries object")
    visible = evidence.get("evidence_ids")
    if not isinstance(visible, list) or any(not isinstance(ref, str) for ref in visible):
        raise ValueError("Evidence must contain an ID list")
    visible = set(visible)
    seen, new_count = set(), 0
    for change in changes:
        if not isinstance(change, dict) or set(change) != _CHANGE_KEYS:
            raise ValueError("Invalid knowledge change fields")
        ident, action = change["id"], change["action"]
        if not isinstance(ident, str) or not _ENTRY_ID.fullmatch(ident) or ident in seen:
            raise ValueError("Each knowledge change needs a distinct safe ID")
        seen.add(ident)
        expected = _integer(change["expected_revision"], "expected_revision")
        if action == "create":
            if ident in entries or expected != 0:
                raise ValueError("create needs a new ID with expected_revision 0")
            new_count += 1
        elif action in ("update", "retire"):
            if ident not in entries or expected != entries[ident]["revision"]:
                raise ValueError("Knowledge revision does not match")
        else:
            raise ValueError("Unknown knowledge action")
        if not isinstance(change["status"], str) or change["status"] not in _STATUSES:
            raise ValueError("Unknown knowledge status")
        for field in ("statement", "scope", "next_test"):
            _text(change[field], field, empty=field == "next_test")
        refs = change["evidence_ids"]
        if (not isinstance(refs, list) or not 1 <= len(refs) <= 64
                or any(not isinstance(ref, str) or ref not in visible for ref in refs)
                or len(set(refs)) != len(refs)):
            raise ValueError("Knowledge references must be distinct visible evidence IDs")
    if len(entries) + new_count > 256:
        raise ValueError("Knowledge exceeds 256 entries")
    return deepcopy(value)


def apply_delta(knowledge: dict, delta: dict, evidence: dict) -> dict:
    delta = validate_delta(delta, knowledge, evidence)
    result = deepcopy(knowledge)
    if not delta["changes"]:
        return result
    for change in delta["changes"]:
        entry = {key: deepcopy(value) for key, value in change.items() if key not in ("action", "expected_revision")}
        entry.update(revision=change["expected_revision"] + 1, active=change["action"] != "retire",
                     last_action=change["action"], round_id=evidence["round_id"], snapshot_id=evidence["snapshot_id"])
        result["entries"][change["id"]] = entry
    result["version"] += 1
    result["last_snapshot_id"] = evidence["snapshot_id"]
    return result
