"""Durable run state and content-addressed, source-only candidate bundles."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time

CODE_EXTENSIONS = {".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".c"}
RUNTIME_EXTENSIONS = {".json", ".toml", ".txt"}
SOURCE_EXTENSIONS = CODE_EXTENSIONS | RUNTIME_EXTENSIONS | {".md"}
BUNDLE_MANIFEST = "bundle.json"


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    handle, name = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows readers may briefly hold a handle without FILE_SHARE_DELETE.
        # Keep the same fully fsynced temporary file and retry the atomic replace;
        # never degrade to truncating the live state file. Permanent ACL errors
        # still propagate after a bounded interval.
        deadline = time.monotonic() + 2.0
        while True:
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def canonical_hash(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _runtime_files(contents):
    def manifest_object(pairs):
        if len(pairs) != 1 or pairs[0][0] != "runtime_files":
            raise ValueError("Expected exactly one runtime_files field")
        return dict(pairs)

    try:
        manifest = json.loads(contents.decode("utf-8-sig"), object_pairs_hook=manifest_object)
    except ValueError as error:
        raise ValueError("Invalid bundle.json runtime file manifest") from error
    if not isinstance(manifest, dict) or not isinstance(manifest["runtime_files"], list):
        raise ValueError("bundle.json requires a runtime_files list")
    declared = set()
    for name in manifest["runtime_files"]:
        if (not isinstance(name, str) or any(character in name for character in ("\\", ":", "\x00"))
                or any(part in {"", ".", "..", "__pycache__"} for part in name.split("/"))
                or name == BUNDLE_MANIFEST or Path(name).suffix.lower() not in RUNTIME_EXTENSIONS):
            raise ValueError(f"Invalid bundle.json runtime file: {name!r}")
        if name in declared:
            raise ValueError(f"Duplicate bundle.json runtime file: {name!r}")
        declared.add(name)
    return declared


def _read_source_file(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Only regular source files are allowed")
    data = path.read_bytes()
    if len(data) > 10 * 1024**2:
        raise ValueError("Candidate source bundle exceeds size limit")
    return data


def _files(source: Path, *, implementation_only=False):
    source = Path(source)
    if source.is_symlink() or (hasattr(source, "is_junction") and source.is_junction()) or not source.is_dir():
        raise ValueError("Candidate must be a real directory, not a symlink")
    entries = {}
    for path in sorted(source.rglob("*")):
        # Reject links even for excluded extensions: a bundle cannot silently depend
        # on a mutable reference outside its recorded content.
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("Candidate links/junctions are not allowed")
        if "__pycache__" not in path.parts:
            entries[path.relative_to(source).as_posix()] = path

    declared = set()
    manifest_data = None
    extensions = CODE_EXTENSIONS if implementation_only else SOURCE_EXTENSIONS
    if implementation_only and BUNDLE_MANIFEST in entries:
        declared = _runtime_files(_read_source_file(entries[BUNDLE_MANIFEST]))
        for name in sorted(declared):
            if name not in entries or not entries[name].is_file():
                raise ValueError(f"Missing or non-regular bundle.json runtime file: {name!r}")
        manifest_data = (json.dumps({"runtime_files": sorted(declared)}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    total = 0
    files = []
    for name, path in entries.items():
        if manifest_data is not None and name == BUNDLE_MANIFEST:
            data = manifest_data
        elif path.is_file() and (name in declared or path.suffix.lower() in extensions):
            data = _read_source_file(path)
        else:
            continue
        total += len(data)
        if len(data) > 10 * 1024**2 or total > 32 * 1024**2:
            raise ValueError("Candidate source bundle exceeds size limit")
        files.append((name, data))
    if not any(name == "candidate.py" for name, _ in files):
        raise ValueError("Candidate bundle must contain candidate.py")
    return files


def bundle_hash(source: Path, *, implementation_only=False) -> str:
    digest = hashlib.sha256()
    for name, data in _files(source, implementation_only=implementation_only):
        # Length prefixes prevent ambiguous filename/content boundaries.
        encoded = name.encode()
        digest.update(len(encoded).to_bytes(8, "big") + encoded)
        digest.update(len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


def snapshot(source: Path, destination: Path, *, implementation_only=False) -> dict:
    """Capture and hash source bytes, optionally including only implementation files."""
    files = _files(source, implementation_only=implementation_only)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    hashes = {}
    for name, data in files:
        encoded = name.encode()
        digest.update(len(encoded).to_bytes(8, "big") + encoded)
        digest.update(len(data).to_bytes(8, "big") + data)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return {"sha256": digest.hexdigest(), "files": hashes}


def verified_copy(source: Path, destination: Path, expected_hash: str, *, implementation_only=False):
    manifest = snapshot(source, destination, implementation_only=implementation_only)
    if manifest["sha256"] != expected_hash:
        raise RuntimeError("Archived candidate content changed; refusing to continue")
    return manifest


class RunLock:
    """Cross-process advisory lock. The persistent lock file is not a stale lock."""
    def __init__(self, path: Path):
        self.path = Path(path)
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0, os.SEEK_END)
                if not self.stream.tell():
                    self.stream.write(b"0")
                    self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            self.stream = None
            raise RuntimeError("Run is already owned by another controller") from exc
        return self

    def __exit__(self, *args):
        if self.stream:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            self.stream.close()
            self.stream = None
