"""Execution-local Archive and read-only host queries for search evidence."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment-tools"))

from shape_harness.storage import atomic_json, bundle_hash, read_json, snapshot


_PUBLIC_FILES = {"diagnostics.json", "diagnostic.txt", "profile.csv"}
_EVALUATION_FILES = ("evaluation.json", "evaluation.log", "invocation.json", "normalized.json",
                     "profile.csv", "profile.ncu-rep", "profile-import.log")
_EXECUTION_FILES = ("prompt.txt", "prompt-manifest.json",
                    "trace/protocol.jsonl", "trace/backend-result.json", "workspace/inputs.json",
                    "workspace/notes.md", "workspace/NOTES.md")
_ABSOLUTE_PATH = re.compile(r'''(?<![\w.])(?:[A-Za-z]:[\\/]|/)[^\s"'<>:;,()\[\]]+''')
_QUOTED_PATH = re.compile(r'''(["'])((?:[A-Za-z]:[\\/]|/)[^\r\n]*?)\1''')


def _diagnostic_text(value):
    def basename(match):
        return re.split(r"[\\/]", match)[-1]

    value = _QUOTED_PATH.sub(lambda m: m[1] + basename(m[2]) + m[1], value)
    return _ABSOLUTE_PATH.sub(lambda m: basename(m[0]), value)


def _regular_file(root, path):
    """Reject links and escapes before exposing paths through either interface."""
    return (not path.is_symlink() and path.is_file()
            and path.resolve().is_relative_to(root.resolve())
            and not any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(root)))


def public_receipt(row):
    """Retain comparison and source identities while withholding host-only locations."""
    public = {key: value for key, value in row.items()
              if key not in {"artifacts", "record_files", "imported_from", "import_chain"}}
    if isinstance(row.get("artifact_origin"), dict):
        public["artifact_origin"] = {"execution_id": row["artifact_origin"].get("execution_id")}
    if isinstance(row.get("historical_reports"), dict):
        public["historical_reports"] = {key: {"reports": value.get("reports")}
                                        for key, value in row["historical_reports"].items()}
    if isinstance(row.get("error"), str):
        public["error"] = _diagnostic_text(row["error"])
    diagnostics = row.get("diagnostics")
    if isinstance(diagnostics, dict) and isinstance(diagnostics.get("execution_error"), str):
        public["diagnostics"] = {**diagnostics, "execution_error": _diagnostic_text(diagnostics["execution_error"])}
    return public


def _execution_events(root, submission_id, ended):
    frozen = root / "search-events.jsonl"
    if _regular_file(root, frozen):
        return {"events.jsonl": str(frozen)}, []
    legacy = root / "events.jsonl"
    if not _regular_file(root, legacy):
        return {}, []
    mixed = False
    events = []
    with legacy.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
            except ValueError:
                mixed = True
                continue
            if not isinstance(event, dict) or event.get("phase") == "final":
                mixed = True
            elif event.get("submission_id") == submission_id:
                events.append({"line": number, "event": event})
    if ended and not mixed:
        return {"events.jsonl": str(legacy)}, []
    return {}, events


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def candidate_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"c-[0-9a-f]{64}", value):
        raise ValueError("Expected a candidate ID c-<64 hexadecimal digits>")
    return value


def is_search_receipt(receipt):
    return receipt.get("phase") == "search"


class Archive:
    def __init__(self, run, *, create=True):
        self.run = Path(run).resolve()
        self.bundles = self.run / "read-only" / "bundles"
        self.evidence = self.bundles.parent / "evidence"
        self.receipts = self.run / "archive" / "submissions"
        if create:
            self.bundles.mkdir(parents=True, exist_ok=True)
            self.receipts.mkdir(parents=True, exist_ok=True)
        elif not self.bundles.is_dir() or not self.receipts.is_dir():
            raise ValueError("Expected an existing Standalone Archive")

    def capture(self, source, expected=None):
        with tempfile.TemporaryDirectory(dir=self.receipts.parent) as scratch:
            temporary = Path(scratch) / "source"
            manifest = snapshot(source, temporary)
            ident = "c-" + manifest["sha256"]
            if expected is not None and ident != expected:
                raise ValueError("Source does not match its archived candidate ID")
            target = self.bundles / ident
            if target.exists():
                self.source(ident)
            else:
                temporary.rename(target)
        return ident, manifest

    def source(self, ident):
        path = self.bundles / candidate_id(ident)
        if not path.is_dir():
            raise ValueError("Candidate is outside the visible Archive")
        if "c-" + bundle_hash(path) != ident:
            raise ValueError("Archived source integrity check failed")
        return path

    def source_ids(self):
        return {path.name for path in self.bundles.iterdir() if path.is_dir()}

    @staticmethod
    def provenance(ident, *, initial, previous, declared_base=None, known=False):
        adjacent = None
        if previous:
            adjacent = {key: previous[key] for key in ("submission_id", "candidate_id")}
        return {"initial_candidate": initial,
                "actual_edit_base": {"candidate_id": declared_base,
                                     "status": "worker_declared" if declared_base else "unknown"},
                "adjacent_snapshot": adjacent, "matches_archived_source": bool(ident and known)}

    def publish_evidence(self, receipt, *, profile_csv=None):
        """Write the Worker-visible evidence projection for one finished search attempt."""
        if not is_search_receipt(receipt):
            raise ValueError("Only search evidence can be published")
        ident = receipt["submission_id"]
        # The receipt was saved when the attempt started. Reuse its identity validation.
        self.get(ident)
        self.evidence.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.evidence) as scratch:
            staged = Path(scratch) / "evidence"
            staged.mkdir()
            public = public_receipt(receipt)
            diagnostics = public.get("diagnostics", {})
            atomic_json(staged / "diagnostics.json", {"scope": public["scope"],
                        "status": public["status"], "error": public.get("error"),
                        "measurement_state": public["measurement_state"], "diagnostics": diagnostics,
                        "profile_scope": public.get("profile_scope")})
            if diagnostics.get("execution_error"):
                (staged / "diagnostic.txt").write_text(diagnostics["execution_error"], encoding="utf-8")
            if profile_csv is not None:
                # The evaluator's public_profile_csv already validates and strips host metadata.
                (staged / "profile.csv").write_bytes(profile_csv)
            target = self.evidence / ident
            staged.rename(target)
        receipt["public_evidence"] = sorted(path.name for path in target.iterdir())

    def evidence_files(self, receipt, *, allow_missing=False):
        if not is_search_receipt(receipt):
            raise ValueError("Submission is outside the visible Archive")
        directory = self.evidence / receipt["submission_id"]
        files = {}
        for name in receipt.get("public_evidence", []):
            if name not in _PUBLIC_FILES:
                raise ValueError("Unknown published evidence file")
            path = directory / name
            if not _regular_file(self.evidence, path):
                if allow_missing:
                    continue
                raise ValueError("Published evidence is unavailable")
            files[name] = str(path)
        return files

    def _copy_public_evidence(self, origin, row):
        files = origin.evidence_files(row, allow_missing=True)
        if not files:
            return
        self.evidence.mkdir(parents=True, exist_ok=True)
        target = self.evidence / row["submission_id"]
        if target.exists():
            for name, path in files.items():
                if not _regular_file(self.evidence, target / name) or (target / name).read_bytes() != Path(path).read_bytes():
                    raise ValueError("Conflicting published evidence")
            return
        with tempfile.TemporaryDirectory(dir=self.evidence) as scratch:
            staged = Path(scratch) / "evidence"
            staged.mkdir()
            for name, path in files.items():
                shutil.copyfile(path, staged / name)
            staged.rename(target)

    def save(self, receipt):
        atomic_json(self.receipts / (receipt["submission_id"] + ".json"), receipt)

    def all(self):
        return [read_json(path) for path in sorted(self.receipts.glob("*.json"))]

    def get(self, ident):
        if not re.fullmatch(r"s-[0-9a-f]{32}", ident):
            raise ValueError("Expected a submission ID s-<32 hexadecimal digits>")
        path = self.receipts / (ident + ".json")
        if not path.is_file():
            raise ValueError("Submission is outside the visible Archive")
        return read_json(path)

    def copy_search_from(self, origin, *, execution_id=None, public=False):
        """Copy a round's public history, or merge one completed Worker's search evidence."""
        rows = [row for row in origin.all() if is_search_receipt(row)
                and (execution_id is None or row["execution_id"] == execution_id)]
        sources = {row["candidate_id"] for row in rows if row.get("candidate_id")}
        if execution_id is None:
            sources.update(path.name for path in origin.bundles.iterdir())
        for ident in sorted(sources):
            ident = candidate_id(ident)
            if (self.bundles / ident).exists():
                origin.source(ident)
                self.source(ident)
            else:
                # Capture's content hash verifies the bytes actually copied.
                self.capture(origin.bundles / ident, expected=ident)
        copied = []
        for row in rows:
            if execution_id is not None:
                row.setdefault("artifact_origin", {"run": str(origin.run), "execution_id": execution_id})
            self._copy_public_evidence(origin, row)
            if public:
                row = public_receipt(row)
            path = self.receipts / (row["submission_id"] + ".json")
            if path.is_file():
                if read_json(path) != row:
                    raise ValueError("Conflicting archived submission")
            else:
                self.save(row)
            copied.append(row)
        return copied

    def import_candidate(self, origin, ident):
        origin = Path(origin).resolve(strict=True)
        candidate_id(ident)
        state = read_json(origin / "execution.json")
        if state.get("ended_at") is None:
            raise ValueError("Import requires a finished Standalone execution")
        imported, manifest = self.capture(origin / "read-only" / "bundles" / ident, expected=ident)
        observed = state.get("observed_changes", {}).get(ident)
        archive = Archive(origin, create=False)
        for path in sorted((origin / "archive" / "submissions").glob("*.json")):
            receipt = read_json(path)
            if is_search_receipt(receipt) and receipt["candidate_id"] == imported:
                receipt.setdefault("artifact_origin", {"run": str(origin), "execution_id": receipt["execution_id"]})
                receipt["imported_from"] = str(origin)
                chain = receipt.setdefault("import_chain", [])
                if str(origin) not in chain:
                    chain.append(str(origin))
                reports = receipt.setdefault("historical_reports", {})
                if observed:
                    reports[state["execution_id"]] = {"run": str(origin), "reports": observed}
                existing = self.receipts / path.name
                if existing.is_file():
                    prior = read_json(existing)
                    if prior["artifact_origin"] != receipt["artifact_origin"]:
                        raise ValueError("Conflicting origin for an imported submission")
                    receipt["import_chain"] = list(dict.fromkeys(prior["import_chain"] + chain))
                    receipt["historical_reports"] = {**prior["historical_reports"], **reports}
                self._copy_public_evidence(archive, receipt)
                self.save(receipt)
        return {"kind": "archive", "run": str(origin), "execution_id": state["execution_id"],
                "candidate_id": imported, "manifest": manifest}

    def query(self, operation, args):
        if operation == "show":
            receipt = self.get(args[0])
            if not is_search_receipt(receipt):
                raise ValueError("Submission is outside the visible Archive")
            return {"submission": public_receipt(receipt)}
        if operation == "evidence":
            receipt = self.get(args[0])
            files = self.evidence_files(receipt, allow_missing=True)
            if len(args) > 1 and args[1] not in files:
                raise ValueError("File is absent from the published evidence")
            return {"submission_id": args[0], "files": files}
        if operation in ("source", "diff"):
            return {"sources": [{"candidate_id": ident, "path": str(self.source(ident))}
                                for ident in args]}
        ident = args[0] if operation == "shapes" else None
        cursor, limit = args[-2:]
        if cursor and not re.fullmatch(r"s-[0-9a-f]{32}", cursor):
            raise ValueError("Expected a submission ID for --after")
        if not limit.isdecimal() or not 1 <= int(limit) <= 50:
            raise ValueError("Page limit must be between 1 and 50")
        if ident:
            self.source(ident)
        files = (path for path in sorted(self.receipts.glob("*.json")) if path.stem > cursor)
        if operation == "shapes":
            keys = (
                "submission_id", "candidate_id", "execution_id", "evaluation_id", "operation",
                "scope", "status", "measurement_state", "qualified", "latencies_us", "coverage",
                "artifact_origin", "evidence_kind",
            )
        elif operation == "list":
            keys = (
                "submission_id", "candidate_id", "execution_id", "submitted_at", "status", "source",
                "operation", "measurement_state", "qualified", "evaluation_id", "artifact_origin",
                "evidence_kind", "public_evidence",
            )
        else:
            raise ValueError("Unknown Archive operation")
        attempts, size, next_after = [], 0, None
        for path in files:
            row = read_json(path)
            if not is_search_receipt(row) or (ident and row["candidate_id"] != ident):
                continue
            row = public_receipt(row)
            item = {key: row.get(key) for key in keys}
            if operation == "list":
                item["source"] = {"initial_candidate": row["source"]["initial_candidate"],
                                  "reference_count": len(row["source"]["references"])}
                item["source"].update({key: row["source"][key] for key in
                    ("actual_edit_base", "adjacent_snapshot", "matches_archived_source") if key in row["source"]})
            if operation == "shapes":
                item["partial_latencies_us"] = {
                    shape: values["candidate"]["median_us"]
                    for shape, values in row.get("diagnostics", {}).get("shapes", {}).items()
                    if "candidate" in values
                }
            item_size = len(json.dumps(item, ensure_ascii=True).encode("utf-8"))
            if len(attempts) == int(limit) or (attempts and size + item_size > 2 * 1024 * 1024):
                next_after = attempts[-1]["submission_id"]
                break
            attempts.append(item)
            size += item_size
        return {"attempts": attempts, "next_after": next_after}

    def _find_search_submission(self, ident):
        if re.fullmatch(r"s-[0-9a-f]{32}", ident):
            row = self.get(ident)
            if is_search_receipt(row):
                return row
        if re.fullmatch(r"e-[0-9a-f]{32}", ident):
            matches = [row for row in self.all() if is_search_receipt(row) and row.get("evaluation_id") == ident]
            if len(matches) == 1:
                return matches[0]
            if matches:
                raise ValueError("Conflicting archived evaluation ID")
        raise ValueError("Search submission or evaluation is outside this Archive")

    def search_index(self, *, execution_id=None, source_id=None):
        keys = ("submission_id", "submission_order", "candidate_id", "evaluation_id", "execution_id", "assignment", "phase",
                "operation", "submitted_at", "status", "measurement_state", "qualified", "scope",
                "source", "public_evidence")
        return [{key: row[key] for key in keys if key in row}
                for row in sorted(self.all(), key=lambda r: (r.get("submitted_at", ""), r["submission_id"]))
                if is_search_receipt(row) and (execution_id is None or row["execution_id"] == execution_id)
                and (source_id is None or row.get("candidate_id") == source_id)]

    def raw_evidence(self, ident):
        """Resolve trusted-host paths, separate from the Worker-visible projection."""
        row = self._find_search_submission(ident)
        public = self.evidence_files(row, allow_missing=True)
        result = {"submission": row,
                  "receipt": str(self.receipts / (row["submission_id"] + ".json")),
                  "source": str(self.source(row["candidate_id"])) if row.get("candidate_id") else None,
                  "public_evidence": public, "evaluation": {}, "execution": {},
                  "origin": {"execution_id": row["execution_id"], "status": "unavailable"}}
        missing = sorted(set(row.get("public_evidence", ())) - public.keys())
        if missing:
            result["public_evidence_unavailable"] = missing
        origin_info = row.get("artifact_origin", {})
        try:
            archive = Archive(origin_info.get("run") or self.run, create=False)
            emitter = archive.get(row["submission_id"])
            state = read_json(archive.run / "execution.json")
            keys = ("phase", "operation", "execution_id", "submission_id", "evaluation_id", "candidate_id", "task_sha256")
            if (state.get("execution_id") != row["execution_id"] or
                    any(emitter.get(key) != row.get(key) for key in keys)):
                raise ValueError("Origin does not match the archived search submission")
        except (OSError, ValueError) as error:
            result["origin"]["reason"] = str(error)
            return result

        root = archive.run
        result["origin"].update(status="verified", run=str(root))
        result["execution"] = {name: str(root / name) for name in _EXECUTION_FILES
                               if _regular_file(root, root / name)}
        event_files, events = _execution_events(root, row["submission_id"], state.get("ended_at"))
        result["execution"].update(event_files)
        if events:
            result["submission_events"] = events
        observations = root / "observations"
        if observations.is_dir() and not observations.is_symlink():
            for path in sorted(observations.rglob("*")):
                if _regular_file(root, path):
                    result["execution"][path.relative_to(root).as_posix()] = str(path)
        evaluation_id = row.get("evaluation_id")
        if isinstance(evaluation_id, str) and re.fullmatch(r"e-[0-9a-f]{32}", evaluation_id):
            relative = f"evaluations/{evaluation_id}"
            if emitter.get("artifacts") == relative:
                directory = root / relative
                result["evaluation"] = {name: str(directory / name) for name in _EVALUATION_FILES
                                        if _regular_file(root, directory / name)}
                if _regular_file(root, directory / "source" / "candidate.py"):
                    result["evaluation_source"] = str(directory / "source")
        return result


def main():
    parser = argparse.ArgumentParser(description="Query original search evidence from an authorized host Archive.")
    parser.add_argument("run", type=Path)
    sub = parser.add_subparsers(dest="operation", required=True)
    index = sub.add_parser("index", help="List search submissions, including failed attempts with no source")
    index.add_argument("--execution-id")
    index.add_argument("--candidate-id", type=candidate_id)
    sub.add_parser("show", help="Locate the emitting execution and original search evidence by submission or evaluation ID").add_argument("id")
    args = parser.parse_args()
    archive = Archive(args.run, create=False)
    if args.operation == "index":
        result = {"attempts": archive.search_index(execution_id=args.execution_id, source_id=args.candidate_id)}
    else:
        result = archive.raw_evidence(args.id)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
