"""Evidence-bound, versioned process memory for V1 Allocation.

No model runner, filesystem access, reward attribution, or policy mutation lives here.
"""
from __future__ import annotations

from copy import deepcopy
import re


ENTRY_FIELDS = {"cue", "allocation_advice", "expected_effect", "limitations", "scope",
                "evidence_strength", "support_ids", "counterevidence_ids"}
HOST_FIELDS = {"id", "revision", "status", "change_reason", "evidence"}
META_FIELDS = {"task_id", "group", "split", "round_id", "artifact", "kind"}
KINDS = {"allocation", "proposal", "plan", "dispatch", "receipt", "final", "cost"}
DECISIONS = {"allocation", "plan", "dispatch"}
RESULTS = {"receipt", "final"}
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


def empty_library() -> dict:
    return {"schema_version": 1, "revision": 0, "entries": [], "history": []}


def _object(value, keys, name):
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{name} must have exactly {sorted(keys)}")


def _text(value, name, limit=8192):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be nonempty text of at most {limit} characters")
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _id(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("Experience id must be a short alphanumeric identifier")


def _strings(value, name, *, minimum=0, maximum=64, length=1024):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError(f"{name} must be a list with {minimum}..{maximum} items")
    for item in value:
        _text(item, name, length)
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must contain distinct items")


def _content(value):
    _object(value, ENTRY_FIELDS, "entry")
    for name in ("cue", "allocation_advice", "expected_effect", "limitations"):
        _text(value[name], name)
    _object(value["scope"], {"task_families", "hardware"}, "scope")
    for name, items in value["scope"].items():
        _strings(items, name, minimum=1, maximum=32, length=160)
        if "*" in items and len(items) != 1:
            raise ValueError("Wildcard scope cannot be mixed with concrete values")
    if value["evidence_strength"] not in ("observational", "confounded"):
        raise ValueError("Experience evidence must be observational or confounded")
    _strings(value["support_ids"], "support_ids", minimum=1)
    _strings(value["counterevidence_ids"], "counterevidence_ids")
    if set(value["support_ids"]) & set(value["counterevidence_ids"]):
        raise ValueError("Evidence cannot both support and contradict the same revision")


def _library(value):
    _object(value, {"schema_version", "revision", "entries", "history"}, "library")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported experience library schema")
    _integer(value["revision"], "library.revision")
    if not isinstance(value["entries"], list) or not isinstance(value["history"], list):
        raise ValueError("Library entries and history must be lists")
    ids = set()
    for row in value["entries"] + value["history"]:
        _object(row, ENTRY_FIELDS | HOST_FIELDS, "stored entry")
        _id(row["id"])
        _integer(row["revision"], "entry.revision", 1)
        if row["status"] not in ("active", "retired"):
            raise ValueError("Unknown experience status")
        _text(row["change_reason"], "change_reason", 4096)
        if not isinstance(row["evidence"], dict):
            raise ValueError("Stored evidence must be a metadata mapping")
        _content({key: row[key] for key in ENTRY_FIELDS})
    for row in value["entries"]:
        if row["id"] in ids:
            raise ValueError("Duplicate current experience id")
        ids.add(row["id"])
    return {row["id"]: row for row in value["entries"]}


def _evidence(ids, evidence_map):
    _strings(ids, "evidence_ids", minimum=1, maximum=128)
    if not isinstance(evidence_map, dict):
        raise ValueError("evidence_map must be an object")
    chain = {}
    for ident in ids:
        row = evidence_map.get(ident)
        if not isinstance(row, dict) or not META_FIELDS.union({"value"}) <= set(row):
            raise ValueError(f"Missing host evidence metadata: {ident}")
        for name in ("task_id", "group", "artifact", "kind"):
            _text(row[name], f"evidence.{name}")
        if row["round_id"] is not None:
            _text(row["round_id"], "evidence.round_id")
        if row["split"] != "development":
            raise ValueError("Only development evidence can update experience")
        if row["kind"] not in KINDS:
            raise ValueError("Unknown evidence kind")
        chain.setdefault((row["task_id"], row["group"]), set()).add(row["kind"])
    if not any(kinds & DECISIONS and kinds & RESULTS for kinds in chain.values()):
        raise ValueError("Experience needs a decision and result from the same source task")


def validate_delta(value: dict, library: dict, evidence_map: dict) -> dict:
    """Validate proposed edits, not their semantic truth or causal effectiveness."""
    existing = _library(library)
    _object(value, {"status", "reason", "operations"}, "experience delta")
    _text(value["reason"], "reason", 4096)
    operations = value["operations"]
    if not isinstance(operations, list):
        raise ValueError("operations must be a list")
    if value["status"] == "no_entry":
        if operations:
            raise ValueError("no_entry cannot contain operations")
        return deepcopy(value)
    if value["status"] != "update" or not 1 <= len(operations) <= 8:
        raise ValueError("An update must contain 1..8 operations")
    seen = set()
    for op in operations:
        if not isinstance(op, dict) or op.get("op") not in ("add", "revise", "retire"):
            raise ValueError("Unknown experience operation")
        keys = {"op", "id", "reason"}
        keys |= {"evidence_ids"} if op["op"] == "retire" else {"entry"}
        if op["op"] != "add":
            keys.add("expected_revision")
        _object(op, keys, "operation")
        _id(op["id"])
        _text(op["reason"], "operation.reason", 4096)
        if op["id"] in seen:
            raise ValueError("One delta cannot change the same id twice")
        seen.add(op["id"])
        previous = existing.get(op["id"])
        if op["op"] == "add":
            if previous is not None:
                raise ValueError("add requires a new experience id")
        else:
            _integer(op["expected_revision"], "expected_revision", 1)
            if (previous is None or previous["status"] != "active" or
                    op["expected_revision"] != previous["revision"]):
                raise ValueError("Edit requires the current active experience revision")
        if op["op"] == "retire":
            _strings(op["evidence_ids"], "evidence_ids", minimum=1)
            refs = op["evidence_ids"]
        else:
            _content(op["entry"])
            refs = op["entry"]["support_ids"] + op["entry"]["counterevidence_ids"]
        _evidence(refs, evidence_map)
    return deepcopy(value)


def apply_delta(library: dict, delta: dict, evidence_map: dict) -> dict:
    delta = validate_delta(delta, library, evidence_map)
    result = deepcopy(library)
    if delta["status"] == "no_entry":
        return result
    existing = {row["id"]: row for row in result["entries"]}
    for op in delta["operations"]:
        prior = existing.get(op["id"])
        if prior is not None:
            result["history"].append(deepcopy(prior))
        if op["op"] == "retire":
            row = deepcopy(prior)
            row["status"] = "retired"
            refs = op["evidence_ids"]
        else:
            row = deepcopy(op["entry"])
            row.update(status="active", evidence={})
            refs = row["support_ids"] + row["counterevidence_ids"]
        row.update(id=op["id"], revision=(prior["revision"] + 1 if prior else 1),
                   change_reason=op["reason"])
        row["evidence"].update({ident: {key: deepcopy(evidence_map[ident][key])
                                      for key in META_FIELDS} for ident in refs})
        existing[op["id"]] = row
    result["entries"] = [existing[key] for key in sorted(existing)]
    result["revision"] += 1
    return result


def retrieve(library: dict, *, task_family: str, hardware: str, limit: int = 8) -> dict:
    """Return bounded process text; never expose source paths or evidence values."""
    rows = _library(library)
    _text(task_family, "task_family", 160)
    _text(hardware, "hardware", 160)
    _integer(limit, "limit")
    if limit > 64:
        raise ValueError("limit must be <= 64")
    eligible = []
    for ident in sorted(rows):
        row = rows[ident]
        scope = row["scope"]
        if (row["status"] == "active" and
                ("*" in scope["task_families"] or task_family in scope["task_families"]) and
                ("*" in scope["hardware"] or hardware in scope["hardware"])):
            eligible.append(row)
    projection = ENTRY_FIELDS | {"id", "revision"}
    return {"entries": [{key: deepcopy(row[key]) for key in sorted(projection)}
                        for row in eligible[:limit]],
            "eligible_count": len(eligible), "omitted_count": max(0, len(eligible) - limit)}
