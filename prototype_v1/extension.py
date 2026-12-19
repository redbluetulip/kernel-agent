"""Optional allocation/knowledge hooks for the existing PlannerRun."""
from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path

from learning_store import LearningStore
from shape_harness.storage import atomic_json, canonical_hash, read_json

PROMPTS = Path(__file__).resolve().parent / "prompts" / "extension"
ROLES = {"allocator", "intra_analyzer", "experience_analyzer", "prompt_optimizer"}
TEMPLATES = {name: PROMPTS / (name + ".md") for name in ROLES - {"allocator"}}
TEMPLATES.update(allocation_policy=PROMPTS / "allocation_policy.md",
                 allocation_contract=PROMPTS / "allocation_contract.md", fixed_diverse=PROMPTS / "fixed_diverse.json")
MODES = {"original", "fixed_diverse", "dynamic", "experience", "prompt"}


def configure_extension(config, base):
    if "extension" not in config["planner"]:
        return
    settings = config["planner"]["extension"]
    allowed = {"allocation_mode", "intra_task", "split", "task_family", "learning_store", "learning_version",
               "prompts", "file_sha256"}
    if not isinstance(settings, dict) or set(settings) - allowed:
        raise ValueError("Invalid planner.extension configuration")
    mode = settings.setdefault("allocation_mode", "original")
    if not isinstance(mode, str) or mode not in MODES or (config["planner"]["mode"] == "p0" and mode != "original"):
        raise ValueError("Allocation requires P1 and a known allocation_mode")
    if type(settings.setdefault("intra_task", False)) is not bool:
        raise ValueError("intra_task must be boolean")
    if settings.setdefault("split", "development") not in ("development", "holdout"):
        raise ValueError("split must be development or holdout")
    if "learning_version" in settings and (not isinstance(settings["learning_version"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", settings["learning_version"])):
        raise ValueError("learning_version must be a SHA-256 publication ID")
    family = settings.setdefault("task_family", config["task"]["id"])
    if not isinstance(family, str) or not family.strip():
        raise ValueError("task_family must be nonempty")
    if config["agent"].get("readable_roots"):
        raise ValueError("Extension runs require isolated readable roots")
    if "learning_store" in settings:
        if not isinstance(settings["learning_store"], str) or not settings["learning_store"]:
            raise ValueError("learning_store must be a path")
        settings["learning_store"] = str((base / settings["learning_store"]).resolve())
    if mode in ("experience", "prompt") and "learning_store" not in settings:
        raise ValueError("Learning mode requires learning_store")
    if settings["split"] == "holdout" and mode in ("experience", "prompt") and not settings.get("learning_version"):
        raise ValueError("Holdout learning runs require an explicit frozen version")
    files = settings.setdefault("prompts", {})
    if not isinstance(files, dict) or set(files) - TEMPLATES.keys():
        raise ValueError("Unknown extension prompt")
    hashes = {}
    for name, default in TEMPLATES.items():
        filename = files.get(name, str(default))
        if not isinstance(filename, str) or not filename:
            raise ValueError("Extension prompt must be a path")
        path = (base / filename).resolve(strict=True)
        data = path.read_bytes()
        if not data.decode("utf-8-sig").strip():
            raise ValueError("Empty extension prompt")
        files[name] = str(path)
        hashes[name] = hashlib.sha256(data).hexdigest()
    settings["file_sha256"] = hashes
    fixed = json.loads(Path(files["fixed_diverse"]).read_text(encoding="utf-8-sig"))
    if not isinstance(fixed, list) or not fixed or any(not isinstance(x, str) or not x.strip() for x in fixed):
        raise ValueError("fixed_diverse must be a nonempty string array")


def validate_allocation(value, context):
    if not isinstance(value, dict) or set(value) != {"assignments", "reason"}:
        raise ValueError("Allocation needs assignments and reason")
    slots = context["allocation_slots"]
    rows = value["assignments"]
    if not isinstance(rows, list) or len(rows) != len(slots):
        raise ValueError("Allocation must cover every proposer slot")
    allowed = set(read_json(Path(context["archive"]["index"])))
    allowed.update(context.get("knowledge", {}).get("entries", {}))
    allowed.update(e["id"] for e in context.get("experiences", {}).get("entries", []))
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"slot", "perspective", "instruction", "rationale", "evidence_ids"}:
            raise ValueError("Invalid allocation item")
        if not isinstance(row["slot"], str) or row["slot"] not in slots or row["slot"] in seen:
            raise ValueError("Duplicate or unknown allocation slot")
        seen.add(row["slot"])
        for key in ("perspective", "instruction", "rationale"):
            if not isinstance(row[key], str) or not row[key].strip() or len(row[key]) > 16000:
                raise ValueError("Invalid allocation text")
        ids = row["evidence_ids"]
        if not isinstance(ids, list) or any(not isinstance(i, str) or i not in allowed for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Invalid allocation evidence")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("Allocation reason required")
    return deepcopy(value)


def validate_role(value, role, context):
    if role == "allocator":
        return validate_allocation(value, context)
    if role == "intra_analyzer":
        from intra_task import validate_delta
        return validate_delta(value, context["knowledge"], context["evidence"])
    if role == "experience_analyzer":
        from experience_evolution import validate_delta
        return validate_delta(value, context["library"], context["evidence_map"])
    if role == "prompt_optimizer":
        from prompt_evolution import validate_proposal
        return validate_proposal(value, context["current_policy"], context["evidence_map"])
    raise ValueError("Unknown extension role")


class ExtensionRuntime:
    def __init__(self, run):
        self.run = run
        self.settings = run.settings.get("extension")
        self.snapshot = None

    @property
    def mode(self):
        return (self.settings or {}).get("allocation_mode", "original")

    @property
    def intra(self):
        return bool((self.settings or {}).get("intra_task"))

    @property
    def extra_stages(self):
        return int(self.mode in ("dynamic", "experience", "prompt")) + int(self.intra)

    def prepare(self):
        if self.settings is None:
            return
        run = self.run
        path = run.root / "extension/snapshot.json"
        if path.exists():
            doc = read_json(path)
            digest = doc.pop("sha256")
            if canonical_hash(doc) != digest or doc["fingerprint"] != run.fingerprint:
                raise ValueError("Extension snapshot changed")
            self.snapshot = doc
            return
        texts = {}
        for name, file in self.settings["prompts"].items():
            data = Path(file).read_bytes()
            if hashlib.sha256(data).hexdigest() != self.settings["file_sha256"][name]:
                raise ValueError("Extension prompt changed after configuration")
            texts[name] = data.decode("utf-8-sig")
        learned = None
        if self.mode in ("experience", "prompt"):
            learned = LearningStore(self.settings["learning_store"], self.mode).read(self.settings.get("learning_version"))
            if learned and learned["provenance"].get("evidence_kind") != run.config["evidence_kind"]:
                raise ValueError("Learning artifact evidence_kind does not match this run")
            if learned and self.settings["split"] == "holdout":
                groups = learned["provenance"].get("training_groups", [])
                if self.settings["task_family"] in groups:
                    raise ValueError("Holdout group overlaps learning sources")
        doc = {"fingerprint": run.fingerprint, "mode": self.mode, "split": self.settings["split"],
               "task_family": self.settings["task_family"], "templates": texts, "learning": learned}
        atomic_json(path, {**doc, "sha256": canonical_hash(doc)})
        self.snapshot = doc

    def text(self, name):
        return self.snapshot["templates"][name]

    def policy(self):
        learned = self.snapshot["learning"]
        return learned["payload"]["policy"] if self.mode == "prompt" and learned else self.text("allocation_policy")

    def knowledge(self, seed):
        if not self.intra:
            return seed
        from intra_task import new_knowledge
        if "knowledge" not in self.run.state:
            self.run.state["knowledge"] = new_knowledge(self.run.config["task"]["id"], self.run.state["execution_id"], seed)
            self.run.save()
        return self.run.state["knowledge"]

    def prompt(self, role, context):
        if role == "allocator":
            return self.text("allocation_contract") + "\n\n# Allocation decision policy\n" + self.policy()
        return self.text(role)

    def allocate(self, rd):
        if self.mode == "original":
            return None
        run = self.run
        if "allocation" in rd:
            return rd["allocation"]
        slots = [f"proposer-{i + 1:03d}" for i in range(rd["proposers"])]
        if self.mode == "fixed_diverse":
            directions = json.loads(self.text("fixed_diverse"))
            output = {"assignments": [{"slot": slot, "perspective": f"fixed-{i % len(directions) + 1}",
                       "instruction": directions[i % len(directions)], "rationale": "Fixed comparison instruction", "evidence_ids": []}
                      for i, slot in enumerate(slots)], "reason": "Fixed diverse control"}
            result = {"status": "completed", "output": output}
        else:
            knowledge = read_json(Path(rd["context"]["archive"]["knowledge"]))
            extra = {"allocation_slots": slots, "knowledge": knowledge}
            if self.mode == "experience":
                from experience_evolution import empty_library, retrieve
                learned = self.snapshot["learning"]
                extra["experiences"] = retrieve(learned["payload"] if learned else empty_library(),
                    task_family=self.settings["task_family"], hardware=str(run.config["task"]["hardware"]))
                extra["experience_version"] = learned["version"] if learned else None
            result = self.call(rd, "allocator", **extra)
        rd["allocation"] = result
        atomic_json(run.root / "planning" / rd["id"] / "allocation.json", result)
        run.save()
        return result

    def call(self, rd, role, **extra):
        run = self.run
        call = run.round_calls(rd).get(role)
        if call is None:
            resources = run.resources()
            if not all(resources.values()):
                return {"status": "not_started_budget", "output": None}
            run.launch([run.prepare_call(rd, role, role, resources, **extra)])
            call = run.round_calls(rd)[role]
        return call

    def analyze(self, rd):
        if not self.intra or rd.get("analysis_done"):
            return
        from intra_task import build_evidence_view, apply_delta
        run = self.run
        knowledge = run.state["knowledge"]
        evidence = build_evidence_view(run.archive, run.state["workers"],
            run.root / "planning" / rd["id"] / "analysis-view", task_id=run.config["task"]["id"],
            run_id=run.state["execution_id"], round_id=rd["id"])
        analysis_rd = {**rd, "context": {**rd["context"], "archive": {"root": evidence["root"], "index": evidence["index"]}}}
        result = self.call(analysis_rd, "intra_analyzer", knowledge=knowledge, evidence=evidence)
        if result.get("output") is not None:
            updated = apply_delta(knowledge, result["output"], evidence)
            atomic_json(run.root / "extension/knowledge" / f"v{updated['version']:06d}.json", updated)
            run.state["knowledge"] = updated
        rd["analysis_done"] = {"status": result["status"], "version": run.state["knowledge"]["version"],
                               "evidence_snapshot": evidence["snapshot_id"]}
        run.save()
