"""Explicitly synthetic learning responses. Never imported by production roles."""
import hashlib
import json
from pathlib import Path


def exercise_extension(prompt):
    import fake_codex as api
    if not Path("context.json").exists():
        inputs = json.loads(Path("inputs.json").read_text(encoding="utf-8"))
        instruction = inputs["instruction"] if "instruction" in inputs else inputs["assignment"]["instruction"]
        api.write_source("fast" if "measured-fast" in instruction else "slow")
        assert api.evaluate()["qualified"]
        Path("notes.md").write_text("CPU fixture used the assigned instruction: " + instruction, encoding="utf-8")
        return
    ctx = json.loads(Path("context.json").read_text(encoding="utf-8"))
    role = ctx["role"]
    if role == "allocator":
        entries = ctx.get("knowledge", {}).get("entries", {})
        experiences = ctx.get("experiences", {}).get("entries", [])
        refs = list(entries)[:1] + [e["id"] for e in experiences[:1]]
        learned = bool(experiences) or "diagnose duplicate routes" in prompt
        marker = "measured-fast" if learned else "unresolved-route"
        out = {"assignments": [{"slot": slot, "perspective": "diagnostic" if entries else "initial exploration",
                 "instruction": f"Fixture {marker}; inspect round {ctx['round_id']} and knowledge {list(entries)}. " +
                                (experiences[0]["allocation_advice"] if experiences else "Independent analysis."),
                 "rationale": "Fixture decision from current state and supplied learning", "evidence_ids": refs}
                for slot in ctx["allocation_slots"]], "reason": "Synthetic state-dependent allocation"}
    elif role == "intra_analyzer":
        old = ctx["knowledge"]["entries"].get("search-uncertainty")
        refs = [i for i in ctx["evidence"]["evidence_ids"] if i.startswith("s-")][:1]
        out = {"base_version": ctx["knowledge"]["version"], "changes": [{"action": "update" if old else "create",
                "id": "search-uncertainty", "expected_revision": old["revision"] if old else 0,
                "statement": "Fixture search produced measured candidates; duplicate routes remain uncertain.",
                "status": "hypothesis", "scope": "Only this synthetic task and its public search receipts",
                "evidence_ids": refs, "next_test": "Compare independent directions before further local edits."}],
               "reason": "Synthetic evidence-linked knowledge revision"} if refs else {
                   "base_version": ctx["knowledge"]["version"], "changes": [], "reason": "No measured evidence"}
    elif role == "experience_analyzer":
        em = ctx["evidence_map"]
        decision = next(k for k, v in em.items() if v["kind"] == "allocation")
        result = next(k for k, v in em.items() if v["kind"] == "receipt" and v["task_id"] == em[decision]["task_id"])
        old = next(iter(ctx["library"]["entries"]), None)
        entry = {"cue": "Multiple proposers repeat a route without resolving uncertainty",
                 "allocation_advice": "Reserve a proposer to diagnose duplicate routes with a measured-fast comparison.",
                 "expected_effect": "A diagnostic instruction reaches the Worker",
                 "limitations": "Synthetic observational feedback; no scientific performance claim",
                 "scope": {"task_families": ["*"], "hardware": ["*"]}, "evidence_strength": "confounded",
                 "support_ids": [decision, result], "counterevidence_ids": []}
        op = {"op": "revise" if old else "add", "id": old["id"] if old else "diagnostic-allocation",
              "reason": "Fixture observed executed directions", "entry": entry}
        if old:
            op["expected_revision"] = old["revision"]
        out = {"status": "update", "reason": "Synthetic feedback-driven library update", "operations": [op]}
    elif role == "prompt_optimizer":
        # A new text is synthesized from the actual supplied feedback identity.
        refs = [k for k, v in ctx["evidence_map"].items() if v["kind"] in ("allocation", "receipt")]
        digest = hashlib.sha256(json.dumps(ctx["evidence_map"], sort_keys=True).encode()).hexdigest()[:12]
        out = {"policy": ctx["current_policy"] + "\nWhen evidence shows redundancy, diagnose duplicate routes before spending another slot.\n" +
                         "Synthetic feedback revision " + digest + ".\n",
               "reason": "Fixture feedback indicates repeated directions", "expected_change": "Allocate a diagnostic comparison",
               "risks": "Fixture only; this does not establish real utility", "evidence_ids": refs[:2]}
    elif role == "proposer":
        assignment = ctx.get("allocation_assignment", {})
        instruction = assignment.get("instruction", "Fixture original direction")
        assert not assignment or instruction in prompt
        out = {"proposals": [{"instruction": instruction, "base_id": None, "reference_ids": []}]}
    else:
        proposals = [p for batch in ctx.get("proposal_batches", []) for p in batch["proposals"]]
        if role == "integrator":
            out = {"tasks": [{"instruction": p["instruction"], "base_id": p["base_id"], "reference_ids": [],
                              "proposal_ids": [p["id"]]} for p in proposals[:ctx["limits"]["max_workers"]]]}
        else:
            out = {"tasks": [{"instruction": "Fixture original direction", "base_id": None, "reference_ids": []}]}
    Path("result.json").write_text(json.dumps(out), encoding="utf-8")
