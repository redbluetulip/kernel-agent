"""Evidence-bound proposal and paired acceptance contracts for Allocation policy evolution.

The learning runner can freeze an evidence-linked proposal for a held-out
experiment or supply paired development results for acceptance.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
import re


MAX_POLICY_CHARS = 16_000
MAX_EXPLANATION_CHARS = 8_000
COST_FIELDS = ("budget_tokens", "active_seconds", "search_gpu_seconds")
PROPOSAL_FIELDS = {"policy", "reason", "expected_change", "risks", "evidence_ids"}
DEFAULT_THRESHOLDS = {"min_mean_gain": 0.0, "max_task_regression": 0.0, "max_cost_ratio": None}


def _text(value, name, *, limit=None, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f"{name} must be {'a' if empty else 'a nonempty'} string")
    if limit is not None and len(value) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8 text") from exc
    return value


def _number(value, name, *, minimum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _ids(values, name, *, nonempty=False):
    if not isinstance(values, list) or (nonempty and not values):
        raise ValueError(f"{name} must be {'a nonempty' if nonempty else 'a'} list")
    for value in values:
        _text(value, name)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain distinct IDs")
    return list(values)


def _hash(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _proposal_shape(output):
    if not isinstance(output, dict) or set(output) != PROPOSAL_FIELDS:
        raise ValueError("Proposal requires exactly policy, reason, expected_change, risks, evidence_ids")
    changing = output["policy"] is not None
    if changing:
        _text(output["policy"], "policy", limit=MAX_POLICY_CHARS)
    _text(output["reason"], "reason", limit=MAX_EXPLANATION_CHARS)
    for field in ("expected_change", "risks"):
        _text(output[field], field, limit=MAX_EXPLANATION_CHARS, empty=not changing)
    _ids(output["evidence_ids"], "evidence_ids", nonempty=changing)


def validate_proposal(output, current_policy, evidence_map):
    """Validate model-authored strategy text against the frozen evidence IDs."""
    _text(current_policy, "current_policy")
    if not isinstance(evidence_map, dict):
        raise ValueError("evidence_map must be an object")
    _proposal_shape(output)
    if any(ident not in evidence_map for ident in output["evidence_ids"]):
        raise ValueError("Proposal cites an unknown evidence ID")
    if output["policy"] is not None:
        if " ".join(output["policy"].split()) == " ".join(current_policy.split()):
            raise ValueError("Policy must change beyond whitespace; use policy=null for no change")
    return deepcopy(output)


def _thresholds(value):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - DEFAULT_THRESHOLDS.keys():
        raise ValueError("Unknown paired acceptance thresholds")
    result = {**DEFAULT_THRESHOLDS, **value}
    for key in ("min_mean_gain", "max_task_regression"):
        _number(result[key], key, minimum=0)
    if result["max_cost_ratio"] is not None:
        _number(result["max_cost_ratio"], "max_cost_ratio", minimum=1)
    return result


def paired_acceptance(pairs, thresholds=None):
    """Compare fresh parent/challenger full-run scores; never infer missing scores.

    Scores are supplied by the runner as log(speedup) or -log(latency), using
    independently verified full-workload results. Invalid contracts raise;
    valid but ineligible or insufficient experiments return a rejection.
    """
    limits = _thresholds(thresholds)
    if not isinstance(pairs, list):
        raise ValueError("pairs must be a list")
    totals = {side: {key: 0 for key in COST_FIELDS} for side in ("baseline", "challenger")}
    result = {"accepted": False, "reason": "no_pairs", "mean_gain": None, "deltas": [],
              "totals": totals, "thresholds": limits, "evidence_kind": "paired_development",
              "baseline_policy_sha256": None, "challenger_policy_sha256": None}
    if not pairs:
        return result
    tasks, runs = set(), set()
    ineligible = []
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != {"task_id", "split", "baseline", "challenger"}:
            raise ValueError("Each pair requires task_id, split, baseline and challenger")
        task_id = _text(pair["task_id"], "task_id")
        if task_id in tasks:
            raise ValueError("Duplicate paired task_id")
        tasks.add(task_id)
        _text(pair["split"], "split")
        if pair["split"] != "development":
            ineligible.append(f"non_development:{task_id}")
        for side in ("baseline", "challenger"):
            row = pair[side]
            fields = {"run_id", "comparison_key", "policy_sha256", "verified", "score", "cost"}
            if not isinstance(row, dict) or set(row) != fields:
                raise ValueError(f"{side} requires exactly {sorted(fields)}")
            run_id = _text(row["run_id"], "run_id")
            if run_id in runs:
                raise ValueError("Every paired rollout must have a distinct run_id")
            runs.add(run_id)
            _text(row["comparison_key"], "comparison_key")
            digest = _hash(row["policy_sha256"], "policy_sha256")
            policy_key = f"{side}_policy_sha256"
            if result[policy_key] is not None and result[policy_key] != digest:
                raise ValueError(f"All {side} rollouts must use the same policy")
            result[policy_key] = digest
            if type(row["verified"]) is not bool:
                raise ValueError("verified must be a boolean")
            if not row["verified"]:
                ineligible.append(f"unverified:{task_id}:{side}")
            if row["score"] is not None or row["verified"]:
                _number(row["score"], "score")
            cost = row["cost"]
            if not isinstance(cost, dict) or set(cost) != set(COST_FIELDS):
                raise ValueError(f"cost requires exactly {COST_FIELDS}")
            for key in COST_FIELDS:
                totals[side][key] += _number(cost[key], f"cost.{key}", minimum=0)
                _number(totals[side][key], f"total.{key}", minimum=0)
        if pair["baseline"]["comparison_key"] != pair["challenger"]["comparison_key"]:
            raise ValueError("Paired rollouts have different comparison configurations")
        if pair["baseline"]["policy_sha256"] == pair["challenger"]["policy_sha256"]:
            raise ValueError("Parent and challenger policies must differ")
        if pair["baseline"]["verified"] and pair["challenger"]["verified"]:
            delta = pair["challenger"]["score"] - pair["baseline"]["score"]
            _number(delta, "paired delta")
            result["deltas"].append({"task_id": task_id, "delta": delta})
    if ineligible:
        result["reason"] = ";".join(ineligible)
        return result
    mean = math.fsum(row["delta"] / len(pairs) for row in result["deltas"])
    _number(mean, "mean_gain")
    result["mean_gain"] = mean
    if mean <= limits["min_mean_gain"]:
        result["reason"] = "no_strict_mean_improvement"
    elif any(row["delta"] < -limits["max_task_regression"] for row in result["deltas"]):
        result["reason"] = "task_regression_exceeded"
    elif limits["max_cost_ratio"] is not None and any(
        totals["challenger"][key] > totals["baseline"][key] * limits["max_cost_ratio"]
        for key in COST_FIELDS
    ):
        result["reason"] = "cost_ratio_exceeded"
    else:
        result["accepted"], result["reason"] = True, "paired_development_improvement"
    return result


def policy_payload(proposal, *, parent_version, source_ids, acceptance=None, source_only=False):
    """Build a candidate-bound immutable-store payload, never update a head."""
    _proposal_shape(proposal)
    if proposal["policy"] is None:
        raise ValueError("A no-change proposal cannot be published")
    if parent_version is not None:
        _text(parent_version, "parent_version")
    _ids(source_ids, "source_ids", nonempty=True)
    digest = hashlib.sha256(proposal["policy"].encode("utf-8")).hexdigest()
    if source_only:
        if acceptance is not None:
            raise ValueError("Source-only publication cannot include paired acceptance")
    else:
        if not isinstance(acceptance, dict) or acceptance.get("accepted") is not True:
            raise ValueError("Publication requires accepted paired development evidence")
        if acceptance.get("evidence_kind") != "paired_development":
            raise ValueError("Publication requires paired development evidence")
        if acceptance.get("challenger_policy_sha256") != digest:
            raise ValueError("Acceptance belongs to a different challenger policy")
    return deepcopy({"kind": "allocation_policy", **proposal, "policy_sha256": digest,
                     "parent_version": parent_version, "source_ids": source_ids, "acceptance": acceptance})
