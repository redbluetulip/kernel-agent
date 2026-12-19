"""Search decisions over completed evaluations; never runs kernels or models.

This is a research prototype, not a GEPA reproduction or a live budget guard.
The archive contains complete runnable programs, including any internal dispatch.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
import re
from typing import Mapping


def positive(value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive number")
    return float(value)


@dataclass(frozen=True)
class Candidate:
    id: str
    parent_id: str | None
    source_sha256: str
    latency_us: tuple[float, ...]


@dataclass(frozen=True)
class Decision:
    policy: str
    parent_id: str
    targets: tuple[str, ...]
    active_pool: tuple[str, ...]
    target_priorities: tuple[float, ...]
    # Audit metadata: keep out of the mutation prompt in selection-only studies.
    conflict_support: tuple[int, ...]


class Search:
    POLICIES = ("simple", "gepa_style", "gap", "conflict")

    def __init__(self, shapes: tuple[str, ...], reference_us: tuple[float, ...],
                 *, weights: tuple[float, ...] | None = None,
                 relative_threshold: float = 0.03, min_support: int = 3,
                 capacity: int = 8, conflict_weight: float = 1.0,
                 exploration_mass: float = 0.2, seed: int = 0):
        self.shapes = tuple(shapes)
        if not self.shapes or any(not isinstance(s, str) or not s for s in self.shapes):
            raise ValueError("Nonempty shape IDs required")
        if len(set(self.shapes)) != len(self.shapes):
            raise ValueError("Duplicate shape IDs")
        self.reference = tuple(positive(x) for x in reference_us)
        raw_weights = tuple(positive(x) for x in (weights if weights is not None else (1.0,) * len(shapes)))
        if len(self.reference) != len(shapes) or len(raw_weights) != len(shapes):
            raise ValueError("Shape, reference and weight lengths differ")
        weight_sum = sum(raw_weights)
        if not math.isfinite(weight_sum):
            raise ValueError("Weight sum must be finite")
        self.weights = tuple(x / weight_sum for x in raw_weights)
        if isinstance(relative_threshold, bool) or not math.isfinite(relative_threshold) or relative_threshold < 0:
            raise ValueError("Invalid relative threshold")
        if type(min_support) is not int or min_support < 1 or type(capacity) is not int or capacity < 2:
            raise ValueError("min_support >= 1 and capacity >= 2 required")
        if isinstance(conflict_weight, bool) or not math.isfinite(conflict_weight) or conflict_weight < 0:
            raise ValueError("Invalid conflict weight")
        self.threshold = math.log1p(relative_threshold)
        self.min_support = min_support
        self.capacity = capacity
        self.conflict_weight = conflict_weight
        self.exploration_mass = positive(exploration_mass)
        self.rng = random.Random(seed)
        self.archive: dict[str, Candidate] = {}
        self.hashes: dict[str, str] = {}
        self.edges: list[dict] = []
        self.support = [0 for _ in shapes]
        self.regressions = [[0 for _ in shapes] for _ in shapes]

    def log_score(self, candidate: Candidate) -> float:
        return sum(w * (math.log(ref) - math.log(t))
                   for w, ref, t in zip(self.weights, self.reference, candidate.latency_us))

    def incumbent(self) -> Candidate:
        if not self.archive:
            raise ValueError("No fully correct evaluated candidate")
        return min(self.archive.values(), key=lambda c: (-self.log_score(c), c.id))

    def add(self, ident: str, parent_id: str | None, source_sha256: str,
            latency_us: Mapping[str, float]) -> bool:
        """Admit an externally verified full-workload result. False = duplicate source.

        A SHA256 must cover the whole source bundle, not just a thin entry point.
        Repeats of identical code belong in the timing evidence, not new candidates.
        """
        if not isinstance(ident, str) or not ident or ident in self.archive:
            raise ValueError("Invalid or reused candidate ID")
        if parent_id is not None and parent_id not in self.archive:
            raise ValueError("Unknown parent; never infer lineage from chronology")
        if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise ValueError("Expected a lowercase source-bundle SHA256")
        if set(latency_us) != set(self.shapes):
            raise ValueError("Evaluation must cover exactly the frozen shape set")
        values = tuple(positive(latency_us[s]) for s in self.shapes)
        if source_sha256 in self.hashes:
            return False
        candidate = Candidate(ident, parent_id, source_sha256, values)
        if parent_id is not None:
            parent = self.archive[parent_id]
            deltas = tuple(math.log(a) - math.log(b) for a, b in zip(parent.latency_us, values))
            improved = [i for i, d in enumerate(deltas) if d > self.threshold]
            regressed = [i for i, d in enumerate(deltas) if d < -self.threshold]
            for i in improved:
                self.support[i] += 1
                for j in regressed:
                    self.regressions[i][j] += 1
            self.edges.append({"parent_id": parent_id, "child_id": ident,
                               "log_speedup": deltas,
                               "improved": [self.shapes[i] for i in improved],
                               "regressed": [self.shapes[i] for i in regressed]})
        self.archive[ident] = candidate
        self.hashes[source_sha256] = ident
        return True

    def observe_evaluator(self, result: dict, *, ident: str, parent_id: str | None,
                          source_sha256: str) -> str:
        """Adapter for the local fixed evaluator's shapes/*/candidate/median_us.

        Failed attempts remain in the caller's immutable attempt/cost ledger.
        This module neither discards their costs nor treats them as fast results.
        """
        if result.get("mode") != "evaluate":
            raise ValueError("Profiling/self-check output is not a full evaluation")
        if result.get("all_pass") is not True or result.get("returncode", 0) != 0:
            return "failed_correctness_or_execution"
        rows = result.get("shapes", {})
        if set(rows) != set(self.shapes):
            raise ValueError("Missing or unexpected shapes")
        if any(rows[s].get("all_pass") is not True for s in self.shapes):
            raise ValueError("Inconsistent per-shape correctness")
        latency = {s: rows[s]["candidate"]["median_us"] for s in self.shapes}
        return "accepted" if self.add(ident, parent_id, source_sha256, latency) else "duplicate_source"

    def pool(self) -> tuple[Candidate, ...]:
        """Bounded deterministic coverage heuristic; always preserve aggregate best.

        All correct candidates stay in the archive. Active entries greedily improve
        its per-shape latency envelope. This is not a true Pareto-front algorithm.
        """
        selected = [self.incumbent()]
        covered = list(selected[0].latency_us)
        remaining = [c for c in self.archive.values() if c.id != selected[0].id]
        while remaining and len(selected) < self.capacity:
            def benefit(c: Candidate) -> float:
                return sum(w * max(0.0, math.log(a) - math.log(b) - self.threshold)
                           for w, a, b in zip(self.weights, covered, c.latency_us))
            winner = min(remaining, key=lambda c: (-benefit(c), -self.log_score(c), c.id))
            if benefit(winner) <= 0:
                break
            selected.append(winner)
            covered = [min(a, b) for a, b in zip(covered, winner.latency_us)]
            remaining.remove(winner)
        return tuple(selected)

    def conflict_rates(self) -> list[list[float | None]]:
        """P(regress j | improve i) in observed parent-child edges, not causation.

        No/support-poor evidence is None, not evidence of compatibility. The
        policy gives it no conflict bonus but retains nonzero exploration.
        """
        return [[(self.regressions[i][j] / self.support[i]
                  if self.support[i] >= self.min_support else None)
                 for j in range(len(self.shapes))] for i in range(len(self.shapes))]

    def choose(self, policy: str) -> Decision:
        if policy not in self.POLICIES:
            raise ValueError("Unknown policy")
        active = self.pool()
        priority = list(self.weights)
        if policy == "simple":
            parent, targets = self.incumbent(), self.shapes
        elif policy == "gepa_style":
            # Per-shape winner votes with tolerance. Kernel-specific approximation:
            # bounded pool, complete evaluations, no minibatch gate or GEPA merge.
            votes = [0.0] * len(active)
            for i, weight in enumerate(self.weights):
                fastest = min(c.latency_us[i] for c in active)
                for k, c in enumerate(active):
                    if math.log(c.latency_us[i]) - math.log(fastest) <= self.threshold:
                        votes[k] += weight
            parent = self.rng.choices(active, weights=votes, k=1)[0]
            targets = (self.rng.choices(self.shapes, weights=priority, k=1)[0],)
        else:
            incumbent = self.incumbent()
            rates = self.conflict_rates()
            for i, weight in enumerate(self.weights):
                fastest = min(c.latency_us[i] for c in active)
                gap = max(0.0, math.log(incumbent.latency_us[i]) - math.log(fastest) - self.threshold)
                pressure = sum(w * (rates[i][j] or 0.0) for j, w in enumerate(self.weights) if j != i)
                beta = self.conflict_weight if policy == "conflict" else 0.0
                priority[i] = weight * (self.exploration_mass + gap + beta * pressure)
            i = self.rng.choices(range(len(self.shapes)), weights=priority, k=1)[0]
            fastest = min(c.latency_us[i] for c in active)
            specialists = [c for c in active if math.log(c.latency_us[i]) - math.log(fastest) <= self.threshold]
            parent = self.rng.choice(specialists)
            targets = (self.shapes[i],)
        return Decision(policy, parent.id, targets, tuple(c.id for c in active),
                        tuple(priority), tuple(self.support))

    def report(self) -> dict:
        incumbent = self.incumbent()
        active = self.pool()
        routes = {s: min(active, key=lambda c: (c.latency_us[i], c.id)).id
                  for i, s in enumerate(self.shapes)}
        envelope = sum(w * (math.log(ref) - math.log(self.archive[routes[s]].latency_us[i]))
                       for i, (s, w, ref) in enumerate(zip(self.shapes, self.weights, self.reference)))
        return {"candidate_count": len(self.archive), "active_pool": [c.id for c in active],
                "best_measured_program": incumbent.id,
                "best_measured_log_speedup": self.log_score(incumbent),
                "diagnostic_only_routes": routes,
                "diagnostic_only_envelope_log_speedup": envelope,
                "envelope_is_measured_dispatch": False,
                "conflict_support": dict(zip(self.shapes, self.support)),
                "conflict_rates": self.conflict_rates(), "edges": self.edges}


def replay(data: dict, policy: str, seed: int = 0) -> dict:
    """Chronological audit, not counterfactual closed-loop policy evaluation.

    The record's next candidate was generated by the original behavior policy.
    A replay recommendation cannot be credited with that candidate's performance.
    """
    config = data["config"]
    search = Search(tuple(config["shapes"]), tuple(config["reference_us"]), seed=seed,
                    **{k: v for k, v in config.items() if k not in {"shapes", "reference_us"}})
    events = []
    for record in data["evaluations"]:
        before = asdict(search.choose(policy)) if search.archive else None
        status = search.observe_evaluator(record["result"], ident=record["id"],
                                         parent_id=record["parent_id"], source_sha256=record["source_sha256"])
        events.append({"id": record["id"], "recommendation_before_observation": before, "status": status})
    return {"mode": "offline_replay_not_policy_effectiveness", "policy": policy,
            "events": events, "report": search.report() if search.archive else None,
            "next_decision": asdict(search.choose(policy)) if search.archive else None}
