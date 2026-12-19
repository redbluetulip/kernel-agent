"""Pure parent-only policies over fully evaluated, source-deduplicated candidates.

No policy selects an optimization target, executes code, or estimates future
improvement. Lower latency is better. References cancel within each shape, so
the policies use log latency directly and are invariant to shape-specific units.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
import random
from typing import Mapping, Sequence


POLICIES = ("shape_softmax", "aggregate_best", "uniform", "gepa_frontier")


@dataclass(frozen=True)
class _Row:
    ident: str
    family: str
    created: int
    log_latency: tuple[float, ...]
    aggregate: float


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    try:
        converted = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(converted) or (positive and converted <= 0):
        raise ValueError(f"Invalid {name}: expected a finite {'positive ' if positive else ''}number")
    return converted


def _validate(candidates: Sequence[Mapping], shape_ids: Sequence[str],
              weights: Mapping[str, float]) -> tuple[list[_Row], tuple[float, ...]]:
    if isinstance(shape_ids, (str, bytes)):
        raise ValueError("shape_ids must be a sequence of IDs")
    shapes = tuple(shape_ids)
    if not shapes or any(not isinstance(s, str) or not s for s in shapes):
        raise ValueError("Nonempty string shape IDs required")
    if len(set(shapes)) != len(shapes):
        raise ValueError("Duplicate shape IDs")
    if not isinstance(weights, Mapping) or set(weights) != set(shapes):
        raise ValueError("Weights must cover exactly the frozen shape set")
    shape_weights = tuple(_number(weights[s], "shape weight", positive=True) for s in shapes)
    try:
        weight_sum = math.fsum(shape_weights)
    except OverflowError as exc:
        raise ValueError("Shape weights must sum to one") from exc
    if not math.isclose(weight_sum, 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Shape weights must sum to one")
    # Normalize harmless serialization-rounding error within the declared tolerance.
    shape_weights = tuple(w / weight_sum for w in shape_weights)
    rows = []
    seen = set()
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ValueError("Candidates must be mappings")
        ident, family = candidate.get("id"), candidate.get("family_id")
        created = candidate.get("created_index")
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("Candidate IDs must be nonempty and unique")
        if not isinstance(family, str) or not family:
            raise ValueError("Candidates require a nonempty family_id")
        if type(created) is not int or created < 0:
            raise ValueError("created_index must be a nonnegative integer")
        latency = candidate.get("latencies_us")
        if not isinstance(latency, Mapping) or set(latency) != set(shapes):
            raise ValueError("Each candidate must cover exactly the frozen shape set")
        logs = tuple(math.log(_number(latency[s], "latency", positive=True)) for s in shapes)
        aggregate = math.fsum(w * t for w, t in zip(shape_weights, logs))
        rows.append(_Row(ident, family, created, logs, aggregate))
        seen.add(ident)
    # Stable sampling and tie resolution independent of caller insertion order.
    rows.sort(key=lambda row: (row.created, row.ident))
    return rows, shape_weights


def _rank(row: _Row) -> tuple[float, int, str]:
    return row.aggregate, row.created, row.ident


def _normalize(values: Mapping[str, float]) -> dict[str, float]:
    total = math.fsum(values.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid probability mass")
    return {ident: value / total for ident, value in values.items()}


def selection_probabilities(candidates: Sequence[Mapping], shape_ids: Sequence[str],
                            weights: Mapping[str, float], *, policy: str = "shape_softmax",
                            temperature: float = 0.25, epsilon: float = 0.1) -> dict[str, float]:
    """Return probabilities for every active candidate, including zero-mass ones.

    shape_softmax: shape-weighted softmax(-log(latency)/temperature), then mix
    epsilon uniform exploration. aggregate_best is pure greedy; uniform is
    uniform; gepa_frontier votes for exact per-shape champions, ties included.
    Only shape_softmax uses temperature and epsilon. All inputs are validated.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown selection policy: {policy}")
    tau = _number(temperature, "temperature", positive=True)
    exploration = _number(epsilon, "epsilon")
    if not 0 <= exploration <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    rows, shape_weights = _validate(candidates, shape_ids, weights)
    if not rows:
        raise ValueError("Cannot select from an empty candidate pool")
    count = len(rows)
    if policy == "aggregate_best":
        best = min(rows, key=_rank).ident
        return {row.ident: float(row.ident == best) for row in rows}
    if policy == "uniform":
        return {row.ident: 1.0 / count for row in rows}
    mass = {row.ident: 0.0 for row in rows}
    for s, weight in enumerate(shape_weights):
        fastest_log = min(row.log_latency[s] for row in rows)
        if policy == "gepa_frontier":
            # Each tied champion receives a full key vote, following per-key
            # appearance counts; normalize across all candidates afterwards.
            for row in rows:
                if row.log_latency[s] == fastest_log:
                    mass[row.ident] += weight
        else:
            logits = [-(row.log_latency[s] - fastest_log) / tau for row in rows]
            terms = [math.exp(value) for value in logits]  # values <= 0; underflow is safe
            total = math.fsum(terms)  # fastest term is exactly 1 even at tiny tau
            for row, term in zip(rows, terms):
                mass[row.ident] += weight * term / total
    mass = _normalize(mass)
    if policy == "shape_softmax":
        mass = {ident: (1.0 - exploration) * probability + exploration / count
                for ident, probability in mass.items()}
    return _normalize(mass)


def select_parent(candidates: Sequence[Mapping], shape_ids: Sequence[str],
                  weights: Mapping[str, float], *, policy: str = "shape_softmax",
                  temperature: float = 0.25, epsilon: float = 0.1,
                  rng: random.Random) -> dict:
    """Sample one parent; return enough audit metadata to replay the draw.

    The caller owns and checkpoints rng state. This function never uses global
    randomness and returns no target shape or instruction to specialize.
    """
    if not isinstance(rng, random.Random):
        raise ValueError("rng must be an explicit random.Random instance")
    probabilities = selection_probabilities(candidates, shape_ids, weights, policy=policy,
                                            temperature=temperature, epsilon=epsilon)
    draw = rng.random()
    cumulative = 0.0
    selected = None
    for ident, probability in probabilities.items():
        cumulative += probability
        if draw < cumulative:
            selected = ident
            break
    if selected is None:  # Guard a final-bit floating-point sum below 1.
        selected = next(ident for ident in reversed(probabilities) if probabilities[ident] > 0)
    return {"parent_id": selected, "policy": policy, "probabilities": probabilities,
            "random_draw": draw,
            "parameters": {"temperature": temperature, "epsilon": epsilon,
                           "used_by_policy": policy == "shape_softmax"}}


def active_pool(candidates: Sequence[Mapping], shape_ids: Sequence[str],
                weights: Mapping[str, float], capacity: int) -> list[str]:
    """Deterministic bounded retention with performance and lineage exploration.

    Retain aggregate best, then the strongest positive envelope complement if
    there is space. Of the remaining slots, reserve max(1, slots//3) for best
    representatives of unseen seed families (bounded by available families).
    Fill remaining slots by envelope gain; with no gain prefer unseen families,
    then aggregate performance. This is an explicit heuristic, not Pareto pruning.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    rows, shape_weights = _validate(candidates, shape_ids, weights)
    if not rows:
        return []
    if len(rows) <= capacity:
        return [row.ident for row in sorted(rows, key=_rank)]
    selected = [min(rows, key=_rank)]
    remaining = [row for row in rows if row.ident != selected[0].ident]
    envelope = list(selected[0].log_latency)

    def gain(row: _Row) -> float:
        return math.fsum(w * max(0.0, current - proposed)
                         for w, current, proposed in zip(shape_weights, envelope, row.log_latency))

    def add(row: _Row) -> None:
        selected.append(row)
        remaining.remove(row)
        envelope[:] = [min(a, b) for a, b in zip(envelope, row.log_latency)]

    def complement() -> _Row:
        return min(remaining, key=lambda row: (-gain(row), *_rank(row)))

    if len(selected) < capacity:
        best_complement = complement()
        if gain(best_complement) > 0:
            add(best_complement)
    slots = capacity - len(selected)
    represented = {row.family for row in selected}
    unseen_count = len({row.family for row in remaining} - represented)
    reserve = min(slots, unseen_count, max(1, slots // 3)) if slots else 0
    for _ in range(reserve):
        representative = min((row for row in remaining if row.family not in represented), key=_rank)
        add(representative)
        represented.add(representative.family)
    while remaining and len(selected) < capacity:
        winner = complement()
        if gain(winner) <= 0:
            represented = {row.family for row in selected}
            unseen = [row for row in remaining if row.family not in represented]
            winner = min(unseen or remaining, key=_rank)
        add(winner)
    return [row.ident for row in selected]
