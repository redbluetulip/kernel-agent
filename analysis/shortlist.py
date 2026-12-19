"""Original offline shortlist comparison. Requires per-shape sample splits, not just summary scores."""
import math
from collections import defaultdict
from statistics import median

def mean(values):
    values = tuple(values)
    return math.fsum(values) / len(values)

def envelope(rows, field):
    return tuple(map(min, zip(*(r[field] for r in rows))))


def comparison(rows, shapes, selection, evaluation, size):
    # Stable sorting preserves completion order for ties.
    ranked = sorted(rows, key=lambda r: mean(r[selection]))
    aggregate = ranked[:size]
    coverage = [ranked[0]]
    remaining = ranked[1:]
    while remaining and len(coverage) < size:
        current = envelope(coverage, selection)
        candidate = min(remaining, key=lambda r: mean(map(min, zip(current, r[selection]))))
        coverage.append(candidate)
        remaining.remove(candidate)

    incumbent = ranked[0][evaluation]
    full = envelope(rows, evaluation)
    full_gain = mean(a - b for a, b in zip(incumbent, full))
    return {
        "incumbent": ranked[0]["id"],
        "full_archive_gain_ratio": math.exp(full_gain),
        "aggregate_top_k": summarize(aggregate, evaluation, shapes, incumbent, full, full_gain),
        "shape_coverage": summarize(coverage, evaluation, shapes, incumbent, full, full_gain),
    }


def summarize(selected, evaluation, shapes, incumbent, full, full_gain):
    best = envelope(selected, evaluation)
    gains = [a - b for a, b in zip(incumbent, best)]
    gaps = [a - b for a, b in zip(best, full)]
    return {
        "submissions": [r["id"] for r in selected],
        "gain_ratio": math.exp(mean(gains)),
        "remaining_archive_gap_ratio": math.exp(mean(gaps)),
        "fraction_of_archive_log_gain": mean(gains) / full_gain if full_gain > 1e-12 else None,
        "shapes_faster_than_incumbent_by_10pct": [
            shape for shape, gain in zip(shapes, gains) if gain > math.log1p(0.10)
        ],
        "shapes_missing_archive_best_by_10pct": [
            shape for shape, gap in zip(shapes, gaps) if gap > math.log1p(0.10)
        ],
        "shapes_missing_archive_best_by_25pct": [
            shape for shape, gap in zip(shapes, gaps) if gap > math.log1p(0.25)
        ],
    }
