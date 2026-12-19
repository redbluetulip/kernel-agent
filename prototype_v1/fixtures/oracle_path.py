"""Path rule extracted from the historical JustGoal evaluator."""

def oracle_cache_path(output):
    # Both arms pay their own cache warm-up from the same starting condition.
    record = output.resolve().parent
    run = record.parent.parent if record.parent.name in ('evaluations', 'profiles') else record
    return run / '.oracle-cache'
