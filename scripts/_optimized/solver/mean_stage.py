"""Optional exact local-sum bound probe ahead of the unchanged mean optimizer."""
from dataclasses import asdict
import os
from time import perf_counter

import numpy as np

if __package__:
    from .local_bound import try_local_mean_bound
else:
    from local_bound import try_local_mean_bound


ROW_CACHE_LIMIT = 131072


def _fixed_total_count(rows, check=lambda: None, max_cache_entries=ROW_CACHE_LIMIT):
    """Check each immutable feature row once; count every parent occurrence."""
    cache = {}
    total = 0
    for p, row in enumerate(rows):
        if p % 128 == 0:
            check()
        saved = cache.get(id(row))
        if saved is None:
            if not row:
                return None
            count = row[0].count
            if any(feature.count != count for feature in row):
                return None
            if len(cache) < max_cache_entries:
                cache[id(row)] = row, count
        else:
            assert saved[0] is row
            count = saved[1]
        total += count
    return total


def _shared_feature_coefficients(rows, check=lambda: None, max_cache_entries=ROW_CACHE_LIMIT):
    """Share exact read-only int64 coefficients by feature-row identity.

    Rows are immutable during one search. Strong cache references prevent id
    reuse; the bounded cache is local to this call and saturation only loses
    sharing. Parent multiplicities remain explicit in the returned lists.
    """
    cache = {}
    counts, qualities = [], []
    for p, row in enumerate(rows):
        if p % 128 == 0:
            check()
        saved = cache.get(id(row))
        if saved is None:
            count = np.fromiter((feature.count for feature in row), dtype=np.int64, count=len(row))
            quality = np.fromiter((feature.quality_sum for feature in row), dtype=np.int64, count=len(row))
            count.flags.writeable = quality.flags.writeable = False
            if len(cache) < max_cache_entries:
                cache[id(row)] = row, count, quality
        else:
            assert saved[0] is row
            _, count, quality = saved
        counts.append(count)
        qualities.append(quality)
    return counts, qualities


def run(model, variables, rows, budget, indices, stages, name, engine):
    """Use a certified bound witness, otherwise preserve the original problem.

    ``model.research_constraints`` must be SignatureConstraint objects aligned
    with these compact rows. The caller must expose the original implementation
    as ``engine._mean_stage_baseline`` before installing this adapter.
    ``REDUCED_CFK_MEAN_BOUND=0`` bypasses the bound probe. With the default
    ``REDUCED_CFK_MEAN_ENCODING=table``, this is the exact original path,
    including diagnostics and budget checks, for baseline interruption tests.
    """
    baseline = engine._mean_stage_baseline
    encoding = os.environ.get("REDUCED_CFK_MEAN_ENCODING", "table")
    if encoding == "one-hot":
        if __package__:
            from .one_hot_stage import run as backend
        else:
            from one_hot_stage import run as backend
        baseline = lambda *args: backend(*args, engine)
    elif encoding != "table":
        raise ValueError("Unknown research mean encoding")
    if os.environ.get("REDUCED_CFK_MEAN_BOUND") == "0" or not hasattr(model, "research_constraints"):
        return baseline(model, variables, rows, budget, indices, stages, name)
    try:
        total_count = _fixed_total_count(rows, budget.check)
    except engine.ResourceLimit:
        # Preserve the baseline's stage record and incumbent on interruption.
        return baseline(model, variables, rows, budget, indices, stages, name)
    if total_count is None or total_count > budget.limits.max_facets:
        return baseline(model, variables, rows, budget, indices, stages, name)

    started = perf_counter()
    limit = min(30.0, .05 * budget.remaining)
    engine._trace("mean_bound_begin", budget, max_seconds=limit, parents=len(rows))
    attempt = None
    try:
        counts, qualities = _shared_feature_coefficients(rows, budget.check)
        attempt = try_local_mean_bound(counts, qualities, model.research_constraints,
                                      budget, hint=indices, max_seconds=limit)
        probe = asdict(attempt)
        # The existing selected-choice witness supplies these positions.
        probe.pop("selected_positions")
        engine._trace("mean_bound_end", budget, status=attempt.solver_status,
                      reason=attempt.reason, pool_proven=attempt.pool_proven,
                      upper_quality_sum=attempt.upper_quality_sum,
                      child_count=attempt.child_count,
                      probe_seconds=perf_counter() - started)
    except engine.ResourceLimit as exc:
        probe = {"pool_proven": False, "reason": str(exc), "resource_limit": str(exc),
                 "scope": "independent_parent_maxima_only",
                 "timings": {"total_seconds": perf_counter() - started}}
        engine._trace("mean_bound_end", budget, status="RESOURCE_LIMIT", reason=str(exc),
                      pool_proven=False, probe_seconds=perf_counter() - started)

    if attempt is not None and attempt.pool_proven:
        parent_maxima = [int(max(row)) for row in qualities]
        assert sum(parent_maxima) == attempt.upper_quality_sum
        stage = {"name": name, "objective": "mean", "status": "BOUND_ATTAINED",
                 "pool_proven": True, "proven": False,
                 "proof_kind": attempt.proof_kind,
                 "solver_status": attempt.solver_status,
                 "domain_count_range": [total_count, total_count], "domain_count_invariant": True,
                 "iterations": [{"kind": "independent_parent_sum_bound", "status": "BOUND_ATTAINED",
                                 "solver_status": attempt.solver_status}],
                 "value": {"numerator": attempt.upper_quality_sum, "denominator": total_count},
                 "upper_quality_sum": attempt.upper_quality_sum,
                 "parent_quality_sum_maxima": parent_maxima,
                 "parent_child_counts": [row[0].count for row in rows],
                 "bound_probe": probe, "elapsed": perf_counter() - started}
        stages.append(stage)
        engine._trace("mean_stage_done", budget, status=stage["status"], pool_proven=True,
                      proof_kind=stage["proof_kind"])
        return attempt.selected_positions, True, stage

    # Neither a restricted INFEASIBLE result nor UNKNOWN changes this full model,
    # its rows, or the incumbent. A resource limit is handled by the baseline's
    # existing exception path, preserving its feasible incumbent.
    selected, proven, stage = baseline(model, variables, rows, budget, indices, stages, name)
    stage["bound_probe"] = probe
    stage["elapsed_without_bound_probe"] = stage["elapsed"]
    stage["elapsed"] = perf_counter() - started
    return selected, proven, stage
