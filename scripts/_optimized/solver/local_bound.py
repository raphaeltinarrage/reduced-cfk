"""Bounded feasibility probe for an exact, fixed-denominator mean upper bound.

No numerical source is modified. This module uses OR-Tools for the restricted
global feasibility problem and the frozen research domain helper for its bound.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from ortools.sat.python import cp_model

if __package__:
    from .domain_reduction import local_sum_upper_bound_domains
else:
    from domain_reduction import local_sum_upper_bound_domains


ROW_CACHE_LIMIT = 131072


def _shared_int64(rows, check=lambda: None, max_cache_entries=ROW_CACHE_LIMIT):
    """Normalize repeated immutable inputs once, without mutating callers."""
    result, cache = [], {}
    for p, row in enumerate(rows):
        if p % 128 == 0:
            check()
        saved = cache.get(id(row))
        if saved is None:
            if isinstance(row, np.ndarray) and row.dtype == np.int64 and not row.flags.writeable:
                array = row
            else:
                array = np.array(row, dtype=np.int64, copy=True)
                array.flags.writeable = False
            if len(cache) < max_cache_entries:
                cache[id(row)] = row, array
        else:
            assert saved[0] is row
            array = saved[1]
        result.append(array)
    return result


def _shared_upper_domains(counts, qualities, check=lambda: None, max_cache_entries=ROW_CACHE_LIMIT):
    """Replay the unchanged local bound per distinct pair, retaining all ties."""
    if len(counts) != len(qualities) or not counts:
        raise ValueError("nonempty aligned parent rows are required")
    active, cache = [], {}
    numerator = denominator = 0
    for p, (count, quality) in enumerate(zip(counts, qualities)):
        if p % 128 == 0:
            check()
        key = id(count), id(quality)
        saved = cache.get(key)
        if saved is None:
            positions, maximum, child_count = local_sum_upper_bound_domains([count], [quality])
            ids = positions[0]
            ids.flags.writeable = False
            if len(cache) < max_cache_entries:
                cache[key] = count, quality, ids, maximum, child_count
        else:
            assert saved[0] is count and saved[1] is quality
            _, _, ids, maximum, child_count = saved
        active.append(ids)
        numerator += maximum
        denominator += child_count
    if not denominator:
        raise ValueError("nonempty aligned parent rows are required")
    return active, numerator, denominator


@dataclass
class BoundAttempt:
    # Positions in the caller's original, already-thresholded candidate rows.
    selected_positions: list[int] | None
    upper_quality_sum: int
    child_count: int
    pool_proven: bool
    solver_status: str | None
    reason: str
    proof_kind: str | None
    timings: dict
    statistics: dict
    scope: str = "independent_parent_maxima_only"


def _conforming(positions, constraints):
    return all(len({int(values[positions[p]]) for p, values in zip(c.parents, c.signatures)}) <= 1
               for c in constraints)


def try_local_mean_bound(counts, qualities, constraints, budget, *, hint=None, max_seconds=5.0):
    """Try to attain the sum of each parent's largest rounded quality sum.

    Preconditions: candidate rows already satisfy one fixed minimum threshold;
    all relevant conformity constraints are supplied; each parent has constant
    child count. The caller retains its original model/domains and incumbent.

    ``pool_proven`` proves the best mean over THESE rows only. Promoting it to a
    global lexicographic proof additionally requires exhaustive original pools
    and a proved optimal primary threshold. INFEASIBLE/UNKNOWN here refers only
    to the locally maximizing subdomains, and must fall back to ordinary mean
    optimization. ResourceLimit raised by the caller's Budget is not suppressed.

    A valid maximizing hint proves the bound directly. Otherwise CP-SAT gets at
    most ``max_seconds`` (including model preparation) and the caller's remaining
    budget, with the caller's existing worker and memory configuration.
    """
    started = perf_counter()
    budget.check()
    counts = _shared_int64(counts, budget.check)
    qualities = _shared_int64(qualities, budget.check)
    active, upper, denominator = _shared_upper_domains(counts, qualities, budget.check)
    if any(int(c[0]) <= 0 for c in counts):
        raise ValueError("child counts must be positive")
    constraints = list(constraints)
    for constraint in constraints:
        if len(constraint.parents) != len(constraint.signatures):
            raise ValueError("constraint parent and signature rows must align")
        for p, values in zip(constraint.parents, constraint.signatures):
            if not 0 <= p < len(counts) or np.asarray(values).shape != counts[p].shape:
                raise ValueError("constraint signature row does not match candidates")
    statistics = {"input_entries": sum(map(len, counts)), "restricted_entries": sum(map(len, active)),
                  "parents": len(counts), "face_constraints": len(constraints), "solver_called": False}
    times = {"preparation_seconds": 0.0, "solver_seconds": 0.0, "total_seconds": 0.0}

    def finish(selected, proven, status, reason):
        times["total_seconds"] = perf_counter() - started
        return BoundAttempt(selected, upper, denominator, proven, status, reason,
                            "independent_parent_sum_bound_attained" if proven else None,
                            times, statistics)

    if denominator > budget.limits.max_facets:
        return finish(None, False, None, "facet_cap_excludes_fixed_count")
    if hint is not None:
        if len(hint) != len(counts) or any(not 0 <= i < len(counts[p]) for p, i in enumerate(hint)):
            raise ValueError("hint positions must lie in the supplied candidate domains")
        value = sum(int(q[i]) for q, i in zip(qualities, hint))
        if value == upper and _conforming(hint, constraints):
            statistics["hint_attains_bound"] = True
            times["preparation_seconds"] = perf_counter() - started
            return finish(list(map(int, hint)), True, None, "feasible_hint_attains_bound")
    if max_seconds <= 0:
        return finish(None, False, None, "probe_disabled")

    model = cp_model.CpModel()
    variables = [model.NewIntVar(0, len(ids)-1, f"local_maximum_{p}") for p, ids in enumerate(active)]
    for face, constraint in enumerate(constraints):
        if face % 128 == 0:
            budget.check()
            if perf_counter() - started >= max_seconds:
                times["preparation_seconds"] = perf_counter() - started
                return finish(None, False, None, "probe_preparation_time_limit")
        vectors = [np.asarray(values)[active[p]] for p, values in zip(constraint.parents, constraint.signatures)]
        # All rows are nonempty; an automatic equality needs no model variable.
        shared_values = sorted({int(x) for row in vectors for x in row})
        if len(shared_values) <= 1:
            continue
        shared = model.NewIntVarFromDomain(cp_model.Domain.FromValues(shared_values), f"signature_{face}")
        for p, values in zip(constraint.parents, vectors):
            model.AddAllowedAssignments([variables[p], shared], list(enumerate(map(int, values))))
    if hint is not None and all(int(hint[p]) in ids for p, ids in enumerate(active)):
        for p, variable in enumerate(variables):
            model.AddHint(variable, int(np.searchsorted(active[p], hint[p])))
    times["preparation_seconds"] = perf_counter() - started
    remaining = min(max_seconds - times["preparation_seconds"], budget.remaining)
    if remaining <= 0:
        return finish(None, False, None, "probe_preparation_time_limit")
    solver = cp_model.CpSolver()
    budget.configure(solver)
    solver.parameters.max_time_in_seconds = remaining
    statistics.update(model_variables=len(model.Proto().variables), model_constraints=len(model.Proto().constraints),
                      solver_called=True, solver_time_limit_seconds=remaining,
                      solver_workers=solver.parameters.num_search_workers)
    solve_started = perf_counter()
    status = budget.solve(solver, model)
    times["solver_seconds"] = perf_counter() - solve_started
    statistics.update(branches=solver.NumBranches(), conflicts=solver.NumConflicts())
    status_name = solver.StatusName(status)
    if status == cp_model.MODEL_INVALID:
        raise RuntimeError(model.Validate())
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        selected = [int(ids[solver.Value(variable)]) for ids, variable in zip(active, variables)]
        if sum(int(q[i]) for q, i in zip(qualities, selected)) != upper or not _conforming(selected, constraints):
            raise ArithmeticError("restricted witness does not attain the compatible sum bound")
        return finish(selected, True, status_name, "feasible_solver_witness_attains_bound")
    if status not in (cp_model.INFEASIBLE, cp_model.UNKNOWN):
        raise RuntimeError(f"unexpected restricted feasibility status {status_name}")
    return finish(None, False, status_name,
                  "local_maxima_incompatible" if status == cp_model.INFEASIBLE else "probe_unresolved")
