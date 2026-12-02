"""Opt-in one-hot primary trial; the outer exact threshold search is unchanged."""
from time import perf_counter

from ortools.sat.python import cp_model

from models import one_hot_primary, threshold as preparation


def _solve(hot, budget, engine):
    solver = cp_model.CpSolver()
    budget.configure(solver)
    solver.parameters.log_search_progress = True
    engine._trace("solver_begin", budget, portfolio="default", primary_encoding="one-hot")
    status = budget.solve(solver, hot.model)
    diagnostics = {}
    try:
        diagnostics.update(num_conflicts=solver.NumConflicts(), num_branches=solver.NumBranches())
    except RuntimeError:
        pass
    engine._trace("solver_end", budget, solver_status=solver.StatusName(status),
                  primary_encoding="one-hot", **diagnostics, resource_limit=("memory_limit"
                  if budget.peak_mb > budget.limits.memory_mb else None))
    if status == cp_model.MODEL_INVALID:
        raise RuntimeError(hot.model.Validate())
    selected = hot.selected(solver) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    return solver, status, selected


def run(mesh, marks, pools, rows, threshold, budget, indices, entry, engine, started):
    prepared = preparation.prepare(mesh, marks, pools, rows, threshold, budget, engine)
    active = prepared.active
    hint = engine._compact_indices(active, indices)
    entry["encoding"] = "one-hot"
    try:
        hot = one_hot_primary.build(prepared.compact, prepared.constraints,
                                    max_facets=budget.limits.max_facets,
                                    infeasible=prepared.infeasible, hint=hint, check=budget.check)
    except one_hot_primary.UnsupportedCountRange as exc:
        # Exceptional native arithmetic support changes only the encoding.
        # Reuse the already prepared exact domain; do not repeat enumeration.
        engine._trace("primary_one_hot_skipped", budget, reason=str(exc))
        entry.update(encoding="table", encoding_fallback_reason=str(exc))
        model, variables, _, active = preparation.encode_prepared(prepared, threshold, budget, engine)
        hot = None
    if hot is not None:
        entry["model_statistics"] = hot.statistics
        engine._trace("threshold_preparation_done", budget, threshold=threshold,
                      active_entries=sum(map(len, active)), constrained_faces=len(prepared.constraints),
                      model_variant=prepared.mode, primary_encoding="one-hot", **hot.statistics)
    entry["active_entries"] = sum(map(len, active))
    entry["preparation_elapsed"] = perf_counter() - started
    engine._trace("threshold_solver_begin", budget, threshold=threshold,
                  active_entries=entry["active_entries"], primary_encoding=entry["encoding"])
    if hot is None:
        solver, status, found = engine._solve(model, variables, budget, hint)
    else:
        solver, status, found = _solve(hot, budget, engine)
    entry["solver_status"] = solver.StatusName(status)
    if budget.peak_mb > budget.limits.memory_mb:
        entry["resource_limit"] = "memory_limit"
    engine._trace("threshold_solver_end", budget, threshold=threshold,
                  solver_status=entry["solver_status"], resource_limit=entry.get("resource_limit"),
                  primary_encoding=entry["encoding"])
    if status == cp_model.UNKNOWN and entry.get("resource_limit"):
        raise engine.ResourceLimit(entry["resource_limit"])
    original = None if found is None else [ids[k] for ids, k in zip(active, found)]
    return status, original
