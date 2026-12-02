"""Optional fixed-count mean backend; primary optimization is unchanged."""
import os
from time import perf_counter

from ortools.sat.python import cp_model

if __package__:
    from . import one_hot_mean
else:
    import one_hot_mean


def _solve(hot, budget, engine):
    """Use the same budget and explicit portfolio as the ordinary mean stage."""
    solver = cp_model.CpSolver()
    budget.configure(solver)
    portfolio = os.environ.get("REDUCED_CFK_MEAN_SOLVERS", "default")
    if portfolio == "core-max-lp":
        if budget.limits.workers < 3:
            raise ValueError("The research core/max_lp portfolio requires at least three workers")
        solver.parameters.subsolvers.extend(["core", "max_lp"])
        solver.parameters.num_full_subsolvers = 2
    elif portfolio != "default":
        raise ValueError("Unknown research mean solver portfolio")
    solver.parameters.log_search_progress = True
    engine._trace("solver_begin", budget, portfolio=portfolio, mean_encoding="one-hot")
    status = budget.solve(solver, hot.model)
    engine._trace("solver_end", budget, solver_status=solver.StatusName(status),
                  mean_encoding="one-hot", resource_limit=("memory_limit"
                  if budget.peak_mb > budget.limits.memory_mb else None))
    if status == cp_model.MODEL_INVALID:
        raise RuntimeError(hot.model.Validate())
    selected = hot.selected(solver) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    return solver, status, selected


def run(model, variables, rows, budget, indices, stages, name, engine):
    """Optimize the supplied compact domain, retaining a better old incumbent.

    Unsupported variable-count or data-conformity inputs go to the original
    optimizer. Native-model and arithmetic errors remain errors. No floating
    objective bound is promoted into an optimality certificate.
    """
    if __package__:
        from .mean_stage import _fixed_total_count
    else:
        from mean_stage import _fixed_total_count
    baseline = engine._mean_stage_baseline
    if not hasattr(model, "research_constraints"):
        return baseline(model, variables, rows, budget, indices, stages, name)
    try:
        count = _fixed_total_count(rows, budget.check)
    except engine.ResourceLimit:
        return baseline(model, variables, rows, budget, indices, stages, name)
    if count is None or count <= 0 or count > budget.limits.max_facets:
        return baseline(model, variables, rows, budget, indices, stages, name)

    started = perf_counter()
    stage = {"name": name, "objective": "mean", "status": "NOT_STARTED",
             "pool_proven": False, "proven": False, "iterations": [],
             "domain_count_range": [count, count], "domain_count_invariant": True,
             "encoding": "one-hot"}
    published = False
    selected = indices

    def totals(chosen):
        return (sum(int(row[k].quality_sum) for row,k in zip(rows,chosen)),
                sum(int(row[k].count) for row,k in zip(rows,chosen)))

    try:
        engine._trace("mean_one_hot_preparation_begin", budget, parents=len(rows))
        try:
            hot = one_hot_mean.build(rows, model.research_constraints,
                                     max_facets=budget.limits.max_facets,
                                     hint=indices, check=budget.check)
        except ValueError as exc:
            # The direct Boolean objective needs a stricter native coefficient
            # guard than separate Element terms. Falling back changes storage,
            # never the objective/domain. Do not mask malformed input metadata.
            if str(exc) not in ("integer objective range exceeds the existing CP-SAT guard",
                                "one-hot coefficient total exceeds the CP-SAT guard"):
                raise
            engine._trace("mean_one_hot_skipped", budget, reason=str(exc))
            return baseline(model, variables, rows, budget, indices, stages, name)
        stages.append(stage)
        published = True
        stage["model_statistics"] = hot.statistics
        stage["preparation_elapsed"] = perf_counter() - started
        engine._trace("mean_one_hot_preparation_done", budget, **hot.statistics)
        solver, status, found = _solve(hot, budget, engine)
        stage["status"] = solver.StatusName(status)
        stage["iterations"].append({"kind": "fixed_denominator", "status": stage["status"],
                                    "objective_offset": hot.objective_offset,
                                    "objective_divisor": hot.objective_divisor})
        if status == cp_model.OPTIMAL and found is None:
            raise ArithmeticError("optimal one-hot solve did not return a witness")
        if status == cp_model.INFEASIBLE and selected is not None:
            raise ArithmeticError("infeasible one-hot model conflicts with the feasible incumbent")
        if found is not None:
            found_sum, found_count = totals(found)
            if found_count != count:
                raise ArithmeticError("one-hot selected count differs from fixed denominator")
            old_sum = None if selected is None else totals(selected)[0]
            if status == cp_model.OPTIMAL and old_sum is not None and found_sum < old_sum:
                raise ArithmeticError("optimal one-hot objective is below the feasible incumbent")
            if old_sum is None or found_sum > old_sum:
                selected = found
        stage["pool_proven"] = status == cp_model.OPTIMAL
        if budget.peak_mb > budget.limits.memory_mb:
            stage["resource_limit"] = "memory_limit"
        return selected, stage["pool_proven"], stage
    except engine.ResourceLimit as exc:
        if not published:
            stages.append(stage)
            published = True
        stage["status"] = str(exc).upper()
        stage["resource_limit"] = str(exc)
        return selected, False, stage
    finally:
        if published:
            stage["elapsed"] = perf_counter() - started
            if selected is not None:
                numerator, denominator = totals(selected)
                stage["value"] = {"numerator": numerator, "denominator": denominator}
            engine._trace("mean_stage_done", budget, status=stage["status"],
                          pool_proven=stage["pool_proven"], mean_encoding="one-hot")
