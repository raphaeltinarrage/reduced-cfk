"""Conforming refinement, maximizing minimum then mean RMS fatness with OR-Tools."""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations
from math import gcd
from time import perf_counter
import warnings

import numpy as np
from ortools.sat.python import cp_model

from .combinatorics import (canonical_cycle, cfk_facets,
                            face_signature, pair, reduced_facets)
from .grande import grande_facets
from .local import LocalCandidate, solve_local
from .mesh import Mesh, normalize_edges
from .quality import rms_fatness, quality_summary
from .resources import Budget, Limits, ResourceLimit, memory_mb


PRIMARY_QUANTUM = 1e-12
QUALITY_SCALE = 1_000_000
MAX_RATIO_ITERATIONS = 64


@dataclass
class RefinementResult:
    mesh: Mesh | None
    status: str
    reason: str
    requested_marks: tuple
    added_marks: tuple = ()
    parent_ids: np.ndarray | None = None
    choices: list = field(default_factory=list)
    objective: float | None = None
    candidates_complete: bool = False
    selection_optimal: bool = False
    elapsed: float = 0.
    peak_memory_mb: float = 0.
    fallback_used: str | bool = False
    quality_requested_region: dict | None = None
    primary_proven: bool = False
    secondary_proven: bool = False
    stages: list = field(default_factory=list)
    objective_metrics: dict = field(default_factory=dict)
    count_invariant: bool | None = None
    count_range: list | None = None

    def summary(self):
        """JSON-compatible metadata; meshes and local witnesses stay separate."""
        return {"status": self.status, "reason": self.reason,
                "requested_marks": len(self.requested_marks),
                "added_marks": [list(map(int, e)) for e in self.added_marks],
                "objective": self.objective,
                "candidates_complete": self.candidates_complete,
                "selection_optimal": self.selection_optimal,
                "elapsed": self.elapsed, "peak_memory_mb": self.peak_memory_mb,
                "fallback_used": self.fallback_used,
                "vertices": len(self.mesh.points) if self.mesh is not None else None,
                "facets": len(self.mesh.facets) if self.mesh is not None else None,
                "quality_requested_region": self.quality_requested_region,
                "primary_proven": self.primary_proven,
                "secondary_proven": self.secondary_proven,
                "stages": self.stages, "objective_metrics": self.objective_metrics,
                "count_invariant": self.count_invariant, "count_range": self.count_range,
                "primary_quantum": PRIMARY_QUANTUM,
                "primary_rounding_error_bound": PRIMARY_QUANTUM / 2,
                "primary_optimality_gap_bound": PRIMARY_QUANTUM if self.primary_proven else None,
                "quality_precision": QUALITY_SCALE,
                "mean_rounding_error_bound": 1 / (2 * QUALITY_SCALE),
                "primary_rounding_rule": "round(candidate_minimum / 1e-12)",
                "mean_rounding_rule": "sum(round(1e6 * child_fatness)) / output_cell_count",
                "proof_scope": "quantized minimum, then rounded arithmetic mean; floating-point geometry"}


_CACHE = OrderedDict()


def _local_marks(facet, marks):
    return tuple((i, j) for i, j in combinations(range(len(facet)), 2)
                 if (int(facet[i]), int(facet[j])) in marks)


def _local_order(facet, ranks):
    return tuple(sorted(range(len(facet)), key=lambda i: ranks[int(facet[i])]))


@dataclass(frozen=True)
class _Features:
    minimum: int
    count: int
    quality_sum: int


def _features(points, candidate):
    vertices = np.array([[(points[i] + points[j]) / 2 for i, j in child]
                         for child in candidate.facets])
    quality = rms_fatness(vertices)
    return _Features(round(float(quality.min()) / PRIMARY_QUANTUM), len(quality),
                     sum(round(QUALITY_SCALE * float(q)) for q in quality))


def _feature_key(features):
    return (min(f.minimum for f in features),
            Fraction(sum(f.quality_sum for f in features), sum(f.count for f in features)))


def _same_candidate(a, b, conformity):
    return a.facets == b.facets and (conformity == "faces" or (
        a.order == b.order and a.contractions == b.contractions))


def _assemble(mesh, marks, choices, budget):
    n = len(mesh.points)
    edges = sorted(marks)
    midpoints = {e: n + k for k, e in enumerate(edges)}
    if edges:
        points = np.vstack((mesh.points, mesh.points[np.array(edges)].mean(axis=1)))
    else:
        points = mesh.points.copy()
    count = sum(len(c.facets) for c in choices)
    if count > budget.limits.max_facets:
        raise ResourceLimit("facet_limit")
    facets = np.empty((count, mesh.dimension + 1), dtype=np.int64)
    parents = np.empty(count, dtype=np.int64)
    at = 0
    for p, (facet, candidate) in enumerate(zip(mesh.facets, choices)):
        if p % 256 == 0:
            budget.check()
        for f in candidate.facets:
            facets[at] = [int(facet[i]) if i == j else midpoints[pair(int(facet[i]), int(facet[j]))]
                          for i, j in f]
            parents[at] = p
            at += 1
    # IDs remain stable; the inherited order is a separate permutation.
    ranks = {v: k for k, v in enumerate(mesh.vertex_order)}
    keys = [(ranks[v], ranks[v]) for v in range(n)]
    keys.extend(pair(ranks[i], ranks[j]) for i, j in edges)
    inherited = tuple(sorted(range(len(points)), key=lambda v: keys[v]))
    return Mesh(points, facets, inherited), parents


def _signature(candidate, facet, face, conformity):
    inverse = {int(v): i for i, v in enumerate(facet)}
    local_face = tuple(inverse[v] for v in face)
    if conformity == "faces":
        return tuple(sorted(tuple(sorted(pair(int(facet[i]), int(facet[j])) for i, j in f))
                            for f in face_signature(candidate.facets, local_face)))
    order = canonical_cycle(int(facet[i]) for i in candidate.order if int(facet[i]) in face)
    contractions = tuple(sorted((pair(int(facet[i]), int(facet[j])), int(facet[v]))
                                for (i, j), v in candidate.contractions.items()
                                if int(facet[i]) in face and int(facet[j]) in face))
    return order, contractions


def shared_faces(mesh, conformity="faces", *, budget=None):
    """All shared proper faces, including lower-dimensional intersections.

    With equal subdivisions, edge restrictions already agree by the common
    marking. In data mode their contraction directions must also agree.
    """
    groups = defaultdict(list)
    minimum = 3 if conformity == "faces" else 2
    for p, facet in enumerate(mesh.facets):
        if budget is not None and p % 128 == 0:
            budget.check()
        for size in range(minimum, mesh.dimension + 1):
            for face in combinations(map(int, facet), size):
                groups[face].append(p)
    return {face: parents for face, parents in groups.items() if len(parents) > 1}


def check_conformity(mesh, choices, conformity="faces"):
    """Independently compare the selected restrictions on every shared face."""
    for face, parents in shared_faces(mesh, conformity).items():
        expected = _signature(choices[parents[0]], mesh.facets[parents[0]], face, conformity)
        if any(_signature(choices[p], mesh.facets[p], face, conformity) != expected for p in parents[1:]):
            return False
    return True


def _construct(mesh, marks, method, budget, edge_allowed=None):
    ranks = {v: k for k, v in enumerate(mesh.vertex_order)}
    choices = []
    for p, f in enumerate(mesh.facets):
        if p % 128 == 0:
            budget.check()
        order = _local_order(f, ranks)
        local_marks = _local_marks(f, marks)
        facets = cfk_facets(mesh.dimension, order) if method == "full" else grande_facets(mesh.dimension, local_marks, order)
        if edge_allowed is not None:
            point = lambda v: (mesh.points[f[v[0]]] + mesh.points[f[v[1]]]) / 2
            if any(not edge_allowed(point(a), point(b)) for child in facets for a, b in combinations(child, 2)):
                return None
        choices.append(LocalCandidate(order, {}, facets))
    return choices


def _seed(mesh, marks, budget, edge_allowed):
    """Try globally consistent earlier/later endpoint contractions."""
    ranks = {v: k for k, v in enumerate(mesh.vertex_order)}
    for reverse in (False, True):
        choices = []
        for p, f in enumerate(mesh.facets):
            if p % 128 == 0:
                budget.check()
            marked = _local_marks(f, marks)
            order = _local_order(f, ranks)
            rank = {v: i for i, v in enumerate(order)}
            c = {e: sorted(e, key=rank.get)[int(reverse)]
                 for e in combinations(range(len(f)), 2) if e not in marked}
            try:
                facets = reduced_facets(mesh.dimension, order, c, marked)
            except ValueError:
                break
            if edge_allowed is not None:
                point = lambda v: (mesh.points[f[v[0]]] + mesh.points[f[v[1]]]) / 2
                if any(not edge_allowed(point(a), point(b)) for child in facets for a, b in combinations(child, 2)):
                    break
            choices.append(LocalCandidate(order, c, facets))
        if len(choices) == len(mesh.facets):
            return choices
    return None


def _set_hints(model, variables, indices):
    model.ClearHints()
    if indices is not None:
        for variable, value in zip(variables, indices):
            model.AddHint(variable, value)


def _table_objective(model, variables, values, label, budget=None):
    """Center and divide integer tables without changing their maximizers."""
    centers = [min(row) for row in values]
    divisor = 0
    for row, center in zip(values, centers):
        for value in row:
            divisor = gcd(divisor, value - center)
    divisor = max(1, divisor)
    maximum = sum((max(row) - center) // divisor for row, center in zip(values, centers))
    if maximum >= 2**62:
        raise ResourceLimit("integer_objective_range")
    terms = []
    for p, (variable, row, center) in enumerate(zip(variables, values, centers)):
        if budget is not None and p % 128 == 0:
            budget.check()
        scaled = [(value - center) // divisor for value in row]
        term = model.NewIntVar(0, max(scaled), f"{label}_{p}")
        model.AddElement(variable, scaled, term)
        terms.append(term)
    model.Maximize(sum(terms))
    return {"objective_offset": sum(centers), "objective_divisor": divisor}


def _solve(model, variables, budget, indices):
    _set_hints(model, variables, indices)
    solver = cp_model.CpSolver()
    budget.configure(solver)
    status = budget.solve(solver, model)
    if status == cp_model.MODEL_INVALID:
        raise RuntimeError(model.Validate())
    selected = ([int(solver.Value(v)) for v in variables]
                if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None)
    return solver, status, selected


def _mean_stage(model, variables, rows, budget, indices, stages, stage_name):
    """Optimize the exact ratio of rounded child qualities to child count."""
    stage = {"name": stage_name, "objective": "mean", "status": "NOT_STARTED",
             "pool_proven": False, "proven": False, "iterations": []}
    stages.append(stage)
    started = perf_counter()
    def totals(chosen):
        return (sum(row[k].quality_sum for row, k in zip(rows, chosen)),
                sum(row[k].count for row, k in zip(rows, chosen)))
    def ratio(chosen):
        return Fraction(*totals(chosen))
    try:
        fixed_count = all(len({f.count for f in row}) == 1 for row in rows)
        if fixed_count or indices is None:
            normalizer = _table_objective(model, variables,
                                          [[f.quality_sum for f in row] for row in rows],
                                          "initial_quality_sum", budget)
            solver, status, found = _solve(model, variables, budget, indices)
            stage["iterations"].append({"kind": "fixed_denominator" if fixed_count else "initial_incumbent",
                                        "status": solver.StatusName(status), **normalizer})
            if found is not None and (indices is None or ratio(found) > ratio(indices)):
                indices = found
            stage["status"] = solver.StatusName(status)
            if fixed_count:
                stage["pool_proven"] = status == cp_model.OPTIMAL
                return indices, stage["pool_proven"], stage
            if indices is None:
                return None, False, stage
        for iteration in range(MAX_RATIO_ITERATIONS):
            budget.check()
            current = ratio(indices)
            a, b = current.numerator, current.denominator
            coefficients = [[b*f.quality_sum - a*f.count for f in row] for row in rows]
            normalizer = _table_objective(model, variables, coefficients, f"ratio_{iteration}", budget)
            solver, status, found = _solve(model, variables, budget, indices)
            entry = {"iteration": iteration, "numerator": a, "denominator": b,
                     "status": solver.StatusName(status), **normalizer,
                     "residual": None, "returned_numerator": None, "returned_denominator": None}
            if found is not None:
                new_a, new_b = totals(found)
                entry.update(residual=b*new_a-a*new_b,
                             returned_numerator=new_a, returned_denominator=new_b)
                if ratio(found) > current:
                    indices = found
            stage["iterations"].append(entry)
            stage["status"] = solver.StatusName(status)
            if status == cp_model.OPTIMAL and entry["residual"] == 0:
                stage["pool_proven"] = True
                return indices, True, stage
            if status == cp_model.OPTIMAL and entry["residual"] < 0:
                raise ArithmeticError("optimal ratio residual below feasible incumbent")
            if found is None or entry["residual"] <= 0:
                return indices, False, stage
        stage["status"] = "ITERATION_LIMIT"
        return indices, False, stage
    except ResourceLimit as exc:
        stage["status"] = str(exc).upper()
        return indices, False, stage
    finally:
        stage["elapsed"] = perf_counter() - started
        if indices is not None:
            a, b = totals(indices)
            stage["value"] = {"numerator": a, "denominator": b}


def _search(mesh, marks, budget, order_mode, conformity, edge_allowed):
    """Exhaust local subdivisions, then prove the two objectives in sequence."""
    metadata = {"primary_proven": False, "secondary_proven": False, "stages": [],
                "count_invariant": None, "count_range": None, "objective_metrics": {}}
    pools, rows = [], []
    complete, incumbent, indices = False, None, None
    seed = _seed(mesh, marks, budget, edge_allowed)
    if seed is not None and sum(len(c.facets) for c in seed) <= budget.limits.max_facets:
        incumbent = seed

    def finish(status, reason):
        if indices is not None:
            selected = [row[k] for row, k in zip(rows, indices)]
            primary, mean = _feature_key(selected)
            metadata["objective_metrics"] = {
                "quantized_minimum": primary * PRIMARY_QUANTUM,
                "model_quality_sum": sum(f.quality_sum for f in selected),
                "model_mean": {"numerator": mean.numerator, "denominator": mean.denominator},
            }
        optimal = metadata["primary_proven"] and metadata["secondary_proven"]
        return incumbent, complete, optimal, status, reason, metadata

    try:
        complete = True
        partial_cache = {}
        ranks = {v: k for k, v in enumerate(mesh.vertex_order)}
        for p, facet in enumerate(mesh.facets):
            budget.check()
            marked = _local_marks(facet, marks)
            order = _local_order(facet, ranks)
            domain = (order,) if order_mode == "fixed" else None
            key = (mesh.dimension, marked, domain, conformity)
            local = (_CACHE.get(key) or partial_cache.get(key)) if edge_allowed is None else None
            if local is None:
                predicate = None
                if edge_allowed is not None:
                    points = mesh.points[facet]
                    predicate = lambda a, b: edge_allowed((points[a[0]] + points[a[1]]) / 2,
                                                          (points[b[0]] + points[b[1]]) / 2)
                local = solve_local(mesh.dimension, marked, orders=domain,
                                    edge_allowed=predicate,
                                    max_seconds=max(1e-6, budget.remaining * .7),
                                    max_candidates=budget.limits.max_candidates,
                                    max_orders=budget.limits.max_orders,
                                    deduplicate=conformity == "faces",
                                    memory_mb=budget.limits.memory_mb)
                if local.complete and edge_allowed is None:
                    _CACHE[key] = local
                    if len(_CACHE) > 128:
                        _CACHE.popitem(last=False)
                elif edge_allowed is None:
                    partial_cache[key] = local
            complete &= local.complete
            candidates = list(local.candidates)
            if seed is not None and not any(_same_candidate(c, seed[p], conformity) for c in candidates):
                candidates.append(seed[p])
            if not candidates:
                incumbent = None
                return finish("infeasible" if local.complete else "unknown", local.reason)
            pools.append(candidates)
            rows.append([_features(mesh.points[facet], c) for c in candidates])
        budget.check()
        lower = sum(min(f.count for f in row) for row in rows)
        upper = sum(max(f.count for f in row) for row in rows)
        metadata.update(count_range=[lower, upper], count_invariant=lower == upper)
        if lower > budget.limits.max_facets:
            return finish("unknown", "facet_limit")
        cap_can_bind = upper > budget.limits.max_facets
        model = cp_model.CpModel()
        variables, counts = [], []
        for p, row in enumerate(rows):
            if p % 128 == 0:
                budget.check()
            variable = model.NewIntVar(0, len(row) - 1, f"choice_{p}")
            variables.append(variable)
            if cap_can_bind:
                count = model.NewIntVar(min(f.count for f in row), max(f.count for f in row), f"count_{p}")
                model.AddElement(variable, [f.count for f in row], count)
                counts.append(count)
        if cap_can_bind:
            model.Add(sum(counts) <= budget.limits.max_facets)
        for face, parents in shared_faces(mesh, conformity, budget=budget).items():
            budget.check()
            signature_ids, tables = {}, []
            for p in parents:
                table = []
                for k, candidate in enumerate(pools[p]):
                    signature = _signature(candidate, mesh.facets[p], face, conformity)
                    sid = signature_ids.setdefault(signature, len(signature_ids))
                    table.append((k, sid))
                tables.append(table)
            if len(signature_ids) > 1:
                shared = model.NewIntVar(0, len(signature_ids) - 1, f"face_{face}")
                for p, table in zip(parents, tables):
                    model.AddAllowedAssignments([variables[p], shared], table)
        if incumbent is not None:
            indices = [next(k for k, c in enumerate(pool) if _same_candidate(c, s, conformity))
                       for pool, s in zip(pools, incumbent)]

        def accept(found):
            nonlocal indices, incumbent
            if found is not None and (indices is None or
                    _feature_key([row[k] for row, k in zip(rows, found)]) >
                    _feature_key([row[k] for row, k in zip(rows, indices)])):
                indices = found
                incumbent = [pool[k] for pool, k in zip(pools, indices)]

        qualities = sorted({f.minimum for row in rows for f in row})
        rank = {q: i for i, q in enumerate(qualities)}
        selected_quality = []
        for p, row in enumerate(rows):
            if p % 128 == 0:
                budget.check()
            score = model.NewIntVar(0, len(qualities) - 1, f"quality_{p}")
            model.AddElement(variables[p], [rank[f.minimum] for f in row], score)
            selected_quality.append(score)
        minimum = model.NewIntVar(0, len(qualities) - 1, "minimum_quality_rank")
        model.AddMinEquality(minimum, selected_quality)
        model.Maximize(minimum)
        stage = {"name": "maximin", "objective": "maximin", "status": "NOT_STARTED",
                 "pool_proven": False, "proven": False}
        metadata["stages"].append(stage)
        started = perf_counter()
        try:
            solver, status, found = _solve(model, variables, budget, indices)
            accept(found)
            stage.update(status=solver.StatusName(status), pool_proven=status == cp_model.OPTIMAL,
                         proven=status == cp_model.OPTIMAL and complete)
            if found is not None:
                stage.update(rank=int(solver.Value(minimum)),
                             value=qualities[int(solver.Value(minimum))] * PRIMARY_QUANTUM,
                             solver_objective=float(solver.ObjectiveValue()),
                             solver_best_bound=float(solver.BestObjectiveBound()))
        except ResourceLimit as exc:
            stage["status"] = str(exc).upper()
            raise
        finally:
            stage["elapsed"] = perf_counter() - started
        metadata["primary_proven"] = stage["proven"]
        # Optimizing the secondary before a global primary proof could spend
        # the budget on an inferior minimum or turn a partial pool into a claim.
        if metadata["primary_proven"]:
            model.Add(minimum == solver.Value(minimum))
            found, proven, stage = _mean_stage(model, variables, rows, budget, indices,
                                               metadata["stages"], "mean")
            accept(found)
            stage["proven"] = proven and complete
            metadata["secondary_proven"] = stage["proven"]
        if incumbent is None:
            infeasible = status == cp_model.INFEASIBLE and complete and not cap_can_bind
            return finish("infeasible" if infeasible else "unknown",
                          "incompatible_candidates" if infeasible else "facet_limit_or_selection_limit")
        optimal = metadata["primary_proven"] and metadata["secondary_proven"]
        return finish("optimal" if optimal else "feasible", "exhausted" if optimal else "search_limit")
    except ResourceLimit as exc:
        complete &= len(pools) == len(mesh.facets)
        return finish("feasible" if incumbent else "unknown", str(exc))


def refine(mesh, marked, *, method="reduced", order_mode="free", conformity="faces",
           fallback=False, limits=None, edge_allowed=None):
    """Refine a pure mesh, maximizing minimum then mean child RMS fatness.

    Minimum fatness is rounded to a fixed 1e-12 grid to avoid giving geometry
    roundoff priority over the mean. After the minimum is proved optimal over
    exhaustive candidates, optimize the arithmetic mean over all output cells.
    Each child score is rounded to 1e-6 for this second objective; its variable
    denominator is included. Raw minimum and mean remain in the result metrics.
    Proofs refer to these rounded objectives, up to floating-point geometry.

    ``method`` is reduced, grande, or full. The full baseline intentionally
    marks every edge and reports these additions. Reduced fallback is invoked
    only on proved infeasibility, never merely on a time limit. ``optimized``
    fallback minimizes added marks before quality, enumerating enlargements
    within the same total budget. ``edge_allowed`` takes two coordinate vectors
    and, when supplied, requires every output edge to satisfy the predicate.
    """
    if method not in ("reduced", "grande", "full") or order_mode not in ("free", "fixed"):
        raise ValueError("invalid method or order_mode")
    if conformity not in ("faces", "data") or fallback not in (False, "full", "optimized"):
        raise ValueError("invalid conformity or fallback")
    if not len(mesh.facets):
        raise ValueError("cannot refine an empty mesh")
    limits = Limits() if limits is None else limits
    budget = Budget(limits)
    requested = normalize_edges(mesh, marked)
    marks = {tuple(map(int, e)) for e in mesh.edges} if method == "full" else requested

    def run(current, construction=method):
        metadata = {}
        if construction == "reduced":
            # Reserve part of each remaining budget for assembling an incumbent.
            original_limits = budget.limits
            budget.limits = replace(original_limits, seconds=original_limits.seconds - .15 * budget.remaining)
            try:
                chosen, complete, optimum, status, reason, metadata = _search(
                    mesh, current, budget, order_mode, conformity, edge_allowed)
            finally:
                budget.limits = original_limits
        else:
            if construction == "full" and len(mesh.facets) * 2**mesh.dimension > limits.max_facets:
                return RefinementResult(None, "unknown", "facet_limit", tuple(sorted(requested)))
            chosen = _construct(mesh, current, construction, budget, edge_allowed)
            complete, optimum = True, True
            status, reason = ("optimal", "prescribed_construction") if chosen is not None else ("infeasible", "edge_predicate")
        if chosen is None:
            return RefinementResult(None, status, reason, tuple(sorted(requested)),
                                    candidates_complete=complete, selection_optimal=optimum, **metadata)
        output, parents = _assemble(mesh, current, chosen, budget)
        quality = rms_fatness(output.points[output.facets])
        metrics = metadata.setdefault("objective_metrics", {})
        quality_sum = sum(round(QUALITY_SCALE * float(q)) for q in quality)
        metrics.update(minimum=float(quality.min()), mean=float(quality.mean()), count=len(quality),
                       rounded_quality_sum=quality_sum,
                       rounded_mean={"numerator": quality_sum, "denominator": len(quality)})
        return RefinementResult(output, status, reason, tuple(sorted(requested)),
                                tuple(sorted(current - requested)), parents, chosen, metrics["minimum"],
                                complete, optimum, **metadata)

    result = None
    try:
        result = run(marks)
        if method == "reduced" and result.status == "infeasible" and fallback:
            all_marks = {tuple(map(int, e)) for e in mesh.edges}
            best = run(all_marks, "full")
            best.fallback_used = fallback
            best.reason = "requested_marking_infeasible; full_fallback"
            if fallback == "optimized":
                best.status, best.candidates_complete, best.selection_optimal = ("feasible" if best.mesh is not None else "unknown"), False, False
                best.primary_proven = best.secondary_proven = False
                missing = sorted(all_marks - requested)
                smaller_complete = True
                def quality_key(candidate):
                    # Use symbolic candidate scores, matching the optimization
                    # path even when assembled vertex ordering changes roundoff.
                    return _feature_key([_features(mesh.points[f], c)
                                         for f, c in zip(mesh.facets, candidate.choices)])
                for count in range(1, len(missing) + 1):
                    level_complete, level_best = True, None
                    for added in combinations(missing, count):
                        budget.check()
                        candidate = run(requested | set(added), "reduced")
                        level_complete &= candidate.candidates_complete and candidate.status in ("optimal", "infeasible")
                        if candidate.mesh is not None and (level_best is None or quality_key(candidate) > quality_key(level_best)):
                            level_best = candidate
                            if best.mesh is None or len(candidate.added_marks) < len(best.added_marks) or (len(candidate.added_marks) == len(best.added_marks) and quality_key(candidate) > quality_key(best)):
                                best = candidate
                    if level_best is not None:
                        best = level_best
                        proved = smaller_complete and level_complete
                        best.status = "optimal" if proved else "feasible"
                        best.candidates_complete = best.selection_optimal = proved
                        best.primary_proven = best.secondary_proven = proved
                        break
                    smaller_complete &= level_complete
                else:
                    if best.mesh is None:
                        best.status = "infeasible" if smaller_complete else "unknown"
                        best.candidates_complete = smaller_complete
                best.fallback_used = fallback
                best.reason = "requested_marking_infeasible; optimized_fallback"
            result = best
    except ResourceLimit as exc:
        if "best" in locals() and best.mesh is not None:
            result = best
            result.status, result.reason = "feasible", str(exc)
            result.fallback_used = fallback
            result.primary_proven = result.secondary_proven = result.selection_optimal = False
        elif result is None or result.mesh is None:
            result = RefinementResult(None, "unknown", str(exc), tuple(sorted(requested)))
    if result.mesh is not None and requested:
        touched = np.array([any(tuple(map(int, e)) in requested for e in combinations(f, 2)) for f in mesh.facets])
        children = result.mesh.facets[touched[result.parent_ids]]
        result.quality_requested_region = quality_summary(result.mesh.points, children)
    result.elapsed = perf_counter() - budget.start
    result.peak_memory_mb = max(budget.peak_mb, memory_mb())
    if result.mesh is not None and result.fallback_used and result.added_marks:
        warnings.warn(f"Reduced CFK fallback={result.fallback_used!r} added {len(result.added_marks)} marked edges; "
                      "see result.added_marks for their endpoints.", UserWarning, stacklevel=2)
    return result
