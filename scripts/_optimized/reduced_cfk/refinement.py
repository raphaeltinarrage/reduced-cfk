"""Conforming refinement, maximizing minimum then mean RMS fatness with OR-Tools."""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations
from math import gcd
from time import perf_counter, process_time
import warnings
import json
import os
import sys

import numpy as np
from ortools.sat.python import cp_model

from .combinatorics import (canonical_cycle, cfk_facets,
                            face_signature, pair, reduced_facets)
from .grande import grande_facets
from .local import LocalCandidate, solve_local
from .mesh import Mesh, normalize_edges
from .quality import rms_fatness, _facet_fatness, _quality_summary_values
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


class _FaceRestrictionCache:
    """Per-search LRU, bounded by entries and stored endpoint-pair symbols."""

    def __init__(self, max_entries=4096, max_symbols=65536):
        self.max_entries = max_entries
        self.max_symbols = max_symbols
        self.entries = OrderedDict()
        self.symbols = 0

    def get(self, facets, local_face):
        key = (id(facets), local_face)
        entry = self.entries.get(key)
        if entry is not None:
            # Holding facets in the value prevents object-ID reuse.
            assert entry[2] is facets
            self.entries.move_to_end(key)
            return entry[0]
        positions = {v: k for k, v in enumerate(local_face)}
        signature = tuple(sorted(tuple(sorted(pair(positions[i], positions[j]) for i, j in f))
                                 for f in face_signature(facets, local_face)))
        weight = sum(map(len, signature))
        if self.max_entries > 0 and weight <= self.max_symbols:
            while self.entries and (len(self.entries) >= self.max_entries or
                                    self.symbols + weight > self.max_symbols):
                _, (_, old_weight, _) = self.entries.popitem(last=False)
                self.symbols -= old_weight
            self.entries[key] = (signature, weight, facets)
            self.symbols += weight
        return signature


def _shared_faces(mesh, conformity, *, budget=None, marked=None):
    """Optionally omit automatically equal faces for optimization only."""
    groups = defaultdict(list)
    minimum = 3 if conformity == "faces" else 2
    for p, facet in enumerate(mesh.facets):
        if budget is not None and p % 128 == 0:
            budget.check()
        parent_marks = None
        if marked is not None and conformity == "faces":
            parent_marks = tuple((int(facet[i]), int(facet[j]))
                                 for i, j in _local_marks(facet, marked))
            if not parent_marks:
                continue
        for size in range(minimum, mesh.dimension + 1):
            for face in combinations(map(int, facet), size):
                if parent_marks is not None and not any(a in face and b in face
                                                        for a, b in parent_marks):
                    continue
                groups[face].append(p)
    return {face: parents for face, parents in groups.items() if len(parents) > 1}


def shared_faces(mesh, conformity="faces", *, budget=None):
    """All shared proper faces, including lower-dimensional intersections.

    With equal subdivisions, edge restrictions already agree by the common
    marking. In data mode their contraction directions must also agree.
    """
    return _shared_faces(mesh, conformity, budget=budget)


def _component_root(forest, parent):
    """Find with compression; absent keys represent singleton roots."""
    path = []
    while parent in forest:
        path.append(parent)
        parent = forest[parent]
    for item in path:
        forest[item] = parent
    return parent


def _essential_face_constraints(groups, *, budget=None):
    """Equate representatives not already linked on a containing face.

    Propagate each retained representative equality to every shared subface.
    No manifold or connected-link assumption is made. Use in faces mode only.
    """
    if budget is not None:
        budget.check()
    ordered = sorted(groups, key=lambda face: (-len(face), face))
    pending = {}
    operations = 0
    for face in ordered:
        if budget is not None:
            budget.check()
        forest = pending.pop(face, {})
        representatives = {}
        for p in groups[face]:
            root = _component_root(forest, p)
            representatives.setdefault(root, p)
            operations += 1
            if budget is not None and operations % 128 == 0:
                budget.check()
        representatives = sorted(representatives.values())
        if len(representatives) <= 1:
            continue
        # A star suffices; never materialize all pairs of incident parents.
        for size in range(3, len(face)):
            for subface in combinations(face, size):
                operations += 1
                if budget is not None and operations % 128 == 0:
                    budget.check()
                if subface not in groups:
                    continue
                lower_forest = pending.setdefault(subface, {})
                for p in representatives[1:]:
                    a = _component_root(lower_forest, representatives[0])
                    b = _component_root(lower_forest, p)
                    if a != b:
                        lower_forest[max(a, b)] = min(a, b)
                    operations += 1
                    if budget is not None and operations % 128 == 0:
                        budget.check()
        yield face, representatives


def check_conformity(mesh, choices, conformity="faces"):
    """Independently compare the selected restrictions on every shared face."""
    for face, parents in shared_faces(mesh, conformity).items():
        expected = _signature(choices[parents[0]], mesh.facets[parents[0]], face, conformity)
        if any(_signature(choices[p], mesh.facets[p], face, conformity) != expected for p in parents[1:]):
            return False
    return True


def _construct(mesh, marks, method, budget, edge_allowed=None):
    # Only immutable symbolic facet tuples are shared; choices remain distinct.
    templates = OrderedDict()
    ranks = {v: k for k, v in enumerate(mesh.vertex_order)}
    choices = []
    for p, f in enumerate(mesh.facets):
        if p % 128 == 0:
            budget.check()
        order = _local_order(f, ranks)
        local_marks = _local_marks(f, marks)
        key = (order, local_marks)
        facets = templates.get(key)
        if facets is None:
            facets = cfk_facets(mesh.dimension, order) if method == "full" else grande_facets(mesh.dimension, local_marks, order)
            if len(templates) >= 1024:
                templates.popitem(last=False)
            templates[key] = facets
        else:
            templates.move_to_end(key)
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
        # Direction and dimension are fixed for this bounded per-call cache.
        templates = OrderedDict()
        choices = []
        for p, f in enumerate(mesh.facets):
            if p % 128 == 0:
                budget.check()
            marked = _local_marks(f, marks)
            order = _local_order(f, ranks)
            rank = {v: i for i, v in enumerate(order)}
            c = {e: sorted(e, key=rank.get)[int(reverse)]
                 for e in combinations(range(len(f)), 2) if e not in marked}
            key = (order, marked)
            facets = templates.get(key)
            if facets is None:
                try:
                    facets = reduced_facets(mesh.dimension, order, c, marked)
                except ValueError:
                    break
                if len(templates) >= 1024:
                    templates.popitem(last=False)
                templates[key] = facets
            else:
                templates.move_to_end(key)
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
    unique = {}
    divisor = 0
    for p, row in enumerate(values):
        if budget is not None and p % 128 == 0:
            budget.check()
        if id(row) in unique:
            continue
        center, upper = min(row), max(row)
        unique[id(row)] = (row, center, upper)
        for i, value in enumerate(row):
            if budget is not None and i % 128 == 0:
                budget.check()
            divisor = gcd(divisor, int(value) - int(center))
    divisor = max(1, divisor)
    maximum = sum((int(unique[id(row)][2]) - int(unique[id(row)][1])) // divisor for row in values)
    if maximum >= 2**62:
        raise ResourceLimit("integer_objective_range")
    scaled_rows = {}
    for key, (row, center, upper) in unique.items():
        if budget is not None:
            budget.check()
        scaled_rows[key] = tuple((int(value) - int(center)) // divisor for value in row)
    terms = []
    for p, (variable, row) in enumerate(zip(variables, values)):
        if budget is not None and p % 128 == 0:
            budget.check()
        _, center, upper = unique[id(row)]
        scaled = scaled_rows[id(row)]
        term = model.NewIntVar(0, (int(upper) - int(center)) // divisor, f"{label}_{p}")
        model.AddElement(variable, scaled, term)
        terms.append(term)
    model.Maximize(sum(terms))
    return {"objective_offset": sum(int(unique[id(row)][1]) for row in values), "objective_divisor": divisor}


def _shared_feature_values(rows, value, budget):
    """Share immutable Python-integer coefficient tuples by feature-row identity."""
    known, output = {}, []
    for p, row in enumerate(rows):
        if p % 128 == 0:
            budget.check()
        key = id(row)
        if key not in known:
            coefficients = []
            for i, feature in enumerate(row):
                if i % 128 == 0:
                    budget.check()
                coefficients.append(int(value(feature)))
            known[key] = tuple(coefficients)
        output.append(known[key])
    return output


def _solve(model, variables, budget, indices):
    _set_hints(model, variables, indices)
    solver = cp_model.CpSolver()
    budget.configure(solver)
    portfolio = os.environ.get("REDUCED_CFK_MEAN_SOLVERS", "default") if model.HasObjective() else "default"
    if portfolio == "core-max-lp":
        if budget.limits.workers < 3:
            raise ValueError("The research core/max_lp portfolio requires at least three workers")
        solver.parameters.subsolvers.extend(["core", "max_lp"])
        solver.parameters.num_full_subsolvers = 2
    elif portfolio != "default":
        raise ValueError("Unknown research mean solver portfolio")
    # Global selection only: local enumeration keeps its existing quiet policy.
    solver.parameters.log_search_progress = True
    _trace("solver_begin", budget, portfolio=portfolio)
    status = budget.solve(solver, model)
    diagnostics = {}
    try:
        diagnostics.update(objective_value=solver.ObjectiveValue(), best_objective_bound=solver.BestObjectiveBound(),
                           num_conflicts=solver.NumConflicts(), num_branches=solver.NumBranches())
    except RuntimeError:
        # A mocked or interrupted solve can have no response object.
        pass
    _trace("solver_end", budget, solver_status=solver.StatusName(status),
           **diagnostics,
           resource_limit="memory_limit" if budget.peak_mb > budget.limits.memory_mb else None)
    if status == cp_model.MODEL_INVALID:
        raise RuntimeError(model.Validate())
    selected = ([int(solver.Value(v)) for v in variables]
                if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None)
    return solver, status, selected


def _mean_stage_baseline(model, variables, rows, budget, indices, stages, stage_name):
    """Optimize the exact ratio of rounded child qualities to child count."""
    stage = {"name": stage_name, "objective": "mean", "status": "NOT_STARTED",
             "pool_proven": False, "proven": False, "iterations": []}
    unique_rows = {id(row): row for row in rows}
    count_ranges = {key: (min(f.count for f in row), max(f.count for f in row))
                    for key, row in unique_rows.items()}
    domain_lower = sum(count_ranges[id(row)][0] for row in rows)
    domain_upper = sum(count_ranges[id(row)][1] for row in rows)
    stage.update(domain_count_range=[domain_lower, domain_upper],
                 domain_count_invariant=domain_lower == domain_upper)
    stages.append(stage)
    started = perf_counter()
    def totals(chosen):
        return (sum(row[k].quality_sum for row, k in zip(rows, chosen)),
                sum(row[k].count for row, k in zip(rows, chosen)))
    def ratio(chosen):
        return Fraction(*totals(chosen))
    try:
        fixed_count = domain_lower == domain_upper
        if fixed_count or indices is None:
            _trace("mean_objective_begin", budget, kind="fixed_denominator" if fixed_count else "initial_incumbent")
            coefficients = _shared_feature_values(rows, lambda f: f.quality_sum, budget)
            normalizer = _table_objective(model, variables, coefficients, "initial_quality_sum", budget)
            del coefficients
            _trace("mean_objective_done", budget, kind="fixed_denominator" if fixed_count else "initial_incumbent")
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
            _trace("mean_objective_begin", budget, kind="ratio", iteration=iteration)
            coefficients = _shared_feature_values(
                rows, lambda f: b * int(f.quality_sum) - a * int(f.count), budget)
            normalizer = _table_objective(model, variables, coefficients, f"ratio_{iteration}", budget)
            del coefficients
            _trace("mean_objective_done", budget, kind="ratio", iteration=iteration)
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
        _trace("mean_stage_done", budget, status=stage["status"], pool_proven=stage["pool_proven"])


def _mean_stage(model, variables, rows, budget, indices, stages, stage_name):
    from solver.mean_stage import run
    return run(model, variables, rows, budget, indices, stages, stage_name,
               sys.modules[__name__])


def _trace(event, budget=None, **fields):
    """Optional append-only research diagnostics; no background timer or signals."""
    path = os.environ.get("REDUCED_CFK_TRACE_JSONL")
    if not path:
        return
    record = {"event": event, "pid": os.getpid(), "monotonic": perf_counter(),
              "rss_mb": memory_mb(), "process_cpu_seconds": process_time(), **fields}
    if budget is not None:
        record.update(elapsed=perf_counter() - budget.start, remaining=budget.remaining)
    try:
        with open(path, "a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError:
        # Diagnostic I/O must not change the selected mathematical problem.
        pass


def _threshold_model_baseline(mesh, marks, pools, rows, threshold, budget, conformity):
    """Build a fresh feasibility model on exactly the original IDs with q>=t."""
    _trace("threshold_preparation_begin", budget, threshold=threshold)
    active, compact = [], []
    for p, row in enumerate(rows):
        if p % 128 == 0:
            budget.check()
        ids = tuple(k for k, f in enumerate(row) if f.minimum >= threshold)
        if not ids:
            raise ValueError("threshold exceeds a parent-local maximum")
        active.append(ids)
        compact.append([row[k] for k in ids])
    model = cp_model.CpModel()
    variables, counts = [], []
    cap_can_bind = sum(max(f.count for f in row) for row in compact) > budget.limits.max_facets
    for p, row in enumerate(compact):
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
    restrictions = _FaceRestrictionCache() if conformity == "faces" else None
    groups = _shared_faces(mesh, conformity, budget=budget, marked=marks)
    constraints = (_essential_face_constraints(groups, budget=budget)
                   if conformity == "faces" else groups.items())
    signature_work = 0
    face_count = 0
    for face, parents in constraints:
        budget.check()
        signature_ids, tables = {}, []
        for p in parents:
            table = []
            if restrictions is not None:
                inverse = {int(v): i for i, v in enumerate(mesh.facets[p])}
                local_face = tuple(inverse[v] for v in face)
            for compact_id, original_id in enumerate(active[p]):
                signature_work += 1
                if signature_work % 128 == 0:
                    budget.check()
                candidate = pools[p][original_id]
                signature = (restrictions.get(candidate.facets, local_face)
                             if restrictions is not None else
                             _signature(candidate, mesh.facets[p], face, conformity))
                sid = signature_ids.setdefault(signature, len(signature_ids))
                table.append((compact_id, sid))
            tables.append(table)
        if len(signature_ids) > 1:
            shared = model.NewIntVar(0, len(signature_ids) - 1, f"face_{face}")
            for p, table in zip(parents, tables):
                model.AddAllowedAssignments([variables[p], shared], table)
            face_count += 1
    # All planner/cache objects die on return, before CP-SAT receives the model.
    _trace("threshold_preparation_done", budget, threshold=threshold,
           active_entries=sum(map(len, active)), signature_evaluations=signature_work,
           constrained_faces=face_count)
    budget.check()
    return model, variables, compact, active


def _threshold_model(mesh, marks, pools, rows, threshold, budget, conformity):
    mode = os.environ.get("REDUCED_CFK_MODEL", "element")
    if mode not in ("baseline", "cached", "reduced", "element"):
        raise ValueError(f"unknown research threshold-model mode: {mode}")
    if mode == "baseline":
        return _threshold_model_baseline(mesh, marks, pools, rows, threshold, budget, conformity)
    from models.threshold import build
    return build(mesh, marks, pools, rows, threshold, budget, conformity,
                 sys.modules[__name__])


def _compact_indices(active, original):
    """A hint is used only when every original incumbent ID survives."""
    if hasattr(active, "compact_indices"):
        return active.compact_indices(original)
    if original is None:
        return None
    try:
        return [ids.index(k) for ids, k in zip(active, original)]
    except ValueError:
        return None


def _threshold_trial(mesh, marks, pools, rows, threshold, budget, conformity, indices, entry):
    """Own and release one trial model; return only status and original IDs."""
    started = perf_counter()
    try:
        encoding = os.environ.get("REDUCED_CFK_PRIMARY_ENCODING", "table")
        if encoding not in ("table", "one-hot"):
            raise ValueError(f"unknown research primary encoding: {encoding}")
        if encoding == "one-hot" and conformity == "faces":
            from solver.primary_stage import run
            return run(mesh, marks, pools, rows, threshold, budget, indices, entry,
                       sys.modules[__name__], started)
        model, variables, compact, active = _threshold_model(
            mesh, marks, pools, rows, threshold, budget, conformity)
        entry["active_entries"] = sum(map(len, active))
        entry["preparation_elapsed"] = perf_counter() - started
        _trace("threshold_solver_begin", budget, threshold=threshold,
               active_entries=entry["active_entries"])
        solver, status, found = _solve(model, variables, budget, _compact_indices(active, indices))
        entry["solver_status"] = solver.StatusName(status)
        if budget.peak_mb > budget.limits.memory_mb:
            entry["resource_limit"] = "memory_limit"
        _trace("threshold_solver_end", budget, threshold=threshold,
               solver_status=entry["solver_status"], resource_limit=entry.get("resource_limit"))
        # UNKNOWN has no witness to retain. FEASIBLE/OPTIMAL must reach the
        # caller first, which accepts the witness before its next budget check.
        if status == cp_model.UNKNOWN and entry.get("resource_limit"):
            raise ResourceLimit(entry["resource_limit"])
        original = None if found is None else [ids[k] for ids, k in zip(active, found)]
        return status, original
    except ResourceLimit as exc:
        entry["resource_limit"] = str(exc)
        raise
    finally:
        entry["elapsed"] = perf_counter() - started


def _primary_stage(rows, indices, complete, budget, trial, stages):
    """Exact monotone search on the union of observed integer quality levels.

    A local upper bound is global only for complete pools. INFEASIBLE excludes
    thresholds; UNKNOWN supplies no exclusion and ends this primary search.
    """
    # Feature rows are immutable for this search. Repeated parent geometry can
    # share a row without changing its candidate positions or objective values.
    unique_rows = {id(row): row for row in rows}
    levels = sorted({f.minimum for row in unique_rows.values() for f in row})
    rank = {q: k for k, q in enumerate(levels)}
    maxima = {key: max(f.minimum for f in row) for key, row in unique_rows.items()}
    parent_maxima = [maxima[id(row)] for row in rows]
    upper = min(parent_maxima)
    hi = rank[upper]
    lo = -1 if indices is None else rank[min(row[k].minimum for row, k in zip(rows, indices))]
    stage = {"name": "maximin", "objective": "maximin", "status": "NOT_STARTED",
             "pool_proven": False, "proven": False, "proof_kind": None,
             "local_upper_bound": upper, "quality_level_count": len(levels),
             "quality_levels": levels, "quality_levels_domain": "full_observed_union",
             "parent_maxima": parent_maxima,
             "bottleneck_parent": parent_maxima.index(upper),
             "initial_lower_bound": None if lo < 0 else levels[lo],
             "initial_lower_rank": lo, "initial_upper_rank": hi,
             "witness_source": None if indices is None else "seed", "trials": []}
    stages.append(stage)
    started = perf_counter()
    first = True
    try:
        while lo < hi:
            budget.check()
            target_rank = hi if first else (lo + hi + 1) // 2
            first = False
            threshold = levels[target_rank]
            entry = {"threshold": threshold, "threshold_rank": target_rank,
                     "predecessor_threshold": levels[target_rank - 1] if target_rank else None,
                     "predecessor_rank": target_rank - 1, "solver_status": None,
                     "actual_minimum": None, "actual_rank": None}
            stage["trials"].append(entry)
            status, found = trial(threshold, indices, entry)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                if found is None:
                    raise ArithmeticError("feasible threshold trial without a witness")
                actual = min(row[k].minimum for row, k in zip(rows, found))
                if not threshold <= actual <= levels[hi]:
                    raise ArithmeticError("threshold witness violates quality bounds")
                entry.update(actual_minimum=actual, actual_rank=rank[actual])
                indices = found
                lo = rank[actual]
                stage["witness_source"] = f"threshold_trial:{len(stage['trials']) - 1}"
            elif status == cp_model.INFEASIBLE:
                hi = target_rank - 1
            elif status == cp_model.UNKNOWN:
                stage["status"] = "SEARCH_UNRESOLVED"
                break
            else:
                raise RuntimeError(f"unexpected threshold solver status {status}")
        stage["pool_infeasible"] = hi < 0
        stage["pool_proven"] = indices is not None and lo == hi
        stage["proven"] = stage["pool_proven"] and complete
        if stage["pool_proven"]:
            stage["proof_kind"] = ("local_upper_bound_attained" if levels[lo] == upper
                                   else "threshold_interval_closed")
            stage["status"] = ("BOUND_ATTAINED" if levels[lo] == upper else "THRESHOLDS_CLOSED")
        elif hi < 0:
            stage["status"] = "POOL_INFEASIBLE"
        return indices, stage
    except ResourceLimit as exc:
        stage["status"] = str(exc).upper()
        stage["resource_limit"] = str(exc)
        # Incumbents discovered before a later resource failure remain valid.
        return indices, stage
    finally:
        stage.update(elapsed=perf_counter() - started, lower_rank=lo, upper_rank=hi,
                     lower_bound=levels[lo] if lo >= 0 else None,
                     upper_bound=levels[hi] if hi >= 0 else None)
        if indices is not None:
            actual = min(row[k].minimum for row, k in zip(rows, indices))
            stage.update(integer_value=actual, value=actual * PRIMARY_QUANTUM)
        _trace("primary_stage_done", budget, status=stage["status"],
               proven=stage["proven"], proof_kind=stage["proof_kind"],
               lower_bound=stage["lower_bound"], upper_bound=stage["upper_bound"])


def _search_impl(mesh, marks, budget, order_mode, conformity, edge_allowed):
    """Exhaust local subdivisions, then prove the two objectives in sequence."""
    metadata = {"primary_proven": False, "secondary_proven": False, "stages": [],
                "count_invariant": None, "count_range": None, "objective_metrics": {}}
    pools, rows = [], []
    from pooling import PoolEvaluator
    from features.canonical_families import CanonicalCutPools
    evaluator = PoolEvaluator() if os.environ.get("REDUCED_CFK_SCORING", "cached") != "baseline" else None
    canonical = (CanonicalCutPools(solver=solve_local)
                 if os.environ.get("REDUCED_CFK_CANONICAL", "1") == "1" else None)
    local_solver = canonical.solve if canonical is not None else solve_local
    local_extras = {"budget_check": budget.check} if canonical is not None else {}
    complete, incumbent, indices = False, None, None
    _trace("search_begin", budget, parents=len(mesh.facets), conformity=conformity)
    seed = _seed(mesh, marks, budget, edge_allowed)
    _trace("seed_done", budget, available=seed is not None)
    if seed is not None and sum(len(c.facets) for c in seed) <= budget.limits.max_facets:
        incumbent = seed

    def finish(status, reason):
        if reason == "search_limit" and budget.peak_mb > budget.limits.memory_mb:
            reason = "memory_limit"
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
                _trace("local_enumeration_begin", budget, parent=p, marked=marked)
                local = local_solver(mesh.dimension, marked, orders=domain,
                                    edge_allowed=predicate,
                                    max_seconds=max(1e-6, budget.remaining * .7),
                                    max_candidates=budget.limits.max_candidates,
                                    max_orders=budget.limits.max_orders,
                                    deduplicate=conformity == "faces",
                                    memory_mb=budget.limits.memory_mb, **local_extras)
                _trace("local_enumeration_done", budget, parent=p, marked=marked,
                       candidates=len(local.candidates), complete=local.complete, reason=local.reason,
                       canonical_reuse=canonical.last_info if canonical is not None else {"kind": "disabled"})
                if local.complete and edge_allowed is None:
                    _CACHE[key] = local
                    if len(_CACHE) > 128:
                        _CACHE.popitem(last=False)
                elif edge_allowed is None:
                    partial_cache[key] = local
            complete &= local.complete
            if evaluator is None:
                candidates = list(local.candidates)
                if seed is not None and not any(_same_candidate(c, seed[p], conformity) for c in candidates):
                    candidates.append(seed[p])
            else:
                candidates = evaluator.candidates(local, seed[p] if seed is not None else None,
                                                  conformity, _same_candidate)
            if not candidates:
                incumbent = None
                return finish("infeasible" if local.complete else "unknown", local.reason)
            pools.append(candidates)
            rows.append([_features(mesh.points[facet], c) for c in candidates] if evaluator is None
                        else evaluator.score(mesh.points[facet], candidates, budget))
            if p % 256 == 0:
                _trace("feature_progress", budget, parents=p + 1)
        budget.check()
        _trace("features_done", budget, parents=len(rows), complete=complete,
               full_entries=sum(map(len, rows)), pooling=evaluator.statistics() if evaluator else None)
        count_ranges = {key: (min(f.count for f in row), max(f.count for f in row))
                        for key, row in {id(row): row for row in rows}.items()}
        lower = sum(count_ranges[id(row)][0] for row in rows)
        upper = sum(count_ranges[id(row)][1] for row in rows)
        metadata.update(count_range=[lower, upper], count_invariant=lower == upper)
        if lower > budget.limits.max_facets:
            return finish("unknown", "facet_limit")
        cap_can_bind = upper > budget.limits.max_facets
        if incumbent is not None:
            seed_positions = OrderedDict()
            seed_indices = []
            for p, (pool, s) in enumerate(zip(pools, incumbent)):
                if p % 128 == 0:
                    budget.check()
                # All referenced pools/facet tuples remain alive in pools and
                # incumbent. Faces mode compares facets only; data mode also
                # distinguishes contraction witnesses and uses the direct path.
                key = (id(pool), id(s.facets)) if conformity == "faces" else None
                position = seed_positions.get(key) if key is not None else None
                if position is None:
                    position = next(k for k, c in enumerate(pool) if _same_candidate(c, s, conformity))
                    if key is not None:
                        seed_positions[key] = position
                        if len(seed_positions) > 4096:
                            seed_positions.popitem(last=False)
                elif key is not None:
                    seed_positions.move_to_end(key)
                seed_indices.append(position)
            indices = seed_indices
            _trace("seed_indices_done", budget, cached_positions=len(seed_positions))

        def accept(found):
            nonlocal indices, incumbent
            if found is not None and (indices is None or
                    _feature_key([row[k] for row, k in zip(rows, found)]) >
                    _feature_key([row[k] for row, k in zip(rows, indices)])):
                indices = found
                incumbent = [pool[k] for pool, k in zip(pools, indices)]

        if (os.environ.get("REDUCED_CFK_PREMODEL_BOUND", "1") != "0"
                and os.environ.get("REDUCED_CFK_MEAN_BOUND", "1") != "0"):
            from solver.premodel_bound import try_witness, mean_certificate
            attempt = try_witness(mesh, marks, pools, rows, complete, budget,
                                  conformity, sys.modules[__name__], hint=indices)
            if attempt is not None:
                # Publish only after every bound, facet cap and conformity
                # check passed. A private/global interruption retains the old
                # complete incumbent and never exposes partial parent indices.
                indices = attempt["indices"]
                incumbent = [pool[k] for pool, k in zip(pools, indices)]
                def no_trial(*args):
                    raise ArithmeticError("attained local upper bound must need no threshold model")
                _, stage = _primary_stage(rows, indices, complete, budget,
                                          no_trial, metadata["stages"])
                assert stage["proven"] and stage["integer_value"] == attempt["threshold"]
                stage["initial_witness_origin"] = "premodel_independent_bounds"
                metadata["primary_proven"] = metadata["secondary_proven"] = True
                metadata["stages"].append(mean_certificate(attempt))
                _trace("mean_stage_done", budget, status="BOUND_ATTAINED", pool_proven=True,
                       proof_kind="independent_parent_sum_bound_attained")
                return finish("optimal", "exhausted")

        trial = lambda threshold, chosen, entry: _threshold_trial(
            mesh, marks, pools, rows, threshold, budget, conformity, chosen, entry)
        found, stage = _primary_stage(rows, indices, complete, budget, trial, metadata["stages"])
        accept(found)
        # Publish the primary proof before any secondary model preparation.
        metadata["primary_proven"] = stage["proven"]
        if stage.get("resource_limit"):
            return finish("feasible" if incumbent else "unknown", stage["resource_limit"])
        if metadata["primary_proven"]:
            threshold = stage["integer_value"]
            _trace("mean_preparation_begin", budget, threshold=threshold)
            model, variables, compact, active = _threshold_model(
                mesh, marks, pools, rows, threshold, budget, conformity)
            compact_indices = _compact_indices(active, indices)
            if compact_indices is None:
                raise ArithmeticError("proved primary witness missing from mean domain")
            _trace("mean_preparation_done", budget, threshold=threshold,
                   active_entries=sum(map(len, active)))
            chosen, proven, mean_stage = _mean_stage(
                model, variables, compact, budget, compact_indices, metadata["stages"], "mean")
            if chosen is not None:
                accept([ids[k] for ids, k in zip(active, chosen)])
            mean_stage["proven"] = proven and complete
            mean_stage["minimum_threshold"] = threshold
            metadata["secondary_proven"] = mean_stage["proven"]
        if incumbent is None:
            infeasible = stage.get("pool_infeasible", False) and complete and not cap_can_bind
            return finish("infeasible" if infeasible else "unknown",
                          "incompatible_candidates" if infeasible else "facet_limit_or_selection_limit")
        optimal = metadata["primary_proven"] and metadata["secondary_proven"]
        return finish("optimal" if optimal else "feasible", "exhausted" if optimal else "search_limit")
    except ResourceLimit as exc:
        complete &= len(pools) == len(mesh.facets)
        return finish("feasible" if incumbent else "unknown", str(exc))


def _search(mesh, marks, budget, order_mode, conformity, edge_allowed):
    try:
        return _search_impl(mesh, marks, budget, order_mode, conformity, edge_allowed)
    finally:
        # Candidate families and boundary arrays belong to this search only.
        from models.threshold import clear
        clear()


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
            # Keep time and resident-memory headroom for cancellation and
            # assembly of the best feasible incumbent. The external watchdog
            # still enforces the caller's original whole-refinement limit.
            original_limits = budget.limits
            search_memory_mb = min(original_limits.memory_mb,
                                   float(os.environ.get("REDUCED_CFK_RESEARCH_SEARCH_MB", "8192")))
            budget.limits = replace(original_limits,
                                    seconds=original_limits.seconds - .15 * budget.remaining,
                                    memory_mb=search_memory_mb)
            _trace("search_budget_begin", budget, search_memory_mb=search_memory_mb,
                   whole_memory_mb=original_limits.memory_mb)
            try:
                chosen, complete, optimum, status, reason, metadata = _search(
                    mesh, current, budget, order_mode, conformity, edge_allowed)
            finally:
                search_memory_exceeded = budget.peak_mb > search_memory_mb
                budget.limits = original_limits
                _trace("search_budget_end", budget, search_memory_mb=search_memory_mb,
                       whole_memory_mb=original_limits.memory_mb,
                       search_memory_exceeded=search_memory_exceeded,
                       peak_memory_mb=budget.peak_mb)
        else:
            if construction == "full" and len(mesh.facets) * 2**mesh.dimension > limits.max_facets:
                return RefinementResult(None, "unknown", "facet_limit", tuple(sorted(requested)))
            chosen = _construct(mesh, current, construction, budget, edge_allowed)
            complete, optimum = True, True
            status, reason = ("optimal", "prescribed_construction") if chosen is not None else ("infeasible", "edge_predicate")
        if chosen is None:
            return RefinementResult(None, status, reason, tuple(sorted(requested)),
                                    candidates_complete=complete, selection_optimal=optimum, **metadata)
        _trace("assembly_begin", budget, parents=len(mesh.facets))
        output, parents = _assemble(mesh, current, chosen, budget)
        _trace("assembly_done", budget, facets=len(output.facets), vertices=len(output.points))
        _trace("output_quality_begin", budget, facets=len(output.facets))
        quality = _facet_fatness(output.points, output.facets)
        metrics = metadata.setdefault("objective_metrics", {})
        quality_sum = sum(round(QUALITY_SCALE * float(q)) for q in quality)
        metrics.update(minimum=float(quality.min()), mean=float(quality.mean()), count=len(quality),
                       rounded_quality_sum=quality_sum,
                       rounded_mean={"numerator": quality_sum, "denominator": len(quality)})
        _trace("output_quality_done", budget, facets=len(quality))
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
        _trace("requested_region_quality_begin", budget, facets=len(result.mesh.facets))
        touched = np.array([any(tuple(map(int, e)) in requested for e in combinations(f, 2)) for f in mesh.facets])
        quality = _facet_fatness(result.mesh.points, result.mesh.facets,
                                 selected=touched[result.parent_ids])
        result.quality_requested_region = _quality_summary_values(quality)
        _trace("requested_region_quality_done", budget, facets=len(quality))
    result.elapsed = perf_counter() - budget.start
    result.peak_memory_mb = max(budget.peak_mb, memory_mb())
    if result.mesh is not None and result.fallback_used and result.added_marks:
        warnings.warn(f"Reduced CFK fallback={result.fallback_used!r} added {len(result.added_marks)} marked edges; "
                      "see result.added_marks for their endpoints.", UserWarning, stacklevel=2)
    return result
