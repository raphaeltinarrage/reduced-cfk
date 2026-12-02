"""Exhaustive geometry and failure checks for minimum-then-mean selection."""
from dataclasses import replace
from fractions import Fraction
import inspect
import json

import numpy as np
import pytest
from ortools.sat.python import cp_model

from reduced_cfk import Mesh, Limits, refine
from reduced_cfk.combinatorics import canonical_cycle
from reduced_cfk.local import solve_local
from reduced_cfk.quality import rms_fatness
from reduced_cfk import refinement as engine


def example():
    return Mesh([[0, 0, 0], [1, 0, 0], [.2, 1, 0], [.1, .1, .8]], [[0, 1, 2, 3]])


def candidate_key(mesh, candidate):
    points = mesh.points[mesh.facets[0]]
    vertices = np.array([[(points[i] + points[j]) / 2 for i, j in child]
                         for child in candidate.facets])
    q = rms_fatness(vertices)
    return round(float(q.min()) / 1e-12), Fraction(sum(round(1e6 * float(x)) for x in q), len(q))


@pytest.mark.parametrize("order_mode", ["free", "fixed"])
@pytest.mark.parametrize("cap", [4, 5])
def test_variable_child_count_matches_exhaustive_geometry(order_mode, cap):
    mesh = example()
    marks = [(0, 1), (0, 3), (1, 2)]
    local = solve_local(3, marks, orders=[(0, 1, 2, 3)] if order_mode == "fixed" else None)
    assert local.complete
    if order_mode == "free":
        assert {len(c.facets) for c in local.candidates} == {4, 5}
    legal = [c for c in local.candidates if len(c.facets) <= cap]
    result = refine(mesh, marks, order_mode=order_mode, limits=Limits(seconds=10, max_facets=cap))
    assert result.status == "optimal" and result.primary_proven and result.secondary_proven
    assert candidate_key(mesh, result.choices[0]) == max(candidate_key(mesh, c) for c in legal)
    assert len(result.mesh.facets) <= cap
    assert result.objective_metrics["model_mean"] == {
        "numerator": candidate_key(mesh, result.choices[0])[1].numerator,
        "denominator": candidate_key(mesh, result.choices[0])[1].denominator,
    }
    if order_mode == "fixed":
        assert canonical_cycle(result.choices[0].order) == canonical_cycle((0, 1, 2, 3))


def test_ratio_differs_from_sum_and_mean_of_parent_means():
    # Sum favors choice2, a mean of parent means favors choice0, but the
    # arithmetic mean over all children favors choice1.
    model = cp_model.CpModel()
    variables = [model.NewIntVar(0, 2, "choice"), model.NewIntVar(0, 0, "fixed")]
    F = engine._Features
    rows = [[F(1, 1, 900000), F(1, 5, 4000000), F(1, 20, 6000000)], [F(1, 10, 2000000)]]
    chosen, proved, stage = engine._mean_stage(model, variables, rows, engine.Budget(Limits()),
                                               [0, 0], [], "mean")
    assert chosen == [1, 0] and proved
    assert stage["iterations"][-1]["residual"] == 0


def test_primary_rounding_retains_raw_child_mean(monkeypatch):
    candidate = solve_local(3, [(0, 1), (0, 2), (0, 3)]).candidates[0]
    low, high = .5, .5
    for _ in range(3):
        high = float(np.nextafter(high, 1.))
    q = np.array([low, high, .8, .9])
    monkeypatch.setattr(engine, "rms_fatness", lambda vertices: q)
    features = engine._features(example().points, candidate)
    assert features.minimum == round(high / 1e-12) == round(low / 1e-12)
    assert features.quality_sum == 2700000


def test_secondary_interruption_retains_primary_and_never_claims_optimal(monkeypatch):
    mesh = example()
    marks = [(0, 1), (0, 2), (0, 3)]
    reference = refine(mesh, marks)
    original, calls = engine.Budget.solve, []
    def interrupted(self, solver, model):
        calls.append(1)
        return cp_model.UNKNOWN if len(calls) == 2 else original(self, solver, model)
    monkeypatch.setattr(engine.Budget, "solve", interrupted)
    result = refine(mesh, marks)
    assert len(calls) == 2
    assert result.mesh is not None and result.status == "feasible"
    assert result.primary_proven and not result.secondary_proven and not result.selection_optimal
    assert result.objective == pytest.approx(reference.objective)
    assert result.stages[-1]["status"] == "UNKNOWN"


def test_ratio_interruption_retains_best_fraction(monkeypatch):
    model = cp_model.CpModel()
    variables = [model.NewIntVar(0, 2, "choice")]
    F = engine._Features
    rows = [[F(1, 1, 900000), F(1, 2, 1600000), F(1, 8, 4000000)]]
    original, calls = engine.Budget.solve, []
    def interrupted(self, solver, model):
        calls.append(1)
        return cp_model.UNKNOWN if len(calls) == 2 else original(self, solver, model)
    monkeypatch.setattr(engine.Budget, "solve", interrupted)
    chosen, proved, stage = engine._mean_stage(model, variables, rows, engine.Budget(Limits()),
                                               [2], [], "mean")
    assert chosen == [1] and not proved
    assert stage["value"] == {"numerator": 1600000, "denominator": 2}


def test_incomplete_enumeration_cannot_start_secondary(monkeypatch):
    engine._CACHE.clear()
    original = engine.solve_local
    def incomplete(*args, **kwargs):
        return replace(original(*args, **kwargs), complete=False, status="feasible", reason="candidate_limit")
    monkeypatch.setattr(engine, "solve_local", incomplete)
    result = refine(example(), [(0, 1), (0, 2), (0, 3)])
    assert result.mesh is not None and result.status == "feasible"
    assert not result.candidates_complete and not result.primary_proven and not result.secondary_proven
    assert len(result.stages) == 1 and result.stages[0]["pool_proven"]


def test_output_limit_cannot_trigger_fallback():
    result = refine(example(), [(0, 1), (0, 2), (0, 3)], fallback="full", limits=Limits(max_facets=1))
    assert result.mesh is None and result.status == "unknown" and result.reason == "facet_limit"
    assert not result.primary_proven and not result.secondary_proven and not result.fallback_used


def test_edge_predicate_is_kept_in_both_objective_stages():
    mesh = example()
    marks = [(0, 1), (0, 3), (1, 2)]
    local = solve_local(3, marks)
    edge_sets = []
    for candidate in local.candidates:
        points = mesh.points[mesh.facets[0]]
        vertices = [[(points[i] + points[j]) / 2 for i, j in child] for child in candidate.facets]
        edge_sets.append({tuple(sorted((tuple(child[i]), tuple(child[j])))) for child in vertices
                          for i in range(4) for j in range(i)})
    forbidden = sorted(set.union(*edge_sets) - set.intersection(*edge_sets))[0]
    allowed = lambda a, b: tuple(sorted((tuple(a), tuple(b)))) != forbidden
    legal = [c for c, edges in zip(local.candidates, edge_sets) if forbidden not in edges]
    assert 0 < len(legal) < len(local.candidates)
    result = refine(mesh, marks, edge_allowed=allowed)
    assert result.status == "optimal"
    assert candidate_key(mesh, result.choices[0]) == max(candidate_key(mesh, c) for c in legal)


def test_integer_objective_range_and_large_canceling_offsets():
    model = cp_model.CpModel()
    variables = [model.NewIntVar(0, 1, "choice"), model.NewIntVar(0, 1, "other")]
    with pytest.raises(engine.ResourceLimit, match="integer_objective_range"):
        engine._table_objective(model, variables, [[0, 2**62], [0, 1]], "range")
    normalizer = engine._table_objective(model, variables[:1], [[10**30, 10**30 + 1]], "center")
    assert normalizer == {"objective_offset": 10**30, "objective_divisor": 1}
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    assert solver.Solve(model) == cp_model.OPTIMAL and solver.Value(variables[0]) == 1


def test_fixed_policy_metadata_and_prescribed_baseline():
    assert "objective" not in inspect.signature(refine).parameters
    assert "tiebreak" not in inspect.signature(refine).parameters
    result = refine(example(), [(0, 1), (0, 2), (0, 3)])
    summary = json.loads(json.dumps(result.summary()))
    assert summary["primary_quantum"] == 1e-12 and summary["quality_precision"] == 1_000_000
    assert summary["primary_proven"] and summary["secondary_proven"]
    assert summary["objective_metrics"]["count"] == len(result.mesh.facets)
    baseline = refine(example(), [(0, 1), (0, 2), (0, 3)], method="grande")
    assert baseline.reason == "prescribed_construction"
    assert not baseline.primary_proven and not baseline.secondary_proven and not baseline.stages
    assert baseline.objective_metrics["mean"] > 0
