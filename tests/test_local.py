from itertools import combinations, product

import numpy as np
import pytest
from ortools.sat.python import cp_model

from reduced_cfk.combinatorics import cfk_facets, reduced_facets
from reduced_cfk.local import build_model, solve_local


def independent_admissible(d, order, contractions):
    eye = np.eye(d + 1)
    for source in cfk_facets(d, order):
        image = {((contractions[v],) * 2 if v in contractions else v) for v in source}
        # Columns in barycentric coordinates have common sum one:
        # their linear independence equals affine independence.
        matrix = np.array([(eye[i] + eye[j]) / 2 for i, j in image])
        if np.linalg.matrix_rank(matrix) != len(image):
            return False
    return True


@pytest.mark.parametrize("d", [1, 2, 3])
def test_projected_sat_equals_direct_rank_for_every_contraction(d):
    order = tuple(range(d + 1))
    edges = list(combinations(range(d + 1), 2))
    infeasible = 0
    for bits in product((0, 1), repeat=len(edges)):
        marked = [e for e, bit in zip(edges, bits) if bit]
        unmarked = [e for e in edges if e not in marked]
        expected = set()
        for choices in product((0, 1), repeat=len(unmarked)):
            contraction = {e: e[bit] for e, bit in zip(unmarked, choices)}
            if independent_admissible(d, order, contraction):
                expected.add(tuple(sorted(contraction.items())))
        found = solve_local(d, marked, orders=[order], deduplicate=False)
        assert found.complete
        assert {tuple(sorted(c.contractions.items())) for c in found.candidates} == expected
        infeasible += not expected
    assert infeasible == (5 if d == 3 else 0)


def test_d4_fixed_order_obstruction_count():
    edges = list(combinations(range(5), 2))
    infeasible = 0
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    for bits in product((0, 1), repeat=10):
        marked = [e for e, bit in zip(edges, bits) if bit]
        model, x = build_model(4, marked, range(5))
        status = solver.Solve(model)
        assert status in (cp_model.OPTIMAL, cp_model.INFEASIBLE)
        infeasible += status == cp_model.INFEASIBLE
        if status == cp_model.OPTIMAL:
            c = {e: e[0] if solver.Value(v) else e[1] for e, v in x.items()}
            assert independent_admissible(4, range(5), c)
    assert infeasible == 391


def test_geometric_clauses_and_limits():
    all_edges = list(combinations(range(3), 2))
    assert solve_local(2, all_edges, edge_allowed=lambda a, b: False).status == "infeasible"
    found = solve_local(3, all_edges, max_candidates=1)
    assert found.status == "feasible" and not found.complete


def test_rejects_dependent_collapsed_images():
    # All candidates are validated on every image, not just top facets.
    found = solve_local(3, [(0, 1)], deduplicate=False)
    assert found.complete and found.candidates
    for candidate in found.candidates:
        assert independent_admissible(3, candidate.order, candidate.contractions)
