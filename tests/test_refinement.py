from itertools import combinations, product
from fractions import Fraction

import numpy as np
import pytest

from reduced_cfk import Mesh, Limits, refine, box_mesh, cross_polytope_boundary
from reduced_cfk.local import solve_local
from reduced_cfk.combinatorics import canonical_cycle
from reduced_cfk.quality import rms_fatness, volumes
from reduced_cfk.refinement import check_conformity


def restriction(candidate, vertices, face):
    # Independently derive geometric restrictions by vertex supports.
    pieces = []
    for facet in candidate.facets:
        part = frozenset(tuple(sorted((int(vertices[i]), int(vertices[j]))))
                         for i, j in facet if vertices[i] in face and vertices[j] in face)
        if part:
            pieces.append(part)
    return frozenset(p for p in pieces if not any(p < q for q in pieces))


@pytest.mark.parametrize("conformity", ["faces", "data"])
def test_global_selection_against_independent_product(conformity):
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [.2, 1, 0], [.1, .1, .8], [.2, .3, -.5]],
                [[0, 1, 2, 3], [0, 1, 2, 4]])
    marks = {(0, 1), (0, 2), (0, 3), (0, 4)}
    candidates = solve_local(3, [(0, 1), (0, 2), (0, 3)], deduplicate=conformity == "faces").candidates
    def quality(c, f):
        return rms_fatness(np.array([[(mesh.points[f[i]] + mesh.points[f[j]]) / 2 for i, j in child]
                                     for child in c.facets]))
    scores = [[quality(c, f) for c in candidates] for f in mesh.facets]
    best = (-1., 0)
    for i, j in product(range(len(candidates)), repeat=2):
        a, b = candidates[i], candidates[j]
        if restriction(a, mesh.facets[0], {0, 1, 2}) != restriction(b, mesh.facets[1], {0, 1, 2}):
            continue
        if conformity == "data":
            if canonical_cycle(v for v in a.order if v < 3) != canonical_cycle(v for v in b.order if v < 3):
                continue
            if {e: v for e, v in a.contractions.items() if max(e) < 3} != {e: v for e, v in b.contractions.items() if max(e) < 3}:
                continue
        q = np.concatenate((scores[0][i], scores[1][j]))
        best = max(best, (round(float(q.min()) / 1e-12),
                          Fraction(sum(round(1e6 * float(x)) for x in q), len(q))))
    result = refine(mesh, marks, conformity=conformity)
    assert result.status == "optimal"
    assert check_conformity(mesh, result.choices, conformity)
    selected_q = np.concatenate([quality(c, f) for c, f in zip(result.choices, mesh.facets)])
    assert (round(float(selected_q.min()) / 1e-12),
            Fraction(sum(round(1e6 * float(q)) for q in selected_q), len(selected_q))) == best
    assert result.primary_proven and result.secondary_proven
    assert result.objective == pytest.approx(selected_q.min())
    assert result.objective_metrics["mean"] == pytest.approx(selected_q.mean())
    assert volumes(result.mesh.points[result.mesh.facets]).sum() == pytest.approx(volumes(mesh.points[mesh.facets]).sum())


def test_general_complex_lower_intersection():
    # Two 4-simplices meet only in a triangle, not in a codimension-one face.
    points = np.eye(7)
    mesh = Mesh(points, [[0, 1, 2, 3, 4], [0, 1, 2, 5, 6]])
    marks = {(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)}
    result = refine(mesh, marks, limits=Limits(seconds=20))
    assert result.mesh is not None
    assert restriction(result.choices[0], mesh.facets[0], {0, 1, 2}) == restriction(result.choices[1], mesh.facets[1], {0, 1, 2})


def test_explicit_fallback_and_obstruction():
    mesh = Mesh(np.eye(5), [[0, 1, 2, 3, 4]])
    marks = [(0, 1), (0, 2), (1, 2), (3, 4)]  # K3 disjoint K2.
    strict = refine(mesh, marks)
    assert strict.status == "infeasible" and strict.mesh is None
    with pytest.warns(UserWarning, match="added 6 marked edges"):
        full = refine(mesh, marks, fallback="full")
    assert full.mesh is not None and full.fallback_used == "full"
    assert len(full.added_marks) == 6
    with pytest.warns(UserWarning, match="added 1 marked edges"):
        optimized = refine(mesh, marks, fallback="optimized", limits=Limits(seconds=20))
    assert optimized.mesh is not None and optimized.fallback_used == "optimized"
    assert len(optimized.added_marks) == 1
    assert optimized.status == "optimal"


def test_limits_never_claim_infeasible_or_trigger_fallback():
    mesh = box_mesh(3, 1)
    result = refine(mesh, mesh.edges[:2], fallback="full", limits=Limits(seconds=1e-6))
    assert result.status == "unknown"
    assert not result.added_marks and not result.fallback_used
    result = refine(mesh, [], method="full", limits=Limits(max_facets=10))
    assert result.mesh is None and result.reason == "facet_limit"


def test_result_metadata_is_json_serializable():
    import json
    result = refine(box_mesh(2, 1), [], method="full")
    assert len(json.dumps(result.summary())) > 0


def test_inherited_full_cfk_cross_polytope():
    mesh = cross_polytope_boundary(4)
    for expected_vertices, expected_facets in [(32, 128), (192, 1024)]:
        result = refine(mesh, mesh.edges, method="full")
        mesh = result.mesh
        assert len(mesh.points) == expected_vertices and len(mesh.facets) == expected_facets
    assert np.sum(volumes(mesh.points[mesh.facets])) == pytest.approx(16 / 3)
