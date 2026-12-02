import pytest

from reduced_cfk import Limits, box_mesh, refine
from reduced_cfk.resources import available_workers


def test_limits_keep_a_conforming_incumbent():
    mesh = box_mesh(3, 1)
    # Every edge marked has a guaranteed full-CFK seed; truncating the order
    # search must not turn it into an infeasible result or invoke fallback.
    result = refine(mesh, mesh.edges, limits=Limits(max_orders=1), fallback="optimized")
    assert result.mesh is not None and result.status == "feasible"
    assert not result.candidates_complete and not result.added_marks
    assert not result.fallback_used


def test_worker_limit():
    with pytest.raises(ValueError):
        Limits(workers=available_workers() + 1)
