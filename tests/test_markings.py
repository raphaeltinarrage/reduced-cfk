from itertools import combinations

import numpy as np
import pytest

from reduced_cfk.combinatorics import reduced_facets
from reduced_cfk.grande import grande_facets
from reduced_cfk.hypersurface import example_level_set, mark_sign_changes, interface_resolution
from reduced_cfk.markings import marking_families
from reduced_cfk.mesh import box_mesh


@pytest.mark.parametrize("d", range(1, 6))
def test_all_sign_blocks_equal_grande(d):
    edges = list(combinations(range(d + 1), 2))
    for cut in range(d + 2):
        marked = [e for e in edges if e[0] < cut <= e[1]]
        contractions = {e: e[0] for e in edges if e not in marked}
        assert reduced_facets(d, range(d + 1), contractions, marked) == grande_facets(d, marked)
        assert "bicoloring" in marking_families(d, marked)


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_blue_and_orange_constructions(d):
    edges = list(combinations(range(d + 1), 2))
    for split in range(d + 2):
        # Selected vertices follow unselected vertices in the blue order.
        marked = [e for e in edges if e[1] >= split]
        contractions = {e: e[0] for e in edges if e not in marked}
        assert reduced_facets(d, range(d + 1), contractions, marked)
        assert "blue" in marking_families(d, marked)
        # Protect the first split vertices: all incident midpoints contract.
        marked = [e for e in edges if e[0] >= split]
        contractions = {e: e[0] for e in edges if e not in marked}
        facets = reduced_facets(d, range(d + 1), contractions, marked)
        assert all((v, v) in f for f in facets for v in range(split))
        assert "orange" in marking_families(d, marked)


def test_level_set_protocol_and_zero_policy():
    mesh = box_mesh(2, 2)
    surface = example_level_set(2, "sphere")
    values = surface(mesh.points)
    marked = mark_sign_changes(mesh, values)
    assert len(marked) > 0 and interface_resolution(mesh, values) > 0
    assert np.all(values[marked[:, 0]] * values[marked[:, 1]] < 0)
    with pytest.raises(ValueError, match="zero set"):
        mark_sign_changes(mesh, np.zeros(len(mesh.points)))
    for kind in ("sphere", "cube"):
        surface = example_level_set(4, kind, oblique=True)
        np.testing.assert_allclose(surface.distance(surface.sample(100)), 0, atol=1e-14)
