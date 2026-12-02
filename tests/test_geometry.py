from itertools import combinations, product

import numpy as np
import pytest

from reduced_cfk.combinatorics import cfk_facets, cyclic_orders, face_signature
from reduced_cfk.grande import grande_facets
from reduced_cfk.mesh import box_mesh
from reduced_cfk.quality import rms_fatness, volumes


def coordinates(facets, d):
    eye = np.eye(d + 1)
    return np.array([[(eye[i] + eye[j]) / 2 for i, j in f] for f in facets])


@pytest.mark.parametrize("d", range(7))
def test_cfk_and_full_grande(d):
    facets = cfk_facets(d)
    assert len(facets) == 2**d
    assert len(set(facets)) == 2**d
    points = coordinates(facets, d)
    parent = volumes(np.eye(d + 1))
    np.testing.assert_allclose(volumes(points), parent / 2**d)
    assert grande_facets(d, combinations(range(d + 1), 2)) == facets


@pytest.mark.parametrize("d", range(1, 4))
def test_all_grande_markings_volume_and_faces(d):
    edges = list(combinations(range(d + 1), 2))
    for bits in product((0, 1), repeat=len(edges)):
        marked = [e for e, bit in zip(edges, bits) if bit]
        facets = grande_facets(d, marked)
        np.testing.assert_allclose(volumes(coordinates(facets, d)).sum(), volumes(np.eye(d + 1)))
        for omitted in range(d + 1):
            face = [v for v in range(d + 1) if v != omitted]
            submarks = [(face.index(i), face.index(j)) for i, j in marked if omitted not in (i, j)]
            expected = tuple(sorted(tuple(sorted((face[i], face[j]) for i, j in f))
                                    for f in grande_facets(d - 1, submarks)))
            assert face_signature(facets, face) == expected


def test_regular_fatness_embedded_and_scaling():
    for d in range(1, 8):
        p = np.eye(d + 1)
        assert rms_fatness(p) == pytest.approx(1.)
        assert rms_fatness(3 * p + 5) == pytest.approx(1.)
    assert rms_fatness([[0., 0.], [1., 0.], [2., 0.]]) == pytest.approx(0.)


def test_box_and_order_count():
    mesh = box_mesh(2, 2, (0, 2))
    np.testing.assert_equal(mesh.points[:3], [[0, 0], [1, 0], [2, 0]])
    assert len(mesh.facets) == 8
    assert volumes(mesh.points[mesh.facets]).sum() == pytest.approx(4.)
    assert [len(list(cyclic_orders(d))) for d in range(6)] == [1, 1, 1, 3, 12, 60]
