"""Grande's ordered placing construction (Section 3.3 of the paper).

All geometry here is on the reference simplex; no geometric mesh tolerance
enters the symbolic subdivision. Floating-point orientation tests suffice for
the small integer coordinates used by this implementation.
"""
from collections import Counter
from functools import lru_cache
from operator import index

import numpy as np

from .combinatorics import pair


@lru_cache(maxsize=256)
def _ordered_facets(d, marked):
    marked = set(marked)
    labels = []
    for i in range(d + 1):
        labels.extend((i, j) for j in range(d, i, -1) if (i, j) in marked)
        labels.append((i, i))
    points = np.zeros((len(labels), d + 1))
    for k, (i, j) in enumerate(labels):
        points[k, i] += 1
        points[k, j] += 1
    cells = {(0,)}
    basis = np.empty((0, d + 1))
    columns = []
    for new in range(1, len(points)):
        vector = points[new] - points[0]
        row = vector.copy()
        for pivot, existing in zip(columns, basis):
            row -= row[pivot] * existing
        nonzero = np.flatnonzero(np.abs(row) > 1e-10)
        if len(nonzero):
            pivot = int(nonzero[0])
            row /= row[pivot]
            # The basis is kept in insertion order; later rows vanish at all
            # previous pivots, so sequential elimination remains valid.
            basis = np.vstack((basis, row))
            columns.append(pivot)
            cells = {cell + (new,) for cell in cells}
            continue
        boundary, opposite = Counter(), {}
        for cell in cells:
            for k, vertex in enumerate(cell):
                face = cell[:k] + cell[k + 1:]
                boundary[face] += 1
                opposite[face] = vertex

        def orientation(vertices):
            p = points[list(vertices)][:, columns]
            return np.linalg.det(p[1:] - p[0])

        additions = {face + (new,) for face, count in boundary.items()
                     if count == 1 and orientation(face + (opposite[face],))
                     * orientation(face + (new,)) < -1e-10}
        if not additions:
            raise ArithmeticError("placing order failed to expose a boundary face")
        cells.update(additions)
    return tuple(sorted(tuple(sorted(labels[v] for v in f)) for f in cells))


def grande_facets(d, marked, order=None):
    """Place marked midpoints in indirect, then original vertices in direct order.

    The insertion sequence for each i is (i,d),...,(i,i+1),(i,i),
    omitting unmarked midpoints. Shared face restrictions therefore agree
    whenever the original orders and markings agree there.
    """
    d = index(d)
    if d < 0:
        raise ValueError("dimension must be nonnegative")
    order = tuple(range(d + 1)) if order is None else tuple(order)
    if sorted(order) != list(range(d + 1)):
        raise ValueError("order must permute 0,...,d")
    inverse = {v: i for i, v in enumerate(order)}
    normalized = set()
    for a, b in marked:
        if a not in inverse or b not in inverse or a == b:
            raise ValueError("invalid marked edge")
        normalized.add(pair(inverse[a], inverse[b]))
    return tuple(sorted(tuple(sorted(pair(order[i], order[j]) for i, j in f))
                        for f in _ordered_facets(d, tuple(sorted(normalized)))))
