"""Pure simplicial meshes stored as points and maximal simplices."""
from dataclasses import dataclass
from itertools import combinations, permutations, product

import numpy as np


@dataclass
class Mesh:
    points: np.ndarray
    facets: np.ndarray
    vertex_order: tuple | None = None

    def __post_init__(self):
        self.points = np.array(self.points, dtype=float, copy=True)
        f = np.asarray(self.facets)
        if self.points.ndim != 2 or not np.isfinite(self.points).all():
            raise ValueError("points must be a finite (n, ambient) array")
        if f.ndim != 2 or f.shape[1] < 1 or not np.issubdtype(f.dtype, np.integer):
            raise ValueError("facets must be an integer (n_facets, d+1) array")
        self.facets = np.sort(np.array(f, dtype=np.int64, copy=True), axis=1)
        if len(f) and (self.facets.min() < 0 or self.facets.max() >= len(self.points)):
            raise ValueError("facet vertex out of bounds")
        if np.any(np.diff(self.facets, axis=1) == 0):
            raise ValueError("a facet cannot repeat a vertex")
        if len(np.unique(self.facets, axis=0)) != len(self.facets):
            raise ValueError("duplicate facets")
        if self.dimension > self.points.shape[1]:
            raise ValueError("intrinsic dimension exceeds ambient dimension")
        if self.vertex_order is None:
            self.vertex_order = tuple(range(len(self.points)))
        else:
            self.vertex_order = tuple(map(int, self.vertex_order))
        if sorted(self.vertex_order) != list(range(len(self.points))):
            raise ValueError("vertex_order must permute all vertex IDs")

    @property
    def dimension(self):
        return self.facets.shape[1] - 1

    @property
    def edges(self):
        if self.dimension == 0 or not len(self.facets):
            return np.empty((0, 2), dtype=np.int64)
        ij = np.array(list(combinations(range(self.dimension + 1), 2)))
        return np.unique(self.facets[:, ij].reshape(-1, 2), axis=0)

    def save(self, path):
        np.savez_compressed(path, points=self.points, facets=self.facets,
                            vertex_order=self.vertex_order)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["points"], data["facets"], tuple(data["vertex_order"]))


def box_mesh(dimension, cells=2, bounds=(0.0, 1.0)):
    """Kuhn triangulation with the first coordinate varying fastest in IDs."""
    if dimension < 1 or cells < 1:
        raise ValueError("dimension and cells must be positive")
    d, q = dimension, cells
    lo, hi = bounds
    if not lo < hi:
        raise ValueError("bounds must increase")
    grid = [tuple(reversed(v)) for v in product(range(q + 1), repeat=d)]
    lookup = {v: i for i, v in enumerate(grid)}
    points = lo + (hi - lo) * np.array(grid, dtype=float) / q
    facets = []
    for lower in product(range(q), repeat=d):
        for perm in permutations(range(d)):
            at = list(lower)
            simplex = [lookup[tuple(at)]]
            for axis in perm:
                at[axis] += 1
                simplex.append(lookup[tuple(at)])
            facets.append(simplex)
    return Mesh(points, np.array(facets, dtype=np.int64))


def cross_polytope_boundary(ambient):
    if ambient < 1:
        raise ValueError("ambient must be positive")
    points = np.vstack((np.eye(ambient), -np.eye(ambient)))
    facets = np.array([[i + ambient * s[i] for i in range(ambient)]
                       for s in product((0, 1), repeat=ambient)], dtype=np.int64)
    return Mesh(points, facets)


def normalize_edges(mesh, marked):
    edges = set(map(tuple, mesh.edges))
    result = set()
    for edge in marked:
        if len(edge) != 2 or any(int(v) != v for v in edge):
            raise ValueError("marked edges must be integer vertex pairs")
        e = tuple(sorted(map(int, edge)))
        if e not in edges:
            raise ValueError(f"marked pair {e} is not a mesh edge")
        result.add(e)
    return result
