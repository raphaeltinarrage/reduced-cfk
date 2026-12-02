"""Analytic level sets, nodal PL marking, and sampled interface measurements."""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .quality import diameters


@dataclass
class LevelSet:
    kind: str
    dimension: int
    center: list
    size: float = .3137
    normal: list = field(default_factory=list)
    offset: float = .41731
    rotation: list = field(default_factory=list)

    def __call__(self, points):
        points = np.asarray(points)
        if self.kind == "sphere":
            return np.sum((points - self.center)**2, axis=-1) - self.size**2
        if self.kind == "plane":
            return points @ np.asarray(self.normal) - self.offset
        if self.kind == "cube":
            return np.max(np.abs((points - self.center) @ np.asarray(self.rotation)), axis=-1) - self.size
        raise ValueError("kind must be sphere, plane, or cube")

    def distance(self, points):
        """Euclidean distance to the analytic boundary (not a PL estimate)."""
        points = np.asarray(points)
        if self.kind == "sphere":
            return abs(np.linalg.norm(points - self.center, axis=-1) - self.size)
        if self.kind == "plane":
            return abs(self(points)) / np.linalg.norm(self.normal)
        q = abs((points - self.center) @ np.asarray(self.rotation)) - self.size
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + abs(np.minimum(np.max(q, axis=-1), 0))

    def sample(self, count=1024, seed=17):
        rng = np.random.default_rng(seed)
        d = self.dimension
        if self.kind == "sphere":
            directions = rng.normal(size=(count, d))
            return self.center + self.size * directions / np.linalg.norm(directions, axis=1)[:, None]
        if self.kind == "cube":
            points = rng.uniform(-self.size, self.size, size=(count, d))
            axes = rng.integers(d, size=count)
            points[np.arange(count), axes] = rng.choice([-self.size, self.size], size=count)
            return self.center + points @ np.asarray(self.rotation).T
        raise ValueError("analytic plane sampling requires a clipping domain")


def example_level_set(d, kind="sphere", oblique=False):
    """Reproducible parameters avoiding zeros on the initial dyadic grid."""
    center = (.5 + .0067 * np.arange(1, d + 1)).tolist()
    rotation = np.eye(d)
    if oblique:
        rng = np.random.default_rng(241 + d)
        rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    normal = np.arange(1, d + 1, dtype=float) if oblique else np.eye(d)[0]
    normal /= np.linalg.norm(normal)
    return LevelSet(kind, d, center, size=.3137 if kind == "sphere" else .2371,
                    normal=normal.tolist(), offset=float(normal.sum() * .41731),
                    rotation=rotation.tolist())


def mark_sign_changes(mesh, values, *, zero_tolerance=0.):
    """Strict sign changes of nodal values; detected zeros abort explicitly.

    This represents the nodal PL zero set. It does not detect multiple analytic
    crossings along an edge whose endpoint signs agree.
    """
    values = np.asarray(values, dtype=float)
    if values.shape != (len(mesh.points),) or not np.isfinite(values).all():
        raise ValueError("provide one finite level-set value per vertex")
    if zero_tolerance < 0:
        raise ValueError("zero_tolerance must be nonnegative")
    if np.any(abs(values) <= zero_tolerance):
        raise ValueError("a vertex lies on or too near the zero set; change the declared parameters")
    edges = mesh.edges
    return edges[np.signbit(values[edges[:, 0]]) != np.signbit(values[edges[:, 1]])]


def interface_resolution(mesh, values):
    v = np.asarray(values)[mesh.facets]
    cut = (v.min(axis=1) < 0) & (v.max(axis=1) > 0)
    return float(np.max(diameters(mesh.points[mesh.facets[cut]]))) if np.any(cut) else None


def interface_samples(mesh, values, *, count=20000, seed=19):
    """Sample cut-simplex PL polygons by their vertices and random convex weights."""
    values = np.asarray(values)
    at = values[mesh.facets]
    cut = np.flatnonzero((at.min(axis=1) < 0) & (at.max(axis=1) > 0))
    if not len(cut):
        return np.empty((0, mesh.points.shape[1]))
    rng = np.random.default_rng(seed)
    if len(cut) > count:
        cut = rng.choice(cut, count, replace=False)
    per_simplex = max(1, count // len(cut))
    samples = []
    for p in cut:
        facet, intersections = mesh.facets[p], []
        for i, j in combinations(facet, 2):
            if values[i] * values[j] < 0:
                t = values[i] / (values[i] - values[j])
                intersections.append((1 - t) * mesh.points[i] + t * mesh.points[j])
        polygon = np.array(intersections)
        samples.extend(polygon)
        samples.extend(rng.dirichlet(np.ones(len(polygon)), size=per_simplex) @ polygon)
    return np.asarray(samples)


def sampled_discrepancy(mesh, values, level_set, *, count=20000, seed=19):
    """Sampled bidirectional discrepancy, explicitly using a PL point cloud.

    The reverse estimate is distance to sampled PL points, which can exceed
    distance to the continuous PL interface. These are not Hausdorff bounds.
    """
    samples = interface_samples(mesh, values, count=count, seed=seed)
    if not len(samples):
        return {"pl_sample_count": 0, "pl_to_analytic_max": None,
                "analytic_to_pl_samples_max": None}
    result = {"pl_sample_count": len(samples),
              "pl_to_analytic_max": float(level_set.distance(samples).max())}
    if level_set.kind != "plane":
        analytic = level_set.sample(1024, seed)
        # Experiments refine a box, so compare the analytic interface inside
        # that box. A rotated high-dimensional cube can extend outside it.
        lo, hi = mesh.points.min(axis=0), mesh.points.max(axis=0)
        inside = np.all((analytic >= lo) & (analytic <= hi), axis=1)
        analytic = analytic[inside]
        if not len(analytic):
            result.update(analytic_sample_count=0, analytic_to_pl_samples_max=None,
                          analytic_to_pl_samples_q95=None)
            return result
        reverse = cKDTree(samples).query(analytic)[0]
        result.update(analytic_sample_count=len(analytic),
                      analytic_to_pl_samples_max=float(reverse.max()),
                      analytic_to_pl_samples_q95=float(np.quantile(reverse, .95)))
    return result
