"""Intrinsic volumes and the paper's regular-simplex-normalized RMS fatness."""
from itertools import combinations
from math import factorial

import numpy as np


def volumes(vertices):
    """Volumes of simplices with shape (..., d+1, ambient), including d=0."""
    v = np.asarray(vertices, dtype=float)
    d = v.shape[-2] - 1
    if d == 0:
        return np.ones(v.shape[:-2])
    if v.shape[-1] < d:
        return np.zeros(v.shape[:-2])
    edges = v[..., 1:, :] - v[..., :1, :]
    # QR avoids squaring the condition number as a Gram determinant would.
    r = np.linalg.qr(np.swapaxes(edges, -1, -2), mode="r")
    return np.abs(np.prod(np.diagonal(r, axis1=-2, axis2=-1), axis=-1)) / factorial(d)


def edge_lengths_squared(vertices):
    v = np.asarray(vertices, dtype=float)
    ij = np.array(list(combinations(range(v.shape[-2]), 2)), dtype=int).reshape(-1, 2)
    diff = v[..., ij[:, 0], :] - v[..., ij[:, 1], :]
    return np.sum(diff * diff, axis=-1)


def rms_fatness(vertices):
    """Return 1 for a regular simplex; 0 for a degenerate positive-dimensional one."""
    v = np.asarray(vertices, dtype=float)
    d = v.shape[-2] - 1
    if d == 0:
        return np.ones(v.shape[:-2])
    mean = np.mean(edge_lengths_squared(v), axis=-1)
    scale = factorial(d) * np.sqrt(2.0 ** d / (d + 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = scale * volumes(v) / mean ** (d / 2)
    return np.where(mean > 0, result, 0.0)


def diameters(vertices):
    v = np.asarray(vertices, dtype=float)
    if v.shape[-2] == 1:
        return np.zeros(v.shape[:-2])
    return np.sqrt(np.max(edge_lengths_squared(v), axis=-1))


def quality_summary(points, facets):
    """Minimum, arithmetic mean, and lower quantiles of output RMS fatness."""
    q = rms_fatness(np.asarray(points)[np.asarray(facets)])
    if len(q) == 0:
        return {"minimum": None, "mean": None, "q01": None, "q05": None, "median": None}
    result = dict(zip(("minimum", "q01", "q05", "median"),
                      map(float, np.quantile(q, [0, .01, .05, .5]))))
    result["mean"] = float(np.mean(q))
    return result
