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


def _facet_fatness(points, facets, *, selected=None, block_size=8192):
    """Evaluate facets in bounded geometry batches, preserving their order.

    Keep the full quality vector so callers retain the original reductions,
    quantiles and rounded integer coefficients. An optional Boolean selection
    is applied within each batch, avoiding a full selected-facet copy.
    """
    points, facets = np.asarray(points), np.asarray(facets)
    if selected is not None:
        selected = np.asarray(selected, dtype=bool)
        if selected.shape != (len(facets),):
            raise ValueError("facet selection must have one entry per facet")
    if not isinstance(block_size, (int, np.integer)) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    count = len(facets) if selected is None else int(np.count_nonzero(selected))
    quality = np.empty(count, dtype=float)
    at = 0
    for start in range(0, len(facets), block_size):
        batch = facets[start:start + block_size]
        if selected is not None:
            batch = batch[selected[start:start + block_size]]
        if len(batch):
            quality[at:at + len(batch)] = rms_fatness(points[batch])
            at += len(batch)
    return quality


def _quality_summary_values(q):
    """The original summary reductions on an already evaluated quality vector."""
    if len(q) == 0:
        return {"minimum": None, "mean": None, "q01": None, "q05": None, "median": None}
    result = dict(zip(("minimum", "q01", "q05", "median"),
                      map(float, np.quantile(q, [0, .01, .05, .5]))))
    result["mean"] = float(np.mean(q))
    return result


def quality_summary(points, facets):
    """Minimum, arithmetic mean, and lower quantiles of output RMS fatness."""
    return _quality_summary_values(_facet_fatness(points, facets))
