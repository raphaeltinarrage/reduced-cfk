"""Research-only pooling of identical symbolic children; production is untouched.

The supported path retains the existing midpoint arithmetic and QR quality
kernel. The optional Gram path is an experiment, NOT an interchangeable scorer.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations
from math import factorial

import numpy as np

from reduced_cfk.quality import rms_fatness, volumes
from reduced_cfk.refinement import PRIMARY_QUANTUM, QUALITY_SCALE, _Features


def readonly(array):
    array = np.ascontiguousarray(array)
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class CompiledFamily:
    """Candidate order is preserved; only repeated child tuples are merged."""

    dimension: int
    symbols: np.ndarray
    children: np.ndarray
    flat_children: np.ndarray
    offsets: np.ndarray
    counts: np.ndarray

    @property
    def candidate_count(self):
        return len(self.counts)

    @property
    def unique_child_count(self):
        return len(self.children)

    @property
    def child_occurrences(self):
        return len(self.flat_children)

    @property
    def array_bytes(self):
        return sum(a.nbytes for a in (self.symbols, self.children,
                   self.flat_children, self.offsets, self.counts))


def compile_family(candidates):
    """Compile an already enumerated candidate family, without new enumeration.

    No vertex reordering is performed inside a child. That matters for the
    floating QR kernel, although geometry itself is invariant under reordering.
    A caller may cache this object by the exact ordered candidate facet tuples.
    """
    if not candidates or any(not c.facets for c in candidates):
        raise ValueError("A nonempty family of nonempty candidates is required")
    dimension = len(candidates[0].facets[0]) - 1
    ids, children, flat, offsets = {}, [], [], [0]
    for candidate in candidates:
        for raw in candidate.facets:
            child = tuple(tuple(map(int, e)) for e in raw)
            if len(child) != dimension + 1:
                raise ValueError("Mixed simplex dimensions")
            for i, j in child:
                if not 0 <= i <= j <= dimension:
                    raise ValueError("Invalid parent midpoint symbol")
            if child not in ids:
                ids[child] = len(children)
                children.append(child)
            flat.append(ids[child])
        offsets.append(len(flat))
    symbols = sorted({symbol for child in children for symbol in child})
    symbol_ids = {symbol: i for i, symbol in enumerate(symbols)}
    return CompiledFamily(
        dimension, readonly(np.asarray(symbols, dtype=np.int64)),
        readonly(np.asarray([[symbol_ids[s] for s in child] for child in children],
                            dtype=np.int64)),
        readonly(np.asarray(flat, dtype=np.int64)),
        readonly(np.asarray(offsets, dtype=np.int64)),
        readonly(np.diff(offsets).astype(np.int64)),
    )


def midpoint_coordinates(points, family):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or len(points) != family.dimension + 1:
        raise ValueError("Incorrect parent point shape")
    if not np.all(np.isfinite(points)):
        raise ValueError("Finite coordinates are required")
    i, j = family.symbols.T
    # Identical individual operations to the reference list comprehension.
    return (points[i] + points[j]) / 2


def child_qualities(points, family, *, chunk_size=1024, budget_check=None):
    """Existing QR kernel, once per unique child, in bounded batches."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    midpoints = midpoint_coordinates(points, family)
    quality = np.empty(family.unique_child_count)
    for start in range(0, len(quality), chunk_size):
        if budget_check is not None:
            budget_check()
        stop = min(start + chunk_size, len(quality))
        quality[start:stop] = rms_fatness(midpoints[family.children[start:stop]])
    if not np.all(np.isfinite(quality)):
        raise ValueError("Nonfinite quality is unsupported")
    return quality


def feature_rows(quality, family):
    """Compute exactly the reference integer objectives on finite quality."""
    quality = np.asarray(quality)
    if quality.shape != (family.unique_child_count,) or not np.all(np.isfinite(quality)):
        raise ValueError("Incorrect or nonfinite quality array")
    if np.max(np.abs(quality / PRIMARY_QUANTUM), initial=0) >= 2**52:
        raise ValueError("Quality outside exact rounding range")
    minimum = np.minimum.reduceat(quality[family.flat_children], family.offsets[:-1])
    quantized = np.rint(minimum / PRIMARY_QUANTUM).astype(np.int64)
    child_sum = np.rint(QUALITY_SCALE * quality).astype(np.int64)
    # RMS fatness is at most 1; counts in local families are tiny compared
    # with int64. Guard rather than silently overflowing on unsupported data.
    if int(np.max(np.abs(child_sum), initial=0)) * int(family.counts.max()) >= 2**63:
        raise OverflowError("Rounded candidate sum exceeds int64")
    totals = np.add.reduceat(child_sum[family.flat_children], family.offsets[:-1])
    return readonly(np.column_stack((quantized, family.counts, totals)))


def evaluate_pool(points, family, *, chunk_size=1024, budget_check=None):
    """Return immutable [minimum, count, quality_sum] rows in candidate order."""
    return feature_rows(child_qualities(points, family, chunk_size=chunk_size,
                                       budget_check=budget_check), family)


def as_features(rows):
    """Adapter for the current search code's _Features interface."""
    return [_Features(*map(int, row)) for row in rows]


class ExactOperationCache:
    """Bounded per-family cache with exact operation-input equivalence.

    The key contains every actual floating midpoint difference, in both
    directions. Equal keys therefore imply bit-identical QR matrices and
    edge-length inputs for every child. This is stronger than mathematical
    translation equivalence: a translation that changes floating subtraction
    does not hit. No approximate rounding, Gram equivalence or digest-only
    collision assumption is used. Cache lifetime must not span numeric-kernel
    changes (NumPy/LAPACK/thread/rounding environment).
    """

    def __init__(self, family, max_bytes=16 * 1024**2):
        self.family = family
        self.max_bytes = int(max_bytes)
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def key(self, points):
        mids = midpoint_coordinates(points, self.family)
        differences = mids[:, None, :] - mids[None, :, :]
        return (mids.shape[1], differences.tobytes(order="C"))

    def evaluate(self, points, *, chunk_size=1024, budget_check=None):
        if budget_check is not None:
            budget_check()
        key = self.key(points)
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        self.misses += 1
        rows = evaluate_pool(points, self.family, chunk_size=chunk_size,
                             budget_check=budget_check)
        cost = len(key[1]) + rows.nbytes + 128
        if cost <= self.max_bytes:
            while self.entries and self.bytes + cost > self.max_bytes:
                old_key, old_rows = self.entries.popitem(last=False)
                self.bytes -= len(old_key[1]) + old_rows.nbytes + 128
            self.entries[key] = rows
            self.bytes += cost
        return rows


def integer_determinant(matrix):
    """Exact small Bareiss determinant for the exploratory symbolic formula."""
    a = [list(map(int, row)) for row in matrix]
    n, sign, previous = len(a), 1, 1
    if n == 0:
        return 1
    for k in range(n - 1):
        pivot = next((p for p in range(k, n) if a[p][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            a[k], a[pivot] = a[pivot], a[k]
            sign *= -1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                numerator = a[i][j] * a[k][k] - a[i][k] * a[k][j]
                assert numerator % previous == 0
                a[i][j] = numerator // previous
        previous = a[k][k]
        for i in range(k + 1, n):
            a[i][k] = 0
    return sign * a[-1][-1]


def compile_gram(family):
    """EXPLORATORY: exact integer coefficients, not equivalent floating scores."""
    d = family.dimension
    weights = np.zeros((len(family.symbols), d), dtype=np.int64)
    for s, (i, j) in enumerate(family.symbols):
        if i:
            weights[s, i - 1] += 1
        if j:
            weights[s, j - 1] += 1
    child = weights[family.children]
    determinant = np.array([abs(integer_determinant(c[1:] - c[:1])) for c in child])
    ij = np.asarray(list(combinations(range(d + 1), 2)))
    edge_weights = child[:, ij[:, 0]] - child[:, ij[:, 1]]
    gram_weights = np.einsum("nei,nej->nij", edge_weights, edge_weights)
    return readonly(determinant.astype(float) / 2**d), readonly(gram_weights)


def gram_qualities(points, family, compiled_gram):
    """EXPLORATORY ONLY: mathematically identical but may change rounded scores."""
    determinants, weights = compiled_gram
    d = family.dimension
    edges = points[1:] - points[:1]
    gram = edges @ edges.T
    mean = np.einsum("nij,ij->n", weights, gram) / (4 * (d * (d + 1) // 2))
    scale = factorial(d) * np.sqrt(2.0**d / (d + 1))
    return scale * float(volumes(points)) * determinants / mean ** (d / 2)
