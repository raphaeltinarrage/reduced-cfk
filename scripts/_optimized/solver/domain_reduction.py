"""Exact preprocessing of a *fixed-threshold* face-conformity model.

Research prototype only; no production imports or monkey patches. Candidate
positions index already-thresholded rows. Every shared signature ID must have
the same meaning for every incident parent of that one constraint. Signature
IDs need not agree between different constraints.

The reducer preserves feasibility and the best ratio sum(quality)/sum(count),
including a global upper bound on count. It does NOT preserve every witness or
the maximum minimum above the supplied threshold. Use fresh thresholded rows
for each primary trial, or use this after the primary optimum has been proved.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SignatureConstraint:
    parents: tuple[int, ...]
    signatures: tuple[np.ndarray, ...]


@dataclass
class Reduction:
    # Original row positions retained for each parent, in increasing order.
    positions: list[np.ndarray]
    # For every input position: its retained representative, or -1 if removed
    # by support propagation. This permits remapping a known feasible hint.
    representatives: list[np.ndarray]
    constraints: list[SignatureConstraint]
    components: list[tuple[int, ...]]
    infeasible: bool
    statistics: dict


class IntegerArrayPool:
    """Share immutable equal vectors; bound the extra interning-key storage.

    The returned values remain exact: int32 is used only after checking the
    observed range. Cache saturation changes storage sharing, never domains.
    """
    def __init__(self, max_key_bytes=16 * 1024**2):
        self.arrays = {}
        self.max_key_bytes = max_key_bytes
        self.key_bytes = 0
        self.hits = 0

    def intern(self, values):
        values = np.asarray(values, dtype=np.int64)
        if values.ndim != 1:
            raise ValueError("integer vector required")
        small = not len(values) or (-2**31 <= int(values.min()) and int(values.max()) < 2**31)
        array = values.astype(np.int32 if small else np.int64, copy=False)
        raw = array.tobytes()
        key = (array.dtype.str, raw)
        old = self.arrays.get(key)
        if old is not None:
            self.hits += 1
            return old
        array.flags.writeable = False
        charge = len(raw) + 128
        if self.key_bytes + charge <= self.max_key_bytes:
            self.arrays[key] = array
            self.key_bytes += charge
        return array


def reduce_domains(counts, qualities, constraints, *, check=lambda: None):
    """Propagate common supports, then remove same-boundary dominated choices.

    ``counts[p]`` and ``qualities[p]`` are exact integer coefficient vectors;
    ``qualities`` is the sum of rounded child qualities, not the floating mean.
    Equal full boundary signatures and equal count allow keeping only the
    largest quality sum. Distinct counts are deliberately never merged.
    ``check`` can enforce the caller's existing time/RSS budget.
    """
    check()
    n = len(counts)
    if len(qualities) != n:
        raise ValueError("one quality vector is required per parent")
    counts = [np.asarray(row, dtype=np.int64) for row in counts]
    qualities = [np.asarray(row, dtype=np.int64) for row in qualities]
    for c, q in zip(counts, qualities):
        if c.ndim != 1 or q.shape != c.shape or np.any(c <= 0):
            raise ValueError("counts must be positive and coefficient rows aligned")
    masks = [np.ones(len(row), dtype=bool) for row in counts]
    incidence = [[] for _ in range(n)]
    normalized = []
    for face, constraint in enumerate(constraints):
        check()
        if len(set(constraint.parents)) != len(constraint.parents):
            raise ValueError("a parent cannot occur twice in one constraint")
        if len(constraint.parents) != len(constraint.signatures):
            raise ValueError("one signature vector is required per incident parent")
        vectors = []
        for p, values in zip(constraint.parents, constraint.signatures):
            if not 0 <= p < n:
                raise ValueError("unknown parent")
            values = np.asarray(values, dtype=np.int64)
            if values.shape != counts[p].shape:
                raise ValueError("signature vector does not match candidate row")
            incidence[p].append((face, len(vectors)))
            vectors.append(values)
        normalized.append(SignatureConstraint(constraint.parents, tuple(vectors)))

    stats = {"parents": n, "input_entries": sum(map(len, counts)),
             "input_constraints": len(normalized), "propagation_visits": 0,
             "unsupported_removed": 0, "dominated_removed": 0}
    position_pool = IntegerArrayPool()
    representative_pool = IntegerArrayPool()
    signature_pool = IntegerArrayPool()

    def storage_stats():
        pools = (position_pool, representative_pool, signature_pool)
        return {"interned_vector_tables": sum(len(p.arrays) for p in pools),
                "interned_vector_hits": sum(p.hits for p in pools),
                "interning_key_bytes": sum(p.key_bytes for p in pools)}

    def finish_infeasible():
        positions = [position_pool.intern(np.flatnonzero(mask)) for mask in masks]
        reps = [representative_pool.intern(np.where(mask, np.arange(len(mask)), -1)) for mask in masks]
        stats.update(output_entries=sum(map(len, positions)), infeasible=True, **storage_stats())
        return Reduction(positions, reps, [], [], True, stats)

    if any(not len(mask) for mask in masks):
        return finish_infeasible()
    pending = deque(range(len(normalized)))
    queued = set(pending)
    while pending:
        check()
        face = pending.popleft()
        queued.remove(face)
        constraint = normalized[face]
        stats["propagation_visits"] += 1
        common = None
        for p, values in zip(constraint.parents, constraint.signatures):
            present = np.unique(values[masks[p]])
            common = present if common is None else np.intersect1d(common, present, assume_unique=True)
        if common is None:
            continue
        if not len(common):
            for p in constraint.parents:
                stats["unsupported_removed"] += int(masks[p].sum())
                masks[p][:] = False
            return finish_infeasible()
        for p, values in zip(constraint.parents, constraint.signatures):
            reduced = masks[p] & np.isin(values, common, assume_unique=False)
            removed = int(masks[p].sum() - reduced.sum())
            if removed:
                masks[p] = reduced
                stats["unsupported_removed"] += removed
                for other, _ in incidence[p]:
                    if other != face and other not in queued:
                        queued.add(other)
                        pending.append(other)

    representatives = []
    positions = []
    for p, mask in enumerate(masks):
        check()
        best = {}
        keys = {}
        for i in np.flatnonzero(mask):
            i = int(i)
            key = (int(counts[p][i]), *(int(normalized[f].signatures[j][i])
                                      for f, j in incidence[p]))
            keys[i] = key
            old = best.get(key)
            if old is None or qualities[p][i] > qualities[p][old]:
                best[key] = i
        reps = np.full(len(mask), -1, dtype=np.int64)
        for i, key in keys.items():
            reps[i] = best[key]
        kept = np.array(sorted(best.values()), dtype=np.int64)
        stats["dominated_removed"] += int(mask.sum()) - len(kept)
        positions.append(position_pool.intern(kept))
        representatives.append(representative_pool.intern(reps))

    reduced_constraints = []
    roots = list(range(n))

    def root(p):
        while p != roots[p]:
            roots[p] = roots[roots[p]]
            p = roots[p]
        return p

    for constraint in normalized:
        check()
        vectors = tuple(signature_pool.intern(values[positions[p]])
                        for p, values in zip(constraint.parents, constraint.signatures))
        # With one common signature, this equality has become automatic.
        if all(len(np.unique(row)) == 1 for row in vectors):
            continue
        reduced_constraints.append(SignatureConstraint(constraint.parents, vectors))
        for p in constraint.parents[1:]:
            a, b = root(constraint.parents[0]), root(p)
            if a != b:
                roots[max(a, b)] = min(a, b)
    components = {}
    for p in range(n):
        components.setdefault(root(p), []).append(p)
    lower = sum(int(counts[p][kept].min()) for p, kept in enumerate(positions))
    upper = sum(int(counts[p][kept].max()) for p, kept in enumerate(positions))
    stats.update(output_entries=sum(map(len, positions)),
                 output_constraints=len(reduced_constraints),
                 components=len(components),
                 largest_component=max(map(len, components.values()), default=0),
                 nontrivial_components=sum(len(c) > 1 for c in components.values()),
                 count_range=[lower, upper], count_invariant=lower == upper,
                 infeasible=False, **storage_stats())
    return Reduction(positions, representatives, reduced_constraints,
                     [tuple(c) for c in components.values()], False, stats)


def remap_hint(reduction, original_positions):
    """Map a feasible incumbent to equal-boundary, no-worse representatives."""
    if original_positions is None or reduction.infeasible:
        return None
    hint = []
    for p, i in enumerate(original_positions):
        representative = int(reduction.representatives[p][i])
        if representative < 0:
            return None
        where = np.searchsorted(reduction.positions[p], representative)
        assert reduction.positions[p][where] == representative
        hint.append(int(where))
    return hint


def local_sum_upper_bound_domains(counts, qualities):
    """Choices attaining the independent-parent mean upper bound, if fixed count.

    A conforming witness using only the returned positions proves global mean
    optimality in this fixed-threshold domain. An infeasible or unresolved
    restricted solve proves no mean optimum and must not replace the original
    optimization problem. The returned bound is in rounded integer units.
    """
    positions = []
    numerator = denominator = 0
    for c, q in zip(counts, qualities):
        c, q = np.asarray(c), np.asarray(q)
        if not len(c) or c.shape != q.shape:
            raise ValueError("nonempty aligned candidate rows are required")
        if len(np.unique(c)) != 1:
            raise ValueError("independent sum bound requires invariant child count")
        maximum = max(map(int, q))
        positions.append(np.flatnonzero(q == maximum))
        numerator += maximum
        denominator += int(c[0])
    if len(counts) != len(qualities) or not denominator:
        raise ValueError("nonempty aligned parent rows are required")
    return positions, numerator, denominator
