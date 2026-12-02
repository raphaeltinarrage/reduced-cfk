"""Research-only relabeling of complete bipartite marked-edge local pools.

This changes neither admissibility nor the candidate family. OR-Tools still
enumerates the canonical problem. General markings and non-free/faces modes
are explicitly delegated to the original solver.
"""
from __future__ import annotations

from collections import OrderedDict
from itertools import combinations
from time import perf_counter

from reduced_cfk.combinatorics import canonical_cycle, pair
from reduced_cfk.local import LocalCandidate, LocalSearch, _marked_edges, solve_local


def canonical_cut(d, marked):
    """Return (small block size, canonical-to-original labels), or None.

    Testing every pair is essential: a merely bipartite subgraph is not the
    complete sign-changing marking and must not enter this cache.
    """
    marked = _marked_edges(d, marked)
    if not marked:
        return None
    a = tuple(i for i in range(d + 1) if i == 0 or (0, i) not in marked)
    b = tuple(i for i in range(d + 1) if i not in a)
    if marked != {pair(i, j) for i in a for j in b}:
        return None
    if (len(a), a) > (len(b), b):
        a, b = b, a
    return len(a), a + b


def relabel_candidate(candidate, mapping):
    """Normalize symbolic storage exactly as reduced_facets does."""
    order = canonical_cycle(tuple(mapping[i] for i in candidate.order))
    contractions = {pair(mapping[i], mapping[j]): mapping[target]
                    for (i, j), target in candidate.contractions.items()}
    facets = tuple(sorted(tuple(sorted(pair(mapping[i], mapping[j])
                                       for i, j in child))
                          for child in candidate.facets))
    return LocalCandidate(order, contractions, facets)


class CanonicalCutPools:
    """Cache complete canonical OR-Tools pools, then relabel exact witnesses.

    Pool completeness is never inferred from candidate counts. An incomplete
    canonical solve may supply valid relabeled candidates, marked incomplete;
    it is not cached. Geometry predicates, fixed orders, data conformity, and
    order caps keep the original solver path. Caller-owned Budget.check can be
    supplied to keep mapping interruptible.
    """

    def __init__(self, max_entries=16, solver=solve_local):
        self.max_entries = int(max_entries)
        self.solver = solver
        self.complete_pools = OrderedDict()
        self.last_info = None

    def solve(self, d, marked, orders=None, edge_allowed=None, *,
              max_seconds=60., max_candidates=100_000, max_orders=None,
              deduplicate=True, memory_mb=2048., budget_check=None):
        started = perf_counter()
        marked = _marked_edges(d, marked)
        kwargs = dict(orders=orders, edge_allowed=edge_allowed, max_seconds=max_seconds,
                      max_candidates=max_candidates, max_orders=max_orders,
                      deduplicate=deduplicate, memory_mb=memory_mb)
        cut = canonical_cut(d, marked)
        eligible = (cut is not None and orders is None and edge_allowed is None
                    and deduplicate and max_orders is None)
        if not eligible:
            self.last_info = {"kind": "original_solver", "eligible": False}
            return self.solver(d, marked, **kwargs)
        small, mapping = cut
        key = (d, small)
        canonical = [(i, j) for i, j in combinations(range(d + 1), 2)
                     if (i < small) != (j < small)]
        cached = self.complete_pools.get(key)
        # A cached family larger than the requested candidate cap must not
        # silently relax the caller's resource constraint.
        if cached is not None and len(cached.candidates) > max_candidates:
            self.last_info = {"kind": "original_solver", "eligible": True,
                              "reason": "cached_family_exceeds_candidate_cap"}
            return self.solver(d, marked, **kwargs)
        hit = cached is not None
        if hit:
            local = cached
            self.complete_pools.move_to_end(key)
        else:
            local = self.solver(d, canonical, **kwargs)
            if local.complete and self.max_entries > 0:
                if len(self.complete_pools) >= self.max_entries:
                    self.complete_pools.popitem(last=False)
                self.complete_pools[key] = local
        mapped = []
        complete, reason = local.complete, local.reason
        for i, candidate in enumerate(local.candidates):
            if i % 128 == 0:
                if budget_check is not None:
                    budget_check()
                if perf_counter() - started >= max_seconds:
                    complete, reason = False, "time_limit"
                    break
            mapped.append(relabel_candidate(candidate, mapping))
        status = ("optimal" if mapped else "infeasible") if complete else (
            "feasible" if mapped else "unknown")
        self.last_info = {"kind": "canonical_cut", "eligible": True,
                          "canonical_block_size": small, "mapping": list(mapping),
                          "cache_hit": hit, "canonical_complete": local.complete,
                          "canonical_candidate_count": len(local.candidates),
                          "returned_complete": complete, "returned_count": len(mapped)}
        return LocalSearch(mapped, complete, status, perf_counter() - started, reason)
