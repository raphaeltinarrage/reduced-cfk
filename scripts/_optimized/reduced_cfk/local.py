"""Fixed-order 2-SAT and projected enumeration using OR-Tools CP-SAT."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

from ortools.sat.python import cp_model

from .combinatorics import Pair, cfk_facets, cyclic_orders, pair, reduced_facets
from .resources import Budget, Limits, ResourceLimit


@dataclass
class LocalCandidate:
    order: tuple
    contractions: dict[Pair, int]
    facets: tuple


@dataclass
class LocalSearch:
    candidates: list[LocalCandidate]
    complete: bool
    status: str
    elapsed: float
    reason: str


def _marked_edges(d, marked):
    if not isinstance(d, int) or d < 0:
        raise ValueError("dimension must be a nonnegative integer")
    result = set()
    for a, b in marked:
        if not (0 <= a <= d and 0 <= b <= d) or a == b:
            raise ValueError("invalid marked edge")
        result.add(pair(a, b))
    return result


def _odd_cycle(facet):
    if any(a == b for a, b in facet):
        return None  # Corner facets impose no constraints.
    adjacency = {}
    for a, b in facet:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    degree = {v: len(n) for v, n in adjacency.items()}
    leaves = deque(v for v, deg in degree.items() if deg <= 1)
    removed = set()
    while leaves:
        v = leaves.popleft()
        if v in removed:
            continue
        removed.add(v)
        for w in adjacency[v] - removed:
            degree[w] -= 1
            if degree[w] == 1:
                leaves.append(w)
    remaining = set(adjacency) - removed
    neighbors = {v: adjacency[v] & remaining for v in remaining}
    if not remaining or any(len(n) != 2 for n in neighbors.values()):
        raise ArithmeticError("inner CFK graph is not unicyclic")
    start = min(remaining)
    previous, current = start, min(neighbors[start])
    cycle = [start]
    while current != start:
        cycle.append(current)
        previous, current = current, next(iter(neighbors[current] - {previous}))
    if len(cycle) % 2 != 1 or set(cycle) != remaining:
        raise ArithmeticError("inner CFK graph has no unique odd cycle")
    return tuple(cycle)


def build_model(d, marked, order, edge_allowed=None, *, model=None, x=None):
    """Build the paper's 2-SAT formula; x[a,b]=True contracts to a<b.

    ``edge_allowed`` is a predicate on two symbolic image vertices; false
    adds the corresponding forbidden-pair clause. Supplying ``model`` and
    ``x`` permits shared endpoint variables across neighboring simplices.
    """
    marked = _marked_edges(d, marked)
    source = cfk_facets(d, tuple(order))
    model = cp_model.CpModel() if model is None else model
    if x is None:
        x = {e: model.NewBoolVar(f"x_{e}") for e in combinations(range(d + 1), 2)
             if e not in marked}
    for f_index, facet in enumerate(source):
        cycle = _odd_cycle(facet)
        if cycle is None:
            continue
        y = [model.NewBoolVar(f"y_{f_index}_{i}") for i in range(len(cycle))]
        for i, a in enumerate(cycle):
            if pair(a, cycle[(i + 1) % len(cycle)]) in marked:
                model.AddBoolOr([y[i].Not(), y[(i + 1) % len(cycle)]])
            for edge in facet:
                if edge not in x or a not in edge:
                    continue
                literal = x[edge].Not() if a == edge[0] else x[edge]
                model.AddBoolOr([literal, y[i]])
                if pair(cycle[i - 1], a) in marked:
                    model.AddBoolOr([literal, y[i - 1].Not()])
    if edge_allowed is not None:
        def images(v):
            if v not in x:
                return [(v, None)]
            a, b = v
            return [((a, a), x[v]), ((b, b), x[v].Not())]

        edges = {tuple(sorted(e)) for f in source for e in combinations(f, 2)}
        for a, b in sorted(edges):
            for u, condition_u in images(a):
                for v, condition_v in images(b):
                    if u != v and not edge_allowed(u, v):
                        model.AddBoolOr([c.Not() for c in (condition_u, condition_v) if c is not None])
    return model, x


def solve_local(d, marked, orders=None, edge_allowed=None, *, max_seconds=60.,
                max_candidates=100_000, max_orders=None, deduplicate=True,
                memory_mb=2048.):
    """Enumerate admissible contractions, blocking x assignments, never y witnesses.

    ``complete`` concerns all requested orders and the chosen equivalence:
    identical output subdivisions are merged unless ``deduplicate=False``.
    The latter is required when matching order/contraction data on faces.
    """
    started = perf_counter()
    budget = Budget(Limits(seconds=max_seconds, memory_mb=memory_mb,
                           max_candidates=max_candidates, max_orders=max_orders))
    marked = _marked_edges(d, marked)
    orders = cyclic_orders(d) if orders is None else orders
    candidates, seen = [], set()

    def finish(complete, reason):
        status = ("optimal" if candidates else "infeasible") if complete else ("feasible" if candidates else "unknown")
        return LocalSearch(candidates, complete, status, perf_counter() - started, reason)

    try:
        for order_index, order in enumerate(orders):
            budget.check()
            if max_orders is not None and order_index >= max_orders:
                return finish(False, "order_limit")
            order = tuple(order)
            model, x = build_model(d, marked, order, edge_allowed)
            while True:
                budget.check()
                if len(candidates) >= max_candidates:
                    return finish(False, "candidate_limit")
                solver = cp_model.CpSolver()
                budget.configure(solver, workers=1)
                status = budget.solve(solver, model)
                if status == cp_model.INFEASIBLE:
                    break
                if status == cp_model.MODEL_INVALID:
                    raise RuntimeError(model.Validate())
                if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                    return finish(False, "solver_unknown")
                selected = {e: bool(solver.Value(v)) for e, v in x.items()}
                contractions = {e: e[0] if val else e[1] for e, val in selected.items()}
                facets = reduced_facets(d, order, contractions, marked)
                if not deduplicate or facets not in seen:
                    candidates.append(LocalCandidate(order, contractions, facets))
                    seen.add(facets)
                if deduplicate and not marked:
                    return finish(True, "unique_output")
                if not x:
                    break
                model.AddBoolOr([x[e].Not() if val else x[e] for e, val in selected.items()])
    except ResourceLimit as exc:
        return finish(False, str(exc))
    return finish(True, "exhausted")
