"""Symbolic CFK templates and the manuscript's independent graph criterion."""
from functools import lru_cache
from itertools import permutations, product
from operator import index

Pair = tuple[int, int]


def pair(i, j):
    return (min(i, j), max(i, j))


def canonical_cycle(order):
    order = tuple(order)
    if not order or len(set(order)) != len(order):
        raise ValueError("order must contain distinct labels")
    k = order.index(min(order))
    forward = order[k:] + order[:k]
    return min(forward, (forward[0],) + forward[:0:-1])


def cyclic_orders(d):
    """Generate orders modulo rotations and reversal (d!/2 for d >= 2)."""
    d = index(d)
    if d < 0:
        raise ValueError("dimension must be nonnegative")
    for tail in permutations(range(1, d + 1)):
        if tail <= tail[::-1]:
            yield (0,) + tail


@lru_cache(maxsize=32)
def _template(d):
    facets = []
    for word in product((0, 1), repeat=d):
        i, j = 0, word.count(0)
        path = [(i, j)]
        for bit in word:
            i += bit == 0
            j += bit == 1
            path.append((i, j))
        facets.append(tuple(sorted(path)))
    return tuple(sorted(facets))


def cfk_facets(d, order=None):
    """The 2**d CFK facets; (i,i) is vertex i and (i,j) a midpoint."""
    d = index(d)
    if d < 0:
        raise ValueError("dimension must be nonnegative")
    order = tuple(range(d + 1)) if order is None else tuple(order)
    if sorted(order) != list(range(d + 1)):
        raise ValueError("order must permute 0,...,d")
    return tuple(sorted(tuple(sorted(pair(order[i], order[j]) for i, j in f))
                        for f in _template(d)))


def graph_components(symbols, d):
    """Yield (vertex set, edge count, contains odd cycle) per used component."""
    symbols = tuple(symbols)
    adjacency = [[] for _ in range(d + 1)]
    for i, j in symbols:
        if not 0 <= i <= j <= d:
            raise ValueError("invalid midpoint symbol")
        adjacency[i].append(j)
        if i != j:
            adjacency[j].append(i)
    visited = set()
    for root in range(d + 1):
        if root in visited or not adjacency[root]:
            continue
        stack, color, vertices, odd = [root], {root: 0}, set(), False
        while stack:
            v = stack.pop()
            if v in vertices:
                continue
            vertices.add(v)
            for w in adjacency[v]:
                if w not in color:
                    color[w] = 1 - color[v]
                    stack.append(w)
                elif color[w] == color[v]:
                    odd = True
        visited.update(vertices)
        yield vertices, sum(i in vertices for i, _ in symbols), odd


def graph_independent(symbols, d):
    """Affine independence via trees and odd unicyclic components."""
    symbols = tuple(symbols)
    if len(set(symbols)) != len(symbols):
        return False
    return all(n < len(v) or (n == len(v) and odd)
               for v, n, odd in graph_components(symbols, d))


def reduced_facets(d, order, contractions, marked):
    """Apply simultaneous contractions, validating EVERY source-facet image.

    Raise ValueError for invalid contraction data. Collapsed images are checked
    before retaining the unique full-dimensional children.
    """
    marked = {pair(*e) for e in marked}
    expected = {(i, j) for i in range(d + 1) for j in range(i + 1, d + 1)}
    if not marked <= expected or set(contractions) != expected - marked:
        raise ValueError("contractions must specify exactly the unmarked edges")
    if any(v not in e for e, v in contractions.items()):
        raise ValueError("a midpoint must contract to one of its endpoints")
    image = {e: (v, v) for e, v in contractions.items()}
    children = set()
    for facet in cfk_facets(d, order):
        child = tuple(sorted({image.get(v, v) for v in facet}))
        if not graph_independent(child, d):
            raise ValueError(f"inadmissible contraction: source {facet}, image {child}")
        if len(child) == d + 1:
            children.add(child)
    # Independent integer conservation identity from the determinant formula.
    if sum(2 ** (sum(1 for _ in graph_components(f, d)) - 1)
           for f in children) != 2**d:
        raise ArithmeticError("reduced subdivision fails volume conservation")
    return tuple(sorted(children))


def face_signature(facets, face):
    """Canonical maximal simplices of the induced subdivision on a face."""
    face = frozenset(face)
    parts = {frozenset(v for v in f if v[0] in face and v[1] in face)
             for f in facets}
    parts.discard(frozenset())
    return tuple(sorted(tuple(sorted(f)) for f in parts
                        if not any(f < g for g in parts)))
