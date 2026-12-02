"""Recognize the manuscript's guaranteed-feasible marking families."""
from functools import lru_cache
from itertools import combinations


@lru_cache(maxsize=4096)
def _families(d, marked):
    marked = set(marked)
    edges = set(combinations(range(d + 1), 2))
    families = []
    if not marked:
        families.append("empty")
    if marked == edges:
        families.append("full")
    for mask in range(1 << (d + 1)):
        subset = {i for i in range(d + 1) if mask & (1 << i)}
        if "bicoloring" not in families and marked == {e for e in edges if (e[0] in subset) != (e[1] in subset)}:
            families.append("bicoloring")
        if "blue" not in families and marked == {e for e in edges if set(e) & subset}:
            families.append("blue")
        if "orange" not in families and marked == {e for e in edges if not set(e) & subset}:
            families.append("orange")
    return tuple(sorted(families)) or ("other",)


def marking_families(d, marked):
    """Return all matching families; labels may overlap (e.g. empty/full)."""
    return _families(d, tuple(sorted(tuple(sorted(map(int, e))) for e in set(map(tuple, marked)))))


def marking_histogram(mesh, marked):
    """Counts of local edge masks and overlapping marking-family membership."""
    marks = set(map(tuple, marked))
    masks, families = {}, {}
    edges = list(combinations(range(mesh.dimension + 1), 2))
    for facet in mesh.facets:
        local = tuple(e for e in edges if tuple(facet[list(e)]) in marks)
        mask = sum(1 << k for k, e in enumerate(edges) if e in local)
        masks[str(mask)] = masks.get(str(mask), 0) + 1
        for family in marking_families(mesh.dimension, local):
            families[family] = families.get(family, 0) + 1
    return {"marked_masks": masks, "marking_families": families}
