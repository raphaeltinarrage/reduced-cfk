"""Per-search candidate-pool and feature reuse for the research source copy."""
from collections import OrderedDict
import os

from features.prototype import ExactOperationCache, as_features, compile_family, evaluate_pool


class PoolEvaluator:
    def __init__(self):
        self.mode = os.environ.get("REDUCED_CFK_SCORING", "cached")
        self.families = {}
        self.adapters = {}
        self.calls = 0

    def candidates(self, local, seed, conformity, same):
        # Exhaustive faces-mode families contain the admissible seed's output
        # subdivision, although a different witness may represent that output.
        # Preserve the baseline's explicit seed insertion for partial/data pools.
        if local.complete and conformity == "faces":
            key = id(local)
            found = self.families.get(key)
            if found is not None:
                assert found[0] is local
                return found[1]
            candidates = tuple(local.candidates)
            self.families[key] = (local, candidates)
            return candidates
        candidates = list(local.candidates)
        if seed is not None and not any(same(c, seed, conformity) for c in candidates):
            candidates.append(seed)
        return tuple(candidates)

    def score(self, points, candidates, budget):
        self.calls += 1
        key = id(candidates)
        entry = self.adapters.get(key)
        if entry is None:
            compiled = compile_family(candidates)
            cache = ExactOperationCache(compiled, max_bytes=8 * 1024**2)
            entry = (candidates, compiled, cache, OrderedDict(), {})
            self.adapters[key] = entry
        else:
            assert entry[0] is candidates
        _, compiled, cache, rows_by_id, tables = entry
        array = (cache.evaluate(points, budget_check=budget.check) if self.mode == "cached"
                 else evaluate_pool(points, compiled, budget_check=budget.check))
        # Reuse immutable Python feature tuples too; sharing only the NumPy
        # evaluation result would still duplicate a large object table per parent.
        old = rows_by_id.get(id(array))
        if old is not None:
            assert old[0] is array
            rows_by_id.move_to_end(id(array))
            return old[1]
        value_key = (array.shape, array.tobytes())
        rows = tables.get(value_key)
        if rows is None:
            rows = tuple(as_features(array))
            tables[value_key] = rows
        rows_by_id[id(array)] = (array, rows)
        while len(rows_by_id) > 128:
            rows_by_id.popitem(last=False)
        return rows

    def statistics(self):
        caches = [entry[2] for entry in self.adapters.values()]
        return dict(mode=self.mode, calls=self.calls, families=len(self.adapters),
                    hits=sum(cache.hits for cache in caches),
                    misses=sum(cache.misses for cache in caches),
                    cached_array_bytes=sum(cache.bytes for cache in caches),
                    compiled_array_bytes=sum(entry[1].array_bytes for entry in self.adapters.values()),
                    unique_feature_tables=sum(len(entry[4]) for entry in self.adapters.values()),
                    unique_feature_entries=sum(sum(len(row) for row in entry[4].values())
                                               for entry in self.adapters.values()))
