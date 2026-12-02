"""Exact independent-parent witness probe before any global CP model.

A failed or gated deterministic witness is only a missed sufficient condition.
It never changes the original candidate domains or proves infeasibility.
"""
from itertools import combinations
from time import perf_counter


class _SkipProbe(Exception):
    pass


def try_witness(mesh, marks, pools, rows, complete, budget, conformity, engine,
                *, hint=None, max_seconds=None, max_entries=2_000_000,
                memory_growth_mb=256.):
    """Return a conforming witness attaining both independent bounds, or None.

All original pools must be complete. Counts must be constant in each full
parent domain, so maximizing the sum at the attained primary upper threshold
also maximizes the arithmetic mean. Only private probe limits are caught;
the caller's ResourceLimit propagates with its existing incumbent untouched.
"""
    started = perf_counter()
    limit = min(60., .05 * budget.remaining) if max_seconds is None else max_seconds
    initial_memory = engine.memory_mb()
    statistics = dict(parents=len(rows), solver_called=False, face_visits=0,
                      face_entries=0, matched_faces=0, automatic_faces=0,
                      data_edge_entries=0, conformity_mode=None)
    engine._trace("premodel_bound_begin", budget, max_seconds=limit,
                  max_entries=max_entries, memory_growth_mb=memory_growth_mb,
                  parents=len(rows))

    def check():
        # A private limit must never hide an already exhausted global budget.
        budget.check()
        if perf_counter() - started >= limit:
            raise _SkipProbe("private_time_limit")
        if engine.memory_mb() - initial_memory > memory_growth_mb:
            raise _SkipProbe("private_memory_limit")

    def finish(reason, result=None):
        engine._trace("premodel_bound_end", budget, reason=reason,
                      proved=result is not None, probe_seconds=perf_counter() - started,
                      **statistics)
        return result

    try:
        check()
        if not complete:
            return finish("incomplete_pools")
        if conformity != "faces":
            return finish("unsupported_conformity")
        unique = {}
        for p, row in enumerate(rows):
            if p % 128 == 0:
                check()
            if not row:
                return finish("empty_domain")
            if id(row) in unique:
                continue
            count = row[0].count
            maximum = -1
            for i, feature in enumerate(row):
                if i % 128 == 0:
                    check()
                if feature.count != count:
                    return finish("variable_child_counts")
                maximum = max(maximum, feature.minimum)
            unique[id(row)] = dict(row=row, count=count, maximum=maximum)
        threshold = min(item["maximum"] for item in unique.values())
        for item in unique.values():
            best, quality = None, -1
            for i, feature in enumerate(item["row"]):
                if i % 128 == 0:
                    check()
                if feature.minimum >= threshold and feature.quality_sum > quality:
                    best, quality = i, feature.quality_sum
            item.update(best=best, quality=quality)
        indices, maxima, counts = [], [], []
        for p, row in enumerate(rows):
            if p % 128 == 0:
                check()
            item = unique[id(row)]
            selected = item["best"]
            if hint is not None:
                old = row[hint[p]]
                if old.minimum >= threshold and old.quality_sum == item["quality"]:
                    selected = hint[p]
            indices.append(selected)
            maxima.append(item["quality"])
            counts.append(item["count"])
        total = sum(counts)
        if total > budget.limits.max_facets:
            return finish("facet_cap")
        statistics.update(unique_feature_rows=len(unique), minimum_upper_bound=threshold,
                          upper_quality_sum=sum(maxima), child_count=total)

        # Stronger, sufficient data condition: the orders restrict one global
        # cyclic order and every shared edge contracts to the same endpoint.
        # Failure here still permits the weaker face-subdivision condition.
        ranks = {v: k for k, v in enumerate(mesh.vertex_order)}
        same_order = True
        for p, facet in enumerate(mesh.facets):
            if p % 128 == 0:
                check()
            candidate = pools[p][indices[p]]
            if engine.canonical_cycle(candidate.order) != engine.canonical_cycle(engine._local_order(facet, ranks)):
                same_order = False
                break
        del ranks
        data_equal = same_order
        if same_order:
            endpoints = {}
            for p, facet in enumerate(mesh.facets):
                if p % 128 == 0:
                    check()
                candidate = pools[p][indices[p]]
                for (i, j), target in candidate.contractions.items():
                    edge = engine.pair(int(facet[i]), int(facet[j]))
                    value = int(facet[target])
                    old = endpoints.get(edge)
                    if old is not None and old != value:
                        data_equal = False
                        break
                    if old is None:
                        if len(endpoints) >= max_entries:
                            raise _SkipProbe("private_entry_limit")
                        endpoints[edge] = value
                if not data_equal:
                    break
            statistics["data_edge_entries"] = len(endpoints)
            del endpoints
        if data_equal:
            statistics["conformity_mode"] = "global_order_and_edge_contractions"
        else:
            # Compare every proper face of size >=3, including disconnected
            # links and lower-dimensional intersections. Edges agree through
            # the common marking; faces with no marked edge are unchanged.
            restrictions = engine._FaceRestrictionCache(max_entries=16384, max_symbols=262144)
            face_codes, signature_codes = {}, {}
            local_faces = tuple(face for size in range(3, mesh.dimension + 1)
                                for face in combinations(range(mesh.dimension + 1), size))
            for p, facet in enumerate(mesh.facets):
                if p % 64 == 0:
                    check()
                marked = engine._local_marks(facet, marks)
                candidate = pools[p][indices[p]]
                for local in local_faces:
                    statistics["face_visits"] += 1
                    if not any(a in local and b in local for a, b in marked):
                        statistics["automatic_faces"] += 1
                        continue
                    local = tuple(sorted(local, key=lambda i: int(facet[i])))
                    face = tuple(int(facet[i]) for i in local)
                    signature = restrictions.get(candidate.facets, local)
                    code = signature_codes.setdefault((len(local), signature), len(signature_codes))
                    old = face_codes.get(face)
                    if old is not None:
                        statistics["matched_faces"] += 1
                        if old != code:
                            return finish("nonconforming_local_maxima")
                    else:
                        if len(face_codes) >= max_entries:
                            raise _SkipProbe("private_entry_limit")
                        face_codes[face] = code
                statistics["face_entries"] = len(face_codes)
            statistics["conformity_mode"] = "every_shared_proper_face"
        check()
        result = dict(indices=indices, threshold=threshold, parent_maxima=maxima,
                      parent_counts=counts, statistics=statistics,
                      elapsed=perf_counter() - started)
        return finish("independent_bounds_attained", result)
    except _SkipProbe as exc:
        return finish(str(exc))
    except engine.ResourceLimit as exc:
        finish("global_" + str(exc))
        raise


def mean_certificate(attempt):
    """Use the already audited attained-parent-sum certificate schema."""
    maxima, counts = attempt["parent_maxima"], attempt["parent_counts"]
    numerator, denominator = sum(maxima), sum(counts)
    proof_kind = "independent_parent_sum_bound_attained"
    probe = dict(upper_quality_sum=numerator, child_count=denominator,
                 pool_proven=True, solver_status=None,
                 reason="feasible_hint_attains_bound", proof_kind=proof_kind,
                 timings=dict(total_seconds=attempt["elapsed"]),
                 statistics=dict(attempt["statistics"], hint_attains_bound=True),
                 scope="independent_parent_maxima_only")
    return dict(name="mean", objective="mean", status="BOUND_ATTAINED",
                pool_proven=True, proven=True, proof_kind=proof_kind, solver_status=None,
                domain_count_range=[denominator, denominator], domain_count_invariant=True,
                iterations=[dict(kind="independent_parent_sum_bound", status="BOUND_ATTAINED", solver_status=None)],
                value=dict(numerator=numerator, denominator=denominator),
                upper_quality_sum=numerator, parent_quality_sum_maxima=maxima,
                parent_child_counts=counts, bound_probe=probe, elapsed=attempt["elapsed"],
                minimum_threshold=attempt["threshold"], witness_source="premodel_independent_bounds")
