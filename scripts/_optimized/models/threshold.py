"""Equivalent threshold-model experiment with reusable boundary signatures."""
import os
import weakref
from dataclasses import dataclass

import numpy as np
from ortools.sat.python import cp_model

from reduced_cfk.combinatorics import face_signature, pair
from solver.domain_reduction import SignatureConstraint, reduce_domains, remap_hint


def _shared_coefficients(rows, check):
    """Keep coefficient storage proportional to distinct immutable feature rows.

    The reducer only reads these int64 arrays, so its np.asarray conversions
    preserve sharing instead of expanding a Python list and an array per parent.
    All input rows remain alive while their identities are used as cache keys.
    """
    known, counts, qualities = {}, [], []
    for p, row in enumerate(rows):
        if p % 128 == 0:
            check()
        key = id(row)
        old = known.get(key)
        if old is None:
            c = np.fromiter((f.count for f in row), dtype=np.int64, count=len(row))
            q = np.fromiter((f.quality_sum for f in row), dtype=np.int64, count=len(row))
            c.flags.writeable = q.flags.writeable = False
            old = known[key] = (c, q)
        counts.append(old[0])
        qualities.append(old[1])
    statistics = dict(unique_coefficient_rows=len(known),
                      coefficient_array_bytes=sum(c.nbytes + q.nbytes for c, q in known.values()),
                      logical_coefficient_entries=sum(map(len, rows)))
    return counts, qualities, statistics


def _select_shared(rows, positions, check):
    """Share selections of the same row by the same retained-index array.

    The reducer interns immutable index arrays with equal contents. Identity is
    enough here, avoiding another retained copy of every array's bytes. If its
    bounded interning cache is full, an unshared selection remains exact.
    """
    selected, known = [], {}
    for p, (row, kept) in enumerate(zip(rows, positions)):
        if p % 128 == 0:
            check()
        key = (id(row), id(kept))
        old = known.get(key)
        if old is None:
            old = tuple(row[i] for i in kept)
            known[key] = old
        selected.append(old)
    return selected


def _model_shape(model):
    """Cheap diagnostics; never serialize a large model solely to measure it."""
    proto = model.Proto()
    size = getattr(proto, "ByteSize", None)
    return dict(model_variables=len(proto.variables), model_constraints=len(proto.constraints),
                serialized_bytes=size() if callable(size) else None,
                serialized_bytes_available=callable(size))


class SignatureMapEmitter:
    """Emit each repeated deterministic parent/signature map only once.

    A parent has one choice variable for this model. If two incident faces use
    the same immutable vector of global signature codes, their target variables
    must have equal values. Reusing the first map plus that equality is exact.
    Retaining the array reference prevents identity reuse; the cache cap affects
    only sharing, never the constraints admitted to the model.
    """
    def __init__(self, model, mode, max_cache_entries=131072):
        self.model = model
        self.mode = mode
        self.max_cache_entries = max_cache_entries
        self.known = {}
        self.emitted = self.hits = self.entries = self.reused_entries = 0

    def add(self, parent, variable, shared, vector):
        key = (parent, id(vector))
        old = self.known.get(key)
        if old is not None:
            assert old[0] is vector
            self.model.Add(shared == old[1])
            self.hits += 1
            self.reused_entries += len(vector)
            return
        if self.mode == "element":
            self.model.AddElement(variable, vector.tolist(), shared)
        else:
            # The 9.15 native table binding needs a concrete sequence despite
            # the Python iterable annotation.
            self.model.AddAllowedAssignments([variable, shared], list(enumerate(map(int, vector))))
        self.emitted += 1
        self.entries += len(vector)
        if len(self.known) < self.max_cache_entries:
            self.known[key] = (vector, shared)

    def statistics(self):
        return dict(signature_maps_emitted=self.emitted, signature_map_reuse_hits=self.hits,
                    emitted_signature_entries=self.entries,
                    reused_signature_entries=self.reused_entries,
                    signature_map_cache_entries=len(self.known),
                    signature_map_cache_limit=self.max_cache_entries)


class BoundaryCache:
    def __init__(self):
        self.codes = {}
        self.restrictions = {}
        self.vectors = {}
        self.evaluations = 0

    def vector(self, pool, local_face, active, check):
        key = (id(pool), local_face, active)
        old = self.vectors.get(key)
        if old is not None:
            assert old[0] is pool
            return old[1]
        positions = {v: k for k, v in enumerate(local_face)}
        result = []
        for at, i in enumerate(active):
            if at % 128 == 0:
                check()
            facets = pool[i].facets
            rkey = (id(facets), local_face)
            entry = self.restrictions.get(rkey)
            if entry is None:
                signature = tuple(sorted(tuple(sorted(pair(positions[a], positions[b]) for a, b in child))
                                         for child in face_signature(facets, local_face)))
                code = self.codes.setdefault((len(local_face), signature), len(self.codes))
                self.restrictions[rkey] = (facets, code)
                self.evaluations += 1
            else:
                assert entry[0] is facets
                code = entry[1]
            result.append(code)
        vector = np.asarray(result, dtype=np.int64)
        vector.flags.writeable = False
        self.vectors[key] = (pool, vector)
        return vector


class ActiveDomains(list):
    def __init__(self, base, reduction, check=lambda: None):
        self.base = base
        self.reduction = reduction
        super().__init__(_select_shared(base, reduction.positions, check))

    def compact_indices(self, original):
        if original is None:
            return None
        try:
            positions = [ids.index(k) for ids, k in zip(self.base, original)]
        except ValueError:
            return None
        return remap_hint(self.reduction, positions)


@dataclass
class PreparedDomains:
    compact: list
    active: list
    constraints: list
    reduction: object
    mode: str

    @property
    def infeasible(self):
        return self.reduction is not None and self.reduction.infeasible


class Builder:
    def __init__(self, mesh, marks, pools, budget, engine):
        self.mesh = weakref.ref(mesh)
        self.pools = pools
        self.restrictions = BoundaryCache()
        groups = engine._shared_faces(mesh, "faces", budget=budget, marked=marks)
        self.faces = list(engine._essential_face_constraints(groups, budget=budget))
        engine._trace("face_plan_done", budget, shared_faces=len(groups), essential_faces=len(self.faces))

    def prepare(self, mesh, marks, pools, rows, threshold, budget, engine):
        cache = {}
        active, compact = [], []
        for p, row in enumerate(rows):
            if p % 128 == 0:
                budget.check()
            old = cache.get(id(row))
            if old is None:
                ids = tuple(i for i, f in enumerate(row) if f.minimum >= threshold)
                selected = tuple(row[i] for i in ids)
                cache[id(row)] = row, ids, selected
            else:
                assert old[0] is row
                _, ids, selected = old
            if not ids:
                raise ValueError("Threshold exceeds a parent-local maximum")
            active.append(ids)
            compact.append(selected)
        del cache
        engine._trace("threshold_domains_filtered", budget, threshold=threshold,
                      active_entries=sum(map(len, active)),
                      unique_active_rows=len({id(row) for row in active}),
                      unique_feature_rows=len({id(row) for row in compact}))
        constraints = []
        for face, parents in self.faces:
            budget.check()
            vectors = []
            for p in parents:
                inverse = {int(v): i for i, v in enumerate(mesh.facets[p])}
                local_face = tuple(inverse[v] for v in face)
                vectors.append(self.restrictions.vector(pools[p], local_face, active[p], budget.check))
            if any(np.any(v != vectors[0][0]) for v in vectors):
                constraints.append(SignatureConstraint(tuple(parents), tuple(vectors)))
        engine._trace("boundary_signatures_done", budget,
                      signature_evaluations=self.restrictions.evaluations,
                      signature_codes=len(self.restrictions.codes), constrained_faces=len(constraints))
        mode = os.environ.get("REDUCED_CFK_MODEL", "element")
        reduction = None
        if mode in ("reduced", "element"):
            counts, qualities, coefficient_statistics = _shared_coefficients(compact, budget.check)
            engine._trace("threshold_coefficients_ready", budget, **coefficient_statistics)
            reduction = reduce_domains(counts, qualities, constraints, check=budget.check)
            del counts, qualities
            engine._trace("domain_reduction_done", budget, **reduction.statistics)
            if not reduction.infeasible:
                active = ActiveDomains(active, reduction, budget.check)
                compact = _select_shared(compact, reduction.positions, budget.check)
                constraints = reduction.constraints
        engine._trace("threshold_domains_materialized", budget,
                      active_entries=sum(map(len, active)),
                      unique_active_rows=len({id(row) for row in active}),
                      unique_feature_rows=len({id(row) for row in compact}))
        budget.check()
        return PreparedDomains(compact, active, constraints, reduction, mode)

    def build(self, mesh, marks, pools, rows, threshold, budget, engine):
        prepared = self.prepare(mesh, marks, pools, rows, threshold, budget, engine)
        return self.encode(prepared, threshold, budget, engine)

    def encode(self, prepared, threshold, budget, engine):
        compact, active = prepared.compact, prepared.active
        constraints, reduction, mode = prepared.constraints, prepared.reduction, prepared.mode
        budget.check()
        model = cp_model.CpModel()
        variables = []
        for p, row in enumerate(compact):
            if p % 128 == 0:
                budget.check()
            variables.append(model.NewIntVar(0, len(row) - 1, f"choice_{p}"))
        engine._trace("threshold_variables_ready", budget, **_model_shape(model))
        emission_statistics = {}
        if reduction is not None and reduction.infeasible:
            model.AddBoolOr([])
        else:
            bounds = {}
            upper_count = 0
            for p, row in enumerate(compact):
                if p % 128 == 0:
                    budget.check()
                key = id(row)
                if key not in bounds:
                    bounds[key] = min(f.count for f in row), max(f.count for f in row)
                upper_count += bounds[key][1]
            if upper_count > budget.limits.max_facets:
                terms = []
                for p, row in enumerate(compact):
                    budget.check()
                    count = model.NewIntVar(*bounds[id(row)], f"count_{p}")
                    model.AddElement(variables[p], [f.count for f in row], count)
                    terms.append(count)
                model.Add(sum(terms) <= budget.limits.max_facets)
                del terms
            del bounds
            engine._trace("threshold_count_cap_ready", budget, upper_child_count=upper_count,
                          count_cap_modeled=upper_count > budget.limits.max_facets, **_model_shape(model))
            emitted_faces = 0
            emitter = SignatureMapEmitter(model, mode)
            try:
                for f, constraint in enumerate(constraints):
                    budget.check()
                    ids = sorted({int(i) for v in constraint.signatures for i in v})
                    shared = model.NewIntVarFromDomain(cp_model.Domain.FromValues(ids), f"face_{f}")
                    for p, vector in zip(constraint.parents, constraint.signatures):
                        emitter.add(p, variables[p], shared, vector)
                    emitted_faces += 1
                    if emitted_faces % 256 == 0:
                        engine._trace("threshold_model_progress", budget,
                                      emitted_faces=emitted_faces, total_faces=len(constraints),
                                      **emitter.statistics(), **_model_shape(model))
            except engine.ResourceLimit as exc:
                engine._trace("threshold_model_interrupted", budget, reason=str(exc),
                              phase="face_constraints", emitted_faces=emitted_faces,
                              total_faces=len(constraints), **emitter.statistics(), **_model_shape(model))
                raise
            emission_statistics = emitter.statistics()
            del emitter
        model.research_constraints = constraints
        model.research_components = None if reduction is None else reduction.components
        engine._trace("threshold_preparation_done", budget, threshold=threshold,
                      active_entries=sum(map(len, active)), signature_evaluations=self.restrictions.evaluations,
                      constrained_faces=len(constraints), model_variant=mode, **emission_statistics)
        budget.check()
        return model, variables, compact, active


_builder = None


def build(mesh, marks, pools, rows, threshold, budget, conformity, engine):
    global _builder
    if conformity != "faces":
        return engine._threshold_model_baseline(mesh, marks, pools, rows, threshold, budget, conformity)
    engine._trace("threshold_preparation_begin", budget, threshold=threshold)
    if _builder is None or _builder.mesh() is not mesh or _builder.pools is not pools:
        _builder = None
        _builder = Builder(mesh, marks, pools, budget, engine)
    return _builder.build(mesh, marks, pools, rows, threshold, budget, engine)


def prepare(mesh, marks, pools, rows, threshold, budget, engine):
    """Prepare the same exact face-equality domains without a native encoding."""
    global _builder
    mode = os.environ.get("REDUCED_CFK_MODEL", "element")
    if mode not in ("baseline", "cached", "reduced", "element"):
        raise ValueError(f"unknown research threshold-model mode: {mode}")
    engine._trace("threshold_preparation_begin", budget, threshold=threshold,
                  primary_encoding="one-hot")
    if _builder is None or _builder.mesh() is not mesh or _builder.pools is not pools:
        _builder = None
        _builder = Builder(mesh, marks, pools, budget, engine)
    return _builder.prepare(mesh, marks, pools, rows, threshold, budget, engine)


def encode_prepared(prepared, threshold, budget, engine):
    """Exact ordinary encoder, used only if a native arithmetic guard rejects."""
    if _builder is None:
        raise RuntimeError("prepared threshold builder was released")
    return _builder.encode(prepared, threshold, budget, engine)


def clear():
    global _builder
    _builder = None
