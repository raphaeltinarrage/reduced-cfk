"""Exact Boolean feasibility encoding of prepared primary-threshold domains.

This encoder has no objective. Child counts may vary between candidates; the
global facet cap is enforced independently of the face-signature equalities.
"""
from dataclasses import dataclass

from ortools.sat.python import cp_model


class UnsupportedCountRange(ValueError):
    """The native linear cap cannot safely represent these coefficients."""


@dataclass
class OneHotPrimary:
    model: object
    choices: list
    statistics: dict

    def set_hint(self, indices, check=lambda: None):
        if indices is not None and (len(indices) != len(self.choices) or
                any(not 0 <= k < len(row) for row, k in zip(self.choices, indices))):
            raise ValueError("hint positions must match the compact candidate rows")
        self.model.ClearHints()
        if indices is not None:
            for row, chosen in zip(self.choices, indices):
                check()
                for k, variable in enumerate(row):
                    if k % 1024 == 0:
                        check()
                    self.model.AddHint(variable, int(k == chosen))

    def selected(self, solution):
        result = []
        for row in self.choices:
            selected = [k for k, variable in enumerate(row) if solution.Value(variable)]
            if len(selected) != 1:
                raise ArithmeticError("one-hot witness does not select exactly one candidate")
            result.append(selected[0])
        return result


def build(rows, constraints, *, max_facets, infeasible=False, hint=None,
          check=lambda: None):
    """Encode exactly the supplied compact choices, including arbitrary marks.

The caller supplies all required shared proper-face constraints. A star of
signature-indicator equalities handles any number of incident parents. The
native range guard is conservative; callers may use the ordinary exact model
if it rejects exceptionally large counts.
"""
    check()
    if not rows or any(not row for row in rows):
        raise ValueError("nonempty parent candidate rows required")
    summaries = {}
    for row in rows:
        if id(row) in summaries:
            continue
        check()
        counts = tuple(int(feature.count) for feature in row)
        if any(c <= 0 for c in counts):
            raise ValueError("positive candidate child counts required")
        low, high = min(counts), max(counts)
        summaries[id(row)] = (row, counts, low, high, sum(c - low for c in counts))
    lower = sum(summaries[id(row)][2] for row in rows)
    upper = sum(summaries[id(row)][3] for row in rows)
    cap_needed = lower <= max_facets < upper
    if cap_needed:
        coefficient_total = sum(summaries[id(row)][4] for row in rows)
        if coefficient_total >= 2**62 or max_facets - lower >= 2**62:
            raise UnsupportedCountRange("one-hot count coefficient range exceeds CP-SAT guard")
    model = cp_model.CpModel()
    choices = []
    for p, row in enumerate(rows):
        check()
        variables = []
        for k in range(len(row)):
            if k % 1024 == 0:
                check()
            variables.append(model.NewBoolVar(f"candidate_{p}_{k}"))
        model.AddExactlyOne(variables)
        choices.append(variables)
    if infeasible or lower > max_facets:
        model.AddBoolOr([])
    elif cap_needed:
        variables, coefficients = [], []
        for row, selection in zip(rows, choices):
            check()
            _, counts, low, _, _ = summaries[id(row)]
            for variable, count in zip(selection, counts):
                if count != low:
                    variables.append(variable)
                    coefficients.append(count - low)
        model.Add(cp_model.LinearExpr.WeightedSum(variables, coefficients) <= max_facets - lower)
        del variables, coefficients

    equations = terms = 0
    if not infeasible and lower <= max_facets:
        for constraint in constraints:
            check()
            if len(set(constraint.parents)) != len(constraint.parents):
                raise ValueError("a parent cannot occur twice in one face constraint")
            if len(constraint.parents) != len(constraint.signatures):
                raise ValueError("face parent/signature rows must align")
            groups = []
            for p, vector in zip(constraint.parents, constraint.signatures):
                if not 0 <= p < len(rows) or len(vector) != len(rows[p]):
                    raise ValueError("face signature vector must match its parent domain")
                by_signature = {}
                for k, signature in enumerate(vector):
                    if k % 1024 == 0:
                        check()
                    by_signature.setdefault(int(signature), []).append(choices[p][k])
                groups.append(by_signature)
            if len(groups) < 2:
                continue
            reference = groups[0]
            for other in groups[1:]:
                for signature in sorted(reference.keys() | other.keys()):
                    left, right = reference.get(signature, ()), other.get(signature, ())
                    model.Add(sum(left) == sum(right))
                    equations += 1
                    terms += len(left) + len(right)
    statistics = dict(parents=len(rows), candidate_booleans=sum(map(len, choices)),
                      exactly_one_constraints=len(rows), signature_equalities=equations,
                      signature_linear_terms=terms, domain_count_range=[lower, upper],
                      count_cap_modeled=cap_needed, explicit_infeasible=bool(infeasible or lower > max_facets),
                      variables=len(model.Proto().variables), constraints=len(model.Proto().constraints),
                      unique_feature_rows=len(summaries))
    result = OneHotPrimary(model, choices, statistics)
    result.set_hint(hint, check)
    return result
