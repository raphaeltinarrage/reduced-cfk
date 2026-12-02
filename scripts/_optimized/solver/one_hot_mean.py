"""Standalone exact one-hot mean model for fixed-count threshold domains.

No engine integration. Candidate positions and SignatureConstraint vectors must
refer to the same already-thresholded/reduced rows. Primary optimality and pool
completeness remain the caller's separate proof obligations.
"""
from dataclasses import dataclass
from math import gcd

from ortools.sat.python import cp_model


@dataclass
class OneHotMean:
    model: object
    choices: list
    objective_offset: int
    objective_divisor: int
    child_count: int
    statistics: dict

    def set_hint(self, indices, *, check=lambda: None):
        if indices is not None and (len(indices) != len(self.choices)
                or any(not 0 <= k < len(row) for row,k in zip(self.choices,indices))):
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


def build(rows, constraints, *, max_facets, hint=None, check=lambda: None):
    """Encode exact choices and equality of signature indicators on all faces.

The objective is sum of rounded child qualities, shifted and divided by an
exact common gcd. Its maximizers equal the mean maximizers only when the child
count is constant in each parent row; other inputs are rejected explicitly.
Python integers are used for arithmetic before the CP-SAT range guard.
"""
    check()
    if not rows or any(not row for row in rows):
        raise ValueError("nonempty parent candidate rows required")
    summaries = {}
    divisor = 0
    for row in rows:
        if id(row) in summaries:
            continue
        check()
        count = int(row[0].count)
        if count <= 0 or any(int(f.count) != count for f in row):
            raise ValueError("one-hot mean requires positive invariant child counts")
        qualities = tuple(int(f.quality_sum) for f in row)
        minimum, maximum = min(qualities), max(qualities)
        for q in qualities:
            divisor = gcd(divisor, q - minimum)
        summaries[id(row)] = (row, count, qualities, minimum, maximum)
    count = sum(summaries[id(row)][1] for row in rows)
    divisor = max(1, divisor)
    offset = sum(summaries[id(row)][3] for row in rows)
    upper = sum((summaries[id(row)][4] - summaries[id(row)][3]) // divisor for row in rows)
    if upper >= 2**62:
        raise ValueError("integer objective range exceeds the existing CP-SAT guard")
    # CP-SAT also checks the sum of all positive objective coefficients without
    # relying on exactly-one constraints. Reject unsupported extreme arithmetic
    # explicitly instead of producing MODEL_INVALID for an otherwise safe sum.
    row_coefficient_totals = {key: sum(q - summary[3] for q in summary[2]) // divisor
                              for key, summary in summaries.items()}
    coefficient_total = sum(row_coefficient_totals[id(row)] for row in rows)
    if coefficient_total >= 2**62:
        raise ValueError("one-hot coefficient total exceeds the CP-SAT guard")
    model = cp_model.CpModel()
    variables = []
    for p,row in enumerate(rows):
        check()
        choices = [model.NewBoolVar(f"candidate_{p}_{k}") for k in range(len(row))]
        model.AddExactlyOne(choices)
        variables.append(choices)
    if count > max_facets:
        model.AddBoolOr([])

    equations = terms = 0
    for face, constraint in enumerate(constraints):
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
                by_signature.setdefault(int(signature), []).append(variables[p][k])
            groups.append(by_signature)
        if len(groups) < 2:
            continue
        # A star of equalities is sufficient for arbitrary face incidence.
        reference = groups[0]
        for other in groups[1:]:
            for signature in sorted(reference.keys() | other.keys()):
                left, right = reference.get(signature, ()), other.get(signature, ())
                model.Add(sum(left) == sum(right))
                equations += 1
                terms += len(left) + len(right)

    coefficient_cache = {}
    objective_variables, objective_coefficients = [], []
    for p,row in enumerate(rows):
        check()
        key = id(row)
        if key not in coefficient_cache:
            _, _, quality, center, _ = summaries[key]
            coefficient_cache[key] = tuple((q - center) // divisor for q in quality)
        for variable, coefficient in zip(variables[p], coefficient_cache[key]):
            if coefficient:
                objective_variables.append(variable)
                objective_coefficients.append(coefficient)
    model.Maximize(cp_model.LinearExpr.WeightedSum(objective_variables, objective_coefficients))
    objective_nonzero_terms = len(objective_variables)
    del objective_variables, objective_coefficients, coefficient_cache
    stats = dict(parents=len(rows), candidate_booleans=sum(map(len,variables)),
                 exactly_one_constraints=len(rows), signature_equalities=equations,
                 signature_linear_terms=terms, objective_nonzero_terms=objective_nonzero_terms,
                 variables=len(model.Proto().variables), constraints=len(model.Proto().constraints),
                 objective_offset=offset, objective_divisor=divisor,
                 independent_normalized_upper_bound=upper, child_count=count,
                 unique_feature_rows=len(summaries))
    result = OneHotMean(model,variables,offset,divisor,count,stats)
    result.set_hint(hint, check=check)
    return result
