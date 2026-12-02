"""Portable input/output and bounded measurements for the paper scripts."""
from pathlib import Path
import csv
import hashlib
import json
from itertools import combinations

HERE = Path(__file__).resolve().parent
METHODS = {"reduced": "Reduced CFK", "grande": "Grande red-green"}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_rows(root):
    with (Path(root) / 'data/measurements.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for key in ('dimension', 'iteration', 'facets'):
            r[key] = int(r[key])
        for key in ('minimum', 'mean', 'max_crossed_edge_length'):
            r[key] = float(r[key])
    return rows


def write_rows(root, rows):
    path = Path(root) / 'data/measurements.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def measure(points, facets, surface, zero_tolerance=1e-14):
    """Full mesh statistics; no global edge array or full geometric tensor."""
    import numpy as np
    from reduced_cfk.quality import rms_fatness, volumes
    values = surface(points)
    if not np.isfinite(values).all() or np.any(abs(values) <= zero_tolerance):
        raise ValueError('Nonfinite or near-zero nodal level-set value')
    minimum, total, volume, longest = float('inf'), 0., 0., 0.
    edges = list(combinations(range(facets.shape[1]), 2))
    for begin in range(0, len(facets), 4096):
        ids = facets[begin:begin + 4096]
        vertices = points[ids]
        q = rms_fatness(vertices)
        minimum = min(minimum, float(q.min()))
        total += float(q.sum())
        volume += float(volumes(vertices).sum())
        for i, j in edges:
            crossed = np.signbit(values[ids[:, i]]) != np.signbit(values[ids[:, j]])
            if crossed.any():
                delta = vertices[crossed, i] - vertices[crossed, j]
                longest = max(longest, float(np.linalg.norm(delta, axis=1).max()))
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError('Empty or degenerate mesh')
    return dict(facets=len(facets), minimum=minimum, mean=total / len(facets),
                max_crossed_edge_length=longest, total_volume=volume)


def proof(search, method, level):
    if level == 0:
        return 'I'
    if method == 'grande':
        return 'G'
    if search.get('candidates_complete') and search.get('primary_proven'):
        return 'P' if search.get('secondary_proven') else 'M'
    return 'F'
