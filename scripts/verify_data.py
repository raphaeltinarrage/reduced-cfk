"""Check bundled hashes; optionally recompute every plotted metric in small batches."""
import argparse
import json
from pathlib import Path
from _common import HERE, METHODS, digest, measure, proof, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE)
    parser.add_argument('--metrics', action='store_true', help='Also recompute geometry (several minutes)')
    args = parser.parse_args()
    root = args.data.resolve()
    manifest = json.loads((root / 'data/manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if digest(root / name) != expected:
            raise ValueError(f'Hash mismatch: {name}')
    rows = read_rows(root)
    if len({(r['dimension'],r['dataset'],r['method'],r['iteration']) for r in rows}) != len(rows):
        raise ValueError('Duplicate measurement')
    indexed = {(f"d{r['dimension']}_{r['dataset']}",r['method'],r['iteration']):r for r in rows}
    for record in manifest['records']:
        if 'measurement' in record:  # Fresh computation.
            row = record['measurement']
            method = next(m for m,label in METHODS.items() if label == row['method'])
        else:  # Published historical record.
            method = record['method']
            row = indexed[record['case'],METHODS[method],record['iteration']]
        if row['proof'] != proof(record.get('search') or {},method,row['iteration']):
            raise ValueError(f'Proof marker disagrees with saved search: {row["mesh"]}')
    backend_provenance = root / '_optimized/provenance.json'
    if backend_provenance.exists():
        for name, binding in json.loads(backend_provenance.read_text()).items():
            if digest(root / '_optimized' / name) != binding['sha256']:
                raise ValueError(f'Frozen numerical source changed: {name}')
    for case, config in manifest['cases'].items():
        for method in ('Reduced CFK','Grande red-green'):
            selected = sorted(r['iteration'] for r in rows if r['dimension']==config['dimension']
                              and r['dataset']==config['dataset'] and r['method']==method)
            if selected and selected != list(range(max(selected)+1)):
                raise ValueError(f'Non-contiguous trajectory: {case} {method}')
    if args.metrics:
        import numpy as np
        from reduced_cfk.hypersurface import LevelSet
        for row in rows:
            case = f"d{row['dimension']}_{row['dataset']}"
            surface = LevelSet(**manifest['cases'][case]['surface'])
            with np.load(root / row['mesh'], allow_pickle=False) as data:
                actual = measure(data['points'], data['facets'], surface)
            for key in ('facets','minimum','mean','max_crossed_edge_length'):
                if not np.isclose(actual[key],row[key],rtol=2e-10,atol=1e-14):
                    raise ValueError(f'Metric mismatch: {row["mesh"]} {key}: {actual[key]} != {row[key]}')
            if not np.isclose(actual['total_volume'],1.,rtol=1e-10,atol=1e-12):
                raise ValueError(f'Volume mismatch: {row["mesh"]}')
            print(row['mesh'], flush=True)
    print(f'Validated {len(manifest["files"])} hashes and {len(rows)} measurement rows'
          + ('; all four metrics and unit-domain volumes agree.' if args.metrics else '.'))


if __name__ == '__main__':
    main()
