"""Draw the 12 paper mesh illustrations (initial mesh and refinements 1–3)."""
import argparse
import json
from pathlib import Path
import _mesh2d as two
import _mesh3d as three
from _common import HERE, METHODS, digest, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE, help='Bundle or recomputation root')
    parser.add_argument('--output', type=Path, help='Figure root (default: DATA/figures)')
    args = parser.parse_args()
    root = args.data.resolve()
    output = (args.output or root / 'figures').resolve()
    for sub in ('meshes', 'previews'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / 'data/manifest.json').read_text())
    measurements = read_rows(root)
    two.plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                            'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7})
    count = 0
    for case, config in manifest['cases'].items():
        d = config['dimension']
        if d not in (2, 3):
            continue
        for method, name in METHODS.items():
            selected = sorted((r for r in measurements if r['dimension']==d
                               and r['dataset']==config['dataset'] and r['method']==name
                               and r['iteration']<=3), key=lambda r:r['iteration'])
            if [r['iteration'] for r in selected] != [0,1,2,3]:
                continue
            experiment = dict(dataset=config['dataset'], method=method,
                              surface=config['surface'], rows=[])
            if d == 2:
                experiment['curve'] = two.curve_points(config['surface'])
            else:
                experiment['object_polygons'] = three.analytic_polygons(config['surface'])
            for record in selected:
                path = root / record['mesh']
                if digest(path) != manifest['files'][record['mesh']]:
                    raise ValueError(f'Changed mesh: {path}')
                with two.np.load(path, allow_pickle=False) as data:
                    points, facets = data['points'], data['facets']
                q = (two.quality if d==2 else three.tetra_quality)(points, facets)
                for key, actual in (('minimum', q.min()), ('mean', q.mean())):
                    if not two.np.isclose(actual, record[key], atol=1e-13, rtol=1e-12):
                        raise ValueError(f'Metric mismatch: {path} {key}')
                row = dict(record, level=record['iteration'], points=points, facets=facets, quality=q)
                if d == 2:
                    row['triangles'] = len(facets)
                else:
                    intersecting = three.intersecting_tetrahedra(points, facets, config['surface'])
                    retained = two.np.ones(len(facets), dtype=bool) if row['level']==0 else intersecting
                    row.update(tetrahedra=len(facets), retained=retained, shown_tetrahedra=int(retained.sum()))
                experiment['rows'].append(row)
            (two if d==2 else three).plot_sequence(experiment, output)
            print(f'{case} / {name}')
            count += 1
    if not count:
        raise SystemExit('No complete 2D/3D illustration trajectory through refinement 3')


if __name__ == '__main__':
    main()
