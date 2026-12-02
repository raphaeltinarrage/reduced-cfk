"""Publication runner: isolated backends, checkpoints and failure reporting."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/run_experiments.py'


def command(output, backend='core', *extra):
    return [sys.executable, str(RUNNER), '--case', 'd2_sphere', '--levels', '1',
            '--output', str(output), '--seconds', '20', '--hard-seconds', '60',
            '--memory-mb', '1024', '--workers', '1', '--backend', backend, *extra]


@pytest.mark.parametrize('backend', ['core', 'optimized'])
@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux RSS watchdog')
def test_runner_from_grid_and_resume(tmp_path, backend):
    output = tmp_path / backend
    args = command(output, backend)
    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
    if 'memory_admission_rejected' in result.stderr:
        pytest.skip('Runner smoke test needs 1 GiB plus the 4 GiB host reserve')
    assert result.returncode == 0, result.stdout + result.stderr
    for method in ('reduced', 'grande'):
        folder = output / 'data/meshes/d2_sphere' / method
        record = json.loads((folder/'level_1.json').read_text())
        assert record['measurement']['proof'] == ('P' if method=='reduced' else 'G')
        assert np.isclose(record['total_volume'], 1)
        with np.load(folder/'mesh_0.npz') as mesh:
            assert mesh['points'].shape == (9,2)
            assert mesh['facets'].shape == (8,3)
        assert record['backend'] == (backend if method=='reduced' else 'core')
    checkpoints = {p:p.stat().st_mtime_ns for p in output.rglob('mesh_*.npz')}
    result = subprocess.run(args + ['--resume'], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert checkpoints == {p:p.stat().st_mtime_ns for p in checkpoints}
    # Resume cannot silently change resource budgets.
    result = subprocess.run(args + ['--resume','--seconds','21'], capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and 'same cases' in result.stderr
    # Mesh corruption is caught before any downstream computation.
    path = next(iter(checkpoints)); path.write_bytes(b'changed checkpoint')
    result = subprocess.run(args + ['--resume'], capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and 'mismatch' in result.stderr


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux RSS watchdog')
def test_watchdog_does_not_commit_killed_worker(tmp_path):
    output = tmp_path/'timed-out'
    args = command(output, 'core', '--methods','reduced','--seconds','.001','--hard-seconds','.01')
    result = subprocess.run(args, capture_output=True, text=True, timeout=15)
    if 'memory_admission_rejected' in result.stderr:
        pytest.skip('Runner smoke test needs 1 GiB plus the 4 GiB host reserve')
    assert result.returncode != 0
    folder = output/'data/meshes/d2_sphere/reduced'
    assert json.loads((folder/'terminal_0.json').read_text())['reason'] == 'time_limit'
    assert not (folder/'level_0.json').exists()
    assert not json.loads((output/'terminal.json').read_text())['completed']


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux RSS watchdog')
def test_published_output_is_protected():
    result = subprocess.run(command(ROOT/'scripts/data'), capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and 'outside scripts/' in result.stderr


def test_measurement_matches_simplex_edges():
    sys.path.insert(0,str(ROOT/'scripts'))
    try:
        from _common import measure
        from reduced_cfk.hypersurface import LevelSet
        surface = LevelSet('plane',2,[0,0],normal=[1,0],offset=.25)
        result = measure(np.array([[0.,0.],[1.,0.],[0.,1.]]),np.array([[0,1,2]]),surface)
        assert result['facets']==1
        assert np.isclose(result['max_crossed_edge_length'],np.sqrt(2))
        assert np.isclose(result['total_volume'],.5)
        assert np.isclose(result['mean'],np.sqrt(3)/2)
    finally:
        sys.path.pop(0)
