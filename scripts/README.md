# Paper experiments

This directory is a self-contained companion to the package. It includes the
15 crossed-edge comparisons in dimensions 2–6, the 12 mesh illustrations in
2D/3D, and every mesh checkpoint plotted in those comparisons. 

## Contents

| Path | Purpose |
| --- | --- |
| `run_experiments.py` | Recompute both methods from the initial grids; checkpoint and resume |
| `experiments.json` | Explicit surfaces, levels and per-refinement resource settings |
| `plot_comparisons.py` | Four-panel comparison figures, using recorded proof statuses |
| `plot_meshes.py` | Initial mesh and first three refinements in 2D and 3D |
| `verify_data.py` | File hashes and optional independent recomputation of plotted metrics |
| `data/measurements.csv` | All 246 plotted observations, including level zero |
| `data/resources.csv` | Historical time/memory limits, timings and stopping reasons |
| `data/manifest.json` | Mesh hashes, surfaces, original provenance labels and proof summaries |
| `data/historical_records.json.gz` | Full saved numerical records and historical configurations |
| `data/meshes/` | Compressed NumPy checkpoints: points, facets and vertex order |
| `figures/comparisons/`, `figures/meshes/` | Original paper PDFs |
| `figures/previews/` | PNG previews for the main README gallery |
| `_optimized/` | Frozen research optimization backend (not part of the core library) |
| `_common.py`, `_mesh2d.py`, `_mesh3d.py` | Shared measurement and drawing functions |

The mesh files account for about 308 MiB. The initial mesh and shared prefixes
are repeated under each trajectory so each case remains easy to inspect.

## Environment

From the repository root, install the package and plotting dependencies:

```bash
python -m pip install -e '.[test,experiments]'
```

The recorded environment used Python 3.13. To use the pinned versions:

```bash
python -m pip install -r scripts/requirements.txt
python -m pip install --no-deps -e .
```

Mesh illustration export also uses Poppler's `pdftotext` and `pdftoppm`
(`poppler-utils` on Debian/Ubuntu). Comparison plots need only Matplotlib.
The resource watchdog for computations requires Linux; plotting and reading
the supplied data do not. Commands below work from the repository root;
script default paths are resolved relative to the script, not the current directory.

## Replot the supplied results

These commands perform no optimization:

```bash
python scripts/verify_data.py
python scripts/plot_comparisons.py
python scripts/plot_meshes.py
```

Both plotting commands accept `--output /path/to/figures` to leave the supplied
PDFs and previews unchanged. The original copies retain their original bytes;
regenerated PDFs may differ in metadata or renderer details.

For a stronger data check, recompute the four plotted quantities and unit-box
volumes from every mesh, using batches of 4096 facets:

```bash
OPENBLAS_NUM_THREADS=1 python scripts/verify_data.py --metrics
```

The fourth metric is the **Euclidean length** of the longest edge whose nodal
level-set values have opposite signs. It is not a ratio, nor a test of every
possible analytic intersection along an edge. All four comparison axes are
logarithmic. Curves stop at the largest contiguous level available for both
methods. A filled CFK disk means both rounded objectives were proved optimal;
level zero is filled by convention. A hollow disk denotes an incomplete proof.

The mesh illustrations show full 2D meshes. In 3D, level zero shows the full
mesh, and later panels show the subcomplex intersecting or inside the analytic
object; caption statistics still refer to the **full mesh**. The geometric
filter and camera are preserved from the paper generators.

## Recompute meshes

List the available cases and run a small example:

```bash
python scripts/run_experiments.py --list
python scripts/run_experiments.py --case d2_sphere --levels 3 --output /tmp/cfk-example
python scripts/plot_comparisons.py --data /tmp/cfk-example
python scripts/plot_meshes.py --data /tmp/cfk-example
```

Recompute all paper trajectories (potentially many hours):

```bash
python scripts/run_experiments.py --all --output /tmp/cfk-paper-rerun
```

The targets for **each** sphere, hyperplane and hypercube are:

| Dimension | Refinements |
| --- | ---: |
| 2 | 19 |
| 3 | 7 |
| 4 | 5 |
| 5 | 3 |
| 6 | 2 |

All start from the Kuhn triangulation of `[0,1]^d`, with two cells along each
coordinate. Surface parameters are explicit in `experiments.json`. Only strict
nodal sign changes are marked, with zero tolerance `1e-14`; a near-zero nodal
value aborts explicitly. Before each refinement, the order is negative vertices
followed by positive vertices, with vertex IDs breaking ties. Face subdivision
equality is enforced and `fallback=False` throughout. The supplied meshes are
not used as seeds by the recomputation command.

Each method runs sequentially in isolated processes, one refinement at a time.
The default settings are derived from the recorded per-step budgets. The runner
reserves another 4096 MiB of available host/cgroup memory before starting each
worker, caps threads at half the available logical CPUs, and holds BLAS threads
to one. The RSS watchdog samples every 0.1 seconds; it can kill a worker after
an overshoot, and is not an operating-system allocation guarantee. The hard
time limit covers startup, marking, refinement, measurement and saving. The
solver's nominal time budget is separate. The facet cap is 30 million.

Override limits explicitly, for example:

```bash
python scripts/run_experiments.py --case d5_hyperplane --output /tmp/cfk-plane5 \
  --seconds 1800 --hard-seconds 2400 --memory-mb 8192 --search-memory-mb 6144 --workers 3
```

A feasible result is saved even if its optimization is incomplete, and subsequent
refinements continue from that mesh. `--stop-on-unproved` instead stops that
trajectory at the first unproved result. Other requested trajectories still run.
A worker failure or resource rejection produces an explicit terminal record and
an unsuccessful command exit; already completed checkpoints are preserved.

To resume after interruption, repeat the **same command**, adding `--resume`.
The configuration, source hashes and completed mesh hashes must match. A level
is committed only after its mesh, measurements and search result are saved;
uncommitted levels are recomputed. Changed limits or different optimization
settings require a new output directory. Resuming does not transfer a solver's
internal state or improve an already committed hollow point.

Results include `run.json`, per-level settings, search stages, logs, measured
RSS and wall time, terminal reasons, and a new `data/measurements.csv` and
`data/manifest.json`. Pass that output directory as `--data` to either plotter
or the verifier. These files are distinct from the supplied published results.

## Research optimization backend and reproducibility

For 2D and Grande, the runner uses the library `src/reduced_cfk`. 
Higher-dimensional Reduced CFK runs use the frozen
backend under `_optimized/`, whose original source hashes are in
`_optimized/provenance.json`. Its runtime modules were copied unchanged from
the validated optimization campaign snapshot. It retains:

- exact primary threshold searches and shared-face signature models;
- canonical local candidate families and pooled, cached geometric scores;
- domain reduction and exact local upper-bound probes;
- compact one-hot primary and fixed-count mean models;
- the `core`/`max_lp` mean-search portfolio when at least three workers are used.

OR-Tools still performs candidate enumeration and global optimization. The
objectives and numerical rounding conventions are the same as the library's.
Unsupported one-hot cases use the retained general model. For comparisons,
`--backend core`, `--primary-encoding table`, and `--mean-encoding table` are
available. The backend is imported only in an isolated computation worker;
installing the package does not install or activate it.

The supplied data reproduces the **exact reported figures**. Fresh computation
reproduces the experiment definitions using the retained optimizations, but
is not a replay of every historical optimization attempt or warm restart.
The paper trajectories combine several runs and solver formulations; their
original configurations, budgets and proof flags remain in the data archive.
The new runner uses one coherent optimized backend and both one-hot encodings
by default above dimension two. Tied solutions, OR-Tools versions, parallel
search and time limits can change a mesh, all later refinements, runtime and
proof status. Full optimization within the supplied budgets is not guaranteed.
No proof flag or historical timing is copied onto a new result.

`I` denotes the initial mesh, `P` both objectives proved, `M` minimum proved
but mean unproved, `F` incomplete primary/candidate proof, and `G` completed
Grande construction. Proofs concern the rounded objectives on floating-point
geometry, not exact geometric certification. Inspect `primary_proven`,
`secondary_proven`, `candidates_complete` and the saved solver stages for details.
