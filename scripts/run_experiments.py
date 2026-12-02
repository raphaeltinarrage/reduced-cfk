"""Recompute the paper meshes from initial grids with isolated, bounded workers.

Linux is required for the RSS watchdog. Run --list first; --all is expensive.
Published data is never used as a continuation seed and cannot be overwritten.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from _common import HERE, METHODS, digest, measure, proof, write_json, write_rows


def cpu_allowance():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    return max(1, cpus // 2)


def available_mb():
    fields = {line.split(':',1)[0]: int(line.split()[1])
              for line in Path('/proc/meminfo').read_text().splitlines()}
    available = fields['MemAvailable'] / 1024
    try:
        relative = next(s.split('::',1)[1] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
        folder = Path('/sys/fs/cgroup') / relative.lstrip('/')
        if not (folder/'memory.max').exists():
            folder = Path('/sys/fs/cgroup')
        maximum = (folder/'memory.max').read_text().strip()
        if maximum != 'max':
            available = min(available, max(0,int(maximum)-int((folder/'memory.current').read_text()))/2**20)
    except (OSError,ValueError,StopIteration):
        pass
    return available


def source_hashes():
    files = [HERE/'run_experiments.py',HERE/'_common.py',HERE/'experiments.json']
    files += sorted((HERE/'_optimized').rglob('*.py'))
    files += sorted((HERE.parent/'src/reduced_cfk').glob('*.py'))
    return {str(p.relative_to(HERE.parent)):digest(p) for p in files}


def backend_environment(settings):
    env = {k:v for k,v in os.environ.items() if not k.startswith('REDUCED_CFK_')}
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
               REDUCED_CFK_SCORING='cached',REDUCED_CFK_MODEL='element',
               REDUCED_CFK_CANONICAL='1',REDUCED_CFK_PREMODEL_BOUND='1',REDUCED_CFK_MEAN_BOUND='1',
               REDUCED_CFK_MEAN_SOLVERS='core-max-lp' if settings['workers']>=3 else 'default',
               REDUCED_CFK_MEAN_ENCODING=settings['mean_encoding'],
               REDUCED_CFK_PRIMARY_ENCODING=settings['primary_encoding'],
               REDUCED_CFK_RESEARCH_SEARCH_MB=str(settings['search_memory_mb']))
    return env


def worker(job_path):
    job = json.loads(job_path.read_text())
    settings, config = job['settings'], job['case_config']
    # The numerical import path is selected before importing either implementation.
    source = HERE/'_optimized' if settings['backend']=='optimized' else HERE.parent/'src'
    sys.path.insert(0,str(source))
    import numpy as np
    import ortools
    from reduced_cfk import Mesh, Limits, box_mesh, refine
    from reduced_cfk import refinement
    from reduced_cfk.hypersurface import LevelSet, mark_sign_changes
    if not Path(refinement.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError('Wrong numerical backend imported')
    root, folder = Path(job['root']), Path(job['folder'])
    level, method = job['level'],job['method']
    started=time.perf_counter()
    surface=LevelSet(**config['surface'])
    if level == 0:
        mesh=box_mesh(config['dimension'],cells=config['cells'])
        search=None; refinement_seconds=0.; input_sha=None
    else:
        previous=folder/f'mesh_{level-1}.npz'
        commit=json.loads((folder/f'level_{level-1}.json').read_text())
        if digest(previous)!=commit['mesh_sha256']:
            raise ValueError('Previous checkpoint changed')
        mesh=Mesh.load(previous);input_sha=digest(previous)
        values=surface(mesh.points)
        marks=mark_sign_changes(mesh,values,zero_tolerance=config['zero_tolerance'])
        mesh.vertex_order=tuple(sorted(range(len(values)),key=lambda v:(values[v]>0,v)))
        os.environ['REDUCED_CFK_TRACE_JSONL']=str(folder/f'trace_{level}.jsonl')
        before=time.perf_counter()
        result=refine(mesh,marks,method=method,conformity='faces',fallback=False,
                      limits=Limits(seconds=settings['seconds'],memory_mb=settings['memory_mb'],
                                    max_facets=settings['max_facets'],max_candidates=sys.maxsize,
                                    workers=settings['workers']))
        refinement_seconds=time.perf_counter()-before
        search=result.summary()
        write_json(folder/f'search_{level}.json',search)
        if result.mesh is None:
            raise RuntimeError(f'No output mesh: {result.status}, {result.reason}')
        mesh=result.mesh
    metrics=measure(mesh.points,mesh.facets,surface,config['zero_tolerance'])
    temporary=folder/f'mesh_{level}.tmp.npz'
    mesh.save(temporary)
    path=folder/f'mesh_{level}.npz';temporary.replace(path)
    row=dict(dimension=config['dimension'],dataset=config['dataset'],iteration=level,
             method=METHODS[method],**{k:v for k,v in metrics.items() if k!='total_volume'},
             proof=proof(search or {},method,level),mesh=str(path.relative_to(root)))
    write_json(folder/f'level_{level}.json',dict(measurement=row,search=search,
               settings=settings,mesh_sha256=digest(path),input_sha256=input_sha,
               refinement_seconds=refinement_seconds,wall_seconds=time.perf_counter()-started,
               total_volume=metrics['total_volume'],numpy=np.__version__,ortools=ortools.__version__,
               python=sys.version,backend=settings['backend']))


def watch(job_path, settings, reserve):
    job=json.loads(job_path.read_text());folder=Path(job['folder']);level=job['level']
    terminal=folder/f'terminal_{level}.json'
    available=available_mb()
    if available < settings['memory_mb'] + reserve:
        write_json(terminal,dict(reason='memory_admission_rejected',available_mb=available,
                                required_mb=settings['memory_mb']+reserve))
        return False
    before=time.monotonic();peak=0.;reason='completed'
    with (folder/f'worker_{level}.log').open('w') as log:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(job_path)],
                               stdout=log,stderr=subprocess.STDOUT,env=backend_environment(settings),
                               start_new_session=True)
        try:
            while child.poll() is None:
                try:
                    text=(Path('/proc')/str(child.pid)/'status').read_text()
                    rss=next(float(line.split()[1])/1024 for line in text.splitlines() if line.startswith('VmRSS:'))
                    peak=max(peak,rss)
                except (OSError,StopIteration):
                    pass
                if peak>settings['memory_mb']:
                    reason='memory_limit'
                elif time.monotonic()-before>settings['hard_seconds']:
                    reason='time_limit'
                if reason!='completed':
                    os.killpg(child.pid,signal.SIGKILL);break
                time.sleep(.1)
            child.wait()
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
            child.wait()
            write_json(terminal,dict(reason='interrupted',peak_rss_mb=peak,wall_seconds=time.monotonic()-before))
            raise
    if reason=='completed' and child.returncode:
        reason='worker_error'
    write_json(terminal,dict(reason=reason,returncode=child.returncode,peak_rss_mb=peak,
                            wall_seconds=time.monotonic()-before))
    return reason=='completed'


def export(root, configs):
    manifest={'schema':1,'cases':{},'files':{},'records':[]}
    rows=[]
    for case, config in configs.items():
        manifest['cases'][case]={k:config[k] for k in ('dimension','dataset','surface','levels')}
        for method in METHODS:
            folder=root/'data/meshes'/case/method
            for level in range(config['levels']+1):
                commit=folder/f'level_{level}.json'
                if not commit.exists():break
                record=json.loads(commit.read_text());row=record['measurement'];path=root/row['mesh']
                if digest(path)!=record['mesh_sha256']:raise ValueError(f'Changed checkpoint: {path}')
                rows.append(row);manifest['files'][row['mesh']]=record['mesh_sha256']
                manifest['records'].append(record)
    if rows:
        write_rows(root,rows);manifest['files']['data/measurements.csv']=digest(root/'data/measurements.csv')
        write_json(root/'data/manifest.json',manifest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--case',action='append',help='Repeat to select cases, e.g. d2_sphere')
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    parser.add_argument('--levels',type=int,help='Override final refinement level')
    parser.add_argument('--output',type=Path,help='New directory outside the supplied bundle')
    parser.add_argument('--resume',action='store_true',help='Continue committed checkpoints with unchanged settings')
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--hard-seconds',type=float)
    parser.add_argument('--memory-mb',type=float)
    parser.add_argument('--search-memory-mb',type=float)
    parser.add_argument('--workers',type=int)
    parser.add_argument('--host-reserve-mb',type=float,default=4096)
    parser.add_argument('--max-facets',type=int,default=30_000_000)
    parser.add_argument('--backend',choices=('core','optimized'),help='Override Reduced CFK backend')
    parser.add_argument('--mean-encoding',choices=('table','one-hot'))
    parser.add_argument('--primary-encoding',choices=('table','one-hot'))
    parser.add_argument('--stop-on-unproved',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker);return
    configs=json.loads((HERE/'experiments.json').read_text())['cases']
    if args.list:
        for case,c in configs.items():print(f'{case}: {c["levels"]} refinements, both methods')
        return
    if not sys.platform.startswith('linux'):parser.error('Linux is required for the RSS watchdog')
    if args.all==bool(args.case):parser.error('Choose --all or one or more --case')
    cases=list(configs) if args.all else args.case
    if any(c not in configs for c in cases):parser.error('Unknown case; see --list')
    if args.output is None:parser.error('--output is required')
    root=args.output.resolve()
    if root.is_relative_to(HERE.resolve()) or root==HERE.parent.resolve():
        parser.error('Output must be outside scripts/ and cannot be the repository root')
    if root.is_relative_to((HERE.parent/'research').resolve()):
        parser.error('Use a new output directory outside the historical research folder')
    if args.levels is not None and args.levels<1:parser.error('--levels must be positive')
    if args.host_reserve_mb<4096:parser.error('Keep at least 4096 MiB of host reserve')
    if args.max_facets<1:parser.error('--max-facets must be positive')
    selected={c:configs[c] for c in cases}
    plan={}
    for case,config in selected.items():
        config['levels']=args.levels or config['levels']
        plan[case]={}
        for method in args.methods:
            plan[case][method]={}
            schedule=config['methods'][method]
            for level in range(config['levels']+1):
                default=schedule.get(str(max(1,level)),schedule[str(max(map(int,schedule)))])
                settings=dict(default,max_facets=args.max_facets)
                for key in ('seconds','hard_seconds','memory_mb','search_memory_mb','workers','mean_encoding','primary_encoding'):
                    if getattr(args,key) is not None:settings[key]=getattr(args,key)
                if args.backend and method=='reduced':settings['backend']=args.backend
                settings['workers']=min(settings['workers'],cpu_allowance())
                if args.workers is not None and args.workers>cpu_allowance():parser.error('Use at most half the available CPUs')
                if args.memory_mb is not None and args.search_memory_mb is None:
                    settings['search_memory_mb']=min(settings['search_memory_mb'],args.memory_mb*.75)
                if not (0<settings['seconds']<settings['hard_seconds']):parser.error('Require 0 < seconds < hard-seconds')
                if not (0<settings['search_memory_mb']<=settings['memory_mb']<=20480):parser.error('Require 0 < search memory <= process memory <= 20480 MiB')
                if settings['workers']<1:parser.error('Workers must be positive')
                plan[case][method][str(level)]=settings
    specification=dict(cases=selected,plan=plan,sources=source_hashes(),
                       host_reserve_mb=args.host_reserve_mb,stop_on_unproved=args.stop_on_unproved)
    specpath=root/'run.json'
    if root.exists():
        if not args.resume:parser.error('Output exists; choose a new directory or --resume')
        if not specpath.exists() or json.loads(specpath.read_text())!=specification:
            parser.error('Resume requires the same cases, limits, levels, methods and source hashes')
    else:
        if args.resume:parser.error('Nothing to resume')
        root.mkdir(parents=True);write_json(specpath,specification)
    failures=[]
    try:
        for case,methods in plan.items():
            for method,levels in methods.items():
                folder=root/'data/meshes'/case/method;folder.mkdir(parents=True,exist_ok=True)
                for number,settings in levels.items():
                    level=int(number);commit=folder/f'level_{level}.json'
                    if commit.exists():
                        record=json.loads(commit.read_text())
                        if digest(folder/f'mesh_{level}.npz')!=record['mesh_sha256']:
                            raise ValueError(f'Checkpoint hash mismatch: {commit}')
                        if level and args.stop_on_unproved and record['measurement']['proof'] not in ('P','G'):
                            failures.append(f'{case}/{method}/{level}: unproved');break
                        continue
                    job=folder/f'job_{level}.json'
                    write_json(job,dict(root=str(root),folder=str(folder),case_config=selected[case],
                                        method=method,level=level,settings=settings))
                    print(f'{case}/{method}: refinement {level}; {settings["seconds"]:g}s search, '
                          f'{settings["hard_seconds"]:g}s wall, {settings["memory_mb"]:g} MiB',flush=True)
                    if not watch(job,settings,args.host_reserve_mb):
                        reason=json.loads((folder/f'terminal_{level}.json').read_text())['reason']
                        failures.append(f'{case}/{method}/{level}: {reason}');break
                    record=json.loads(commit.read_text())
                    if level and args.stop_on_unproved and record['measurement']['proof'] not in ('P','G'):
                        failures.append(f'{case}/{method}/{level}: unproved');break
                export(root,selected)
    finally:
        export(root,selected)
    write_json(root/'terminal.json',dict(completed=not failures,issues=failures))
    if failures:raise SystemExit('\n'.join(failures))
    print(f'Completed requested refinements. Measurements: {root / "data/measurements.csv"}')


if __name__=='__main__':
    main()
