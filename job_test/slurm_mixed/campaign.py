#!/usr/bin/env python3
"""Create, submit and report a fresh mixed Python/LAMMPS Slurm smoke test."""

import argparse
from copy import deepcopy
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

from analyze import analyze, save_report

HERE = Path(__file__).resolve().parent
SITES = {'kestrel': 'kestrel-gpu', 'kestrel-cpu': 'kestrel-cpu',
         'perlmutter': 'perlmutter-gpu', 'perlmutter-cpu': 'perlmutter-cpu'}
TAG = 'slurm-mixed-smoke'
NODES, MINUTES, MEMORY_MIB = 2, 20, 32768
LAMMPS_INPUT = '''units lj
atom_style atomic
lattice fcc 0.8442
region box block 0 12 0 12 0 12
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 1.44 87287 loop geom
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
fix integrate all nve
thermo 0
shell date +%s.%N > lammps-start.txt
timer timeout 00:00:20 every 10
run 1000000
shell date +%s.%N > lammps-end.txt
'''


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def pbx(root):
    from parslbox.api import ParslBox

    return ParslBox(db_path=root / 'jobs.db', config_path=root / 'config.yaml')


def name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise argparse.ArgumentTypeError('expected a scheduler name')
    return value


def make_plan(args):
    from parslbox.commands.helpers.submit_helpers import ValidationError, summarize_python_env_setup
    from parslbox.resource_manager.mpi_config import load_mpi_config
    from parslbox.resource_manager.slurm_steps import StepPlan, StepShape, uses_slurm_steps
    from parslbox.system_configs.loader import get_system_config

    source_system = SITES[args.site]
    base_hardware = get_system_config(source_system)
    simple = getattr(args, 'simple_workers', False)
    if simple and not getattr(base_hardware, 'SLURM_DISTRIBUTED_WORKERS', False):
        raise ValueError(f'{source_system} already uses batch-local workers; omit --simple-workers.')
    system = f'{source_system}-simple' if simple else source_system
    hardware = get_system_config(system)
    distributed = getattr(hardware, 'SLURM_DISTRIBUTED_WORKERS', False)
    gpus = hardware.GPUS_PER_NODE
    cpus = hardware.CORES_PER_NODE - len(getattr(hardware, 'EXCLUDE_CORES', None) or [])
    if args.site.startswith('kestrel') and not args.partition:
        example = 'gpu-h100s' if gpus else 'a full-node CPU partition permitted for your account'
        raise ValueError(f'Kestrel requires --partition (e.g. {example}).')
    if args.qos == 'shared' or (args.partition or '').startswith('shared'):
        raise ValueError('Choose a partition/QoS that permits two full nodes, not shared.')
    qos = args.qos or ('regular' if args.site.startswith('perlmutter') else None)
    config = yaml.safe_load(args.config.read_text())
    if simple and isinstance(config, dict) and isinstance(config.get(source_system), dict):
        config.setdefault(system, deepcopy(config[source_system]))
        for app in ('python', 'lammps-kk', 'lammps'):
            profiles = config.get(app, {})
            if source_system in profiles:
                profiles.setdefault(system, deepcopy(profiles[source_system]))
    if not isinstance(config, dict) or not isinstance(config.get(system), dict):
        raise ValueError(f'The input config must contain {system} or the matching base profile for --simple-workers.')
    profile = config[system]
    try:
        setup = summarize_python_env_setup(profile.get('pbx_python_env_setup'), system)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc
    if setup['state'] != 'configured':
        raise ValueError(setup['detail'])
    if not config.get('schedulers', {}).get('slurm', {}).get('template'):
        raise ValueError('The input config is missing a Slurm scheduler template.')
    if not args.partition:
        slurm = config['schedulers']['slurm']
        # The API renders {queue} literally. Omit the standard partition line
        # in the private copy when using the site's default partition.
        slurm['template'] = re.sub(r'(?m)^[ \t]*#SBATCH[ \t]+(?:--partition(?:=|\s+)|-p\s+)'
                                   r'\{queue\}[ \t]*\n', '', slurm['template'])
        if '{queue}' in slurm['template']:
            raise ValueError('Custom Slurm template uses {queue}; supply --partition explicitly.')
    config['python'] = {system: dict(config.get('python', {}).get(system) or {})}
    config['python'][system].pop('slurm_step_memory_mib', None)
    app_order = ('lammps-kk', 'lammps') if gpus else ('lammps', 'lammps-kk')
    app = args.lammps_app or next((app for app in app_order
                                   if config.get(app, {}).get(system, {}).get('executable_path')), None)
    if not app:
        raise ValueError(f'Configure lammps-kk or lammps for {system} in the input YAML.')
    lammps = dict(config.get(app, {}).get(system) or {})
    executable = shlex.split(str(lammps.get('executable_path') or ''))
    if len(executable) != 1 or not executable[0].strip() or executable[0].lower() in ('none', 'path/to/lmp'):
        raise ValueError(f'{app}.executable_path must be a single LAMMPS executable name or path.')
    if '/' in executable[0] and not Path(executable[0]).is_absolute():
        raise ValueError(f'{app}.executable_path must be absolute when it contains a slash.')
    if Path(executable[0]).is_absolute() and not Path(executable[0]).is_file():
        raise ValueError(f'LAMMPS executable not found: {executable[0]}')
    lammps.pop('slurm_step_memory_mib', None)
    config[app] = {system: lammps}
    config['custom_apps'] = {}  # Only the two built-in apps are used by this copy.
    options = [f'#SBATCH --cpus-per-task={cpus}', '#SBATCH --ntasks-per-node=1', f'#SBATCH --mem={MEMORY_MIB}M']
    if gpus:
        options.append(f'#SBATCH --gpus-per-node={gpus}')
    if args.site.startswith('perlmutter'):
        options.append(f'#SBATCH --constraint={"gpu" if gpus else "cpu"}')
    if qos:
        options.append(f'#SBATCH --qos={qos}')
    profile['sched_opts'] = '\n'.join(options)
    mpi_configs = {kind: load_mpi_config(system, kind, hardware, config) for kind in ('python', app)}
    if not uses_slurm_steps(hardware, mpi_configs):
        raise ValueError('The campaign requires native srun for both applications.')
    for mpi in mpi_configs.values():
        StepPlan(StepShape(1, 1, 1, 0, False), ('preview',), 1, 'preview').command(mpi)

    jobs = []

    def add(label, workload, *, ranks, nnodes=1, ngpus=0, occupancy=None):
        shape = StepShape.from_job(SimpleNamespace(ngpus=ngpus, num_nodes=nnodes,
                                                   node_occupancy=occupancy, ranks_per_node=ranks), hardware)
        jobs.append(dict(name=label, workload=workload, app=app if workload == 'lammps' else 'python',
                         nodes=nnodes, gpus=ngpus, ranks_per_node=ranks, occupancy=occupancy,
                         cpus_per_rank=shape.cpus_per_rank, cpus_per_node=shape.cpus,
                         gpus_per_rank=shape.gpus_per_rank, gpus_per_node=shape.gpus_per_node,
                         full_node=shape.full_node, hold_seconds=60 if workload == 'python' else None,
                         inspect_worker_step=distributed and shape.full_node))

    add('python-sub-cpu', 'python', ranks=4, occupancy=0.25)
    add('lammps-sub-cpu', 'lammps', ranks=4, occupancy=0.25)
    if gpus:
        add('python-sub-gpu', 'python', ranks=1, ngpus=1)
        add('lammps-sub-gpu', 'lammps', ranks=1, ngpus=1)
        add('python-full-cpu', 'python', ranks=16, occupancy=1.0)
        add('lammps-full-gpu', 'lammps', ranks=gpus, ngpus=gpus)
        add('python-two-node-gpu', 'python', ranks=gpus, nnodes=NODES, ngpus=NODES * gpus)
        add('lammps-two-node-gpu', 'lammps', ranks=gpus, nnodes=NODES, ngpus=NODES * gpus)
    else:
        # Eight divides both CPU profiles so each full-node step requests all CPUs.
        for workload in ('python', 'lammps'):
            add(f'{workload}-full-cpu', workload, ranks=8, occupancy=1.0)
        for workload in ('python', 'lammps'):
            add(f'{workload}-two-node-cpu', workload, ranks=8, nnodes=NODES, occupancy=1.0)

    import parslbox
    package = Path(parslbox.__file__).resolve().parent
    try:
        revision = subprocess.check_output(['git', '-C', str(package), 'rev-parse', 'HEAD'],
                                           text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        if not (package.parent / 'pyproject.toml').is_file():
            revision = None
    except (OSError, subprocess.SubprocessError):
        revision = None  # A wheel need not be inside a Git checkout.
    kit = {filename: hashlib.sha256((HERE / filename).read_bytes()).hexdigest()
           for filename in ('campaign.py', 'analyze.py', 'rank_probe.py')}
    plan = dict(site=args.site, system=system, account=args.account, partition=args.partition, qos=qos,
                nodes=NODES, cpus_per_node=cpus, gpus_per_node=gpus, memory_mib_per_node=MEMORY_MIB,
                walltime_minutes=MINUTES, revision=revision, kit_sha256=kit, jobs=jobs, lammps_app=app,
                distributed_workers=distributed)
    return plan, config, executable[0]


def register(root, plan, config, executable):
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    kit = root / 'kit'
    kit.mkdir()
    for filename in plan['kit_sha256']:
        shutil.copyfile(HERE / filename, kit / filename)
    wrapper = kit / 'lmp-probed'
    wrapper.write_text('#!/bin/sh\nexec ' + shlex.join(['python3', str(kit / 'rank_probe.py'), executable]) + ' "$@"\n')
    wrapper.chmod(0o700)
    config[plan['lammps_app']][plan['system']]['executable_path'] = shlex.quote(str(wrapper))
    (root / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    api = pbx(root)
    for job in plan['jobs']:
        path = root / job['name']
        path.mkdir()
        write_json(path / 'case.json', job)
        if job['workload'] == 'python':
            filename = 'rank_probe.py'
            shutil.copyfile(kit / filename, path / filename)
        else:
            filename = 'in.lammps'
            (path / filename).write_text(LAMMPS_INPUT)
        job['id'] = add_job(api, plan, path, job['app'], filename, job['nodes'], job['gpus'],
                            job['ranks_per_node'], job['occupancy'])
    final = root / 'final-analysis'
    final.mkdir()
    shutil.copyfile(kit / 'analyze.py', final / 'analyze.py')
    plan['analysis_id'] = add_job(api, plan, final, 'python', 'analyze.py', 1, 0, 1, 0.03125,
                                 [job['id'] for job in plan['jobs']])
    write_json(root / 'campaign.json', plan)


def add_job(api, plan, path, app, filename, nodes, gpus, ranks, occupancy, parents=None):
    env = path / 'env.sh'
    env.write_text('# Use the environment from the selected app and system config.\n')
    ids, failures, _ = api.add_jobs([str(path)], app=app, config=plan['system'], tag=TAG,
                                   input_file=filename, nnodes=nodes, ngpus=gpus, ranks_per_node=ranks,
                                   node_occupancy=occupancy, env_file=str(env), parents=parents)
    if failures or len(ids) != 1:
        raise ValueError(f'Could not register {path.name}: {failures}')
    return ids[0]


def submit(root, plan):
    write_json(root / 'submission-started.json', {'time': time.time()})
    result = pbx(root).sbatch(config=plan['system'], job_name='pbx-slurm-mixed', queue=plan['partition'] or '',
                             select=str(plan['nodes']), walltime=plan['walltime_minutes'], project=plan['account'],
                             rundir=root / 'run', apps=['python', plan['lammps_app']], tags=[TAG], dynamic=False)
    record = {key: result.get(key) for key in ('success', 'job_id', 'error', 'submit_file')}
    if result.get('success'):
        match = re.fullmatch(r'(?:Submitted batch job )?(\d+)(?:;[\w.-]+)?', str(result.get('job_id')).strip())
        if not match:
            raise ValueError('Submission status is uncertain: cannot parse the batch ID. Check Slurm; do not resubmit.')
        record['job_id'] = match[1]
    write_json(root / 'submission.json', record)
    if not result.get('success'):
        raise ValueError(f'ParslBox submission failed: {record["error"]}')
    return record['job_id']


TERMINAL = {'BOOT_FAIL', 'CANCELLED', 'COMPLETED', 'DEADLINE', 'FAILED', 'NODE_FAIL', 'OUT_OF_MEMORY',
            'PREEMPTED', 'REVOKED', 'TIMEOUT'}


def query(*argv):
    try:
        return subprocess.run(argv, text=True, capture_output=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def batch_state(batch):
    # Do not mistake a transient squeue/sacct error or accounting lag for completion.
    queue = query('squeue', '--noheader', f'--jobs={batch}', '--format=%i|%T')
    if queue and any(line.split('|', 1)[0].strip() == batch for line in queue.splitlines()):
        return None
    accounting = query('sacct', '--noheader', '--parsable2', '--allocations', f'--jobs={batch}',
                       '--format=JobIDRaw,State%30,ExitCode')
    for line in (accounting or '').splitlines():
        fields = line.strip().split('|')
        if len(fields) != 3 or fields[0] != batch:
            continue
        state = fields[1].split()[0].rstrip('+') if fields[1].strip() else ''
        if state in TERMINAL:
            return {'state': state, 'exit_code': fields[2]}
    return None


def finish(root, batch, max_minutes):
    deadline = time.monotonic() + max_minutes * 60
    print(f'Slurm batch {batch}; waiting for a terminal state. Run directory: {root}', flush=True)
    try:
        while (state := batch_state(batch)) is None and time.monotonic() < deadline:
            time.sleep(min(20, max(0, deadline - time.monotonic())))
    except KeyboardInterrupt:
        print('Stopped waiting, not the batch. Use --report-only to resume without submitting.', file=sys.stderr)
        return 130
    if state is None:
        print('No terminal Slurm accounting record. Use --report-only to resume without submitting.', file=sys.stderr)
        return 2
    report = analyze(root, batch, state)
    # Concurrent report-only invocations are safe; each publishes a complete report.
    save_report(root / 'report.json', report)
    print(f'{"PASS" if report["ok"] else "FAIL"}: {root / "report.json"}', flush=True)
    for error in report['errors']:
        print(f'  {error}', flush=True)
    if report['first_actionable_error']:
        error = report['first_actionable_error']
        print(f'First actionable error: {error["path"]}: {error["message"]}', flush=True)
    return 0 if report['ok'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Fresh output directory on compute-visible storage')
    parser.add_argument('--site', choices=SITES)
    parser.add_argument('--simple-workers', action='store_true',
                        help='Select the batch-local -simple profile when one exists')
    parser.add_argument('--config', type=Path, help='Working site config.yaml (read-only input, not a database)')
    parser.add_argument('--account', type=name)
    parser.add_argument('--partition', type=name, help='Required on Kestrel; optional on Perlmutter')
    parser.add_argument('--qos', type=name, help='Defaults to regular on Perlmutter; omitted on Kestrel')
    parser.add_argument('--lammps-app', choices=('lammps-kk', 'lammps'), help='Auto-selects a configured app by default')
    parser.add_argument('--max-wait-minutes', type=int, default=1440, help='Queue and completion wait bound (default: 1440)')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--confirm', action='store_true', help='Register, submit one two-node 20-minute batch, and report')
    action.add_argument('--report-only', action='store_true', help='Wait/report for the existing batch; never submit')
    args = parser.parse_args(argv)
    from parslbox.api import ParslBoxError

    if args.max_wait_minutes < 1:
        parser.error('--max-wait-minutes must be positive')
    root = args.root.expanduser().absolute()
    submitting = False
    try:
        if not shutil.which('sacct') or not shutil.which('squeue'):
            raise ValueError('Run on a Slurm login node with sacct and squeue on PATH.')
        if args.report_only:
            record = json.loads((root / 'submission.json').read_text())
            if not record.get('success') or not re.fullmatch(r'\d+', str(record.get('job_id'))):
                raise ValueError('No confirmed batch is recorded; inspect the submission and do not resubmit blindly.')
            batch = record['job_id']
        else:
            if not all((args.site, args.config, args.account)):
                parser.error('--confirm requires --site, --config and --account')
            if not shutil.which('sbatch'):
                raise ValueError('Run on a Slurm login node with sbatch on PATH.')
            if any(c.isspace() or c in '"$`\\' for c in str(root)):
                raise ValueError('Campaign root must not contain whitespace, quotes, $, or backslashes.')
            if root.exists() or root.is_symlink():
                raise ValueError(f'Campaign directory already exists: {root}. It will not be reused.')
            plan, config, executable = make_plan(args)
            print(f'{args.site}: {NODES} nodes, {plan["cpus_per_node"]} CPUs and {plan["gpus_per_node"]} GPUs '
                  f'per node, {MEMORY_MIB // 1024} GiB per node, {MINUTES} minutes; '
                  f'{len(plan["jobs"])} workloads plus analysis.', flush=True)
            register(root, plan, config, executable)
            submitting = True
            batch = submit(root, plan)
            submitting = False
        return finish(root, batch, args.max_wait_minutes)
    except (OSError, ValueError, RuntimeError, ParslBoxError, yaml.YAMLError) as exc:
        if submitting:
            save_report(root / 'report.json', {'ok': False, 'campaign_root': str(root),
                                               'phase': 'submission', 'errors': [str(exc)]})
        print(f'{exc}\nCampaign path: {root}. No automatic retry.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
