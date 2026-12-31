#!/usr/bin/env python3
"""Plan, register, submit, or verify isolated ParslBox Slurm smoke tests."""

import argparse
import itertools
import json
import re
import shutil
import subprocess
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SITES = {'kestrel': 'kestrel-gpu', 'perlmutter': 'perlmutter-gpu'}
MANIFEST = 'campaign.json'


def dump(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError('an absolute path is required')
    return path.resolve()


def safe_name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise argparse.ArgumentTypeError('expected a scheduler name, not a directive or shell expression')
    return value


def job(name, phase=0, *, ranks=1, cpus=32, gpus=0, nodes=1, expected='Done', **extra):
    return dict(name=name, phase=phase, ranks=ranks, cpus=cpus, gpus=gpus, nodes=nodes, expected=expected, **extra)


def make_plan(args):
    if not args.config.is_file():
        raise ValueError('supply an existing ParslBox config.yaml')
    config = yaml.safe_load(args.config.read_text())
    system = SITES[args.site]
    if not isinstance(config, dict) or system not in config or system not in config.get('python', {}):
        raise ValueError(f'configure the system and Python app for {system} before testing')
    if args.mpi_check and args.case != 'multi':
        raise ValueError('--mpi-check is only for the multi case')
    if args.exclusive and args.case not in ('pack', 'multi'):
        raise ValueError('exclusive mode would invalidate this case\'s requested resource shape')
    if args.exclusive and (args.partition.startswith('debug') or args.qos == 'shared'):
        raise ValueError('do not combine exclusive tests with a debug partition or shared QoS')
    if args.case == 'pack':
        jobs = [job('cpu-a', ranks=32), job('cpu-b', ranks=32),
                job('gpu-a', 1, gpus=1), job('gpu-b', 1, gpus=1),
                job('mixed-cpu', 2, ranks=32), job('mixed-gpu', 2, gpus=1),
                job('two-gpus-per-rank', 3, gpus=2),
                job('two-ranks-per-gpu', 4, ranks=2, gpus=1)]
        pairs = [['cpu-a', 'cpu-b'], ['gpu-a', 'gpu-b'], ['mixed-cpu', 'mixed-gpu']]
        serial = []
        nodes, cpus, gpus, mem = 1, 64, 2, 16
    elif args.case == 'memory':
        jobs = [job('memory-a', ranks=32, touch=64), job('memory-b', ranks=32, touch=64)]
        pairs, serial = [], [['memory-a', 'memory-b']]
        nodes, cpus, gpus, mem = 1, 64, 2, 16
    elif args.case == 'multi':
        jobs = [job('full-cpu', ranks=128, cpus=128), job('full-gpu', 1, ranks=4, gpus=4),
                job('two-node-cpu', 2, ranks=128, cpus=128, nodes=2),
                job('two-node-gpu', 3, ranks=4, gpus=8, nodes=2)]
        pairs, serial = [], []
        nodes, cpus, gpus, mem = 2, 128, 4, 16
    else:
        jobs = [job('oversized-cpu', ranks=128, cpus=128, expected='Ready'), job('fits', gpus=1)]
        pairs, serial = [], []
        nodes, cpus, gpus, mem = 1, 32, 1, 8
    # Perlmutter GPU nodes have 64 cores / 128 threads. Use thread-granularity
    # binding and request the same Slurm CPU units as the profile.
    options = ['#SBATCH --ntasks-per-node=1', f'#SBATCH --cpus-per-task={cpus}',
               f'#SBATCH --gpus-per-node={gpus}', f'#SBATCH --mem={mem}G']
    if args.site == 'perlmutter':
        options.append('#SBATCH --constraint=gpu')
    if args.qos:
        options.append(f'#SBATCH --qos={args.qos}')
    if args.exclusive:
        options.append('#SBATCH --exclusive')
    settings = {'mode': 'legacy'} if args.legacy else {'mode': 'managed-v1', 'cpu_bind': 'threads'}
    if args.case == 'memory' and not args.legacy:
        settings['step_memory_mib'] = 9 * 1024
    return dict(site=args.site, system=system, case=args.case, mode=settings['mode'], steps=settings,
                config=str(args.config), account=args.account, partition=args.partition, qos=args.qos,
                nodes=nodes, cpus=cpus, gpus=gpus, memory_mib=1024 * mem, exclusive=args.exclusive,
                sched_opts=options, jobs=jobs, concurrent=pairs, serial=serial,
                mpi_check=args.mpi_check, revision=subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip())


def pbx(root):
    from parslbox.api import ParslBox

    return ParslBox(db_path=root / 'jobs.db', config_path=root / 'config.yaml')


def register(root, plan):
    config = yaml.safe_load(Path(plan['config']).read_text())
    system = config[plan['system']]
    system['slurm_steps'] = plan['steps']
    # Use the deliberately explicit allocation, not stale flags from a home setup.
    system['sched_opts'] = '\n'.join(plan['sched_opts'])
    config['python'][plan['system']].pop('slurm_step_memory_mib', None)
    probe_app = 'python' if plan['mode'] == 'legacy' else 'slurm-probe'
    if probe_app != 'python':
        config['custom_apps'] = {probe_app: {'module': str(HERE / 'hook_app.py'), 'class': 'SlurmProbe'}}
        config[probe_app] = {plan['system']: config['python'][plan['system']].copy()}
    plan['app'] = probe_app
    root.mkdir(parents=False, exist_ok=False)
    with (root / 'config.yaml').open('x') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    api = pbx(root)
    for row in plan['jobs']:
        path = root / row['name']
        path.mkdir()
        shutil.copyfile(HERE / 'probe.py', path / 'probe.py')
        (path / 'env.sh').write_text('# Environment comes from the selected Python app.\n')
        visible = max(1, row['gpus'] // (row['nodes'] * row['ranks'])) if row['gpus'] else 0
        row['visible'] = visible
        parents = [other['id'] for other in plan['jobs'] if other['phase'] == row['phase'] - 1]
        mpi_arg = ' --mpi-check' if plan.get('mpi_check', False) and row['nodes'] > 1 else ''
        ids, failures, _ = api.add_jobs(
            [str(path)], app=probe_app, config=plan['system'], tag='slurm-campaign',
            input_file='probe.py', env_file=str(path / 'env.sh'),
            ranks_per_node=row['ranks'], node_occupancy=None if row['gpus'] else row['cpus'] / 128,
            ngpus=row['gpus'], nnodes=row['nodes'], parents=parents,
            app_args=f"--cuda {visible} --seconds 12 --touch-mib {row.get('touch', 0)}{mpi_arg}")
        if failures or len(ids) != 1:
            raise ValueError(f"Could not register {row['name']}: {failures}")
        row['id'] = ids[0]
    dump(root / MANIFEST, plan)


def load_campaign(root, name):
    path = root / name
    if not path.is_file():
        raise ValueError(f'Missing campaign artifact: {path}')
    return json.loads(path.read_text())


def batch_id(value):
    match = re.fullmatch(r'(?:Submitted batch job )?(\d+)(?:;[\w.-]+)?', str(value).strip())
    if not match:
        raise ValueError('Scheduler response did not yield a batch ID. Check the queue before retrying.')
    return match[1]


def submit(root, plan):
    actual = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != plan['revision']:
        raise ValueError('Checkout changed after registration; register a new campaign')
    # The exclusive lock precedes scheduler submission: an interrupted command
    # must not silently submit a second batch when its outcome is unknown.
    dump(root / 'submission-started.json', {'revision': actual})
    result = pbx(root).sbatch(config=plan['system'], job_name=f"pbx-{plan['case']}", queue=plan['partition'],
                             select=str(plan['nodes']), walltime=15, project=plan['account'],
                             rundir=root / 'run', apps=[plan['app']], tags=['slurm-campaign'], dynamic=False)
    record = {key: result.get(key) for key in ('success', 'job_id', 'rundir', 'submit_file', 'error')}
    if record['success']:
        record['job_id'] = batch_id(record['job_id'])
    dump(root / 'submission.json', record)
    if not result.get('success'):
        raise ValueError(f'Submission failed: {record}')
    return record


def overlaps(one, other):
    return min(r['end'] for r in one + other) > max(r['start'] for r in one + other)


def verify(root, plan):
    submit_record = load_campaign(root, 'submission.json')
    db = root / 'jobs.db'
    if not db.is_file() or not (root / 'config.yaml').is_file():
        raise ValueError('Refusing to initialize missing campaign DB or config')
    rows = {row['job_id']: row for row in pbx(root).list_jobs()}
    probes, errors, notes = {}, [], []
    if plan['mode'] == 'managed-v1':
        grant = load_campaign(root / 'run', 'slurm_grant.json')
        if str(grant['job_id']) != str(submit_record['job_id']):
            errors.append('Managed grant came from an unexpected batch')
        if plan['case'] == 'pack' and not plan['exclusive'] and any(
                h['cpus'] >= 128 or h['gpus'] >= 4 for h in grant['hosts']):
            errors.append('The shared packing case did not receive a partial CPU and GPU grant')
        if len(grant['hosts']) != plan['nodes'] or any(
                h['cpus'] < plan['cpus'] or h['gpus'] < plan['gpus'] or h['memory_mib'] < plan['memory_mib']
                for h in grant['hosts']):
            errors.append('Allocation grant was smaller than the campaign request')
    for job in plan['jobs']:
        name = job['name']
        status = rows.get(job['id'], {}).get('status')
        found = [json.loads(p.read_text()) for p in (root / name).glob('probe-rank-*.json')]
        probes[name] = found
        if status != job['expected']:
            errors.append(f"{name}: expected {job['expected']}, got {status}")
        if job['expected'] == 'Ready':
            if found:
                errors.append(f'{name}: an unplaceable job launched')
            continue
        if len(found) != job['nodes'] * job['ranks'] or len({r['host'] for r in found}) != job['nodes']:
            errors.append(f'{name}: incomplete rank or host coverage')
        if any('error' in r or len(r.get('uuid', [])) != job['visible'] or not r.get('cpus')
               or str(r.get('batch')) != str(submit_record['job_id']) for r in found):
            errors.append(f'{name}: failed or incorrect CPU/CUDA/batch evidence')
        for host in {r['host'] for r in found}:
            on_host = [r for r in found if r['host'] == host]
            if len(on_host) != job['ranks']:
                errors.append(f'{name}: incorrect ranks per host on {host}')
            if len({u for r in on_host for u in r.get('uuid', [])}) != job['gpus'] // job['nodes']:
                errors.append(f'{name}: incorrect GPU assignment on {host}')
            if any(set(a['cpus']) & set(b['cpus']) for a, b in itertools.combinations(on_host, 2)):
                errors.append(f'{name}: ranks shared CPU IDs on {host}')
        if plan.get('mpi_check', False) and job['nodes'] > 1 and any(
                r.get('mpi_size') != job['nodes'] * job['ranks'] for r in found):
            errors.append(f'{name}: MPI collective evidence missing or incorrect')
        if plan['mode'] == 'managed-v1':
            for hook in ('pre', 'post'):
                marker = root / name / f'hook-{hook}.json'
                if not marker.is_file():
                    errors.append(f'{name}: missing {hook}-processing step')
                else:
                    data = json.loads(marker.read_text())
                    if (data['host'] not in {r['host'] for r in found} or len(data['cpus']) != 1
                            or data['cuda_devices'] or data['step'] in {r['step'] for r in found}):
                        errors.append(f'{name}: incorrect {hook}-processing step resources')
        if found and not any(r.get('memory') for r in found):
            notes.append(f'{name}: no readable cgroup-v2 memory evidence')
    for a, b in plan['concurrent']:
        one, other = probes[a], probes[b]
        if not one or not other or not overlaps(one, other):
            errors.append(f'{a} / {b}: did not overlap')
        for x, y in itertools.product(one, other):
            if x['host'] == y['host'] and (set(x['cpus']) & set(y['cpus']) or
                                          set(x.get('uuid', [])) & set(y.get('uuid', []))):
                errors.append(f'{a} / {b}: overlapping CPU IDs or GPU UUIDs')
                break
    for a, b in plan['serial']:
        one, other = probes[a], probes[b]
        if one and other and not (max(r['end'] for r in one) <= min(r['start'] for r in other)
                                  or max(r['end'] for r in other) <= min(r['start'] for r in one)):
            errors.append(f'{a} / {b}: overlapped despite RAM admission limit')
    return {'ok': not errors, 'errors': errors, 'notes': notes,
            'batch': submit_record['job_id'], 'jobs': {j['name']: rows.get(j['id'], {}).get('status') for j in plan['jobs']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('plan', 'register', 'submit', 'verify'):
        command = sub.add_parser(action)
        command.add_argument('--root', type=absolute, required=True)
        if action in ('plan', 'register'):
            command.add_argument('--site', choices=SITES, required=True)
            command.add_argument('--case', choices=('pack', 'memory', 'multi', 'oversized'), required=True)
            command.add_argument('--config', type=absolute, required=True)
            command.add_argument('--partition', type=safe_name, required=True)
            command.add_argument('--account', type=safe_name, required=True)
            command.add_argument('--qos', type=safe_name)
            command.add_argument('--exclusive', action='store_true')
            command.add_argument('--legacy', action='store_true')
            command.add_argument('--mpi-check', action='store_true',
                                 help='Multi case only: run collectives using the configured mpi4py')
        if action == 'submit':
            command.add_argument('--confirm', action='store_true', required=True)
    args = parser.parse_args()
    try:
        if args.action in ('plan', 'register'):
            plan = make_plan(args)
            if args.action == 'register':
                register(args.root, plan)
            print(json.dumps(plan, indent=2))
        else:
            plan = load_campaign(args.root, MANIFEST)
            if args.action == 'submit':
                print(json.dumps(submit(args.root, plan), indent=2))
            else:
                result = verify(args.root, plan)
                print(json.dumps(result, indent=2))
                return 0 if result['ok'] else 1
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
