"""Analyze a mixed campaign, as the last ParslBox job or after batch exit."""

import ast
import itertools
import json
import math
import re
import tempfile
from pathlib import Path


def read_json(path, errors):
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError('expected a JSON object')
        return data
    except (OSError, ValueError) as exc:
        errors.append(f'{path.name}: {exc}')
        return {}


def text(path):
    try:
        return path.read_text(errors='replace')
    except OSError:
        return ''


def stamp(path):
    try:
        value = float(path.read_text())
        return value if math.isfinite(value) else None
    except (OSError, ValueError):
        return None


def interval(start, end):
    if all(type(t) in (float, int) and math.isfinite(t) for t in (start, end)) and end > start:
        return [start, end]
    return None


def shared_seconds(a, b):
    return round(max(0, min(a[1], b[1]) - max(a[0], b[0])), 6)


def job_report(root, case, batch, state, grant_hosts):
    job_name = case['name']
    path = root / job_name
    errors = []
    if state != 'Done':
        errors.append(f'expected Done, got {state or "no job record"}')
    samples = [read_json(p, errors) for p in sorted(path.glob('rank-*.json'))]
    good = [r for r in samples if isinstance(r.get('host'), str) and type(r.get('rank')) is int]
    expected_ranks = case['nodes'] * case['ranks_per_node']
    if sorted(r['rank'] for r in good) != list(range(expected_ranks)):
        errors.append(f'expected {expected_ranks} distinct ranks, got {[r["rank"] for r in good]}')
    if len({r.get('step') for r in good}) != 1 or any(not r.get('step') for r in good):
        errors.append('rank evidence must identify one Slurm step')
    hosts = {}
    for rank in sorted(good, key=lambda r: r['rank']):
        host = rank['host']
        h = hosts.setdefault(host, {'ranks': [], 'cpu_ids': set(), 'gpu_uuids': set()})
        cpus = set(rank.get('cpus', []))
        gpus = set(rank.get('uuid', []))
        if rank.get('batch') != batch or rank.get('error'):
            errors.append(f'rank {rank["rank"]}: {rank.get("error") or "wrong Slurm batch"}')
        if not isinstance(rank.get('step'), str) or host not in grant_hosts:
            errors.append(f'rank {rank["rank"]}: missing step or host not in recorded grant ({host})')
        if len(cpus) != case['cpus_per_rank'] or len(gpus) != case['gpus_per_rank']:
            errors.append(f'rank {rank["rank"]}: expected {case["cpus_per_rank"]} CPUs and '
                          f'{case["gpus_per_rank"]} GPUs, observed {len(cpus)} and {len(gpus)}')
        if h['cpu_ids'] & cpus or h['gpu_uuids'] & gpus:
            errors.append(f'rank {rank["rank"]}: shared CPU IDs or GPU UUIDs with another rank on {host}')
        h['ranks'].append(rank['rank'])
        h['cpu_ids'].update(cpus)
        h['gpu_uuids'].update(gpus)
    if len(hosts) != case['nodes']:
        errors.append(f'expected {case["nodes"]} hosts, observed {len(hosts)}')
    for host, h in hosts.items():
        for key in ('cpu_ids', 'gpu_uuids'):
            h[key] = sorted(h[key])
        if (len(h['ranks']) != case['ranks_per_node'] or len(h['cpu_ids']) != case['cpus_per_node']
                or len(h['gpu_uuids']) != case['gpus_per_node']):
            errors.append(f'{host}: distinct CPUs, GPUs or ranks do not match this job plan')

    lammps = None
    window = None
    if case['workload'] == 'lammps':
        log = text(path / 'log.lammps')
        loop = re.search(r'Loop time of\s+(\S+)\s+on\s+(\d+)\s+procs?\s+for\s+(\d+)\s+steps', log)
        grids = re.findall(r'(\d+) by (\d+) by (\d+) MPI processor grid', log)
        mpi_sizes = sorted({math.prod(map(int, grid)) for grid in grids})
        lammps = {'mpi_ranks': mpi_sizes[0] if len(mpi_sizes) == 1 else None,
                  'steps': int(loop[3]) if loop else None, 'finished': 'Total wall time:' in log}
        if not lammps['finished'] or lammps['mpi_ranks'] != expected_ranks or not lammps['steps']:
            errors.append(f'LAMMPS did not record a completed positive-step run with {expected_ranks} MPI ranks')
        if lammps['finished'] and lammps['mpi_ranks'] == expected_ranks and lammps['steps']:
            window = interval(stamp(path / 'lammps-start.txt'), stamp(path / 'lammps-end.txt'))
    elif len(good) == expected_ranks and all(interval(r.get('start'), r.get('end')) for r in good):
        window = interval(max(r['start'] for r in good), min(r['end'] for r in good))
    if not window:
        errors.append('no complete workload timing interval')
    elif case['workload'] == 'lammps' and any(
            type(r.get('start')) not in (float, int) or r['start'] > window[0] + 1 for r in good):
        errors.append('LAMMPS timing begins before its instrumented ranks launched')
    return {'id': case['id'], 'workload': case['workload'], 'status': state,
            'expected': {key: case[key] for key in ('nodes', 'ranks_per_node', 'cpus_per_rank', 'gpus_per_rank',
                                                    'cpus_per_node', 'gpus_per_node', 'full_node')},
            'observed': hosts, 'ranks': good, 'lammps_run': lammps, 'workload_interval': window, 'errors': errors}


def pair_reports(jobs, *, cpu_only=False):
    results, errors = [], []
    coverage = {'cpu_cpu': False, 'gpu_gpu': None if cpu_only else False,
                'cpu_gpu': None if cpu_only else False}
    for (a, one), (b, two) in itertools.combinations(jobs.items(), 2):
        win_a, win_b = one['workload_interval'], two['workload_interval']
        seconds = shared_seconds(win_a, win_b) if win_a and win_b else None
        common = sorted(one['observed'].keys() & two['observed'].keys())
        collisions = {}
        for host in common:
            l, r = one['observed'][host], two['observed'][host]
            cpu = sorted(set(l['cpu_ids']) & set(r['cpu_ids']))
            gpu = sorted(set(l['gpu_uuids']) & set(r['gpu_uuids']))
            full = one['expected']['full_node'] or two['expected']['full_node']
            if seconds and (cpu or gpu or full):
                collisions[host] = {'cpu_ids': cpu, 'gpu_uuids': gpu, 'full_node_reused': full}
        results.append({'jobs': [a, b], 'overlap_seconds': seconds, 'common_hosts': common,
                        'conflicts_during_overlap': collisions})
        if collisions:
            errors.append(f'{a} / {b}: CPU/GPU conflict or full-node reuse during overlap')
        if (seconds and common and not collisions and not one['errors'] and not two['errors']
                and not (one['expected']['full_node'] or two['expected']['full_node'])
                and one['workload'] != two['workload']):
            count = bool(one['expected']['gpus_per_node']) + bool(two['expected']['gpus_per_node'])
            coverage[('cpu_cpu', 'cpu_gpu', 'gpu_gpu')[count]] = True
    for category, observed in coverage.items():
        if observed is False:
            errors.append(f'{category}: no verified same-node overlap between sub-node Python and LAMMPS jobs')
    return results, coverage, errors


ACTIONABLE = re.compile(r'\b(?:error|failed|failure|abort(?:ed)?|traceback|exception|'
                        r'oom.kill|segmentation fault|command not found|cannot|invalid|fatal)\b', re.I)


def first_actionable(root, plan, jobs):
    paths = []
    for case in plan['jobs']:
        name = case['name']
        if jobs[name]['errors']:
            folder = root / name
            paths += [folder / f'pbx_job_{case["id"]}.err', folder / 'log.lammps',
                      folder / f'pbx_job_{case["id"]}.out']
            for rank in jobs[name]['ranks']:
                if rank.get('error'):
                    return {'path': str(folder / f'rank-{rank["rank"]}.json'), 'message': rank['error']}
    paths += [root / 'run' / name for name in ('pbx_scheduler.out', 'log.pbx')]
    for path in paths:
        for line in text(path).splitlines():
            if ACTIONABLE.search(line) and not any(s in line.lower() for s in
                                                  ('without errors', 'last error: none', 'traceback (most recent')):
                return {'path': str(path), 'message': line.strip()[:600]}
    return None


def memory_mib(value):
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([KMGT]?)', value)
    if not match:
        return None
    return float(match[1]) * {'K': 1 / 1024, '': 1, 'M': 1, 'G': 1024, 'T': 1024**2}[match[2]]


def distributed_report(root, batch, grant_hosts, jobs):
    report = {'managers': [], 'full_node_checks': {}}
    errors = []
    for log in (root / 'run').glob('*/htex_slurm_managed/interchange.log'):
        for line in text(log).splitlines():
            match = re.search(r"Registration info for manager b'([\w.-]+)': (\{.*\})$", line)
            if not match:
                continue
            try:
                meta = ast.literal_eval(match[2])
                host = meta['hostname'].split('.')[0]
                directory = log.parent / f'block-{meta["block_id"]}' / match[1]
                workers = sorted(p.name for p in directory.glob('worker_*.log')
                                 if re.search(r'Worker \d+ started', text(p)))
                report['managers'].append({'id': match[1], 'host': host, 'worker_logs': workers})
            except (KeyError, TypeError, SyntaxError, ValueError):
                continue
    manager_hosts = {m['host'] for m in report['managers'] if m['worker_logs']}
    if not grant_hosts or manager_hosts != set(grant_hosts):
        errors.append('Parsl manager registrations and worker startup logs do not cover the allocated hosts')
    node_count = len(grant_hosts)
    for name, job in jobs.items():
        expected = job['expected']
        if not expected['full_node']:
            continue
        nodes = job['observed'].keys()
        per_node = [grant_hosts[host] for host in nodes if host in grant_hosts]
        expected_ram = min((min(h['memory_mib'], h.get('job_cgroup_memory_mib') or h['memory_mib'])
                            - h.get('runner_memory_mib', 0) for h in per_node), default=0)
        checks = {}
        for rank in job['ranks']:
            if 'live_steps' not in rank:
                continue
            sample = rank['live_steps']
            workers = sample['workers']
            app = sample['application']
            tres = dict(item.split('=', 1) for item in app.get('TRES', '').split(',') if '=' in item)
            ram = memory_mib(tres.get('mem', ''))
            gpu_tres = {key: val for key, val in tres.items() if key == 'gres/gpu' or key.startswith('gres/gpu:')}
            gpus = expected['gpus_per_node'] * expected['nodes']
            observed_gpus = gpu_tres.get('gres/gpu', str(sum(int(v) for v in gpu_tres.values() if v.isdecimal())))
            cpus = expected['cpus_per_node'] * expected['nodes']
            valid = (len(workers) == 1 and workers[0].get('StepId', '').startswith(f'{batch}.')
                     and workers[0].get('StepId') != app.get('StepId')
                     and workers[0].get('Nodes') == workers[0].get('Tasks') == str(node_count)
                     and 'gres/gpu' not in workers[0].get('TRES', '')
                     and app.get('CPUs') == str(cpus) and observed_gpus == str(gpus)
                     and ram is not None and math.isclose(ram, expected_ram * expected['nodes'], abs_tol=1))
            checks[rank['host']] = {'ok': valid, 'requested_mib_per_node': expected_ram,
                                    'allocated_mib_total': ram, 'application': app, 'workers': workers}
        report['full_node_checks'][name] = checks
        if not nodes or checks.keys() != nodes or not all(check['ok'] for check in checks.values()):
            errors.append(f'{name}: did not verify full application CPU/GPU/RAM TRES with the GPU-free worker step active')
    return report, errors


def analyze(root, batch, scheduler=None):
    from parslbox.api import ParslBox, ParslBoxError

    errors = []
    plan = read_json(root / 'campaign.json', errors)
    grant = read_json(root / 'run' / 'slurm_grant.json', errors)
    if str(grant.get('job_id')) != batch:
        errors.append('No allocation grant for this batch')
    hosts = {h['host']: h for h in grant.get('hosts', [])}
    if plan and (len(hosts) != plan['nodes'] or any(h['cpus'] < plan['cpus_per_node']
                 or h['gpus'] != plan['gpus_per_node'] or h['memory_mib'] < plan['memory_mib_per_node']
                 for h in hosts.values())):
        errors.append('The recorded CPU/GPU/host RAM grant did not meet the full-node plan')
    if not (root / 'jobs.db').is_file() or not (root / 'config.yaml').is_file():
        errors.append('Missing campaign DB or config; refusing to initialize replacement files')
        statuses = {}
    else:
        try:
            api = ParslBox(db_path=root / 'jobs.db', config_path=root / 'config.yaml')
            statuses = {row['job_id']: row['status'] for row in api.list_jobs()}
        except (OSError, ParslBoxError) as exc:
            errors.append(f'Unable to read ParslBox campaign status: {exc}')
            statuses = {}
    jobs = {case['name']: job_report(root, case, batch, statuses.get(case['id']), hosts)
            for case in plan.get('jobs', [])}
    for name, job in jobs.items():
        errors.extend(f'{name}: {error}' for error in job['errors'])
    pairs, coverage, pair_errors = pair_reports(jobs, cpu_only=plan.get('gpus_per_node') == 0)
    errors.extend(pair_errors)
    workers = None
    if plan.get('distributed_workers'):
        workers, worker_errors = distributed_report(root, batch, hosts, jobs)
        errors.extend(worker_errors)
    analysis_status = statuses.get(plan.get('analysis_id'))
    if scheduler:
        if scheduler['state'] != 'COMPLETED' or scheduler['exit_code'] != '0:0':
            errors.append(f'Slurm ended {scheduler["state"]} ({scheduler["exit_code"]})')
        if analysis_status != 'Done' or not (root / 'report.in-batch.json').is_file():
            errors.append(f'Final Python analysis job did not complete ({analysis_status or "missing"}); '
                          'this report was generated on the login node')
    return {'ok': not errors, 'batch_id': batch, 'campaign_root': str(root), 'scheduler': scheduler,
            'requested': {key: value for key, value in plan.items() if key != 'jobs'}, 'actual_grant': grant,
            'analysis_job': {'id': plan.get('analysis_id'), 'status': analysis_status},
            'jobs': jobs, 'pairs': pairs, 'same_host_subnode_overlap': coverage, 'errors': errors,
            'distributed_workers': workers,
            'evidence_notes': ['LAMMPS rank bindings were measured immediately before exec, not inside MPI.',
                               'Python rank times use compute-node wall clocks; cross-node overlap assumes synchronized clocks.'],
            'first_actionable_error': first_actionable(root, plan, jobs) if errors and jobs else None}


def save_report(path, data):
    # Publish atomically so an interrupted reporter cannot leave a partial JSON file.
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.report-', delete=False) as out:
        json.dump(data, out, indent=2)
        out.write('\n')
    Path(out.name).replace(path)


if __name__ == '__main__':
    import os

    from parslbox.apps.utils import report_status

    root = Path.cwd().parent
    report = analyze(root, os.environ['SLURM_JOB_ID'])
    save_report(root / 'report.in-batch.json', report)
    # Done means the analyzer produced its report, not that its assertions passed.
    report_status('done')
