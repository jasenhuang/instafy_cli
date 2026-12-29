#!/usr/bin/env python3
"""Direct GPU execution of frozen Colab script task packages with public model download (no Drive mount)."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from colab_comfyui import confirm_gpu, digest, download_model, file_ok, git_install, install_deps, path_in
from task_package import identifier, json_bytes, load_package


def require_script_package(package):
    if package['task'].get('execution') != 'script':
        raise ValueError('Colab only supports script task packages (execution="script")')


def resources(packages):
    core = packages[0]['sources']['core']
    models = {}
    plugins = {}
    for package in packages:
        source = package['sources']
        if source['core'] != core:
            raise ValueError('All tasks in one batch must pin the same ComfyUI core')
        for target, items in ((models, source['models']), (plugins, source['plugins'])):
            for name, spec in items.items():
                if name in target and target[name] != spec:
                    raise ValueError(f'Conflicting resource: {name}')
                target[name] = spec
    return core, models, plugins


def check_media(package, directory):
    for name in package['task']['references']['images']:
        from PIL import Image
        with Image.open(path_in(directory, name)) as image:
            image.load()
    for name in package['task']['references']['videos']:
        if not shutil.which('ffprobe'):
            raise ValueError('Media preflight requires ffprobe')
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_type',
             '-of', 'json', str(path_in(directory, name))],
            capture_output=True, text=True, check=True,
        )
        if not json.loads(result.stdout).get('streams'):
            raise ValueError(f'No video stream: {name}')


def run_script_task(runtime_dir, root, package, directory, stage_dir, prefix, timeout, log_path):
    task = package['task']
    script = task.get('script')
    if not script:
        raise ValueError('Script task is missing script')
    runtime_dir = Path(runtime_dir)
    script_path = path_in(runtime_dir, script)
    if not script_path.is_file():
        raise ValueError(f'Workflow script not found: {script}')
    expected = task.get('script_sha256')
    if not expected or digest(script_path) != expected:
        raise ValueError(f'Workflow script checksum mismatch: {script}')
    stage_dir = Path(stage_dir)
    result_path = stage_dir.with_name(stage_dir.name + '.result.json')
    runner = path_in(runtime_dir, 'workflow_runner.py')
    command = [
        sys.executable, str(runner),
        '--root', str(root),
        '--runtime-dir', str(runtime_dir),
        '--workflow', task['workflow'],
        '--task', str(Path(directory) / 'task.json'),
        '--package-dir', str(directory),
        '--output-dir', str(stage_dir),
        '--prefix', prefix,
        '--result', str(result_path),
    ]
    env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}
    env.pop('CIVITAI_TOKEN', None)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('ab') as log:
        proc = subprocess.Popen(command, cwd=str(root), env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise TimeoutError(f'Script workflow timeout; inspect {log_path}')
    if returncode != 0:
        tail = log_path.read_bytes()[-4000:].decode(errors='replace')
        raise RuntimeError(f'Script workflow failed (exit {returncode}): {tail}; inspect {log_path}')
    if not result_path.is_file():
        raise RuntimeError(f'Script workflow produced no result manifest; inspect {log_path}')
    details = json.loads(result_path.read_text())
    stage_root = stage_dir.resolve()
    files = []
    for raw in details.get('files', []):
        path = Path(raw)
        if not path.is_absolute():
            path = stage_root / path
        path = path.resolve()
        if not path.is_relative_to(stage_root) or not path.is_file():
            raise RuntimeError(f'Script workflow produced an invalid output: {raw}')
        files.append(path)
    if not files:
        raise RuntimeError('Script workflow produced no output files')
    return {'files': files, 'result': details}


def resolve_download_specs(models, sources_cfg):
    cfg_models = (sources_cfg or {}).get('models') or {}
    merged = {}
    for name, spec in models.items():
        entry = cfg_models.get(name)
        if not entry or entry.get('bytes') != spec['bytes'] or entry.get('sha256') != spec['sha256']:
            raise ValueError(f'sources.json entry missing or checksum mismatch for model: {name}')
        if not entry.get('sources'):
            raise ValueError(f'No public download URL in sources.json for model: {name}')
        merged[name] = {**spec, 'sources': entry['sources']}
    return merged


def run_batch(archives, sources_path, root, output, run_id, timeout=3600, mirror=False):
    identifier(run_id)
    archives = [Path(p).resolve() for p in archives]
    if not archives:
        raise ValueError('Empty batch')
    packages = []
    archive_shas = []
    for path in archives:
        pkg = load_package(path)
        require_script_package(pkg)
        packages.append(pkg)
        archive_shas.append(digest(path))
    ids = [p['task']['id'] for p in packages]
    if len(ids) != len({task_id.casefold() for task_id in ids}):
        raise ValueError('Duplicate task ids')

    core, models, plugins = resources(packages)
    sources_cfg = json.loads(Path(sources_path).read_text()) if sources_path else {}
    download_specs = resolve_download_specs(models, sources_cfg)

    with tempfile.TemporaryDirectory(prefix='aigc-media-check-') as check_tmp:
        for path, package in zip(archives, packages):
            directory = Path(check_tmp) / package['task']['id']
            load_package(path, directory)
            check_media(package, directory)

    confirm_gpu(root, models)
    git_install(root, core)
    for name, spec in plugins.items():
        git_install(path_in(root / 'custom_nodes', name), spec)
    install_deps(root, plugins)

    for name, spec in download_specs.items():
        destination = path_in(root / 'models', name)
        if destination.exists():
            if not file_ok(destination, spec):
                raise ValueError(f'Invalid existing local model: {name}')
            continue
        download_model(destination, spec, mirror=mirror)

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = output / f'batch-{run_id}.json'
    result = {
        'run_id': run_id, 'status': 'running', 'task_ids': ids, 'tasks': [],
        'log': str(output / f'batch-{run_id}.log'), 'core': core, 'models': models,
        'plugins': {name: spec['ref'] for name, spec in plugins.items()},
    }

    def save():
        report.write_bytes(json_bytes(result))

    save()
    runtime_dir = Path(__file__).resolve().parent
    batch_log = output / f'batch-{run_id}.log'
    script_logs = []
    with tempfile.TemporaryDirectory(prefix='aigc-run-') as temp:
        temp = Path(temp)
        try:
            for archive, archive_sha, package in zip(archives, archive_shas, packages):
                task = package['task']
                task_id = task['id']
                started = time.monotonic()
                directory = temp / task_id
                load_package(archive, directory)
                target = path_in(output, task_id + '/' + run_id)
                target.mkdir(parents=True, exist_ok=False)
                row = {
                    'id': task_id, 'workflow': task['workflow'], 'mode': 'script', 'task': task, 'files': [],
                    'package': {'path': str(archive), 'sha256': archive_sha},
                }
                try:
                    prefix = f'instafy_colab/{task_id}/{run_id}/result'
                    stage_dir = temp / (task_id + '-stage')
                    task_log = temp / (task_id + '.script.log')
                    script_logs.append(task_log)
                    response = run_script_task(runtime_dir, root, package, directory, stage_dir, prefix, timeout, task_log)
                    for source in response['files']:
                        destination = target / source.name
                        shutil.copyfile(source, destination)
                        sha = digest(source)
                        if digest(destination) != sha:
                            raise ValueError('Output copy checksum mismatch')
                        row['files'].append({'path': str(destination), 'bytes': destination.stat().st_size, 'sha256': sha})
                    row['status'] = 'success'
                except Exception as error:
                    row.update(status='failed', error_type=type(error).__name__, error=str(error))
                row['seconds'] = round(time.monotonic() - started, 2)
                metadata = target / 'result.json'
                metadata.write_bytes(json_bytes(row))
                row['metadata'] = str(metadata)
                result['tasks'].append(row)
                save()
                print('TASK_RESULT:', task_id, row['status'], flush=True)
                if row.get('error_type') == 'TimeoutError':
                    break
        finally:
            batch_log.write_bytes(b'')
            for part in script_logs:
                if Path(part).exists():
                    with open(batch_log, 'ab') as out, open(part, 'rb') as inp:
                        shutil.copyfileobj(inp, out)
    result['skipped'] = [task_id for task_id in ids if task_id not in {r['id'] for r in result['tasks']}]
    result['status'] = 'completed' if not result['skipped'] and all(row['status'] == 'success' for row in result['tasks']) else 'failed'
    save()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('archives', type=Path, nargs='+')
    run.add_argument('--sources', type=Path, required=True)
    run.add_argument('--root', type=Path, default=Path('/content/novel-comfyui'))
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--run-id', required=True)
    run.add_argument('--timeout', type=int, default=3600)
    run.add_argument('--mirror', action='store_true')
    args = p.parse_args()
    try:
        result = run_batch(args.archives, args.sources, args.root, args.output, args.run_id, args.timeout, mirror=args.mirror)
    except Exception as error:
        identifier(args.run_id)
        args.output.mkdir(parents=True, exist_ok=True)
        failure = {'run_id': args.run_id, 'status': 'failed', 'tasks': [], 'error_type': type(error).__name__, 'error': str(error)}
        (args.output / f'batch-{args.run_id}.json').write_bytes(json_bytes(failure))
        raise
    if result['skipped'] or any(row['status'] != 'success' for row in result['tasks']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
