"""Colab environment helpers used by task_runtime.py (direct GPU setup + verified public model download)."""
import hashlib
import importlib.metadata as md
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

GiB = 2**30
PINNED_GPU_PACKAGES = ('torch', 'torchvision', 'torchaudio', 'triton')
APPROVED_HOSTS = {'huggingface.co', 'hf-mirror.com', 'civitai.com', 'www.civitai.com', 'civitai.red'}
CIVITAI_HOSTS = {'civitai.com', 'www.civitai.com', 'civitai.red'}


def cmd(*parts, **kwargs):
    return subprocess.run([str(p) for p in parts], check=True, **kwargs)


def path_in(base, name):
    p = (base / name).resolve()
    if not p.is_relative_to(base.resolve()):
        raise ValueError(f'Path outside target directory: {name}')
    return p


def digest(p):
    sha = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def file_ok(p, spec):
    return (p.is_file() and bool(spec.get('sha256')) and p.stat().st_size == spec['bytes']
            and digest(p) == spec['sha256'])


def git_install(dest, spec):
    url, ref = spec['git'], spec.get('commit') or spec.get('ref')
    if not url or not ref:
        raise ValueError(f'Missing pinned Git source: {dest.name}')
    if dest.exists():
        if not (dest / '.git').exists():
            raise ValueError(f'Not a managed Git checkout; pick a clean --root: {dest}')
        got = cmd('git', '-C', dest, 'rev-parse', 'HEAD', capture_output=True, text=True).stdout.strip()
        if got != ref or cmd('git', '-C', dest, 'status', '--porcelain', '--untracked-files=no', capture_output=True, text=True).stdout.strip():
            raise ValueError(f'Existing checkout differs or has edits: {dest}; pick a clean --root')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.clone-', dir=dest.parent) as tmp:
        stage = Path(tmp) / 'repo'
        stage.mkdir()
        cmd('git', '-C', stage, 'init', '-q')
        cmd('git', '-C', stage, 'remote', 'add', 'origin', url)
        target = f"refs/tags/{spec['tag']}" if spec.get('tag') else ref
        cmd('git', '-C', stage, 'fetch', '-q', '--depth=1', 'origin', target)
        if spec.get('sparse'):
            cmd('git', '-C', stage, 'sparse-checkout', 'set', '--no-cone', *spec['sparse'])
        cmd('git', '-C', stage, 'checkout', '-q', '--detach', 'FETCH_HEAD')
        got = cmd('git', '-C', stage, 'rev-parse', 'HEAD', capture_output=True, text=True).stdout.strip()
        if got != ref:
            raise ValueError(f'Git commit mismatch for {dest.name}: {got} != {ref}')
        stage.rename(dest)


def install_deps(root, plugins):
    reqs = [root / 'requirements.txt']
    for name, spec in plugins.items():
        p = root / 'custom_nodes' / name / spec.get('requirements_subdir', '') / 'requirements.txt'
        if p.is_file():
            reqs.append(p)
    versions = {}
    for name in PINNED_GPU_PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            if name in ('torch', 'torchvision'):
                raise RuntimeError(f'Colab GPU runtime is missing {name}; select a compatible runtime first.')
    with tempfile.TemporaryDirectory(prefix='comfy-deps-') as tmp:
        constraint = Path(tmp) / 'gpu-versions.txt'
        constraint.write_text(''.join(f'{n}=={v}\n' for n, v in versions.items()))
        args = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '-c', constraint]
        for p in reqs:
            args.extend(('-r', p))
        cmd(*args)
        # Verify in a fresh process, not against the notebook kernel's already-loaded modules.
        cmd(sys.executable, '-c', 'import torch, torchvision; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable in the selected runtime"')


def iter_model_urls(spec, mirror=False):
    for src in spec.get('sources', []):
        urls = [src['url']]
        if src.get('mirror_url'):
            if mirror:
                urls.insert(0, src['mirror_url'])
            else:
                urls.append(src['mirror_url'])
        for url in urls:
            yield src.get('provider', ''), url


def download_model(dest, spec, mirror=False):
    if dest.exists():
        if file_ok(dest, spec):
            print('MODEL_VERIFIED:', dest.name, flush=True)
            return
        raise ValueError(f'Invalid existing local model: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    if part.exists() and part.stat().st_size >= spec['bytes']:
        if file_ok(part, spec):
            part.replace(dest)
            print('MODEL_READY:', dest.name, flush=True)
            return
        part.unlink()
    urls = list(iter_model_urls(spec, mirror))
    if not urls:
        raise ValueError(f'No public download URL in sources.json for model: {dest.name}')
    for provider, url in urls:
        parsed = urlsplit(url)
        if parsed.scheme != 'https' or parsed.hostname not in APPROVED_HOSTS or parsed.username or parsed.password:
            raise ValueError(f'Unapproved download origin for {dest.name}: {parsed.hostname}')
        print('MODEL_DOWNLOAD:', dest.name, 'from', parsed.hostname, flush=True)
        extra = []
        config = None
        if provider == 'civitai' and parsed.hostname in CIVITAI_HOSTS:
            token = os.getenv('CIVITAI_TOKEN', '')
            if token:
                if not re.fullmatch(r'[\w.\-]+', token, re.ASCII):
                    raise ValueError('CIVITAI_TOKEN has unexpected characters')
                extra = ['--config', '-']
                config = f'header = "Authorization: Bearer {token}"\n'
        try:
            cmd(
                'curl', '--fail', '--location', '--retry', '3', '--retry-delay', '2',
                '--connect-timeout', '20', '--proto', '=https', '--proto-redir', '=https',
                '--continue-at', '-', '--output', part, *extra, url, input=config, text=True,
            )
        except subprocess.CalledProcessError:
            continue
        if file_ok(part, spec):
            part.replace(dest)
            print('MODEL_READY:', dest.name, flush=True)
            return
        raise ValueError(f'Downloaded model failed size/SHA-256 verification: {dest.name}')
    raise RuntimeError(f'No reachable verified URL for model: {dest.name}')


def confirm_gpu(root, specifications):
    g = cmd('nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader', capture_output=True, text=True)
    print('GPU:', g.stdout.strip(), flush=True)
    ancestor = next(p for p in (root, *root.parents) if p.exists())
    free = shutil.disk_usage(ancestor).free
    need = 5 * GiB
    for name, spec in specifications.items():
        p = path_in(root / 'models', name)
        if not p.exists():
            part = p.with_name(p.name + '.part')
            need += max(0, spec['bytes'] - (part.stat().st_size if part.is_file() else 0))
    print(f'Disk free: {free/GiB:.1f} GiB; estimated additional requirement: {need/GiB:.1f} GiB', flush=True)
    if free < need:
        raise RuntimeError('Not enough disk space. Select a larger runtime or use a persistent GPU VM.')
