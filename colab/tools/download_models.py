#!/usr/bin/env python3
"""Standalone CPU model cache downloader for Google Drive (no GPU, ComfyUI, or installs).
Default is read-only (--plan-downloads). Use --download-models explicitly to download.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlsplit

GiB = 2**30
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


def sources(spec, mirror):
    for src in spec.get('sources', []):
        urls = [src['url']]
        if src.get('mirror_url'):
            if mirror:
                urls.insert(0, src['mirror_url'])
            else:
                urls.append(src['mirror_url'])
        for url in urls:
            yield src['provider'], url


def download(dest, spec, mirror):
    if dest.exists():
        if file_ok(dest, spec):
            print('Verified, skip:', dest.name, flush=True)
            return
        raise ValueError(f'Existing file failed SHA-256 or size check; not overwriting: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    if part.exists() and part.stat().st_size >= spec['bytes']:
        if file_ok(part, spec):
            part.replace(dest)
            return
        raise ValueError(f'Invalid complete partial file: {part}; inspect/remove it before retrying.')
    for provider, url in sources(spec, mirror):
        host = urlsplit(url)
        if host.scheme != 'https' or host.hostname not in APPROVED_HOSTS or host.username or host.password:
            raise ValueError('Only approved HTTPS download origins are accepted.')
        print('Download:', dest.name, 'from', host.hostname, flush=True)
        extra = []
        config = None
        if provider == 'civitai' and host.hostname in CIVITAI_HOSTS:
            token = os.getenv('CIVITAI_TOKEN', '')
            if token:
                if not re.fullmatch(r'[\w.\-]+', token, re.ASCII):
                    raise ValueError('CIVITAI_TOKEN has unexpected characters')
                extra = ['--config', '-']
                config = f'header = "Authorization: Bearer {token}"\n'
        try:
            cmd('curl', '--fail', '--location', '--retry', '3', '--retry-delay', '2',
                '--connect-timeout', '20', '--proto', '=https', '--proto-redir', '=https',
                '--continue-at', '-', '--output', part, *extra, url, input=config, text=True)
        except subprocess.CalledProcessError:
            continue
        if file_ok(part, spec):
            part.replace(dest)
            return
        raise ValueError(f'Provider response failed size/SHA-256 verification: {part}; inspect before retrying.')
    raise RuntimeError(f'No reachable verified URL for {dest.name}; any partial download was kept.')


def download_models(cfg, directory, mirror, execute=False):
    """Download only resolved models; no GPU, Git checkout or Python installs."""
    directory = directory.resolve()
    selected = {name: spec for name, spec in cfg['models'].items()
                if spec.get('sources') and spec.get('sha256')}
    unresolved = [name for name in cfg['models'] if name not in selected]
    destinations = {name: path_in(directory, name) for name in selected}
    total = sum(spec['bytes'] for spec in selected.values())
    result = {'selected': len(selected), 'total_bytes': total,
              'unresolved': unresolved, 'verified': [], 'failed': {}}
    print(f'Models: {len(selected)} resolved, {len(unresolved)} skipped; '
          f'{total / 1e9:.2f} GB / {total / GiB:.2f} GiB', flush=True)
    print('Model cache:', directory, flush=True)
    for name, spec in selected.items():
        print(f"MODEL {name} | {spec['bytes'] / 1e9:.2f} GB", flush=True)
    if unresolved:
        print('Skipped (missing source/SHA-256):', json.dumps(unresolved, ensure_ascii=False), flush=True)
    if not execute:
        print('Read-only download plan — no directories or files are created.', flush=True)
        return result
    directory.mkdir(parents=True, exist_ok=True)
    status = directory / '.download-status.json'

    def save_status():
        result['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        status.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')

    save_status()
    for index, (name, spec) in enumerate(selected.items(), 1):
        print(f'[{index}/{len(selected)}] {name}', flush=True)
        try:
            download(destinations[name], spec, mirror)
        except Exception as error:
            result['failed'][name] = str(error)
            print('FAILED:', name, str(error), flush=True)
        else:
            result['verified'].append(name)
        save_status()
    print(f"Verified: {len(result['verified'])}; failed: {len(result['failed'])}; status: {status}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default_cfg = Path(__file__).with_name('sources.json')
    if not default_cfg.is_file():
        default_cfg = Path(__file__).resolve().parent.parent / 'sources.json'
    p.add_argument('--config', type=Path, default=default_cfg)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan-downloads', action='store_true', help='Preview all resolved model downloads; no GPU required')
    mode.add_argument('--download-models', action='store_true', help='Download all resolved models only; no GPU or installs')
    p.add_argument('--models-dir', type=Path, default=Path('/content/drive/MyDrive/aigc/models'))
    p.add_argument('--mirror', action='store_true', help='Prefer hf-mirror over huggingface.co')
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg.get('schema_version') != 1:
        p.error('Unsupported config schema')
    result = download_models(cfg, args.models_dir, args.mirror, args.download_models)
    if result['failed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
