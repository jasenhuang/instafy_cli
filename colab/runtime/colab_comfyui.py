"""Colab ComfyUI runtime helpers used by task_runtime.py (no public model downloads or sources.json)."""
from contextlib import contextmanager
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

GiB = 2**30
PINNED_GPU_PACKAGES = ('torch', 'torchvision', 'torchaudio', 'triton')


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
        constraint.write_text(''.join(f'{n}=={v}\n' for n,v in versions.items()))
        args = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '-c', constraint]
        for p in reqs:
            args.extend(('-r', p))
        cmd(*args)
        # Verify in a fresh process, not against the notebook kernel's already-loaded modules.
        cmd(sys.executable, '-c', 'import torch, torchvision; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable in the selected runtime"')


def request(endpoint, path, data=None, timeout=30):
    payload = json.dumps(data).encode() if data is not None else None
    req = Request(endpoint + path, data=payload, headers={'Content-Type':'application/json'})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except HTTPError as e:
        raise RuntimeError(f'{path} HTTP {e.code}: {e.read().decode(errors="replace")[:3500]}') from e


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


def prepare_input(root, src, normalize=False):
    place = root / 'input' / 'novel_colab'
    place.mkdir(parents=True, exist_ok=True)
    src = Path(src).absolute()
    if not src.is_file():
        raise ValueError(f'Input not found: {src}')
    # Use distinct names to avoid replacing a file from another notebook run.
    with tempfile.NamedTemporaryFile(dir=place, prefix='clip-' if normalize else 'image-',
                                     suffix='.mp4' if normalize else src.suffix, delete=False) as f:
        p = Path(f.name)
    try:
        if normalize:
            cmd('ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-i',src,
                '-t','5','-map','0:v:0','-vf','fps=24,scale=640:640:force_original_aspect_ratio=decrease:force_divisible_by=2','-an','-c:v','libx264','-pix_fmt','yuv420p',p)
        else:
            shutil.copyfile(src,p)
    except BaseException:
        p.unlink(missing_ok=True)
        raise
    return p.relative_to(root / 'input').as_posix()


def validate_graph(g, info):
    """Check references, required inputs and scalar types without queuing a render."""
    errors = []
    for nid, node in g.items():
        schema = info.get(node['class_type'])
        if not schema:
            errors.append(f"{nid}: unregistered {node['class_type']}")
            continue
        inputs = node['inputs']
        def check(group, prefix='', required=True):
            for name, spec in group.items():
                key = prefix + name
                kind = spec[0]
                meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                if key not in inputs:
                    if required and kind not in ('COMFY_AUTOGROW_V3', 'BDGROUP'):
                        errors.append(f'{nid}.{key}: missing required input')
                    continue
                value = inputs[key]
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                    target = g.get(value[0])
                    outputs = info.get(target['class_type'], {}).get('output', []) if target else []
                    if not target or not 0 <= value[1] < len(outputs):
                        errors.append(f'{nid}.{key}: invalid link {value}')
                    continue
                if kind == 'COMFY_DYNAMICCOMBO_V3':
                    option = next((o for o in meta.get('options', []) if o['key'] == value), None)
                    if option is None:
                        errors.append(f'{nid}.{key}: invalid dynamic option {value!r}')
                    else:
                        check(option.get('inputs', {}).get('required', {}), key + '.')
                        check(option.get('inputs', {}).get('optional', {}), key + '.', False)
                elif kind == 'INT' and (not isinstance(value, int) or isinstance(value, bool)):
                    errors.append(f'{nid}.{key}: expected INT')
                elif kind == 'FLOAT' and (not isinstance(value, (int, float)) or isinstance(value, bool)):
                    errors.append(f'{nid}.{key}: expected FLOAT')
                elif kind == 'BOOLEAN' and not isinstance(value, bool):
                    errors.append(f'{nid}.{key}: expected BOOLEAN')
                elif kind == 'STRING' and not isinstance(value, str):
                    errors.append(f'{nid}.{key}: expected STRING')
                elif isinstance(kind, list) and name not in ('image', 'file', 'audio') and value not in kind:
                    errors.append(f'{nid}.{key}: invalid choice {value!r}')
        check(schema.get('input', {}).get('required', {}))
        check(schema.get('input', {}).get('optional', {}), required=False)
        for key, value in inputs.items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                if value[0] not in g:
                    errors.append(f'{nid}.{key}: dangling link')
    if errors:
        raise ValueError('Graph validation failed:\n' + '\n'.join(errors))


def prepare_graph(root, profile, info, prefix):
    g = json.loads(json.dumps(profile['graph']))
    omitted = set()
    for nid, node in g.items():
        inputs = node['inputs']
        media_key = {'LoadImage': 'image', 'LoadVideo': 'file', 'LoadAudio': 'audio'}.get(node['class_type'])
        if media_key:
            if not inputs.get(media_key):
                omitted.add(nid)
            else:
                inputs[media_key] = prepare_input(root, inputs[media_key])
        if 'filename_prefix' in inputs:
            inputs['filename_prefix'] = f'{prefix}_{nid.replace(":", "_")}'
    for nid in omitted:
        del g[nid]
    for node in g.values():
        for key, value in list(node['inputs'].items()):
            if isinstance(value, list) and len(value) == 2 and value[0] in omitted:
                del node['inputs'][key]
    validate_graph(g, info)
    return g


@contextmanager
def comfy_server(root, port):
    if not root.joinpath('main.py').is_file():
        raise ValueError('Run --install for this profile first.')
    with tempfile.NamedTemporaryFile(dir=root, prefix='colab-comfy-', suffix='.log', delete=False) as logfile:
        print('ComfyUI log:', logfile.name, flush=True)
        env = {**os.environ, 'HF_HUB_OFFLINE':'1', 'HF_HUB_DISABLE_TELEMETRY':'1'}
        env.pop('CIVITAI_TOKEN', None)
        endpoint = f'http://127.0.0.1:{port}'
        try:
            request(endpoint, '/system_stats', timeout=2)
        except (URLError, TimeoutError):
            pass
        else:
            raise RuntimeError('That local port already has a ComfyUI process. Use a different --port.')
        proc = subprocess.Popen([sys.executable,'main.py','--listen','127.0.0.1','--port',str(port)],cwd=root,env=env,stdout=logfile,stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f'ComfyUI exited; inspect {logfile.name}')
                try:
                    info = request(endpoint, '/object_info', timeout=5)
                    if info:
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(2)
            else:
                raise RuntimeError(f'ComfyUI startup timeout: {logfile.name}')
            yield endpoint, info, logfile.name, proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def execute_graph(root, endpoint, g, prefix, timeout, logfile, proc):
    pid = request(endpoint,'/prompt',{'prompt':g})['prompt_id']
    print('Queued. Follow the log for stage timings.',flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        h = request(endpoint,f'/history/{pid}').get(pid)
        if h:
            if h.get('status',{}).get('status_str') != 'success':
                errors = [m[1].get('exception_message') for m in h.get('status',{}).get('messages',[]) if m[0]=='execution_error']
                raise RuntimeError(f'Workflow failed: {errors}; inspect {logfile}')
            directory = path_in(root/'output', str(Path(prefix).parent))
            files = [p for p in sorted(directory.glob(Path(prefix).name+'*')) if p.is_file()]
            if not files:
                raise RuntimeError('Graph succeeded but no output found; check the log.')
            return {'prompt_id':pid, 'files':files, 'history':h}
        if proc.poll() is not None:
            raise RuntimeError(f'ComfyUI exited; inspect {logfile}')
        time.sleep(5)
    raise TimeoutError(f'Workflow timeout; inspect {logfile}')
