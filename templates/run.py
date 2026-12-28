#!/usr/bin/env python3
"""Self-contained runner bundled inside an `instafy pack` task package.

Unzip the task archive on any machine that can reach a ComfyUI HTTP server
(default http://127.0.0.1:8188) and run:

    python3 run.py
    python3 run.py --url http://127.0.0.1:8188 -o ./outputs
    python3 run.py --async
    python3 run.py --dry-run

Uses only the Python 3 standard library; no extra packages or ComfyUI path
configuration are required.
"""
import argparse
import copy
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import uuid

BASE_DIR = Path(__file__).resolve().parent

MEDIA_LOAD_FIELDS = {
    'LoadImage': ('image', 'file'),
    'LoadImageMask': ('image', 'file'),
    'LoadImageOutput': ('image', 'file'),
    'LoadVideo': ('file', 'video', 'filename'),
    'VHS_LoadVideo': ('video', 'file', 'filename'),
    'VHS_LoadVideoPath': ('video', 'file', 'filename'),
    'LoadAudio': ('audio', 'file', 'filename'),
    'VHS_LoadAudio': ('audio', 'file', 'filename'),
    'VHS_LoadAudioUpload': ('audio', 'file', 'filename'),
}

DIRECTOR_CLASS_TYPES = {'MiniMaxH3Director', 'ComfyMiniMaxH3Director'}
VIDEO_SAVE_NODES = {'SaveVideo', 'VHS_VideoCombine', 'SaveAnimatedWEBP', 'SaveAnimatedWEBM'}
DIRECTOR_PATH_KEYS = ('imageFile', 'videoFile', 'audioFile')

MIME_OVERRIDES = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
    '.bmp': 'image/bmp',
    '.mp4': 'video/mp4',
    '.m4v': 'video/x-m4v',
    '.mov': 'video/quicktime',
    '.webm': 'video/webm',
    '.mkv': 'video/x-matroska',
    '.avi': 'video/x-msvideo',
    '.mp3': 'audio/mpeg',
    '.wav': 'audio/wav',
    '.flac': 'audio/flac',
    '.m4a': 'audio/mp4',
    '.aac': 'audio/aac',
    '.ogg': 'audio/ogg',
    '.opus': 'audio/opus',
}


def log(msg):
    sys.stderr.write(msg + '\n')
    sys.stderr.flush()


def resolve_inside(base, rel):
    base = Path(base).resolve()
    target = (base / rel).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f'Path escapes directory: {rel}')
    return target


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def is_link(value):
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    )


def is_save_node(class_type):
    return class_type.startswith('Save') or class_type in VIDEO_SAVE_NODES


def format_comfy_error(raw_text):
    try:
        data = json.loads(raw_text)
    except Exception:
        return raw_text[:2000]
    if not isinstance(data, dict):
        return str(data)[:2000]
    lines = []
    err = data.get('error')
    if isinstance(err, dict) and 'message' in err:
        lines.append(str(err['message']))
    elif err:
        lines.append(err if isinstance(err, str) else json.dumps(err, ensure_ascii=False))
    for nid, node_err in (data.get('node_errors') or {}).items():
        if not isinstance(node_err, dict):
            continue
        cls = node_err.get('class_type', '')
        for item in node_err.get('errors') or []:
            if isinstance(item, dict):
                msg = f"{item.get('message', '')} {item.get('details', '')}".strip()
                lines.append(f'Node {nid} ({cls}): {msg}')
    return '\n'.join(lines) or raw_text[:2000]


def http_json(base_url, pathname, payload=None, timeout=60):
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = Request(base_url + pathname, data=data, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'{pathname} HTTP {exc.code}: {format_comfy_error(body)}') from exc
    except (URLError, OSError) as exc:
        raise RuntimeError(f'Cannot connect to ComfyUI ({base_url}): {exc}') from exc


def upload_media(base_url, file_path, upload_name, subfolder, timeout=120):
    boundary = '----instafy' + uuid.uuid4().hex
    ext = Path(file_path).suffix.lower()
    mime = MIME_OVERRIDES.get(ext) or mimetypes.guess_type(upload_name)[0] or 'application/octet-stream'
    file_bytes = Path(file_path).read_bytes()

    parts = []
    for key, val in (('subfolder', subfolder), ('type', 'input'), ('overwrite', 'true')):
        parts.append(
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
            f'{val}\r\n'.encode('utf-8')
        )
    parts.append(
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="image"; filename="{upload_name}"\r\n'
        f'Content-Type: {mime}\r\n\r\n'.encode('utf-8')
    )
    parts.append(file_bytes)
    parts.append(f'\r\n--{boundary}--\r\n'.encode('utf-8'))
    body = b''.join(parts)

    req = Request(
        base_url + '/upload/image',
        data=body,
        headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
        method='POST',
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8'))
    except HTTPError as exc:
        err = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'Upload {file_path} failed (HTTP {exc.code}): {format_comfy_error(err)}') from exc
    except (URLError, OSError) as exc:
        raise RuntimeError(f'Cannot connect to ComfyUI ({base_url}): {exc}') from exc

    sub = data.get('subfolder') or ''
    name = data['name']
    return f'{sub}/{name}' if sub else name


def download_output(base_url, ref, dest_path, timeout=300):
    qs = urlencode({
        'filename': ref['filename'],
        'subfolder': ref.get('subfolder') or '',
        'type': ref.get('type') or 'output',
    })
    req = Request(f'{base_url}/view?{qs}')
    try:
        with urlopen(req, timeout=timeout) as resp:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(dest_path, 'wb') as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
    except HTTPError as exc:
        raise RuntimeError(f"Download {ref['filename']} failed: HTTP {exc.code}") from exc
    except (URLError, OSError) as exc:
        raise RuntimeError(f"Download {ref['filename']} failed: {exc}") from exc


def verify_manifest(base_dir):
    manifest_path = base_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing manifest.json in {base_dir}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = manifest.get('files')
    if manifest.get('schema_version') != 1 or not isinstance(files, dict):
        raise ValueError('Invalid manifest.json')
    for rel, spec in files.items():
        target = resolve_inside(base_dir, rel)
        if not target.is_file():
            raise ValueError(f'Missing package file: {rel}')
        if target.stat().st_size != spec.get('bytes') or sha256_file(target) != spec.get('sha256'):
            raise ValueError(f'Checksum mismatch: {rel}')
    return manifest


def collect_task_references(task):
    refs = task.get('references', {})
    names = []
    for kind in ('images', 'videos', 'audios'):
        for name in refs.get(kind, []):
            if name not in names:
                names.append(name)
    pose = refs.get('pose')
    if isinstance(pose, str) and pose and pose not in names:
        names.append(pose)
    return names


def rewrite_director_timeline(value, media_map):
    if isinstance(value, list):
        return [rewrite_director_timeline(item, media_map) for item in value]
    if isinstance(value, dict):
        updated = {k: rewrite_director_timeline(v, media_map) for k, v in value.items()}
        for key in DIRECTOR_PATH_KEYS:
            raw = updated.get(key)
            if isinstance(raw, str) and raw:
                if raw in media_map:
                    mapped = media_map[raw]
                    updated[key] = mapped
                    if 'fileName' in updated:
                        updated['fileName'] = Path(mapped).name
                    if 'subfolder' in updated:
                        updated['subfolder'] = ''
                    if 'type' in updated:
                        updated['type'] = 'input'
                elif raw.startswith('inputs/'):
                    raise ValueError(f'Director timeline references undeclared task file: {raw}')
        return updated
    return value


def required_input_names(info, class_type):
    schema = info.get(class_type, {})
    required = schema.get('input', {}).get('required', {})
    names = []
    for name, spec in required.items():
        if isinstance(spec, list) and spec and spec[0] in ('COMFY_AUTOGROW_V3', 'BDGROUP'):
            continue
        names.append(name)
    return names


def prune_omitted_nodes(graph, omitted, info):
    doomed = set(omitted)
    queue = list(doomed)
    while queue:
        nid = queue.pop()
        if nid not in graph:
            continue
        del graph[nid]

        for other in graph.values():
            inputs = other.get('inputs', {})
            for key, val in list(inputs.items()):
                if is_link(val) and val[0] == nid:
                    del inputs[key]

        if not info:
            continue
        for other_id, other in list(graph.items()):
            if other_id in doomed:
                continue
            other_inputs = other.get('inputs', {})
            missing = any(
                field not in other_inputs
                and not any(k.startswith(f'{field}.') for k in other_inputs)
                for field in required_input_names(info, other.get('class_type', ''))
            )
            if missing:
                doomed.add(other_id)
                queue.append(other_id)


def prepare_graph(raw_graph, media_map, info, prefix):
    graph = copy.deepcopy(raw_graph)
    had_save = any(is_save_node(node.get('class_type', '')) for node in graph.values())
    omitted = set()

    for nid, node in graph.items():
        class_type = node.get('class_type', '')
        inputs = node.get('inputs', {})

        if class_type in MEDIA_LOAD_FIELDS:
            matched_field = next((f for f in MEDIA_LOAD_FIELDS[class_type] if f in inputs), None)
            if matched_field is not None:
                val = inputs[matched_field]
                if not is_link(val):
                    if val in (None, ''):
                        omitted.add(nid)
                    elif isinstance(val, str):
                        if val in media_map:
                            inputs[matched_field] = media_map[val]
                        elif val.startswith('inputs/'):
                            raise ValueError(f'Graph references undeclared task file: {val}')

        if class_type in DIRECTOR_CLASS_TYPES:
            raw_timeline = inputs.get('timeline_data')
            if isinstance(raw_timeline, str) and raw_timeline.strip():
                try:
                    parsed = json.loads(raw_timeline)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    inputs['timeline_data'] = json.dumps(
                        rewrite_director_timeline(parsed, media_map),
                        ensure_ascii=False,
                    )

        if is_save_node(class_type) and 'filename_prefix' in inputs and not is_link(inputs['filename_prefix']):
            inputs['filename_prefix'] = f'{prefix}_{nid.replace(":", "_")}'

    if omitted:
        prune_omitted_nodes(graph, omitted, info)
        if had_save and not any(is_save_node(node.get('class_type', '')) for node in graph.values()):
            raise ValueError('Workflow cannot run after pruning unused media slots (save node removed)')

    errors = []
    for nid, node in graph.items():
        class_type = node.get('class_type', '')
        if info and class_type not in info:
            errors.append(f'{nid}: unregistered {class_type}')
        for key, value in (node.get('inputs') or {}).items():
            if is_link(value) and value[0] not in graph:
                errors.append(f'{nid}.{key}: dangling link {value}')
    if errors:
        raise ValueError('Graph validation failed:\n' + '\n'.join(errors))

    return graph


def collect_output_refs(entry):
    refs = []
    seen = set()
    for node_out in (entry.get('outputs') or {}).values():
        if not isinstance(node_out, dict):
            continue
        for value in node_out.values():
            if not isinstance(value, list):
                continue
            for item in value:
                if not isinstance(item, dict):
                    continue
                filename = item.get('filename')
                if not isinstance(filename, str) or not filename:
                    continue
                item_type = item.get('type')
                if item_type and item_type != 'output':
                    continue
                key = (filename, item.get('subfolder') or '')
                if key not in seen:
                    seen.add(key)
                    refs.append(item)
    return refs


def check_history_error(entry):
    status = entry.get('status') or {}
    if status.get('status_str') == 'error':
        messages = status.get('messages') or []
        errors = [
            m[1].get('exception_message')
            for m in messages
            if isinstance(m, list) and len(m) >= 2 and m[0] == 'execution_error' and isinstance(m[1], dict)
        ]
        detail = '; '.join(e for e in errors if e) or json.dumps(messages, ensure_ascii=False)[:2000]
        raise RuntimeError(f'ComfyUI execution failed: {detail}')


def unique_target(out_dir, filename):
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = out_dir / filename
    idx = 2
    while candidate.exists():
        candidate = out_dir / f'{stem}-{idx}{suffix}'
        idx += 1
    return candidate


def run_task(base_dir, url, out_dir, timeout=1800, async_mode=False, skip_verify=False, dry_run=False):
    base_dir = Path(base_dir).resolve()
    base_url = url.rstrip('/')
    if not skip_verify:
        verify_manifest(base_dir)
        log('Manifest SHA-256 verification passed.')

    task = json.loads((base_dir / 'task.json').read_text(encoding='utf-8'))
    if task.get('execution', 'graph') != 'graph':
        raise RuntimeError(f"Unsupported execution mode for standalone run.py: {task.get('execution')}")
    raw_graph = json.loads((base_dir / 'graph.json').read_text(encoding='utf-8'))

    task_id = task['id']
    run_id = 'run-' + uuid.uuid4().hex[:12]
    subfolder = f'instafy_tasks/{task_id}_{run_id}'
    refs = collect_task_references(task)

    if dry_run:
        media_map = {m: f"{subfolder}/{m.removeprefix('inputs/').replace('/', '_')}" for m in refs}
        info = None
        try:
            info = http_json(base_url, '/object_info', timeout=30)
        except Exception as exc:
            log(f'Note: skipped live /object_info check ({exc})')
        prepare_graph(raw_graph, media_map, info, f'instafy_tasks/{task_id}/{run_id}')
        log(f'Dry-run OK: {task_id} ({task["workflow"]})')
        return {'id': task_id, 'run_id': run_id, 'status': 'dry-run', 'files': []}

    # 1. Fetch /object_info once (needed for pruning unused media slots and validating node classes)
    info = http_json(base_url, '/object_info', timeout=60)

    # 2. Upload all reference media to isolated subfolder on ComfyUI
    media_map = {}
    for member in refs:
        src = resolve_inside(base_dir, member)
        upload_name = member.removeprefix('inputs/').replace('/', '_')
        log(f'Uploading {member} -> {subfolder}/{upload_name} ...')
        media_map[member] = upload_media(base_url, src, upload_name, subfolder)

    # 3. Prepare and submit graph
    prefix = f'instafy_tasks/{task_id}/{run_id}'
    graph = prepare_graph(raw_graph, media_map, info, prefix)
    started = time.monotonic()
    resp = http_json(
        base_url,
        '/prompt',
        {'prompt': graph, 'client_id': f'instafy-pkg-{os.getpid()}'},
        timeout=60,
    )
    prompt_id = resp.get('prompt_id')
    if not prompt_id:
        raise RuntimeError(f'/prompt did not return prompt_id: {resp}')
    log(f'Queued {task_id} ({task["workflow"]}), prompt_id={prompt_id}')

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    if async_mode:
        result = {
            'id': task_id,
            'run_id': run_id,
            'workflow': task['workflow'],
            'prompt_id': prompt_id,
            'status': 'queued',
            'task': task,
            'files': [],
        }
        (out_path / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(prompt_id)
        return result

    # 4. Poll until completion
    deadline = started + timeout
    last_tick = started
    entry = None
    while time.monotonic() < deadline:
        history = http_json(base_url, f'/history/{prompt_id}', timeout=30)
        if isinstance(history, dict) and prompt_id in history:
            entry = history[prompt_id]
            break
        now = time.monotonic()
        if now - last_tick >= 15:
            log(f'Waiting... {now - started:.1f}s elapsed')
            last_tick = now
        time.sleep(2)
    if entry is None:
        raise TimeoutError(f'Timeout ({timeout}s) waiting for prompt_id={prompt_id}')

    check_history_error(entry)
    output_refs = collect_output_refs(entry)
    if not output_refs:
        raise RuntimeError('Task completed but produced no output files')

    # 5. Download outputs and write result.json
    saved_files = []
    for ref in output_refs:
        dest = unique_target(out_path, ref['filename'])
        download_output(base_url, ref, dest)
        saved_files.append({
            'filename': dest.name,
            'path': str(dest),
            'bytes': dest.stat().st_size,
            'sha256': sha256_file(dest),
        })

    elapsed = round(time.monotonic() - started, 2)
    result = {
        'id': task_id,
        'run_id': run_id,
        'workflow': task['workflow'],
        'prompt_id': prompt_id,
        'status': 'success',
        'seconds': elapsed,
        'task': task,
        'files': saved_files,
    }
    (out_path / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    log(f'Done in {elapsed}s -> {out_path}')
    for f in saved_files:
        print(f['path'])
    return result


def main():
    parser = argparse.ArgumentParser(description='Run this unpacked Instafy task package against a ComfyUI server.')
    parser.add_argument('--url', default=os.environ.get('COMFY_URL', 'http://127.0.0.1:8188'),
                        help='ComfyUI HTTP URL (default: $COMFY_URL or http://127.0.0.1:8188)')
    parser.add_argument('-o', '--out', default=str(BASE_DIR / 'outputs'),
                        help='Output directory for generated files and result.json (default: ./outputs)')
    parser.add_argument('--timeout', type=int, default=1800, help='Wait timeout in seconds (default: 1800)')
    parser.add_argument('-a', '--async', dest='async_mode', action='store_true',
                        help='Submit to ComfyUI queue and exit immediately with prompt_id')
    parser.add_argument('--skip-verify', action='store_true', help='Skip manifest.json SHA-256 verification')
    parser.add_argument('--dry-run', action='store_true', help='Verify package and graph without submitting')
    args = parser.parse_args()

    try:
        run_task(
            BASE_DIR,
            url=args.url,
            out_dir=args.out,
            timeout=args.timeout,
            async_mode=args.async_mode,
            skip_verify=args.skip_verify,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        log(f'Error: {exc}')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
