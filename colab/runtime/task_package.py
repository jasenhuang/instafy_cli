"""Colab-side task package loader and manifest/checksum verifier."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile

from colab_comfyui import path_in

MAX_PACKAGE_BYTES = 2 * 1024**3
ALLOWED_EXTS = {
    'images': {'.png', '.jpg', '.jpeg', '.webp', '.bmp'},
    'videos': {'.mp4', '.mov', '.webm', '.mkv', '.avi'},
}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', value):
        raise ValueError('Task id must use 1-64 ASCII letters, digits, underscores or hyphens')
    return value


def load_package(path, destination=None):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [item.filename for item in entries]
        if len(names) != len(set(names)) or len(names) > 200 or sum(item.file_size for item in entries) > MAX_PACKAGE_BYTES:
            raise ValueError('Duplicate entries or oversized task package')
        for item in entries:
            name = PurePosixPath(item.filename)
            if (name.is_absolute() or '..' in name.parts or str(name) != item.filename
                    or '\\' in item.filename or item.is_dir() or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError('Unsafe package entry')
        for name in ('task.json', 'sources.json', 'manifest.json'):
            if name not in names or archive.getinfo(name).file_size > 2 * 1024**2:
                raise ValueError('Missing or oversized package metadata')
        task = json.loads(archive.read('task.json'))
        if not isinstance(task, dict):
            raise ValueError('Package metadata must be JSON objects')
        mode = task.get('execution', 'graph')
        if mode not in ('graph', 'script'):
            raise ValueError('Unsupported task execution mode')
        metadata = ['task.json', 'sources.json', 'manifest.json']
        if mode == 'graph':
            if 'graph.json' not in names or archive.getinfo('graph.json').file_size > 2 * 1024**2:
                raise ValueError('Missing or oversized package metadata')
            metadata.append('graph.json')
        elif 'graph.json' in names:
            raise ValueError('Script package must not contain graph.json')
        data = {name.removesuffix('.json'): json.loads(archive.read(name)) for name in metadata}
        if any(not isinstance(value, dict) for value in data.values()):
            raise ValueError('Package metadata must be JSON objects')
        files = data['manifest'].get('files', {})
        if not isinstance(files, dict):
            raise ValueError('Invalid package manifest')
        if (type(data['manifest'].get('schema_version')) is not int
                or data['manifest'].get('schema_version') != 1
                or set(files) != set(names) - {'manifest.json'}):
            raise ValueError('Package manifest does not match its files')
        identifier(data['task'].get('id'))
        for name, spec in files.items():
            if not isinstance(spec, dict) or set(spec) != {'bytes', 'sha256'}:
                raise ValueError('Invalid manifest file metadata')
            with archive.open(name) as stream:
                sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            if archive.getinfo(name).file_size != spec['bytes'] or sha != spec['sha256']:
                raise ValueError(f'Package checksum mismatch: {name}')
        refs = data['task'].get('references', {})
        if (not isinstance(refs, dict) or set(refs) != {'images', 'videos'} or any(
                not isinstance(values, list) or any(not isinstance(name, str) for name in values)
                for values in refs.values())):
            raise ValueError('Invalid package reference lists')
        for kind, values in refs.items():
            for index, name in enumerate(values, 1):
                suffix = PurePosixPath(name).suffix
                if name != f'inputs/{kind}/{index:02d}{suffix}' or suffix not in ALLOWED_EXTS[kind]:
                    raise ValueError('Non-normalized package reference path')
        referenced = {name for values in refs.values() for name in values}
        if (referenced != set(names) - set(metadata) - {'manifest.json'}
                or any(not name.startswith('inputs/') for name in referenced)):
            raise ValueError('Package reference files do not match the task')
        if destination is not None:
            destination = Path(destination)
            destination.mkdir(parents=True, exist_ok=False)
            for name in names:
                dest = path_in(destination, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, dest.open('wb') as output:
                    shutil.copyfileobj(source, output)
    return data
