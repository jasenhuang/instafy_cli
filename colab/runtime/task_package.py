"""Task package loader and manifest/checksum verifier (unified script mode)."""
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
    'images': {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif'},
    'videos': {'.mp4', '.m4v', '.mov', '.webm', '.mkv', '.avi', '.mpg', '.mpeg'},
    'audios': {'.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.oga', '.opus', '.aiff', '.aif', '.wma'},
    'pose': {'.mp4', '.m4v', '.mov', '.webm', '.mkv', '.avi', '.mpg', '.mpeg'},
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
        if task.get('execution') != 'script':
            raise ValueError('Task package only supports script execution mode')
        if 'graph.json' in names:
            raise ValueError('Script package must not contain graph.json')
        metadata = ['task.json', 'sources.json', 'manifest.json']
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
        optional_runners = set()
        for runner_file in ('run.py', 'workflow.py'):
            if runner_file in names:
                if archive.getinfo(runner_file).file_size > 2 * 1024**2:
                    raise ValueError(f'Oversized runner file: {runner_file}')
                optional_runners.add(runner_file)
        if 'workflow.py' in optional_runners:
            expected_sha = data['task'].get('script_sha256')
            if not expected_sha or files['workflow.py']['sha256'] != expected_sha:
                raise ValueError('Bundled workflow.py does not match task script_sha256')
        refs = data['task'].get('references', {})
        allowed_ref_keys = {'images', 'videos', 'audios', 'pose'}
        if (not isinstance(refs, dict) or not {'images', 'videos'}.issubset(refs)
                or not set(refs).issubset(allowed_ref_keys)):
            raise ValueError('Invalid package reference lists')
        for kind in ('images', 'videos', 'audios'):
            if kind == 'audios' and kind not in refs:
                continue
            values = refs[kind]
            if not isinstance(values, list) or any(not isinstance(name, str) for name in values):
                raise ValueError('Invalid package reference lists')
        if 'pose' in refs and not isinstance(refs['pose'], str):
            raise ValueError('Invalid package reference lists')
        referenced = set()
        for kind in ('images', 'videos', 'audios'):
            if kind == 'audios' and kind not in refs:
                continue
            for index, name in enumerate(refs[kind], 1):
                suffix = PurePosixPath(name).suffix
                if name != f'inputs/{kind}/{index:02d}{suffix}' or suffix not in ALLOWED_EXTS[kind]:
                    raise ValueError('Non-normalized package reference path')
                referenced.add(name)
        if 'pose' in refs:
            pose_name = refs['pose']
            suffix = PurePosixPath(pose_name).suffix
            matches_own = pose_name == f'inputs/pose/01{suffix}' and suffix in ALLOWED_EXTS['pose']
            reuses_video = pose_name in refs['videos']
            if not matches_own and not reuses_video:
                raise ValueError('Non-normalized package reference path')
            referenced.add(pose_name)
        if (referenced != set(names) - set(metadata) - optional_runners - {'manifest.json'}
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
