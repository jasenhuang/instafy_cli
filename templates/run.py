#!/usr/bin/env python3
"""Standalone in-process ComfyUI runner bundled inside `instafy pack` task archives.

Zero third-party dependencies beyond Python stdlib and the target host's ComfyUI Python environment.
Usage:
  unzip task.zip -d task && cd task
  /path/to/comfyui-python run.py --comfy-root /root/ComfyUI
"""
import argparse
import asyncio
import gc
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.request
import uuid


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_inside(base: Path, name: str) -> Path:
    resolved_base = base.resolve()
    target = (resolved_base / name).resolve()
    if not target.is_relative_to(resolved_base):
        raise ValueError(f'Path outside target directory: {name}')
    return target


def verify_manifest(package_dir: Path, task: dict) -> None:
    manifest_path = package_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise RuntimeError(f'Missing manifest.json in {package_dir}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = manifest.get('files')
    if manifest.get('schema_version') != 1 or not isinstance(files, dict):
        raise RuntimeError('Invalid manifest.json')
    for rel, spec in files.items():
        target = resolve_inside(package_dir, rel)
        if not target.is_file():
            raise RuntimeError(f'Missing file listed in manifest: {rel}')
        actual_size = target.stat().st_size
        actual_sha = sha256_file(target)
        if actual_size != spec.get('bytes') or actual_sha != spec.get('sha256'):
            raise RuntimeError(f'Checksum mismatch for {rel}')
    workflow_path = package_dir / 'workflow.py'
    if not workflow_path.is_file():
        raise RuntimeError(f'Missing workflow.py in {package_dir}')
    expected_sha = task.get('script_sha256')
    if expected_sha and sha256_file(workflow_path) != expected_sha:
        raise RuntimeError('workflow.py checksum does not match task.json script_sha256')


def check_models(comfy_root: Path, sources: dict) -> None:
    models = sources.get('models') or {}
    if not isinstance(models, dict) or not models:
        return
    models_root = comfy_root / 'models'
    missing = []
    for rel in sorted(models):
        target = resolve_inside(models_root, rel)
        if not target.is_file():
            missing.append(rel)
    if missing:
        listing = '\n'.join(f'  - {models_root / rel}' for rel in missing)
        raise RuntimeError(
            f'Missing {len(missing)} required model file(s) under {models_root}:\n{listing}\n'
            'Pass --skip-model-check to bypass this preflight check.'
        )


def free_comfy_server(url: str) -> None:
    endpoint = url.rstrip('/') + '/free'
    payload = json.dumps({'unload_models': True, 'free_memory': True}).encode('utf-8')
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
        print(f'Requested VRAM release from {endpoint}', file=sys.stderr, flush=True)
    except urllib.error.URLError as exc:
        print(f'Warning: failed to contact {endpoint} ({exc}); continuing anyway', file=sys.stderr, flush=True)


_CACHEABLE_LOADERS = frozenset({
    'CLIPLoader',
    'DualCLIPLoader',
    'CLIPLoaderGGUF',
    'DualCLIPLoaderGGUF',
    'UNETLoader',
    'UnetLoaderGGUF',
    'UnetLoaderGGUFAdvanced',
    'CheckpointLoaderSimple',
    'VAELoader',
    'FrameInterpolationModelLoader',
    'LatentUpscaleModelLoader',
})


class ScriptContext:
    """In-process ComfyUI execution context matching colab/runtime/workflow_runner.py."""

    def __init__(
        self,
        root: Path,
        output_dir: Path,
        prefix: str,
        workflow: str,
        task: dict,
        plugins: list[str] | None = None,
        cache_loaders: bool = False,
    ):
        self.root = root.resolve()
        self.output_dir = output_dir.resolve()
        self.prefix = prefix
        self.workflow = workflow
        self.task = task
        self._declared_plugins: list[str] = list(plugins or [])
        self._loaded_plugins: set[str] = set()
        self._builtin_extras_loaded = False
        self._nodes = None
        self._extra_initialized = False
        self._current_node_id = None
        self._cache_loaders = bool(cache_loaders)
        self._loader_cache: dict = {}

    def _apply_output_dir(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            import folder_paths
            folder_paths.output_directory = str(self.output_dir)
            folder_paths.get_output_directory = lambda _d=str(self.output_dir): _d
        except Exception:
            pass
        try:
            import comfy.cli_args
            if hasattr(comfy.cli_args, 'args'):
                comfy.cli_args.args.output_directory = str(self.output_dir)
        except Exception:
            pass

    def configure_task(
        self,
        output_dir: Path,
        prefix: str,
        workflow: str,
        task: dict,
        plugins: list[str] | None = None,
    ):
        if workflow != self.workflow and self._loader_cache:
            self._loader_cache.clear()
            self.clear_vram()
        self.output_dir = output_dir.resolve()
        self.prefix = prefix
        self.workflow = workflow
        self.task = task
        self._declared_plugins = list(plugins or [])
        self._current_node_id = None
        self._apply_output_dir()

    def prepare_comfy(self):
        if self._nodes is not None:
            self._apply_output_dir()
            return self
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
        os.chdir(self.root)
        old_argv = sys.argv
        sys.argv = [str(self.root / 'main.py')]
        try:
            import folder_paths  # noqa: F401
            import comfy.model_management as mm
            import nodes
        finally:
            sys.argv = old_argv
        try:
            import torch
            if torch.cuda.is_available():
                total_vram = torch.cuda.get_device_properties(0).total_memory
                if total_vram <= 28 * (1024 ** 3):
                    min_reserve = int(2.5 * (1024 ** 3))
                    if getattr(mm, 'EXTRA_RESERVED_VRAM', 0) < min_reserve:
                        mm.EXTRA_RESERVED_VRAM = min_reserve
        except Exception:
            pass
        self._nodes = nodes
        self._apply_output_dir()
        try:
            from server import PromptServer
            if getattr(PromptServer, 'instance', None) is None:
                class _DummyRoutes:
                    def _reg(self, *args, **kwargs):
                        return lambda fn: fn
                    get = post = put = delete = patch = head = options = route = static = view = _reg

                class _DummyRouter:
                    frozen = False
                    def _noop(self, *args, **kwargs):
                        return None
                    add_get = add_post = add_put = add_delete = add_route = add_routes = add_static = _noop

                class _DummyApp:
                    def __init__(self):
                        self.router = _DummyRouter()
                    def add_routes(self, *args, **kwargs):
                        return None

                class _DummyPromptQueue:
                    def __init__(self):
                        self.currently_running = {}
                        self.queue = []
                    def get_current_queue(self):
                        return ([], [])
                    def get_current_queue_volatile(self):
                        return ([], [])
                    def get_history(self, *args, **kwargs):
                        return {}

                class _DummyNodeReplaceManager:
                    def register(self, *args, **kwargs):
                        return None

                class _DummyPromptServer:
                    def __init__(self):
                        self.routes = _DummyRoutes()
                        self.app = _DummyApp()
                        self.prompt_queue = _DummyPromptQueue()
                        self.node_replace_manager = _DummyNodeReplaceManager()
                        self.client_id = None
                        self.last_node_id = None
                        self.last_prompt_id = None
                        self.workflow_metadata = {}
                        self.on_prompt_handlers = []
                        self.sockets = {}
                        self.sockets_metadata = {}
                        self.supports = ['custom_nodes_from_web']
                        self.number = 0
                        self.web_root = ''
                        self.loop = None
                    def send_sync(self, *args, **kwargs):
                        return None
                    def send_progress_text(self, *args, **kwargs):
                        return None
                    def queue_updated(self, *args, **kwargs):
                        return None
                    def add_on_prompt_handler(self, handler, *args, **kwargs):
                        self.on_prompt_handlers.append(handler)
                    def trigger_on_prompt(self, json_data):
                        return json_data
                    def get_queue_info(self):
                        return {'exec_info': {'queue_remaining': 0}}
                    async def send(self, *args, **kwargs):
                        return None
                    async def send_json(self, *args, **kwargs):
                        return None
                    async def send_bytes(self, *args, **kwargs):
                        return None
                    async def send_image(self, *args, **kwargs):
                        return None
                    async def send_image_with_metadata(self, *args, **kwargs):
                        return None

                PromptServer.instance = _DummyPromptServer()
        except Exception:
            pass
        return self

    def stage_input(self, source_path: str, kind: str, index: int) -> str:
        source = Path(source_path).resolve()
        if not source.is_file():
            raise ValueError(f'Input file not found: {source}')
        task_id = str(self.task.get('id', 'task'))
        relative = Path('instafy_script') / task_id / kind / f'{index + 1:02d}{source.suffix.lower()}'
        destination = resolve_inside(self.root / 'input', str(relative))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.stat().st_size != source.stat().st_size:
            shutil.copyfile(source, destination)
        return relative.as_posix()

    def _node_mapping(self):
        if self._nodes is None:
            self.prepare_comfy()
        return self._nodes.NODE_CLASS_MAPPINGS

    def _run_maybe_async(self, value):
        if inspect.iscoroutine(value):
            return asyncio.run(value)
        return value

    def _load_builtin_extras(self):
        if self._builtin_extras_loaded:
            return
        self._builtin_extras_loaded = True
        init_apis = getattr(self._nodes, 'init_public_apis', None)
        if callable(init_apis):
            try:
                self._run_maybe_async(init_apis())
            except Exception:
                pass
        init_builtin = getattr(self._nodes, 'init_builtin_extra_nodes', None)
        if callable(init_builtin):
            self._run_maybe_async(init_builtin())

    def _resolve_custom_node_dir(self, plugin_name: str) -> Path | None:
        custom_root = self.root / 'custom_nodes'
        if not custom_root.is_dir():
            return None
        direct = custom_root / plugin_name
        if direct.exists():
            return direct
        target_lower = plugin_name.lower()
        for entry in custom_root.iterdir():
            if entry.name.lower() == target_lower:
                return entry
        return None

    def _load_declared_plugins(self):
        load_one = getattr(self._nodes, 'load_custom_node', None)
        if not callable(load_one) or not self._declared_plugins:
            return
        for plugin in self._declared_plugins:
            key = plugin.lower()
            if key in self._loaded_plugins:
                continue
            plugin_dir = self._resolve_custom_node_dir(plugin)
            if plugin_dir is None:
                continue
            self._loaded_plugins.add(key)
            self._run_maybe_async(load_one(str(plugin_dir)))

    def _init_extra_nodes(self):
        if self._extra_initialized:
            return
        self._extra_initialized = True
        init = getattr(self._nodes, 'init_extra_nodes', None)
        if not callable(init):
            return
        for kwargs in ({'init_custom_nodes': True, 'init_api_nodes': True}, {}):
            try:
                self._run_maybe_async(init(**kwargs))
                return
            except TypeError:
                continue

    def _ensure_node(self, class_type: str):
        mapping = self._node_mapping()
        if class_type in mapping:
            return mapping[class_type]
        if not self._builtin_extras_loaded and callable(getattr(self._nodes, 'init_builtin_extra_nodes', None)):
            self._load_builtin_extras()
            mapping = self._nodes.NODE_CLASS_MAPPINGS
            if class_type in mapping:
                return mapping[class_type]
        if self._declared_plugins and callable(getattr(self._nodes, 'load_custom_node', None)):
            self._load_declared_plugins()
            mapping = self._nodes.NODE_CLASS_MAPPINGS
            if class_type in mapping:
                return mapping[class_type]
        self._init_extra_nodes()
        mapping = self._nodes.NODE_CLASS_MAPPINGS
        if class_type not in mapping:
            raise KeyError(f'ComfyUI node is not registered: {class_type}')
        return mapping[class_type]

    def _prepare_list_inputs(self, cls, inputs):
        if not getattr(cls, 'INPUT_IS_LIST', False):
            return inputs
        return {k: (v if isinstance(v, list) else [v]) for k, v in inputs.items()}

    def _normalize_node_outputs(self, cls, result):
        if hasattr(result, 'args'):
            result = result.args
        elif isinstance(result, dict) and isinstance(result.get('result'), (tuple, list)):
            result = result['result']
        if not isinstance(result, (tuple, list)):
            return result
        output_is_list = getattr(cls, 'OUTPUT_IS_LIST', None)
        if output_is_list is None and callable(getattr(cls, 'GET_SCHEMA', None)):
            try:
                schema = cls.GET_SCHEMA()
                outputs = getattr(schema, 'outputs', None) or []
                if any(getattr(item, 'is_output_list', False) for item in outputs):
                    output_is_list = [bool(getattr(item, 'is_output_list', False)) for item in outputs]
            except Exception:
                output_is_list = None
        if not output_is_list:
            return result
        normalized = []
        for idx, value in enumerate(result):
            if idx < len(output_is_list) and output_is_list[idx] and isinstance(value, list):
                if len(value) == 1:
                    normalized.append(value[0])
                    continue
                if len(value) > 1 and all(hasattr(item, 'shape') for item in value):
                    try:
                        import torch
                        normalized.append(torch.cat(value, dim=0))
                        continue
                    except Exception:
                        pass
            normalized.append(value)
        return tuple(normalized)

    def _call_v3_node(self, cls, inputs):
        from comfy_api.latest import _io, io
        input_is_list = bool(getattr(cls, 'INPUT_IS_LIST', False))
        inputs = self._prepare_list_inputs(cls, inputs)
        valid_inputs = cls.INPUT_TYPES()
        _, hidden_spec, v3_data = _io.get_finalized_class_inputs(valid_inputs, inputs)
        hidden_values = {}
        if hidden_spec:
            hidden_map = {
                io.Hidden.unique_id.name: (io.Hidden.unique_id, str(self._current_node_id or '0')),
                io.Hidden.prompt.name: (io.Hidden.prompt, {}),
                io.Hidden.extra_pnginfo.name: (io.Hidden.extra_pnginfo, {}),
                io.Hidden.dynprompt.name: (io.Hidden.dynprompt, None),
            }
            for name, (key, val) in hidden_map.items():
                if name in hidden_spec:
                    hidden_values[key] = val
        v3_data['hidden_inputs'] = hidden_values
        if hasattr(cls, 'VALIDATE_CLASS'):
            cls.VALIDATE_CLASS()
        class_clone = cls.PREPARE_CLASS_CLONE(v3_data)
        nested = _io.build_nested_inputs(inputs, v3_data, input_is_list=input_is_list)
        function = getattr(class_clone, cls.FUNCTION)
        result = self._run_maybe_async(function(**nested))
        return self._normalize_node_outputs(cls, result)

    def _loader_cache_key(self, class_type: str, inputs: dict):
        if not self._cache_loaders or class_type not in _CACHEABLE_LOADERS:
            return None
        items = []
        for k, v in sorted(inputs.items()):
            if not isinstance(v, (str, int, float, bool, type(None))):
                return None
            items.append((k, v))
        return (class_type, tuple(items))

    def call_node(self, class_type, **inputs):
        cache_key = self._loader_cache_key(class_type, inputs)
        if cache_key is not None and cache_key in self._loader_cache:
            return self._loader_cache[cache_key]
        cls = self._ensure_node(class_type)
        if hasattr(cls, 'PREPARE_CLASS_CLONE') and hasattr(cls, 'INPUT_TYPES'):
            out = self._call_v3_node(cls, inputs)
            if cache_key is not None:
                self._loader_cache[cache_key] = out
            return out
        node = cls()
        function = getattr(node, cls.FUNCTION)
        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            hidden = {}
            for name, value in (
                ('unique_id', str(self._current_node_id or '0')),
                ('prompt', {}),
                ('extra_pnginfo', {}),
            ):
                parameter = signature.parameters.get(name)
                if parameter is not None and name not in inputs and parameter.default is inspect.Parameter.empty:
                    hidden[name] = value
            if hidden:
                inputs = {**hidden, **inputs}
        inputs = self._prepare_list_inputs(cls, inputs)
        result = self._run_maybe_async(function(**inputs))
        out = self._normalize_node_outputs(cls, result)
        if cache_key is not None:
            self._loader_cache[cache_key] = out
        return out

    def soft_empty_cache(self):
        try:
            import comfy.model_management as mm
            mm.soft_empty_cache()
        except Exception:
            pass
        gc.collect()

    def clear_vram(self):
        try:
            import comfy.model_management as mm
            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception:
            pass
        gc.collect()

    def vae_decode(self, samples, vae, tile_size=768, overlap=96, temporal_size=64, temporal_overlap=8):
        try:
            return self.call_node('VAEDecode', samples=samples, vae=vae)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if 'outofmemory' not in type(exc).__name__.lower() and 'out of memory' not in msg:
                raise
            print('[run.py] VAEDecode hit CUDA OOM; retrying with VAEDecodeTiled', file=sys.stderr, flush=True)
            self.soft_empty_cache()
            return self.call_node(
                'VAEDecodeTiled',
                samples=samples,
                vae=vae,
                tile_size=tile_size,
                overlap=overlap,
                temporal_size=temporal_size,
                temporal_overlap=temporal_overlap,
            )

    def interpolate_chunked(self, interp_model, images, multiplier=2, chunk_frames=64):
        if not (hasattr(images, 'shape') and hasattr(images, 'dtype')):
            return self.call_node('FrameInterpolate', multiplier=multiplier, interp_model=interp_model, images=images)[0]
        total = int(images.shape[0])
        if total < 2 or total <= chunk_frames:
            return self.call_node('FrameInterpolate', multiplier=multiplier, interp_model=interp_model, images=images)[0]

        import torch
        step = max(2, int(chunk_frames) - 1)
        expected_out = (total - 1) * int(multiplier) + 1
        out = None
        write_pos = 0
        start = 0
        while start < total - 1:
            end = min(total, start + step + 1)
            part = self.call_node(
                'FrameInterpolate',
                multiplier=multiplier,
                interp_model=interp_model,
                images=images[start:end],
            )[0]
            if hasattr(part, 'detach'):
                part = part.detach().cpu()
            if start > 0:
                part = part[1:]
            if out is None:
                out = torch.empty((expected_out, *part.shape[1:]), dtype=part.dtype, device=part.device)
            n = int(part.shape[0])
            out[write_pos:write_pos + n].copy_(part)
            write_pos += n
            del part
            self.soft_empty_cache()
            if end >= total:
                break
            start = end - 1
        return out[:write_pos]

    def collect_outputs(self):
        if not self.output_dir.exists():
            return []
        return sorted(path for path in self.output_dir.rglob('*') if path.is_file())

    def output_name(self, suffix='.png'):
        suffix = suffix if suffix.startswith('.') else '.' + suffix
        return Path(self.prefix).name + suffix

    def save_image(self, images, filename=None):
        import numpy as np
        from PIL import Image
        if filename is None:
            filename = self.output_name('.png')
        target = resolve_inside(self.output_dir, filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        batch = images
        if hasattr(batch, 'detach'):
            batch = [batch]
        elif not isinstance(batch, (list, tuple)):
            batch = [batch]
        saved = []
        for index, tensor in enumerate(batch):
            array = np.clip(255.0 * tensor.detach().cpu().numpy(), 0, 255).astype(np.uint8)
            path = target if len(batch) == 1 else target.with_name(f'{target.stem}_{index:05d}{target.suffix}')
            Image.fromarray(array).save(path)
            saved.append(path)
        return saved


def load_workflow_module(workflow_path: Path):
    spec = importlib.util.spec_from_file_location('instafy_packed_workflow', workflow_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load workflow script: {workflow_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'run', None)):
        raise RuntimeError(f'Workflow script has no run(ctx, params, refs): {workflow_path}')
    return module


def normalize_outputs(value, output_dir: Path) -> list[Path]:
    files: list[Path] = []

    def visit(item):
        if isinstance(item, (str, Path)):
            files.append(resolve_inside(output_dir, str(item)))
        elif isinstance(item, (list, tuple)):
            for entry in item:
                visit(entry)
        else:
            raise TypeError(f'Unsupported workflow output value: {type(item).__name__}')

    visit(value)
    result: list[Path] = []
    for path in files:
        if not path.is_file():
            raise RuntimeError(f'Workflow reported a missing output file: {path}')
        if path not in result:
            result.append(path)
    return result


def _load_package_spec(package_dir: Path, skip_verify: bool):
    task_path = package_dir / 'task.json'
    sources_path = package_dir / 'sources.json'
    workflow_path = package_dir / 'workflow.py'
    if not task_path.is_file():
        raise RuntimeError(f'Missing task.json in {package_dir}')
    task = json.loads(task_path.read_text(encoding='utf-8'))
    if task.get('execution') != 'script':
        raise RuntimeError(f'run.py requires a script task package (execution="script"): {package_dir}')
    sources = json.loads(sources_path.read_text(encoding='utf-8')) if sources_path.is_file() else {}
    if not skip_verify:
        verify_manifest(package_dir, task)
    module = load_workflow_module(workflow_path)
    plugins: list[str] = []
    spec = getattr(module, 'SPEC', None)
    if isinstance(spec, dict) and isinstance(spec.get('plugins'), list):
        plugins.extend(str(p) for p in spec['plugins'] if isinstance(p, str))
    for p in (sources.get('plugins') or {}).keys():
        if p not in plugins:
            plugins.append(str(p))
    return task, sources, module, plugins


def _prepare_task_inputs(package_dir: Path, task: dict):
    refs = {}
    for kind in ('images', 'videos', 'audios'):
        raw_list = task.get('references', {}).get(kind)
        if raw_list is not None:
            refs[kind] = [str(resolve_inside(package_dir, name)) for name in raw_list]
        elif kind in ('images', 'videos'):
            refs[kind] = []
    params = dict(task.get('params', {}))
    params['prompt'] = task['prompt']
    params['negative_prompt'] = task.get('negative_prompt', '')
    return params, refs


def _inference_context():
    try:
        import torch
        return torch.inference_mode()
    except Exception:
        import contextlib
        return contextlib.nullcontext()


def main() -> int:
    package_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Run an unpacked Instafy script task package against a local ComfyUI checkout.')
    parser.add_argument(
        '--comfy-root',
        type=Path,
        default=Path(os.environ.get('INSTAFY_COMFY_ROOT', '/root/ComfyUI')),
        help='Path to the ComfyUI checkout (default: $INSTAFY_COMFY_ROOT or /root/ComfyUI)',
    )
    parser.add_argument('--out', '-o', type=Path, default=package_dir / 'outputs', help='Output directory (single-task mode)')
    parser.add_argument('--prefix', default=None, help='Output filename prefix (single-task mode)')
    parser.add_argument(
        '--free-url',
        default=None,
        help='Optional running ComfyUI URL (e.g. http://127.0.0.1:8188) to call POST /free before running',
    )
    parser.add_argument('--skip-model-check', action='store_true', help='Skip preflight check of sources.json models')
    parser.add_argument('--skip-verify', action='store_true', help='Skip manifest SHA-256 verification')
    parser.add_argument(
        '--batch',
        nargs='+',
        type=Path,
        default=None,
        help='Run multiple unpacked task package directories sequentially inside one Python process',
    )
    parser.add_argument(
        '--batch-result',
        type=Path,
        default=None,
        help='Write structured JSON summary for --batch mode to this path',
    )
    args = parser.parse_args()

    comfy_root = args.comfy_root.expanduser().resolve()
    if not comfy_root.is_dir():
        raise RuntimeError(f'ComfyUI directory not found: {comfy_root} (use --comfy-root to specify)')

    if args.batch:
        pkg_dirs = [p.expanduser().resolve() for p in args.batch]
        loaded = []
        for pdir in pkg_dirs:
            task, sources, module, plugins = _load_package_spec(pdir, args.skip_verify)
            if not args.skip_model_check:
                check_models(comfy_root, sources)
            loaded.append((pdir, task, module, plugins))
        if not args.skip_verify:
            print(f'Manifest SHA-256 verification passed ({len(loaded)} task(s)).', file=sys.stderr, flush=True)
        if args.free_url:
            free_comfy_server(args.free_url)

        batch_results = []
        ctx: ScriptContext | None = None
        for index, (pdir, task, module, plugins) in enumerate(loaded, 1):
            output_dir = (pdir / 'outputs').resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            task_id = str(task.get('id', f'task-{index}'))
            prefix = f'{task_id}_{uuid.uuid4().hex[:8]}'
            workflow_name = str(task.get('workflow', ''))
            params, refs = _prepare_task_inputs(pdir, task)
            if ctx is None:
                ctx = ScriptContext(
                    comfy_root, output_dir, prefix, workflow_name, task, plugins=plugins, cache_loaders=True
                )
            else:
                ctx.configure_task(output_dir, prefix, workflow_name, task, plugins=plugins)
            print(
                f'[{index}/{len(loaded)}] Running {task_id} ({workflow_name}) against {comfy_root} ...',
                file=sys.stderr,
                flush=True,
            )
            try:
                with _inference_context():
                    result = module.run(ctx, params, refs)
            except Exception:
                import traceback
                traceback.print_exc(file=sys.stderr)
                raise
            files = normalize_outputs(result, output_dir)
            if not files:
                raise RuntimeError(f'Workflow produced no output files for task {task_id}')
            batch_results.append({
                'dir': str(pdir),
                'id': task_id,
                'workflow': workflow_name,
                'files': [str(path) for path in files],
            })
            for path in files:
                print(path, flush=True)

        if args.batch_result:
            args.batch_result.parent.mkdir(parents=True, exist_ok=True)
            args.batch_result.write_text(json.dumps({'tasks': batch_results}, ensure_ascii=False, indent=2), encoding='utf-8')
        return 0

    task, sources, module, plugins = _load_package_spec(package_dir, args.skip_verify)
    if not args.skip_verify:
        print('Manifest SHA-256 verification passed.', file=sys.stderr, flush=True)
    if not args.skip_model_check:
        check_models(comfy_root, sources)
    if args.free_url:
        free_comfy_server(args.free_url)

    output_dir = args.out.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:8]
    task_id = str(task.get('id', 'task'))
    prefix = args.prefix or f'{task_id}_{run_id}'
    params, refs = _prepare_task_inputs(package_dir, task)

    ctx = ScriptContext(comfy_root, output_dir, prefix, str(task.get('workflow', '')), task, plugins=plugins)
    print(f'Running {task_id} ({task.get("workflow")}) against {comfy_root} ...', file=sys.stderr, flush=True)
    try:
        with _inference_context():
            result = module.run(ctx, params, refs)
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        raise
    files = normalize_outputs(result, output_dir)
    if not files:
        raise RuntimeError('Workflow produced no output files')
    for path in files:
        print(path, flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'Error: {exc}', file=sys.stderr)
        raise SystemExit(1)
