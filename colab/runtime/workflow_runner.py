#!/usr/bin/env python3
"""In-process script execution backend for Colab task packages (no HTTP server / graph)."""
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

RUNTIME_DIR = Path(__file__).resolve().parent


def digest(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def resolve_inside(base, name):
    base = Path(base).resolve()
    target = (base / name).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f'Path outside target directory: {name}')
    return target


class ScriptContext:
    """Helpers exposed to workflow scripts running inside the pinned ComfyUI checkout."""

    def __init__(self, root, runtime_dir, output_dir, prefix, workflow, task, plugins=None):
        self.root = Path(root).resolve()
        self.runtime_dir = Path(runtime_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.prefix = prefix
        self.workflow = workflow
        self.task = task
        self._declared_plugins = list(plugins or [])
        self._loaded_plugins = set()
        self._builtin_extras_loaded = False
        self._nodes = None
        self._extra_initialized = False
        self._current_node_id = None

    def prepare_comfy(self):
        if self._nodes is not None:
            return self
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        os.chdir(self.root)
        old_argv = sys.argv
        sys.argv = [str(self.root / 'main.py')]
        try:
            import folder_paths
            import comfy.model_management  # noqa: F401
            import nodes
        finally:
            sys.argv = old_argv
        self._nodes = nodes
        try:
            folder_paths.output_directory = str(self.output_dir)
            folder_paths.get_output_directory = lambda: str(self.output_dir)
        except Exception:
            pass
        try:
            import comfy.cli_args
            if hasattr(comfy.cli_args, 'args'):
                comfy.cli_args.args.output_directory = str(self.output_dir)
        except Exception:
            pass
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

    def stage_input(self, source_path, kind, index):
        source = Path(source_path).resolve()
        if not source.is_file():
            raise ValueError(f'Input file not found: {source}')
        task_id = str(self.task.get('id', 'task'))
        relative = Path('novel_script') / task_id / kind / f'{index + 1:02d}{source.suffix.lower()}'
        destination = resolve_inside(self.root / 'input', str(relative))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.stat().st_size != source.stat().st_size:
            shutil.copyfile(source, destination)
        return relative.as_posix()

    def _node_mapping(self):
        if self._nodes is None:
            self.prepare_comfy()
        mapping = self._nodes.NODE_CLASS_MAPPINGS
        return mapping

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

    def _resolve_custom_node_dir(self, plugin_name):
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

    def _ensure_node(self, class_type):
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

    def call_node(self, class_type, **inputs):
        cls = self._ensure_node(class_type)
        if hasattr(cls, 'PREPARE_CLASS_CLONE') and hasattr(cls, 'INPUT_TYPES'):
            return self._call_v3_node(cls, inputs)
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
        return self._normalize_node_outputs(cls, result)

    def collect_outputs(self):
        if not self.output_dir.exists():
            return []
        return sorted(path for path in self.output_dir.rglob('*') if path.is_file())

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
        """Decode latent with VAEDecode, falling back to VAEDecodeTiled on CUDA OOM."""
        try:
            return self.call_node('VAEDecode', samples=samples, vae=vae)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if 'outofmemory' not in type(exc).__name__.lower() and 'out of memory' not in msg:
                raise
            print('[workflow_runner] VAEDecode hit CUDA OOM; retrying with VAEDecodeTiled', flush=True)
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
        """Run FrameInterpolate in bounded frame chunks to control peak RAM/VRAM on long videos."""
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


def load_script(runtime_dir, script_name):
    runtime_dir = Path(runtime_dir).resolve()
    script_path = resolve_inside(runtime_dir, script_name)
    if not script_path.is_file():
        raise ValueError(f'Workflow script not found: {script_name}')
    module_name = 'instafy_workflow_' + hashlib.sha1(str(script_path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load workflow script: {script_name}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'run', None)):
        raise RuntimeError(f'Workflow script has no run(ctx, params, refs): {script_name}')
    return module


def normalize_outputs(value, output_dir):
    files = []

    def visit(item):
        if isinstance(item, (str, Path)):
            files.append(resolve_inside(output_dir, str(item)))
        elif isinstance(item, (list, tuple)):
            for entry in item:
                visit(entry)
        else:
            raise TypeError(f'Unsupported workflow output value: {type(item).__name__}')

    visit(value)
    result = []
    for path in files:
        if not path.is_file():
            raise RuntimeError(f'Workflow reported a missing output file: {path}')
        if path not in result:
            result.append(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--runtime-dir', type=Path, default=RUNTIME_DIR)
    parser.add_argument('--workflow', required=True)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--package-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--result', type=Path, required=True)
    args = parser.parse_args()

    task = json.loads(Path(args.task).read_text())
    if task.get('execution') != 'script':
        raise ValueError('workflow_runner requires a script task package')
    if task.get('workflow') != args.workflow:
        raise ValueError('Task workflow does not match --workflow')
    script_name = task.get('script')
    expected = task.get('script_sha256')
    if not script_name or not expected:
        raise ValueError('Script task is missing script or script_sha256')
    script_path = resolve_inside(args.runtime_dir, script_name)
    if not script_path.is_file():
        raise ValueError(f'Workflow script not found: {script_name}')
    actual = digest(script_path)
    if actual != expected:
        raise ValueError(f'Workflow script checksum mismatch: {script_name}')

    module = load_script(args.runtime_dir, script_name)
    refs = {}
    for kind in ('images', 'videos'):
        refs[kind] = [str(resolve_inside(args.package_dir, name)) for name in task.get('references', {}).get(kind, [])]
    params = dict(task.get('params', {}))
    params['prompt'] = task['prompt']
    params['negative_prompt'] = task.get('negative_prompt', '')

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plugins = []
    spec = getattr(module, 'SPEC', None)
    if isinstance(spec, dict) and isinstance(spec.get('plugins'), list):
        plugins = [str(p) for p in spec['plugins'] if isinstance(p, str)]
    ctx = ScriptContext(args.root, args.runtime_dir, output_dir, args.prefix, args.workflow, task, plugins=plugins)
    try:
        import torch
        grad_ctx = torch.inference_mode()
    except Exception:
        import contextlib
        grad_ctx = contextlib.nullcontext()
    with grad_ctx:
        result = module.run(ctx, params, refs)
    files = normalize_outputs(result, output_dir)
    if not files:
        raise RuntimeError('Workflow produced no output files')
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps({
        'workflow': args.workflow,
        'files': [str(path) for path in files],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
