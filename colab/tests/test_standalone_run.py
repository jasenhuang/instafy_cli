import hashlib
import http.server
import importlib.util
import json
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
import zlib
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PKG_ROOT = BASE.parent
sys.path.insert(0, str(BASE / 'runtime'))
import task_package as packages


def load_standalone_runner():
    spec = importlib.util.spec_from_file_location('standalone_run', PKG_ROOT / 'templates' / 'run.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner = load_standalone_runner()


def png_chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


PNG = (
    b'\x89PNG\r\n\x1a\n'
    + png_chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
    + png_chunk(b'IDAT', zlib.compress(b'\x00\x00\x00\x00'))
    + png_chunk(b'IEND', b'')
)


def make_fake_comfy(root: Path, models=()):
    root = Path(root)
    (root / 'input').mkdir(parents=True, exist_ok=True)
    (root / 'comfy').mkdir(parents=True, exist_ok=True)
    (root / 'comfy' / '__init__.py').write_text('')
    (root / 'comfy' / 'model_management.py').write_text(
        'def unload_all_models(): pass\n'
        'def soft_empty_cache(): pass\n'
    )
    (root / 'folder_paths.py').write_text(
        'output_directory = ""\n'
        'def get_output_directory(): return output_directory\n'
    )
    (root / 'nodes.py').write_text(
        'from pathlib import Path\n'
        'import folder_paths\n'
        'class EchoSave:\n'
        '    FUNCTION = "save"\n'
        '    def save(self, text, staged, filename_prefix):\n'
        '        out = Path(folder_paths.get_output_directory()) / f"{filename_prefix}.txt"\n'
        '        out.parent.mkdir(parents=True, exist_ok=True)\n'
        '        out.write_text(f"{text}|{staged}")\n'
        '        return ({},)\n'
        'NODE_CLASS_MAPPINGS = {"EchoSave": EchoSave}\n'
    )
    for rel in models:
        m = root / 'models' / rel
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_bytes(b'weights')
    return root


def write_unpacked_script_package(dest_dir: Path, task: dict, workflow_code: bytes, media: dict, sources=None):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    task = dict(task)
    task['execution'] = 'script'
    task['script'] = task.get('script', 'scripts/test/echo.py')
    task['script_sha256'] = hashlib.sha256(workflow_code).hexdigest()
    payloads = {
        'task.json': packages.json_bytes(task),
        'sources.json': packages.json_bytes(sources or {'core': {}, 'plugins': {}, 'models': {}}),
        'run.py': (PKG_ROOT / 'templates' / 'run.py').read_bytes(),
        'workflow.py': workflow_code,
        **media,
    }
    manifest = {
        'schema_version': 1,
        'files': {k: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()} for k, v in payloads.items()},
    }
    for rel, data in payloads.items():
        p = dest_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (dest_dir / 'manifest.json').write_bytes(packages.json_bytes(manifest))
    return dest_dir


class StandaloneRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def test_task_package_accepts_unified_script_zip_with_run_and_workflow_py(self):
        wf_code = b'def run(ctx, params, refs): return []\n'
        wf_sha = hashlib.sha256(wf_code).hexdigest()
        task = {
            'schema_version': 1,
            'id': 'media-1',
            'workflow': 'minimax_h3/minimax_h3_r2v.json',
            'execution': 'script',
            'script': 'scripts/minimax_h3/minimax_h3_r2v.py',
            'script_sha256': wf_sha,
            'prompt': 'dance',
            'negative_prompt': '',
            'references': {
                'images': ['inputs/images/01.png'],
                'videos': ['inputs/videos/01.mp4'],
                'audios': ['inputs/audios/01.mp3'],
            },
            'params': {'seed': 7},
        }
        payloads = {
            'task.json': packages.json_bytes(task),
            'sources.json': packages.json_bytes({'core': {}, 'plugins': {}, 'models': {}}),
            'run.py': (PKG_ROOT / 'templates' / 'run.py').read_bytes(),
            'workflow.py': wf_code,
            'inputs/images/01.png': PNG,
            'inputs/videos/01.mp4': b'fake-mp4',
            'inputs/audios/01.mp3': b'fake-mp3',
        }
        manifest = {
            'schema_version': 1,
            'files': {k: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()} for k, v in payloads.items()},
        }
        out_zip = self.base / 'unified.zip'
        with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_STORED) as z:
            for name, data in payloads.items():
                z.writestr(name, data)
            z.writestr('manifest.json', packages.json_bytes(manifest))
        loaded = packages.load_package(out_zip)
        self.assertEqual(loaded['task']['execution'], 'script')
        self.assertEqual(loaded['task']['references']['audios'], ['inputs/audios/01.mp3'])

    def test_run_py_executes_workflow_in_process_and_checks_models_and_free_url(self):
        wf_code = (
            "def run(ctx, params, refs):\n"
            "    ctx.prepare_comfy()\n"
            "    staged = ctx.stage_input(refs['images'][0], 'images', 0)\n"
            "    ctx.call_node('EchoSave', text=params['prompt'], staged=staged, filename_prefix=ctx.prefix)\n"
            "    ctx.clear_vram()\n"
            "    return ctx.collect_outputs()\n"
        ).encode('utf-8')
        task = {
            'schema_version': 1,
            'id': 'local-1',
            'workflow': 'test/echo.json',
            'prompt': 'sunset',
            'negative_prompt': '',
            'references': {'images': ['inputs/images/01.png'], 'videos': []},
            'params': {'seed': 42},
        }
        sources = {
            'core': {},
            'plugins': {},
            'models': {'vae/demo.safetensors': {'bytes': 7, 'sha256': '0' * 64}},
        }
        pkg_dir = write_unpacked_script_package(
            self.base / 'pkg', task, wf_code, {'inputs/images/01.png': PNG}, sources=sources
        )
        comfy_root = make_fake_comfy(self.base / 'ComfyUI', models=())

        # Missing model fails cleanly before running workflow
        missing_proc = subprocess.run(
            [sys.executable, str(pkg_dir / 'run.py'), '--comfy-root', str(comfy_root)],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(missing_proc.returncode, 0)
        self.assertIn('vae/demo.safetensors', missing_proc.stderr)

        # Create the required model + spin up a tiny mock /free server
        (comfy_root / 'models' / 'vae').mkdir(parents=True, exist_ok=True)
        (comfy_root / 'models' / 'vae' / 'demo.safetensors').write_bytes(b'weights')

        freed = []

        class FreeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                freed.append((self.path, json.loads(self.rfile.read(length).decode())))
                self.send_response(200)
                self.end_headers()

        httpd = socketserver.TCPServer(('127.0.0.1', 0), FreeHandler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{httpd.server_address[1]}'
            out_dir = self.base / 'outs'
            proc = subprocess.run(
                [
                    sys.executable,
                    str(pkg_dir / 'run.py'),
                    '--comfy-root',
                    str(comfy_root),
                    '--out',
                    str(out_dir),
                    '--prefix',
                    'demo_out',
                    '--free-url',
                    url,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_path = Path(proc.stdout.strip())
            self.assertEqual(out_path, out_dir / 'demo_out.txt')
            self.assertEqual(out_path.read_text(), 'sunset|instafy_script/local-1/images/01.png')
            self.assertEqual(freed, [('/free', {'unload_models': True, 'free_memory': True})])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_tampered_workflow_rejected_by_manifest_check(self):
        wf_code = b'def run(ctx, params, refs): return []\n'
        task = {
            'schema_version': 1,
            'id': 'tamper-1',
            'workflow': 'test/echo.json',
            'prompt': 'hi',
            'negative_prompt': '',
            'references': {'images': [], 'videos': []},
            'params': {},
        }
        pkg_dir = write_unpacked_script_package(self.base / 'tamper', task, wf_code, {})
        (pkg_dir / 'workflow.py').write_text('def run(ctx, params, refs): raise RuntimeError("tampered")\n')
        comfy_root = make_fake_comfy(self.base / 'ComfyUI')
        proc = subprocess.run(
            [sys.executable, str(pkg_dir / 'run.py'), '--comfy-root', str(comfy_root)],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('Checksum mismatch', proc.stderr)

    def test_on_demand_plugin_loading_and_batch_loader_cache(self):
        import importlib.util
        import types

        run_spec = importlib.util.spec_from_file_location('run_opt_mod', PKG_ROOT / 'templates' / 'run.py')
        run_mod = importlib.util.module_from_spec(run_spec)
        run_spec.loader.exec_module(run_mod)

        # 1. On-demand plugin loading loads only declared plugins and never calls full init_extra_nodes
        custom_dir = self.base / 'fake_comfy' / 'custom_nodes' / 'ComfyUI-GGUF'
        custom_dir.mkdir(parents=True)
        (self.base / 'fake_comfy' / 'custom_nodes' / 'UnrelatedHeavyPlugin').mkdir(parents=True)

        events = []
        fake_nodes = types.SimpleNamespace(NODE_CLASS_MAPPINGS={})

        async def fake_builtin():
            events.append('builtin')

        async def fake_load_one(path_str):
            events.append(f'plugin:{Path(path_str).name}')
            class FakeGGUF:
                FUNCTION = 'load'
                def load(self, unet_name):
                    events.append(f'gguf_load:{unet_name}')
                    return (f'model:{unet_name}',)
            fake_nodes.NODE_CLASS_MAPPINGS['UnetLoaderGGUF'] = FakeGGUF

        async def fake_full(**kwargs):
            events.append('FULL_SCAN')

        fake_nodes.init_builtin_extra_nodes = fake_builtin
        fake_nodes.load_custom_node = fake_load_one
        fake_nodes.init_extra_nodes = fake_full

        ctx = run_mod.ScriptContext(
            self.base / 'fake_comfy',
            self.base / 'out1',
            'p1',
            'qwen/t2i.json',
            {'id': 't1'},
            plugins=['ComfyUI-GGUF'],
            cache_loaders=True,
        )
        ctx._nodes = fake_nodes

        m1 = ctx.call_node('UnetLoaderGGUF', unet_name='qwen.gguf')
        self.assertEqual(m1, ('model:qwen.gguf',))
        self.assertNotIn('FULL_SCAN', events)
        self.assertEqual(events, ['builtin', 'plugin:ComfyUI-GGUF', 'gguf_load:qwen.gguf'])

        # 2. Same-workflow task in batch reuses cached loader without re-reading disk
        ctx.configure_task(self.base / 'out2', 'p2', 'qwen/t2i.json', {'id': 't2'}, plugins=['ComfyUI-GGUF'])
        m2 = ctx.call_node('UnetLoaderGGUF', unet_name='qwen.gguf')
        self.assertEqual(m2, ('model:qwen.gguf',))
        self.assertEqual(events.count('gguf_load:qwen.gguf'), 1)

        # 3. Switching workflow invalidates loader cache
        ctx.configure_task(self.base / 'out3', 'p3', 'flux/t2i.json', {'id': 't3'}, plugins=['ComfyUI-GGUF'])
        m3 = ctx.call_node('UnetLoaderGGUF', unet_name='qwen.gguf')
        self.assertEqual(m3, ('model:qwen.gguf',))
        self.assertEqual(events.count('gguf_load:qwen.gguf'), 2)


if __name__ == '__main__':
    unittest.main()
