import hashlib
import importlib.util
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
import zlib
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / 'runtime'))
import task_package as packages
import task_runtime as runtime


def png_chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


PNG = (
    b'\x89PNG\r\n\x1a\n'
    + png_chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
    + png_chunk(b'IDAT', zlib.compress(b'\x00\x00\x00\x00'))
    + png_chunk(b'IEND', b'')
)


class TaskFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.cfg = json.loads((BASE / 'sources.json').read_text())
        self.catalog = json.loads((BASE / 'task_catalog.json').read_text())
        self.workflow = 'pony/pony_t2i.json'
        self.bundle = json.loads((BASE / 'workflows' / self.workflow).read_text())
        self.cache = self.base / 'cache'
        for index, name in enumerate(self.bundle['models']):
            data = ('model-' + str(index)).encode()
            self.cfg['models'][name]['bytes'] = len(data)
            self.cfg['models'][name]['sha256'] = hashlib.sha256(data).hexdigest()
            target = self.cache / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def pack(self, task_id='task-1', **changes):
        workflow = changes.get('workflow', self.workflow)
        bundle = json.loads((BASE / 'workflows' / workflow).read_text())
        raw_refs = changes.get('references', {})
        norm_refs = {'images': [], 'videos': []}
        media = {}
        for kind in ('images', 'videos'):
            for idx, name in enumerate(raw_refs.get(kind, []), 1):
                src = self.base / name
                member = f'inputs/{kind}/{idx:02d}{src.suffix.lower()}'
                media[member] = src.read_bytes()
                norm_refs[kind].append(member)
        task = {
            'schema_version': 1,
            'id': task_id,
            'workflow': workflow,
            'prompt': changes.get('prompt', 'A paper crane on a wooden desk.'),
            'negative_prompt': changes.get('negative_prompt', 'blur'),
            'params': changes.get('params', {'seed': 42}),
            'references': norm_refs,
        }
        sources = {
            'core': {k: self.cfg['core'][k] for k in ('git', 'commit', 'tag') if k in self.cfg['core']},
            'plugins': {
                n: {k: self.cfg['plugins'][n][k] for k in ('git', 'ref', 'sparse', 'requirements_subdir') if k in self.cfg['plugins'][n]}
                for n in bundle['nodes']
            },
            'models': {n: {'bytes': self.cfg['models'][n]['bytes'], 'sha256': self.cfg['models'][n]['sha256']} for n in bundle['models']},
        }
        payloads = {
            'task.json': packages.json_bytes(task),
            'graph.json': packages.json_bytes(bundle['graph']),
            'sources.json': packages.json_bytes(sources),
            **media,
        }
        manifest = {
            'schema_version': 1,
            'files': {k: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()} for k, v in payloads.items()},
        }
        output = self.base / (task_id + '.zip')
        with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_STORED) as z:
            for name, data in payloads.items():
                z.writestr(name, data)
            z.writestr('manifest.json', packages.json_bytes(manifest))
        return output

    def pack_script(self, task_id='script-1', **changes):
        workflow = changes.get('workflow', self.workflow)
        scripts = json.loads((BASE / 'script_catalog.json').read_text())
        spec = scripts['workflows'][workflow]
        raw_refs = changes.get('references', {})
        norm_refs = {'images': [], 'videos': []}
        media = {}
        for kind in ('images', 'videos'):
            for idx, name in enumerate(raw_refs.get(kind, []), 1):
                src = self.base / name
                member = f'inputs/{kind}/{idx:02d}{src.suffix.lower()}'
                media[member] = src.read_bytes()
                norm_refs[kind].append(member)
        task = {
            'schema_version': 1,
            'id': task_id,
            'workflow': workflow,
            'prompt': changes.get('prompt', 'A paper crane on a wooden desk.'),
            'negative_prompt': changes.get('negative_prompt', 'blur'),
            'params': changes.get('params', {'seed': 42}),
            'references': norm_refs,
            'execution': 'script',
            'script': 'workflows/' + spec['script'],
            'script_sha256': spec['script_sha256'],
        }
        sources = {
            'core': {k: self.cfg['core'][k] for k in ('git', 'commit', 'tag') if k in self.cfg['core']},
            'plugins': {},
            'models': {n: {'bytes': self.cfg['models'][n]['bytes'], 'sha256': self.cfg['models'][n]['sha256']} for n in spec['models']},
        }
        payloads = {
            'task.json': packages.json_bytes(task),
            'sources.json': packages.json_bytes(sources),
            **media,
        }
        manifest = {
            'schema_version': 1,
            'files': {k: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()} for k, v in payloads.items()},
        }
        output = self.base / (task_id + '.zip')
        with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_STORED) as z:
            for name, data in payloads.items():
                z.writestr(name, data)
            z.writestr('manifest.json', packages.json_bytes(manifest))
        return output


class LoaderSecurityTests(TaskFixture):
    def test_zip_traversal_duplicate_and_checksum_mismatch_rejected(self):
        bad = self.base / 'bad.zip'
        with zipfile.ZipFile(bad, 'w') as z:
            z.writestr('../escape', b'data')
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            packages.load_package(bad, self.base / 'extract')
        self.assertFalse((self.base / 'extract').exists())

        archive = self.pack()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(archive, 'a') as z:
                z.writestr('task.json', b'{}')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            packages.load_package(archive)

        archive2 = self.pack('task-2')
        changed = self.base / 'changed.zip'
        with zipfile.ZipFile(archive2) as z:
            content = {n: z.read(n) for n in z.namelist()}
        content['graph.json'] = b'{}'
        with zipfile.ZipFile(changed, 'w') as z:
            for n, v in content.items():
                z.writestr(n, v)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            packages.load_package(changed)

    def test_script_package_loads_without_graph_and_rejects_graph_entry(self):
        archive = self.pack_script()
        loaded = packages.load_package(archive)
        self.assertEqual(loaded['task']['execution'], 'script')
        self.assertNotIn('graph', loaded)
        self.assertEqual(loaded['task']['script'], 'workflows/pony/pony_t2i.py')
        with zipfile.ZipFile(archive) as z:
            content = {n: z.read(n) for n in z.namelist()}
        content['graph.json'] = b'{}'
        with zipfile.ZipFile(self.base / 'script-with-graph.zip', 'w') as z:
            for n, v in content.items():
                z.writestr(n, v)
        with self.assertRaisesRegex(ValueError, 'Script package must not contain graph.json'):
            packages.load_package(self.base / 'script-with-graph.zip')


class RuntimeTests(TaskFixture):
    def test_drive_guard_rejects_an_unmounted_directory(self):
        with patch.object(Path, 'is_mount', return_value=False), patch.object(Path, 'is_dir', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'not mounted'):
                runtime.require_drive()
        with patch.object(Path, 'is_mount', return_value=True), patch.object(Path, 'is_dir', return_value=True):
            runtime.require_drive()

    def test_cpu_preflight_checks_shared_models_once_then_stages(self):
        archives = [self.pack('one'), self.pack('two')]
        stage = self.base / 'stage'
        report = self.base / 'ready.json'
        with patch.object(runtime, 'file_ok', wraps=runtime.file_ok) as check, patch.object(
            runtime, 'confirm_gpu'
        ) as gpu, redirect_stdout(io.StringIO()):
            result = runtime.preflight(archives, self.cache, stage, report)
            self.assertEqual(check.call_count, 2)
            gpu.assert_not_called()
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(len(result['packages']), 2)
        for row in result['packages']:
            self.assertEqual(runtime.digest(Path(row['path'])), row['sha256'])

    def test_bad_cache_and_bad_video_fail_before_staging(self):
        archive = self.pack()
        (self.cache / self.bundle['models'][0]).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'invalid Drive model'):
            runtime.preflight([archive], self.cache, self.base / 'stage', self.base / 'report.json')
        self.assertFalse((self.base / 'stage').exists())
        package = {'task': {'references': {'images': [], 'videos': ['motion.mp4']}}}
        with patch.object(runtime.shutil, 'which', return_value='/bin/ffprobe'), patch.object(
            runtime.subprocess, 'run', return_value=type('Result', (), {'stdout': '{"streams":[]}'})()
        ):
            with self.assertRaisesRegex(ValueError, 'No video stream'):
                runtime.check_media(package, self.base)

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'Pillow required for image decoding test')
    def test_valid_and_malformed_images_are_checked_before_model_hashing(self):
        image = self.base / 'valid.png'
        image.write_bytes(PNG)
        package = {'task': {'references': {'images': ['valid.png'], 'videos': []}}}
        runtime.check_media(package, self.base)
        (self.base / 'bad.png').write_bytes(b'invalid image')
        archive = self.pack(
            workflow='pi-H3/pi_h3_i2v.json',
            negative_prompt='',
            params={},
            references={'images': ['bad.png']},
        )
        with patch.object(runtime, 'file_ok') as hashes:
            with self.assertRaises(OSError):
                runtime.preflight([archive], self.cache, self.base / 'stage', self.base / 'report.json')
            hashes.assert_not_called()

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required for video decoding test')
    def test_real_video_stream_preflight(self):
        video = self.base / 'valid.mp4'
        subprocess.run(
            [
                'ffmpeg',
                '-v',
                'error',
                '-f',
                'lavfi',
                '-i',
                'color=c=black:s=32x32:r=24',
                '-t',
                '1',
                '-c:v',
                'mpeg4',
                str(video),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        runtime.check_media({'task': {'references': {'images': [], 'videos': ['valid.mp4']}}}, self.base)

    def run_fake_batch(self, first_error=None):
        archives = [self.pack('one'), self.pack('two')]
        ready = self.base / 'ready.json'
        with redirect_stdout(io.StringIO()):
            runtime.preflight(archives, self.cache, self.base / 'stage', ready)
        root = self.base / 'comfy'
        output = self.base / 'outputs'
        log = self.base / 'comfy.log'
        log.write_text('log')

        def git(destination, spec):
            destination.mkdir(parents=True, exist_ok=True)

        @contextmanager
        def server(root, port):
            yield 'http://localhost', self.catalog['nodes'], str(log), object()

        calls = []

        def execute(root, endpoint, graph, prefix, timeout, logfile, proc):
            calls.append(prefix)
            if first_error and len(calls) == 1:
                raise first_error
            dest = root / 'output' / prefix
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest = dest.with_suffix('.png')
            dest.write_bytes(b'image')
            return {'prompt_id': 'prompt-' + str(len(calls)), 'files': [dest], 'history': {}}

        with patch.object(runtime, 'confirm_gpu'), patch.object(
            runtime, 'git_install', side_effect=git
        ), patch.object(runtime, 'install_deps'), patch.object(
            runtime, 'comfy_server', side_effect=server
        ) as start, patch.object(
            runtime, 'execute_graph', side_effect=execute
        ), redirect_stdout(
            io.StringIO()
        ):
            result = runtime.run_batch(ready, root, output, 'run-test')
            self.assertEqual(start.call_count, 1)
        return result, calls

    def _fake_script_task(self, root, output_dir, prefix, timeout, log_path):
        def run(runtime_dir, root_arg, package, directory, stage_dir, prefix_arg, timeout_arg, log_arg):
            stage_dir = Path(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            dest = stage_dir / 'result.png'
            dest.write_bytes(b'script-image')
            Path(log_arg).write_text('script ran ' + package['task']['id'] + '\n')
            return {'files': [dest]}
        return run

    def test_script_only_batch_does_not_start_comfyui_server(self):
        archives = [self.pack_script('s-one'), self.pack_script('s-two')]
        ready = self.base / 'ready-script.json'
        with redirect_stdout(io.StringIO()):
            runtime.preflight(archives, self.cache, self.base / 'stage-script', ready)
        root = self.base / 'comfy-script'
        output = self.base / 'outputs-script'
        calls = []

        def fake_run(runtime_dir, root_arg, package, directory, stage_dir, prefix, timeout, log_path):
            calls.append(package['task']['id'])
            stage_dir = Path(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            dest = stage_dir / 'result.png'
            dest.write_bytes(b'script-image-' + package['task']['id'].encode())
            Path(log_path).write_text('script log ' + package['task']['id'] + '\n')
            return {'files': [dest]}

        with patch.object(runtime, 'confirm_gpu'), patch.object(runtime, 'git_install'), patch.object(
            runtime, 'install_deps'
        ), patch.object(runtime, 'comfy_server') as start, patch.object(
            runtime, 'run_script_task', side_effect=fake_run
        ), redirect_stdout(io.StringIO()):
            result = runtime.run_batch(ready, root, output, 'run-script')
            start.assert_not_called()
        self.assertEqual(calls, ['s-one', 's-two'])
        self.assertEqual([t['status'] for t in result['tasks']], ['success', 'success'])
        self.assertEqual([t['mode'] for t in result['tasks']], ['script', 'script'])
        self.assertTrue((output / 'batch-run-script.log').is_file())
        self.assertIn('script log s-one', (output / 'batch-run-script.log').read_text())
        self.assertEqual(runtime.digest(Path(result['tasks'][0]['files'][0]['path'])),
                         result['tasks'][0]['files'][0]['sha256'])

    def test_mixed_batch_starts_server_once_for_graph_task(self):
        archives = [self.pack_script('mix-script'), self.pack('mix-graph')]
        ready = self.base / 'ready-mix.json'
        with redirect_stdout(io.StringIO()):
            runtime.preflight(archives, self.cache, self.base / 'stage-mix', ready)
        root = self.base / 'comfy-mix'
        output = self.base / 'outputs-mix'
        log = self.base / 'comfy-mix.log'
        log.write_text('server log\n')

        def git(destination, spec):
            destination.mkdir(parents=True, exist_ok=True)

        @contextmanager
        def server(root, port):
            yield 'http://localhost', self.catalog['nodes'], str(log), object()

        graph_calls = []

        def execute(root, endpoint, graph, prefix, timeout, logfile, proc):
            graph_calls.append(prefix)
            dest = root / 'output' / prefix
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest = dest.with_suffix('.png')
            dest.write_bytes(b'graph-image')
            return {'prompt_id': 'prompt-1', 'files': [dest], 'history': {}}

        def fake_run(runtime_dir, root_arg, package, directory, stage_dir, prefix, timeout, log_path):
            stage_dir = Path(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            dest = stage_dir / 'result.png'
            dest.write_bytes(b'script-image')
            Path(log_path).write_text('script log\n')
            return {'files': [dest]}

        with patch.object(runtime, 'confirm_gpu'), patch.object(
            runtime, 'git_install', side_effect=git
        ), patch.object(runtime, 'install_deps'), patch.object(
            runtime, 'comfy_server', side_effect=server
        ) as start, patch.object(
            runtime, 'execute_graph', side_effect=execute
        ), patch.object(
            runtime, 'run_script_task', side_effect=fake_run
        ), redirect_stdout(io.StringIO()):
            result = runtime.run_batch(ready, root, output, 'run-mix')
            self.assertEqual(start.call_count, 1)
        self.assertEqual(len(graph_calls), 1)
        self.assertEqual([t['status'] for t in result['tasks']], ['success', 'success'])
        self.assertEqual([t['mode'] for t in result['tasks']], ['script', 'graph'])
        batch_log = (output / 'batch-run-mix.log').read_text()
        self.assertIn('server log', batch_log)
        self.assertIn('script log', batch_log)

    def test_batch_reuses_server_and_exports_outputs(self):
        result, calls = self.run_fake_batch()
        self.assertEqual(len(calls), 2)
        self.assertEqual([t['status'] for t in result['tasks']], ['success', 'success'])
        for task in result['tasks']:
            self.assertTrue(Path(task['metadata']).is_file())
            self.assertEqual(runtime.digest(Path(task['files'][0]['path'])), task['files'][0]['sha256'])

    def test_failure_continues_but_timeout_stops_queue(self):
        result, _ = self.run_fake_batch(RuntimeError('sample failed'))
        self.assertEqual([t['status'] for t in result['tasks']], ['failed', 'success'])
        with tempfile.TemporaryDirectory() as temp:
            old = self.base
            self.base = Path(temp)
            result, calls = self.run_fake_batch(TimeoutError('sample timed out'))
            self.base = old
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['skipped'], ['two'])


class ScriptGeneratedTests(unittest.TestCase):
    def test_generated_script_calls_nodes_explicitly_and_handles_optional_refs(self):
        import workflow_runner as wr
        module_path = BASE / 'workflows' / 'qwen' / 'qwen_image_2_1_image_edit.py'
        spec = importlib.util.spec_from_file_location('generated_qwen_edit', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / 'comfy'
            output = base / 'stage'
            input_image = base / 'ref.png'
            input_image.write_bytes(b'img')

            class FakeContext(wr.ScriptContext):
                def __init__(self):
                    super().__init__(
                        root, base, output, 'novel_colab/plan-1/run/result',
                        module.NAME, {'id': 'plan-1'},
                    )
                    self.calls = []

                def prepare_comfy(self):
                    return self

                def call_node(self, class_type, **inputs):
                    self.calls.append((class_type, inputs))
                    if class_type == 'LoadImage':
                        return (inputs['image'],)
                    if class_type == 'SaveImageAdvanced':
                        output.mkdir(parents=True, exist_ok=True)
                        (output / 'result.png').write_bytes(b'out')
                        return ({},)
                    return tuple(f'{class_type}:{i}' for i in range(8))

            params = {'prompt': 'hello', 'negative_prompt': 'bad', 'width': 512,
                      'height': 768, 'seed': 7, 'steps': 4, 'cfg': 1}
            for refs in ([str(input_image)], [str(input_image), str(input_image)]):
                ctx = FakeContext()
                files = module.run(ctx, params, {'images': refs, 'videos': []})
                self.assertEqual([p.name for p in files], ['result.png'])
                (output / 'result.png').unlink()
                load_calls = [c for c in ctx.calls if c[0] == 'LoadImage']
                self.assertEqual(len(load_calls), len(refs))
                encode = next(inp for cls, inp in ctx.calls if cls == 'TextEncodeQwenImage21')
                self.assertEqual(encode['prompt'], 'hello')
                self.assertEqual(encode['negative_prompt'], 'bad')
                self.assertIn('images.image_1', encode)
                self.assertEqual('images.image_2' in encode, len(refs) == 2)
                latent = next(inp for cls, inp in ctx.calls if cls == 'EmptyLatentImage')
                self.assertEqual((latent['width'], latent['height']), (512, 768))
                sampler = next(inp for cls, inp in ctx.calls if cls == 'KSampler')
                self.assertEqual(sampler['seed'], 7)
                staged = root / 'input' / load_calls[0][1]['image']
                self.assertEqual(staged.read_bytes(), b'img')


class ScriptRunnerTests(unittest.TestCase):
    def test_workflow_runner_checks_hash_and_executes_script(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            runtime_dir = base / 'runtime'
            (runtime_dir / 'workflows').mkdir(parents=True)
            script = runtime_dir / 'workflows' / 'echo.py'
            script.write_text(
                "from pathlib import Path\n"
                "def run(ctx, params, refs):\n"
                "    out = ctx.output_dir / ctx.output_name('.txt')\n"
                "    out.write_text(params['prompt'] + '|' + params['negative_prompt'])\n"
                "    return out\n"
            )
            sha = hashlib.sha256(script.read_bytes()).hexdigest()
            task = {
                'schema_version': 1, 'id': 'echo-1', 'workflow': 'test/echo.json',
                'prompt': 'hello', 'negative_prompt': 'world', 'params': {},
                'references': {'images': [], 'videos': []}, 'execution': 'script',
                'script': 'workflows/echo.py', 'script_sha256': sha,
            }
            package_dir = base / 'package'
            package_dir.mkdir()
            (package_dir / 'task.json').write_text(json.dumps(task))
            output_dir = base / 'stage'
            result_path = base / 'result.json'
            argv = [
                sys.executable, str(BASE / 'runtime' / 'workflow_runner.py'),
                '--root', str(base), '--runtime-dir', str(runtime_dir),
                '--workflow', 'test/echo.json', '--task', str(package_dir / 'task.json'),
                '--package-dir', str(package_dir), '--output-dir', str(output_dir),
                '--prefix', 'novel_colab/echo-1/run/result', '--result', str(result_path),
            ]
            proc = subprocess.run(argv, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual((output_dir / 'result.txt').read_text(), 'hello|world')
            self.assertEqual(json.loads(result_path.read_text())['files'], [str(output_dir / 'result.txt')])

            script.write_text(script.read_text() + '\n# changed\n')
            bad = subprocess.run(argv, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn('checksum mismatch', bad.stderr)


if __name__ == '__main__':
    unittest.main()
