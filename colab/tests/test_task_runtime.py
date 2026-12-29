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
PKG_ROOT = BASE.parent
SCRIPTS_DIR = PKG_ROOT / 'scripts'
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


def load_script_spec(workflow_name):
    script_rel = str(Path(workflow_name).with_suffix('.py'))
    script_path = SCRIPTS_DIR / script_rel
    mod_spec = importlib.util.spec_from_file_location('wf_spec', script_path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return {
        **mod.SPEC,
        'script': script_rel,
        'script_sha256': hashlib.sha256(script_path.read_bytes()).hexdigest(),
    }


class TaskFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.cfg = json.loads((BASE / 'sources.json').read_text())
        self.workflow = 'pony/pony_t2i.json'
        self.spec = load_script_spec(self.workflow)
        self.cache = self.base / 'cache'
        for index, name in enumerate(self.spec['models']):
            data = ('model-' + str(index)).encode()
            self.cfg['models'][name]['bytes'] = len(data)
            self.cfg['models'][name]['sha256'] = hashlib.sha256(data).hexdigest()
            target = self.cache / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def pack_graph_for_rejection(self, task_id='graph-1'):
        task = {
            'schema_version': 1,
            'id': task_id,
            'workflow': self.workflow,
            'prompt': 'A paper crane.',
            'negative_prompt': 'blur',
            'params': {'seed': 42},
            'references': {'images': [], 'videos': []},
        }
        sources = {
            'core': {k: self.cfg['core'][k] for k in ('git', 'commit', 'tag') if k in self.cfg['core']},
            'plugins': {},
            'models': {n: {'bytes': self.cfg['models'][n]['bytes'], 'sha256': self.cfg['models'][n]['sha256']} for n in self.spec['models']},
        }
        payloads = {
            'task.json': packages.json_bytes(task),
            'graph.json': packages.json_bytes({}),
            'sources.json': packages.json_bytes(sources),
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
        spec = load_script_spec(workflow)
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
            'script': 'scripts/' + spec['script'],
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

        archive = self.pack_script()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(archive, 'a') as z:
                z.writestr('task.json', b'{}')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            packages.load_package(archive)

        archive2 = self.pack_script('task-2')
        changed = self.base / 'changed.zip'
        with zipfile.ZipFile(archive2) as z:
            content = {n: z.read(n) for n in z.namelist()}
        content['sources.json'] = b'{}'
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
        self.assertEqual(loaded['task']['script'], 'scripts/pony/pony_t2i.py')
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

    def test_preflight_rejects_non_script_package(self):
        graph_pkg = self.pack_graph_for_rejection()
        with self.assertRaisesRegex(ValueError, 'only supports script'):
            runtime.preflight([graph_pkg], self.cache, self.base / 'stage', self.base / 'ready.json')

    def test_cpu_preflight_checks_shared_models_once_then_stages(self):
        archives = [self.pack_script('one'), self.pack_script('two')]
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
        archive = self.pack_script()
        (self.cache / self.spec['models'][0]).write_bytes(b'bad')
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
        archive = self.pack_script(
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
        archives = [self.pack_script('one'), self.pack_script('two')]
        ready = self.base / 'ready.json'
        with redirect_stdout(io.StringIO()):
            runtime.preflight(archives, self.cache, self.base / 'stage', ready)
        root = self.base / 'comfy'
        output = self.base / 'outputs'
        calls = []

        def fake_run(runtime_dir, root_arg, package, directory, stage_dir, prefix, timeout, log_path):
            calls.append(package['task']['id'])
            if first_error and len(calls) == 1:
                raise first_error
            stage_dir = Path(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            dest = stage_dir / 'result.png'
            dest.write_bytes(b'script-image-' + package['task']['id'].encode())
            Path(log_path).write_text('script log ' + package['task']['id'] + '\n')
            return {'files': [dest]}

        with patch.object(runtime, 'confirm_gpu'), patch.object(runtime, 'git_install'), patch.object(
            runtime, 'install_deps'
        ), patch.object(runtime, 'run_script_task', side_effect=fake_run), redirect_stdout(io.StringIO()):
            result = runtime.run_batch(ready, root, output, 'run-script')
        return result, calls, output

    def test_script_batch_exports_outputs_and_logs(self):
        result, calls, output = self.run_fake_batch()
        self.assertEqual(calls, ['one', 'two'])
        self.assertEqual([t['status'] for t in result['tasks']], ['success', 'success'])
        self.assertEqual([t['mode'] for t in result['tasks']], ['script', 'script'])
        self.assertTrue((output / 'batch-run-script.log').is_file())
        self.assertIn('script log one', (output / 'batch-run-script.log').read_text())
        for task in result['tasks']:
            self.assertTrue(Path(task['metadata']).is_file())
            self.assertEqual(runtime.digest(Path(task['files'][0]['path'])), task['files'][0]['sha256'])

    def test_failure_continues_but_timeout_stops_queue(self):
        result, _, _ = self.run_fake_batch(RuntimeError('sample failed'))
        self.assertEqual([t['status'] for t in result['tasks']], ['failed', 'success'])
        with tempfile.TemporaryDirectory() as temp:
            old = self.base
            self.base = Path(temp)
            result, calls, _ = self.run_fake_batch(TimeoutError('sample timed out'))
            self.base = old
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['skipped'], ['two'])


class ScriptGeneratedTests(unittest.TestCase):
    def test_generated_script_calls_nodes_explicitly_and_handles_optional_refs(self):
        import workflow_runner as wr
        module_path = SCRIPTS_DIR / 'qwen' / 'qwen_image_2_1_image_edit.py'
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
            # The current template exposes exactly one optional image slot; extra refs are not used.
            for refs in ([str(input_image)], [str(input_image), str(input_image)]):
                ctx = FakeContext()
                files = module.run(ctx, params, {'images': refs, 'videos': []})
                self.assertEqual([p.name for p in files], ['result.png'])
                (output / 'result.png').unlink()
                load_calls = [c for c in ctx.calls if c[0] == 'LoadImage']
                self.assertEqual(len(load_calls), 1)
                encode = next(inp for cls, inp in ctx.calls if cls == 'TextEncodeQwenImage21')
                self.assertEqual(encode['prompt'], 'hello')
                self.assertEqual(encode['negative_prompt'], 'bad')
                self.assertIn('images.image_1', encode)
                self.assertNotIn('images.image_2', encode)
                latent = next(inp for cls, inp in ctx.calls if cls == 'EmptyLatentImage')
                self.assertEqual((latent['width'], latent['height']), (512, 768))
                sampler = next(inp for cls, inp in ctx.calls if cls == 'KSampler')
                self.assertEqual(sampler['seed'], 7)
                staged = root / 'input' / load_calls[0][1]['image']
                self.assertEqual(staged.read_bytes(), b'img')

    def test_singularity_aio_script_defaults_640x1152_and_disables_refine_tiling(self):
        import workflow_runner as wr
        module_path = SCRIPTS_DIR / 'minimax_h3' / 'minimax_h3_singularity_aio.py'
        spec = importlib.util.spec_from_file_location('singularity_aio', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / 'comfy'
            output = base / 'stage'
            input_image = base / 'char.png'
            input_image.write_bytes(PNG)
            input_video = base / 'source.mp4'
            input_video.write_bytes(b'fake-mp4')

            class FakeContext(wr.ScriptContext):
                def __init__(self):
                    super().__init__(
                        root, base, output, 'novel_colab/aio-1/run/result',
                        module.NAME, {'id': 'aio-1'},
                    )
                    self.calls = []

                def prepare_comfy(self):
                    return self

                def call_node(self, class_type, **inputs):
                    self.calls.append((class_type, inputs))
                    if class_type == 'MiniMaxH3Director':
                        return ('imgs', 'audio', 24.27, 1040, None, 'Director OK', None, None)
                    if class_type == 'ComfyMathExpression':
                        return (inputs['values.a'] * 2.0, 48, True)
                    if class_type == 'SaveVideo':
                        output.mkdir(parents=True, exist_ok=True)
                        (output / 'result.mp4').write_bytes(b'mp4')
                        return ({},)
                    return tuple(f'{class_type}:{i}' for i in range(4))

            fake_meta = {'width': 480, 'height': 864, 'fps': 24.273, 'duration': 42.846, 'frame_count': 1040}
            ctx = FakeContext()
            with patch.object(module, 'probe_video_meta', return_value=fake_meta), redirect_stdout(io.StringIO()):
                files = module.run(
                    ctx,
                    {'prompt': 'Replace person in <Video 1> with <Picture 1>.', 'negative_prompt': ''},
                    {'images': [str(input_image)], 'videos': [str(input_video)]},
                )
            self.assertEqual([p.name for p in files], ['result.mp4'])
            by_type = {}
            for cls, inp in ctx.calls:
                by_type.setdefault(cls, []).append(inp)

            # First pass: 640x1152, 8 steps, 4 balanced 260f segments
            director = by_type['MiniMaxH3Director'][0]
            self.assertEqual((director['width'], director['height'], director['ref_max_size']), (640, 1152, 1152))
            self.assertEqual(director['steps'], 8)
            self.assertEqual(director['total_frames'], 1040)
            self.assertEqual(director['frame_rate'], 24.273)
            td = json.loads(director['timeline_data'])
            self.assertEqual((td['width'], td['height'], td['refMaxSize']), (640, 1152, 1152))
            self.assertEqual(td['video']['videoFile'], 'novel_script/aio-1/videos/01.mp4')
            self.assertEqual(td['global']['refs'][0]['imageFile'], 'novel_script/aio-1/images/01.png')
            self.assertEqual([s['length'] for s in td['segments']], [260, 260, 260, 260])

            # Second pass Refine: enable_tiling=False, enable_latent_chunking=True
            refine = by_type['MiniMaxH3DirectorRefine'][0]
            self.assertIs(refine['enable_tiling'], False)
            self.assertIs(refine['enable_latent_chunking'], True)
            self.assertEqual(refine['mode'], 'upscale')
            self.assertEqual(refine['upscale_method'], 'h3_latent')
            self.assertEqual(refine['megapixels'], 1.4)

            # Sol-Attn applied to both first-pass and refine models (no KJNodes SageAttention)
            self.assertNotIn('PathchSageAttentionKJ', by_type)
            self.assertNotIn('MiniMaxH3MemoryEfficientSageAttentionPatch', by_type)
            sol_calls = by_type['BlockSparseAttention']
            self.assertEqual(len(sol_calls), 2)
            for sc in sol_calls:
                self.assertEqual(sc['selection'], 'sol-attn')
                self.assertEqual(sc['selection.tau'], 1.3)
                self.assertEqual(sc['start_percent'], 0.2)
                self.assertEqual(sc['sink_conditioning'], 'exact_kv_and_rows')

            # RIFE 2x + CreateVideo
            self.assertEqual(by_type['FrameInterpolationModelLoader'][0]['model_name'], 'rife_v4.26.safetensors')
            self.assertEqual(by_type['FrameInterpolate'][0]['multiplier'], 2)
            self.assertEqual(by_type['ComfyMathExpression'][0]['expression'], 'a * 2')
            self.assertAlmostEqual(by_type['CreateVideo'][0]['fps'], 48.54)

    def test_singularity_ic_script_uses_ref2va_ic_and_chunks_long_video(self):
        import workflow_runner as wr

        mod = wr.load_script(PKG_ROOT, 'scripts/minimax_h3/minimax_h3_singularity_ic.py')

        # Target resolution helper
        self.assertEqual(mod.compute_ic_target_size(640, 1152, megapixels=2.07), (1088, 1920))
        self.assertEqual(mod.compute_ic_target_size(640, 1152, megapixels=3.68), (1440, 2560))
        self.assertEqual(mod.compute_ic_target_size(640, 1152, refine_width=1440, refine_height=2560), (1440, 2560))

        # Chunk planning helper (short, exact 124, long 250 with full 124f back-shifted tail)
        self.assertEqual(mod.plan_ic_chunks(80), [(0, 80, 90, 0)])
        self.assertEqual(mod.plan_ic_chunks(124), [(0, 124, 124, 0)])
        chunks_250 = mod.plan_ic_chunks(250, max_chunk_frames=124, overlap=5)
        self.assertEqual(len(chunks_250), 3)
        self.assertEqual(chunks_250[0][0], 0)
        self.assertEqual(chunks_250[-1][1], 250)
        for start, end, aligned, ov in chunks_250:
            self.assertEqual(aligned, 124)
            self.assertEqual(end - start, 124)
        stitched = mod._stitch_chunks([(list(range(s, e)), ov) for s, e, _, ov in chunks_250])
        self.assertEqual(stitched, list(range(250)))

        # Full mocked run on a 200-frame video (2 IC chunks)
        calls = []

        class FakeFrames(list):
            def __init__(self, items, h=1152, w=640):
                super().__init__(items)
                self._h = h
                self._w = w

            @property
            def shape(self):
                return (len(self), self._h, self._w, 3)

            def __getitem__(self, key):
                res = super().__getitem__(key)
                if isinstance(key, slice):
                    return FakeFrames(res, self._h, self._w)
                return res

        class FakeCtx:
            def __init__(self):
                self.prefix = 'novel_colab/ic-test'
                self._current_node_id = None

            def prepare_comfy(self):
                return self

            def stage_input(self, path, kind, idx):
                return f'novel_script/ic-test/{kind}/{idx + 1:02d}{Path(path).suffix}'

            def call_node(self, class_type, **kwargs):
                calls.append((class_type, kwargs))
                if class_type == 'MiniMaxH3Director':
                    return (FakeFrames([f'f{i}' for i in range(200)]), 'audio', 24.0, 200, None, 'director-ok', None, None)
                if class_type == 'MiniMaxH3ReferenceToVideo':
                    return ('ic_cond', 'ic_ref_latent')
                if class_type == 'VAEDecode':
                    # Return same frame count as aligned length fed into ReferenceToVideo
                    last_len = [k['length'] for t, k in calls if t == 'MiniMaxH3ReferenceToVideo'][-1]
                    return (FakeFrames([f'hi{i}' for i in range(last_len)], 1920, 1088),)
                if class_type == 'ComfyMathExpression':
                    return (kwargs['values.a'] * 2,)
                return (f'{class_type}_out',)

            def collect_outputs(self):
                return [Path('/tmp/out_ic.mp4')]

        fake_meta = {'width': 720, 'height': 1280, 'fps': 24.0, 'duration': 8.33, 'frame_count': 200}
        with patch.object(mod, 'probe_video_meta', return_value=fake_meta):
            out = mod.run(
                FakeCtx(),
                {'prompt': 'Swap person cleanly.'},
                {'images': ['/fake/ref.png'], 'videos': ['/fake/src.mp4']},
            )
        self.assertEqual(out, [Path('/tmp/out_ic.mp4')])

        by_type = {}
        for ctype, kw in calls:
            by_type.setdefault(ctype, []).append(kw)

        # No v1 DirectorRefine and no FL2VA anywhere; A100 VRAM cleanup enabled between segments
        self.assertNotIn('MiniMaxH3DirectorRefine', by_type)
        director = by_type['MiniMaxH3Director'][0]
        self.assertNotIn('refine', director)
        self.assertEqual(director['width'], 640)
        self.assertEqual(director['height'], 1152)
        self.assertTrue(director['clear_vram_between_segments'])

        unets = [u['unet_name'] for u in by_type['UNETLoader']]
        self.assertEqual(unets, [
            'Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors',
            'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
        ])

        # Stage 2 LoRAs loaded in exact official order: HyperFlow -> LMS Sharp -> IC LoRA
        loras = [l['lora_name'] for l in by_type['LoraLoaderModelOnly']]
        self.assertEqual(loras[-3:], [
            'minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors',
            'minimax_h3_lms_v1.0_r64.safetensors',
            'minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors',
        ])

        # Sol-Attn applied to both Stage 1 (0.2) and Stage 2 IC (0.0)
        sol_calls = by_type['BlockSparseAttention']
        self.assertEqual(len(sol_calls), 2)
        self.assertEqual(sol_calls[0]['start_percent'], 0.2)
        self.assertEqual(sol_calls[1]['start_percent'], 0.0)

        # IC ran 2 full 124f native chunks at 1088x1920 (tail shifted back, zero static padding) and stitched back to exact 200 frames
        refs = by_type['MiniMaxH3ReferenceToVideo']
        self.assertEqual(len(refs), 2)
        self.assertEqual([(r['width'], r['height'], r['length']) for r in refs], [(1088, 1920, 124), (1088, 1920, 124)])
        self.assertEqual(by_type['OpenH3ICSigmas'][0]['sampler'], 'up3')
        self.assertEqual(by_type['LatentUpscaleModelLoader'][0]['model_name'], 'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors')
        self.assertEqual(len(by_type['FrameInterpolate'][0]['images']), 200)
        self.assertAlmostEqual(by_type['CreateVideo'][0]['fps'], 48.0)

        # VAEDecode CUDA OOM automatically falls back to VAEDecodeTiled
        oom_calls = []

        class OomCtx:
            def call_node(self, class_type, **kwargs):
                oom_calls.append((class_type, kwargs))
                if class_type == 'VAEDecode':
                    raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
                return ('tiled_ok',)

        self.assertEqual(mod._decode_ic_latent(OomCtx(), 'lat', 'vae'), ('tiled_ok',))
        self.assertEqual([c[0] for c in oom_calls], ['VAEDecode', 'VAEDecodeTiled'])
        self.assertEqual(oom_calls[1][1]['tile_size'], 768)
        self.assertEqual(oom_calls[1][1]['temporal_size'], 64)

    def test_all_19_workflows_stage_vram_prefix_and_bugfixes(self):
        import workflow_runner as wr

        scripts = sorted(SCRIPTS_DIR.rglob('*.py'))
        self.assertGreaterEqual(len(scripts), 19)

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / 'comfy'
            img = base / 'ref.png'
            img.write_bytes(PNG)
            vid = base / 'src.mp4'
            vid.write_bytes(b'fake-mp4')

            for script_path in scripts:
                rel = script_path.relative_to(PKG_ROOT).as_posix()
                mod = wr.load_script(PKG_ROOT, rel)
                spec = mod.SPEC
                out_dir = base / 'stage' / script_path.stem
                prefix = f'novel_colab/{script_path.stem}/run/result'

                class SmokeCtx(wr.ScriptContext):
                    def __init__(self):
                        super().__init__(root, BASE, out_dir, prefix, mod.NAME, {'id': script_path.stem})
                        self.events = []

                    def prepare_comfy(self):
                        return self

                    def clear_vram(self):
                        self.events.append(('clear_vram', {}))

                    def soft_empty_cache(self):
                        self.events.append(('soft_empty_cache', {}))

                    def call_node(self, class_type, **inputs):
                        self.events.append((class_type, inputs))
                        if class_type in ('SaveImage', 'SaveImageAdvanced', 'SaveVideo', 'VHS_VideoCombine'):
                            out_dir.mkdir(parents=True, exist_ok=True)
                            (out_dir / 'out.bin').write_bytes(b'ok')
                            return ({},)
                        if class_type == 'MiniMaxH3Director':
                            return (['frames_tensor'], ['audio_dict'], 24.0, 2, None, 'ok', None, None)
                        if class_type == 'ComfyMathExpression':
                            return (48.0, 124, True)
                        return tuple(f'{class_type}:{i}' for i in range(8))

                refs = {
                    'images': [str(img)] * spec['references']['images']['min'],
                    'videos': [str(vid)] * spec['references']['videos']['min'],
                }
                params = {'prompt': 'user prompt', 'negative_prompt': 'neg prompt'}
                if 'width' in spec['params'] and 'height' in spec['params']:
                    params['width'] = 768
                    params['height'] = 1280
                ctx = SmokeCtx()
                fake_meta = {'width': 720, 'height': 1280, 'fps': 24.0, 'duration': 5.0, 'frame_count': 120}
                if hasattr(mod, 'probe_video_meta'):
                    with patch.object(mod, 'probe_video_meta', return_value=fake_meta), redirect_stdout(io.StringIO()):
                        files = mod.run(ctx, params, refs)
                else:
                    files = mod.run(ctx, params, refs)

                self.assertEqual(len(files), 1, rel)
                types_order = [t for t, _ in ctx.events]
                save_calls = [inp for t, inp in ctx.events if t in ('SaveImage', 'SaveImageAdvanced', 'SaveVideo', 'VHS_VideoCombine')]
                self.assertEqual(len(save_calls), 1, rel)
                self.assertEqual(save_calls[0]['filename_prefix'], prefix, rel)

                # Verify VRAM cleanup runs in every workflow (except singularity_ic / pure director without downstream decode/RIFE)
                if script_path.name != 'minimax_h3_singularity_ic.py' and 'MiniMaxH3Director' not in types_order:
                    self.assertIn('clear_vram', types_order, rel)

                # Verify dual-14B Wan workflows unload high-noise UNet before loading low-noise UNet
                if script_path.name in ('wan2_2_14B_i2v.py', 'wan2_2_14B_t2v.py'):
                    unet_indices = [i for i, (t, _) in enumerate(ctx.events) if t == 'UNETLoader']
                    self.assertEqual(len(unet_indices), 2, rel)
                    between = types_order[unet_indices[0]:unet_indices[1]]
                    self.assertIn('KSamplerAdvanced', between, rel)
                    self.assertIn('clear_vram', between, rel)

                # Verify wan_animate2_v2v bugfixes (single GetVideoComponents, no origami bird, no dead ContextWindowsManual)
                if script_path.name == 'wan_animate2_v2v.py':
                    self.assertEqual(types_order.count('GetVideoComponents'), 1)
                    self.assertNotIn('ContextWindowsManual', types_order)
                    text_prompts = [inp['text'] for t, inp in ctx.events if t == 'CLIPTextEncode']
                    self.assertFalse(any('origami' in p.lower() for p in text_prompts))

                # Verify MiniMaxH3Director OUTPUT_IS_LIST outputs are unwrapped before FrameInterpolate / CreateVideo
                if rel == 'scripts/minimax_h3/minimax_h3_singularity_aio.py':
                    fi_calls = [inp for t, inp in ctx.events if t == 'FrameInterpolate']
                    cv_calls = [inp for t, inp in ctx.events if t == 'CreateVideo']
                    self.assertEqual(fi_calls[0]['images'], 'frames_tensor')
                    self.assertEqual(cv_calls[0]['audio'], 'audio_dict')

                # Verify flux2_klein_i2i passes dynamic width/height to Flux2Scheduler
                if script_path.name == 'flux2_klein_i2i.py':
                    sched = next(inp for t, inp in ctx.events if t == 'Flux2Scheduler')
                    self.assertEqual((sched['width'], sched['height']), (768, 1280))

                # Verify singularity_aio enables segment VRAM cleanup
                if rel == 'scripts/minimax_h3/minimax_h3_singularity_aio.py':
                    director = next(inp for t, inp in ctx.events if t == 'MiniMaxH3Director')
                    self.assertTrue(director['clear_vram_between_segments'])

            # Verify ScriptContext.vae_decode OOM fallback to VAEDecodeTiled
            oom_events = []

            class RunnerOomCtx(wr.ScriptContext):
                def call_node(self, class_type, **inputs):
                    oom_events.append((class_type, inputs))
                    if class_type == 'VAEDecode':
                        raise RuntimeError('CUDA out of memory')
                    return ('tiled',)

            oom_ctx = RunnerOomCtx(root, BASE, base / 'oom', 'pref', 'wf', {'id': 'oom'})
            with redirect_stdout(io.StringIO()):
                self.assertEqual(oom_ctx.vae_decode('lat', 'vae'), ('tiled',))
            self.assertEqual([t for t, _ in oom_events], ['VAEDecode', 'VAEDecodeTiled'])


class ScriptRunnerTests(unittest.TestCase):
    def test_workflow_runner_checks_hash_and_executes_script(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            runtime_dir = base / 'runtime'
            (runtime_dir / 'scripts').mkdir(parents=True)
            script = runtime_dir / 'scripts' / 'echo.py'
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
                'script': 'scripts/echo.py', 'script_sha256': sha,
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

    def test_script_context_awaits_async_init_and_dispatches_v3_nodes(self):
        import types
        import workflow_runner as wr

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)

            class FakeHiddenEnum:
                def __init__(self, name):
                    self.name = name

            class FakeHidden:
                unique_id = FakeHiddenEnum('unique_id')
                prompt = FakeHiddenEnum('prompt')
                extra_pnginfo = FakeHiddenEnum('extra_pnginfo')
                dynprompt = FakeHiddenEnum('dynprompt')

            class FakeNodeOutput:
                def __init__(self, *args):
                    self.args = args

            class FakeV3Node:
                FUNCTION = 'execute'
                INPUT_IS_LIST = False
                hidden = None

                @classmethod
                def INPUT_TYPES(cls):
                    return {'required': {'selection': ['COMFY_DYNAMICCOMBO_V3']}, 'hidden': {'extra_pnginfo': 'EXTRA_PNGINFO'}}

                @classmethod
                def PREPARE_CLASS_CLONE(cls, v3_data):
                    assert 'hidden_inputs' in v3_data
                    clone = type('ClonedV3', (cls,), {})
                    clone.hidden = types.SimpleNamespace(extra_pnginfo=v3_data['hidden_inputs'].get(FakeHidden.extra_pnginfo))
                    return clone

                @classmethod
                def execute(cls, selection):
                    assert cls.hidden.extra_pnginfo == {}
                    return FakeNodeOutput(f"{selection['selection']}:{selection['tau']}")

            fake_io = types.SimpleNamespace(Hidden=FakeHidden)

            def fake_finalized(valid_inputs, live_inputs):
                return valid_inputs, valid_inputs.get('hidden'), {'dynamic_paths': {'selection': 'selection.selection', 'selection.tau': 'selection.tau'}}

            def fake_nested(values, v3_data, input_is_list=False):
                return {'selection': {'selection': values['selection'], 'tau': values['selection.tau']}}

            fake_priv_io = types.SimpleNamespace(
                get_finalized_class_inputs=fake_finalized,
                build_nested_inputs=fake_nested,
            )
            fake_latest = types.SimpleNamespace(_io=fake_priv_io, io=fake_io)
            fake_api = types.SimpleNamespace(latest=fake_latest)

            fake_nodes = types.SimpleNamespace(NODE_CLASS_MAPPINGS={})
            init_called = []

            async def async_init(init_custom_nodes=True, init_api_nodes=True):
                init_called.append((init_custom_nodes, init_api_nodes))
                fake_nodes.NODE_CLASS_MAPPINGS['BlockSparseAttention'] = FakeV3Node

            fake_nodes.init_extra_nodes = async_init

            ctx = wr.ScriptContext(base, base, base / 'out', 'prefix', 'test', {'id': 't1'})
            ctx._nodes = fake_nodes
            with patch.dict(sys.modules, {'comfy_api': fake_api, 'comfy_api.latest': fake_latest}):
                res = ctx.call_node('BlockSparseAttention', selection='sol-attn', **{'selection.tau': 1.3})
            self.assertEqual(init_called, [(True, True)])
            self.assertEqual(res, ('sol-attn:1.3',))

    def test_call_node_normalizes_output_is_list_input_is_list_and_ui_result(self):
        import importlib.util
        import types
        import workflow_runner as wr

        run_spec = importlib.util.spec_from_file_location('standalone_run_mod', PKG_ROOT / 'templates' / 'run.py')
        run_mod = importlib.util.module_from_spec(run_spec)
        run_spec.loader.exec_module(run_mod)

        class ListOutNode:
            FUNCTION = 'execute'
            OUTPUT_IS_LIST = (True, True, False)

            def execute(self):
                return (['img_tensor'], [{'waveform': 'pcm'}], 24.0)

        class ListInNode:
            FUNCTION = 'execute'
            INPUT_IS_LIST = True

            def execute(self, item, tag):
                return (f'{item!r}|{tag!r}',)

        class UiResultNode:
            FUNCTION = 'execute'

            def execute(self):
                return {'ui': {'text': ['hi']}, 'result': ('unwrapped_val',)}

        fake_nodes = types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                'ListOutNode': ListOutNode,
                'ListInNode': ListInNode,
                'UiResultNode': UiResultNode,
            }
        )

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            contexts = [
                wr.ScriptContext(base, base, base / 'out', 'prefix', 'test', {'id': 't1'}),
                run_mod.ScriptContext(base, base / 'out', 'prefix', 'test', {'id': 't1'}),
            ]
            for ctx in contexts:
                ctx._nodes = fake_nodes
                out = ctx.call_node('ListOutNode')
                self.assertEqual(out, ('img_tensor', {'waveform': 'pcm'}, 24.0))
                res_in = ctx.call_node('ListInNode', item='single', tag=['already'])
                self.assertEqual(res_in, ("['single']|['already']",))
                res_ui = ctx.call_node('UiResultNode')
                self.assertEqual(res_ui, ('unwrapped_val',))


if __name__ == '__main__':
    unittest.main()
