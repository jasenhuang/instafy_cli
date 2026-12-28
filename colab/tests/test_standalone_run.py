import hashlib
import http.server
import importlib.util
import json
import socketserver
import struct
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


def write_unpacked_package(dest_dir, task, graph, media, sources=None):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        'task.json': packages.json_bytes(task),
        'graph.json': packages.json_bytes(graph),
        'sources.json': packages.json_bytes(sources or {'core': {}, 'plugins': {}, 'models': {}}),
        'run.py': (PKG_ROOT / 'templates' / 'run.py').read_bytes(),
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


class MockComfyHttpServer:
    def __init__(self, object_info):
        self.object_info = object_info
        self.uploads = []
        self.submitted = []
        self.history = {}
        self.outputs = {}
        self._counter = 0

        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send_json(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == '/object_info':
                    return self._send_json(200, owner.object_info)
                if self.path.startswith('/history/'):
                    pid = self.path.split('/history/', 1)[1]
                    entry = owner.history.get(pid)
                    return self._send_json(200, {pid: entry} if entry else {})
                if self.path.startswith('/view?'):
                    from urllib.parse import parse_qs, urlparse
                    qs = parse_qs(urlparse(self.path).query)
                    fname = qs.get('filename', [''])[0]
                    data = owner.outputs.get(fname)
                    if data is None:
                        return self._send_json(404, {'error': 'missing output'})
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/octet-stream')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json(404, {'error': 'not found'})

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                body = self.rfile.read(length)
                if self.path == '/upload/image':
                    # Parse multipart fields for subfolder and filename
                    ct = self.headers.get('Content-Type', '')
                    boundary = ct.split('boundary=', 1)[1].encode()
                    subfolder = ''
                    filename = 'file.bin'
                    for part in body.split(b'--' + boundary):
                        if b'name="subfolder"' in part:
                            subfolder = part.split(b'\r\n\r\n', 1)[1].rstrip(b'\r\n').decode()
                        elif b'name="image"' in part and b'filename="' in part:
                            header = part.split(b'\r\n\r\n', 1)[0].decode(errors='replace')
                            filename = header.split('filename="', 1)[1].split('"', 1)[0]
                    owner.uploads.append({'subfolder': subfolder, 'name': filename})
                    return self._send_json(200, {'name': filename, 'subfolder': subfolder, 'type': 'input'})
                if self.path == '/prompt':
                    payload = json.loads(body.decode())
                    owner._counter += 1
                    pid = f'prompt-{owner._counter}'
                    owner.submitted.append((pid, payload['prompt']))
                    out_name = f'{pid}_00001_.png'
                    owner.outputs[out_name] = PNG
                    owner.history[pid] = {
                        'status': {'status_str': 'success', 'completed': True, 'messages': []},
                        'outputs': {'save': {'images': [{'filename': out_name, 'subfolder': '', 'type': 'output'}]}},
                    }
                    return self._send_json(200, {'prompt_id': pid})
                self._send_json(404, {'error': 'not found'})

        self._httpd = socketserver.TCPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self._httpd.server_address[1]}'
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()


class StandaloneRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.object_info = {
            'LoadImage': {'input': {'required': {'image': [['a.png']]}}, 'output': ['IMAGE', 'MASK']},
            'LoadVideo': {'input': {'required': {'file': [['a.mp4']]}}, 'output': ['VIDEO']},
            'LoadAudio': {'input': {'required': {'audio': [['a.mp3']]}}, 'output': ['AUDIO']},
            'ImageScaleToTotalPixels': {'input': {'required': {'image': ['IMAGE']}}, 'output': ['IMAGE']},
            'VAEEncode': {'input': {'required': {'pixels': ['IMAGE']}}, 'output': ['LATENT']},
            'MiniMaxH3Director': {
                'input': {
                    'required': {'global_prompt': ['STRING'], 'timeline_data': ['STRING']},
                    'optional': {'pose_control_video': ['IMAGE']},
                },
                'output': ['IMAGE', 'AUDIO', 'FLOAT'],
            },
            'TextEncodeQwen': {
                'input': {
                    'required': {'prompt': ['STRING'], 'images': ['COMFY_AUTOGROW_V3']},
                    'optional': {'extra_latent': ['LATENT']},
                },
                'output': ['CONDITIONING'],
            },
            'SaveImage': {'input': {'required': {'images': ['IMAGE'], 'filename_prefix': ['STRING']}}, 'output': []},
        }
        self.server = MockComfyHttpServer(self.object_info)
        self.addCleanup(self.server.close)

    def test_task_package_supports_audios_and_pose(self):
        task = {
            'schema_version': 1,
            'id': 'media-1',
            'workflow': 'minimax_h3/r2v.json',
            'prompt': 'dance',
            'negative_prompt': '',
            'references': {
                'images': ['inputs/images/01.png'],
                'videos': ['inputs/videos/01.mp4'],
                'audios': ['inputs/audios/01.mp3'],
                'pose': 'inputs/pose/01.mp4',
            },
            'params': {'seed': 7},
        }
        graph = {
            '1': {'class_type': 'LoadImage', 'inputs': {'image': 'inputs/images/01.png'}},
            '9': {'class_type': 'SaveImage', 'inputs': {'images': ['1', 0], 'filename_prefix': 'out'}},
        }
        payloads = {
            'task.json': packages.json_bytes(task),
            'graph.json': packages.json_bytes(graph),
            'sources.json': packages.json_bytes({'core': {}, 'plugins': {}, 'models': {}}),
            'inputs/images/01.png': PNG,
            'inputs/videos/01.mp4': b'fake-mp4',
            'inputs/audios/01.mp3': b'fake-mp3',
            'inputs/pose/01.mp4': b'fake-pose',
        }
        manifest = {
            'schema_version': 1,
            'files': {k: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()} for k, v in payloads.items()},
        }
        out_zip = self.base / 'media.zip'
        with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_STORED) as z:
            for name, data in payloads.items():
                z.writestr(name, data)
            z.writestr('manifest.json', packages.json_bytes(manifest))
        loaded = packages.load_package(out_zip)
        self.assertEqual(loaded['task']['references']['audios'], ['inputs/audios/01.mp3'])
        self.assertEqual(loaded['task']['references']['pose'], 'inputs/pose/01.mp4')

    def test_run_task_verifies_uploads_prunes_and_downloads_outputs(self):
        task = {
            'schema_version': 1,
            'id': 'prune-1',
            'workflow': 'flux/flux2_klein_i2i.json',
            'prompt': 'sunset',
            'negative_prompt': '',
            'references': {'images': ['inputs/images/01.png'], 'videos': []},
            'params': {'seed': 42},
        }
        graph = {
            '1': {'class_type': 'LoadImage', 'inputs': {'image': 'inputs/images/01.png'}},
            '2': {'class_type': 'LoadImage', 'inputs': {'image': ''}},
            '3': {'class_type': 'ImageScaleToTotalPixels', 'inputs': {'image': ['2', 0]}},
            '4': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['3', 0]}},
            '5': {'class_type': 'TextEncodeQwen', 'inputs': {'prompt': 'sunset', 'extra_latent': ['4', 0]}},
            '9': {'class_type': 'SaveImage', 'inputs': {'images': ['1', 0], 'filename_prefix': 'old'}},
        }
        pkg_dir = write_unpacked_package(self.base / 'pkg', task, graph, {'inputs/images/01.png': PNG})
        out_dir = self.base / 'outputs'

        res = runner.run_task(pkg_dir, self.server.url, out_dir)
        self.assertEqual(res['status'], 'success')
        self.assertEqual(len(res['files']), 1)
        saved = Path(res['files'][0]['path'])
        self.assertTrue(saved.is_file())
        self.assertEqual(saved.read_bytes(), PNG)
        self.assertTrue((out_dir / 'result.json').is_file())

        # Uploaded to isolated subfolder with non-colliding name
        self.assertEqual(len(self.server.uploads), 1)
        self.assertEqual(self.server.uploads[0]['name'], 'images_01.png')
        self.assertTrue(self.server.uploads[0]['subfolder'].startswith('instafy_tasks/prune-1_run-'))

        # Unused slot branch (2 -> 3 -> 4) pruned cleanly
        _, submitted = self.server.submitted[0]
        self.assertNotIn('2', submitted)
        self.assertNotIn('3', submitted)
        self.assertNotIn('4', submitted)
        self.assertIn('5', submitted)
        self.assertNotIn('extra_latent', submitted['5']['inputs'])

    def test_director_timeline_and_separate_pose_upload_without_name_collision(self):
        timeline = {
            'version': 4,
            'video': {'videoFile': 'inputs/videos/01.mp4', 'fileName': '01.mp4', 'type': 'input', 'subfolder': ''},
            'global': {
                'refs': [{'index': 0, 'imageFile': 'inputs/images/01.png', 'fileName': '01.png', 'type': 'input', 'subfolder': ''}],
                'refAudios': [{'index': 0, 'audioFile': 'inputs/audios/01.mp3', 'fileName': '01.mp3', 'type': 'input', 'subfolder': ''}],
            },
        }
        task = {
            'schema_version': 1,
            'id': 'dir-1',
            'workflow': 'minimax_h3_director/minimax_h3_director_rv2v.json',
            'prompt': '',
            'negative_prompt': '',
            'references': {
                'images': ['inputs/images/01.png'],
                'videos': ['inputs/videos/01.mp4'],
                'audios': ['inputs/audios/01.mp3'],
                'pose': 'inputs/pose/01.mp4',
            },
            'params': {'seed': 1},
        }
        graph = {
            '18': {'class_type': 'LoadVideo', 'inputs': {'file': 'inputs/pose/01.mp4'}},
            '5': {
                'class_type': 'MiniMaxH3Director',
                'inputs': {'global_prompt': '', 'timeline_data': json.dumps(timeline), 'pose_control_video': ['18', 0]},
            },
            '9': {'class_type': 'SaveImage', 'inputs': {'images': ['5', 0], 'filename_prefix': 'out'}},
        }
        pkg_dir = write_unpacked_package(
            self.base / 'dir-pkg',
            task,
            graph,
            {
                'inputs/images/01.png': PNG,
                'inputs/videos/01.mp4': b'vid',
                'inputs/audios/01.mp3': b'aud',
                'inputs/pose/01.mp4': b'pose',
            },
        )
        res = runner.run_task(pkg_dir, self.server.url, self.base / 'dir-out')
        self.assertEqual(res['status'], 'success')

        uploaded_names = {u['name'] for u in self.server.uploads}
        self.assertEqual(uploaded_names, {'images_01.png', 'videos_01.mp4', 'audios_01.mp3', 'pose_01.mp4'})

        _, submitted = self.server.submitted[0]
        self.assertTrue(submitted['18']['inputs']['file'].endswith('/pose_01.mp4'))
        rewritten = json.loads(submitted['5']['inputs']['timeline_data'])
        self.assertTrue(rewritten['video']['videoFile'].endswith('/videos_01.mp4'))
        self.assertTrue(rewritten['global']['refs'][0]['imageFile'].endswith('/images_01.png'))
        self.assertTrue(rewritten['global']['refAudios'][0]['audioFile'].endswith('/audios_01.mp3'))

    def test_tampered_file_rejected_by_manifest_check(self):
        task = {
            'schema_version': 1,
            'id': 'tamper-1',
            'workflow': 'qwen/qwen_image_2_1_t2i.json',
            'prompt': 'hi',
            'negative_prompt': '',
            'references': {'images': [], 'videos': []},
            'params': {},
        }
        graph = {'9': {'class_type': 'SaveImage', 'inputs': {'images': ['1', 0], 'filename_prefix': 'out'}}}
        pkg_dir = write_unpacked_package(self.base / 'tamper', task, graph, {})
        (pkg_dir / 'graph.json').write_text('{"tampered": true}')
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            runner.run_task(pkg_dir, self.server.url, self.base / 'out')


if __name__ == '__main__':
    unittest.main()
