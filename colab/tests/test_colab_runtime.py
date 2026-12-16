import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from urllib.error import URLError
from unittest.mock import patch

BASE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('colab_comfyui', BASE/'runtime'/'colab_comfyui.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
dl_spec = importlib.util.spec_from_file_location('download_models', BASE/'tools'/'download_models.py')
downloader = importlib.util.module_from_spec(dl_spec)
dl_spec.loader.exec_module(downloader)


def schema(required=None, optional=None, outputs=None):
    return {'input':{'required':required or {},'optional':optional or {}}, 'output':outputs or ['IMAGE']}


class RunnerTests(unittest.TestCase):
    def test_invalid_reference_and_required_input(self):
        info = {'Decode':schema({'samples':['LATENT']})}
        with self.assertRaisesRegex(ValueError, 'missing required'):
            runner.validate_graph({'1':{'class_type':'Decode','inputs':{}}},info)
        with self.assertRaisesRegex(ValueError, 'invalid link'):
            runner.validate_graph({'1':{'class_type':'Decode','inputs':{'samples':['9',0]}}},info)

    def test_dynamic_widget_types(self):
        info = {'Resize':schema({'mode':['COMFY_DYNAMICCOMBO_V3',{'options':[{'key':'scale','inputs':{'required':{'scale':['FLOAT']}}}]}]})}
        runner.validate_graph({'1':{'class_type':'Resize','inputs':{'mode':'scale','mode.scale':1.5}}},info)
        with self.assertRaisesRegex(ValueError, 'expected FLOAT'):
            runner.validate_graph({'1':{'class_type':'Resize','inputs':{'mode':'scale','mode.scale':'bad'}}},info)

    def test_optional_media_removed_and_output_is_unique(self):
        g = {'1':{'class_type':'LoadImage','inputs':{'image':''}},
             '2':{'class_type':'Condition','inputs':{'images.image_1':['1',0]}},
             '3':{'class_type':'SaveImage','inputs':{'images':['2',0],'filename_prefix':'old'}}}
        info = {'Condition':schema(), 'SaveImage':schema({'images':['IMAGE'],'filename_prefix':['STRING']})}
        result = runner.prepare_graph(Path('/unused'),{'graph':g},info,'novel_colab/test')
        self.assertNotIn('1',result)
        self.assertEqual(result['2']['inputs'],{})
        self.assertEqual(result['3']['inputs']['filename_prefix'],'novel_colab/test_3')
        self.assertIn('1',g)  # Don't mutate the embedded template.

    def test_missing_mandatory_media_fails_before_submission(self):
        g = {'1':{'class_type':'LoadImage','inputs':{'image':''}},
             '2':{'class_type':'Condition','inputs':{'first_frame':['1',0]}}}
        info = {'Condition':schema({'first_frame':['IMAGE']})}
        with self.assertRaisesRegex(ValueError, 'missing required'):
            runner.prepare_graph(Path('/unused'),{'graph':g},info,'test')

    def test_media_paths_are_copied(self):
        g = {'1':{'class_type':'LoadVideo','inputs':{'file':'/content/clip.mp4'}},
             '2':{'class_type':'LoadImage','inputs':{'image':'/content/ref.png'}}}
        info = {'LoadVideo':schema({'file':['STRING']}), 'LoadImage':schema({'image':['STRING']})}
        with patch.object(runner,'prepare_input',side_effect=lambda root,src:'novel_colab/'+Path(src).name) as upload:
            result = runner.prepare_graph(Path('/unused'),{'graph':g},info,'test')
        self.assertEqual(upload.call_count,2)
        self.assertEqual(result['1']['inputs']['file'],'novel_colab/clip.mp4')
        self.assertEqual(result['2']['inputs']['image'],'novel_colab/ref.png')

    def test_comfy_server_and_execute_graph_close_process(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'main.py').touch()
            out = root/'output'/'novel_colab'
            out.mkdir(parents=True)
            info = {'SaveImage':schema({'filename_prefix':['STRING']})}
            g = {'1':{'class_type':'SaveImage','inputs':{'filename_prefix':'novel_colab/test_1'}}}
            def api(endpoint,path,data=None,timeout=30):
                if path == '/system_stats':
                    raise URLError('No server')
                if path == '/object_info':
                    return info
                if path == '/prompt':
                    (out/'test_1_00001.png').touch()
                    return {'prompt_id':'job'}
                return {'job':{'status':{'status_str':'success'}}}
            with patch.object(runner.subprocess,'Popen') as popen, patch.object(runner,'request',side_effect=api), contextlib.redirect_stdout(io.StringIO()):
                popen.return_value.poll.return_value = None
                with runner.comfy_server(root,8188) as (endpoint,loaded,logfile,proc):
                    self.assertEqual(loaded,info)
                    res = runner.execute_graph(root,endpoint,g,'novel_colab/test_1',10,logfile,proc)
                    self.assertEqual([p.name for p in res['files']],['test_1_00001.png'])
                popen.return_value.terminate.assert_called_once()
                popen.return_value.wait.assert_called_once()


class DownloadModelsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {'schema_version':1, 'models':{
            'vae/a.safetensors':{'bytes':3,'sha256':'a'*64,'sources':[{'provider':'hf','url':'https://huggingface.co/example/a'}]},
            'vae/b.safetensors':{'bytes':4,'sha256':'b'*64,'sources':[{'provider':'hf','url':'https://huggingface.co/example/b'}]},
            'vae/unresolved.safetensors':{'bytes':5,'sha256':None,'sources':[]}}}

    def test_preview_is_read_only(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(downloader,'download') as download, contextlib.redirect_stdout(io.StringIO()):
            target = Path(temp)/'not-created'
            result = downloader.download_models(self.cfg,target,False,False)
            self.assertEqual(result['selected'],2)
            self.assertEqual(result['unresolved'],['vae/unresolved.safetensors'])
            self.assertFalse(target.exists())
            download.assert_not_called()

    def test_download_continues_after_failure_and_records_status(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(downloader,'download',side_effect=[RuntimeError('unreachable'),None]) as download, contextlib.redirect_stdout(io.StringIO()):
            target = Path(temp)/'models'
            result = downloader.download_models(self.cfg,target,True,True)
            self.assertEqual(download.call_count,2)
            self.assertEqual(result['verified'],['vae/b.safetensors'])
            self.assertIn('vae/a.safetensors',result['failed'])
            saved = json.loads((target/'.download-status.json').read_text())
            self.assertEqual(saved['verified'],result['verified'])
            self.assertFalse(hasattr(downloader,'confirm_gpu'))
            self.assertFalse(hasattr(downloader,'git_install'))

    def test_unsafe_paths_rejected_before_write(self):
        self.cfg['models']['../escape'] = self.cfg['models']['vae/a.safetensors']
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)/'models'
            with self.assertRaisesRegex(ValueError,'outside target'):
                downloader.download_models(self.cfg,target,False,True)
            self.assertFalse(target.exists())

    def test_existing_and_complete_partial_models_skip_network(self):
        import hashlib
        data=b'model'
        model={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'sources':[]}
        with tempfile.TemporaryDirectory() as temp, patch.object(downloader,'cmd') as command, contextlib.redirect_stdout(io.StringIO()):
            dest=Path(temp)/'model.safetensors'
            dest.write_bytes(data)
            downloader.download(dest,model,False)
            dest.unlink()
            part=dest.with_name(dest.name+'.part')
            part.write_bytes(data)
            downloader.download(dest,model,False)
            self.assertEqual(dest.read_bytes(),data)
            self.assertFalse(part.exists())
            command.assert_not_called()

    def test_partial_download_uses_resume_and_verifies(self):
        import hashlib
        data=b'model-data'
        model={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
               'sources':[{'provider':'hf','url':'https://huggingface.co/example/model'}]}
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            dest=Path(temp)/'model.safetensors'
            part=dest.with_name(dest.name+'.part')
            part.write_bytes(data[:3])
            def curl(*args,**kwargs):
                self.assertIn('--continue-at',args)
                self.assertEqual(args[args.index('--continue-at')+1],'-')
                self.assertEqual(Path(args[args.index('--output')+1]),part)
                with part.open('ab') as output:
                    output.write(data[3:])
            with patch.object(downloader,'cmd',side_effect=curl):
                downloader.download(dest,model,False)
            self.assertEqual(dest.read_bytes(),data)
            self.assertFalse(part.exists())

    def test_unreachable_url_keeps_partial_file(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(downloader,'cmd',side_effect=subprocess.CalledProcessError(22,['curl'])), contextlib.redirect_stdout(io.StringIO()):
            dest=Path(temp)/'model.safetensors'
            part=dest.with_name(dest.name+'.part')
            part.write_bytes(b'x')
            with self.assertRaisesRegex(RuntimeError,'partial download was kept'):
                downloader.download(dest,self.cfg['models']['vae/a.safetensors'],False)
            self.assertEqual(part.read_bytes(),b'x')
            self.assertFalse(dest.exists())

    def test_civitai_red_token_uses_stdin_not_url_or_arguments(self):
        import hashlib
        data=b'model'
        model={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
               'sources':[{'provider':'civitai','url':'https://civitai.red/api/download/models/1?fileId=2'}]}
        with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ',{'CIVITAI_TOKEN':'synthetic-secret'}), contextlib.redirect_stdout(io.StringIO()):
            dest=Path(temp)/'model.safetensors'
            def curl(*args,**kwargs):
                self.assertNotIn('synthetic-secret',' '.join(map(str,args)))
                self.assertNotIn('--location-trusted',args)
                self.assertIn('Authorization: Bearer synthetic-secret',kwargs['input'])
                Path(args[args.index('--output')+1]).write_bytes(data)
            with patch.object(downloader,'cmd',side_effect=curl):
                downloader.download(dest,model,False)
            self.assertEqual(dest.read_bytes(),data)

    def test_existing_invalid_model_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)/'bad.safetensors'
            dest.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'not overwriting'):
                downloader.download(dest,self.cfg['models']['vae/a.safetensors'],False)
            self.assertEqual(dest.read_bytes(),b'bad')

    def test_cpu_notebook_syntax_and_no_gpu_request(self):
        notebook=json.loads((BASE/'tools'/'download_models.ipynb').read_text())
        self.assertNotIn('accelerator',notebook['metadata'])
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                source=''.join(cell['source'])
                ast.parse(source)
                self.assertNotIn('nvidia-smi',source)
                self.assertNotIn("['--install']",source)
        source='\n'.join(''.join(c['source']) for c in notebook['cells'])
        self.assertIn('/content/drive/MyDrive/aigc/models',source)
        self.assertIn('--download-models',source)
        self.assertIn('download_models.py',source)

    def test_cpu_cli_without_workflow_or_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            config=Path(temp)/'sources.json'
            config.write_text(json.dumps(self.cfg))
            argv=['download_models.py','--config',str(config),'--download-models','--models-dir',str(Path(temp)/'models')]
            with patch.object(sys,'argv',argv), patch.object(downloader,'download') as download, patch.object(downloader,'cmd') as command, contextlib.redirect_stdout(io.StringIO()):
                downloader.main()
                self.assertEqual(download.call_count,2)
                command.assert_not_called()


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((BASE/'sources.json').read_text())
        cls.inventory = sorted(k for k,v in cls.cfg['workflows'].items() if v['kind']=='inventory')

    def test_qwen_sources_match_original_files_and_plugin_is_pinned(self):
        expected={'unet/qwen-image-2.1-turbo-Q8_0.gguf':(7687189664,'f81cc9c5220af9f5e2651a61f5cce9213125023c0eda806ef7e340bcb3e03f7b'),
                  'vae/qwen_image_2.1_vae_bf16.safetensors':(675509688,'bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9')}
        for name,(size,sha) in expected.items():
            model=self.cfg['models'][name]
            self.assertEqual((model['bytes'],model['sha256']),(size,sha))
            sources=[source for source in model['sources'] if source['provider']=='hf']
            self.assertTrue(sources)
            for source in sources:
                self.assertEqual(source['sha256'],sha)
                self.assertRegex(source['url'],r'/resolve/[0-9a-f]{40}/')
        self.assertRegex(self.cfg['plugins']['ComfyUI-GGUF']['ref'],r'^[0-9a-f]{40}$')

    def test_all_workflows_have_script_implementations(self):
        import ast
        catalog = json.loads((BASE / 'task_catalog.json').read_text())
        script_catalog = json.loads((BASE / 'script_catalog.json').read_text())
        self.assertEqual(set(script_catalog['workflows']), set(catalog['workflows']))
        for workflow, spec in script_catalog['workflows'].items():
            script = BASE / 'workflows' / spec['script']
            source = script.read_text()
            tree = ast.parse(source)
            values = {
                node.targets[0].id: ast.literal_eval(node.value)
                for node in tree.body
                if isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            }
            self.assertEqual(values.get('NAME'), workflow)
            self.assertIn('ctx.call_node', source)
            self.assertNotIn('run_plan', source)

    def test_script_catalog_hashes_match_script_files(self):
        import hashlib
        catalog = json.loads((BASE / 'script_catalog.json').read_text())
        for workflow, spec in catalog['workflows'].items():
            script = BASE / 'workflows' / spec['script']
            self.assertTrue(script.is_file(), workflow)
            self.assertEqual(hashlib.sha256(script.read_bytes()).hexdigest(), spec['script_sha256'], workflow)

    def test_one_graph_per_inventory(self):
        graphs = sorted(str(p.relative_to(BASE/'workflows')) for p in (BASE/'workflows').rglob('*.json'))
        self.assertEqual(graphs,self.inventory)

    def test_graphs_have_no_dangling_links_or_cycles(self):
        for workflow in self.inventory:
            bundle = json.loads((BASE/'workflows'/workflow).read_text())
            self.assertRegex(bundle['source_sha256'],r'^[0-9a-f]{64}$')
            g = bundle['graph']
            visited, active = set(), set()
            def visit(nid):
                self.assertNotIn(nid,active)
                if nid in visited:
                    return
                active.add(nid)
                for value in g[nid]['inputs'].values():
                    if isinstance(value,list) and len(value)==2 and isinstance(value[0],str) and isinstance(value[1],int):
                        self.assertIn(value[0],g)
                        visit(value[0])
                active.remove(nid)
                visited.add(nid)
            for nid in g:
                visit(nid)

    def test_subgraph_and_named_widget_regressions(self):
        minimax = json.loads((BASE/'workflows/minimax_h3/minimax_h3_i2v.json').read_text())['graph']
        upscaler = next(n for n in minimax.values() if n['class_type']=='MinimaxH3LatentUpscaler3D')
        self.assertEqual(upscaler['inputs']['mode'],'scale by multiplier')
        self.assertEqual(upscaler['inputs']['mode.scale'],1.5)
        animate = json.loads((BASE/'workflows/wan/wan_animate2_v2v.json').read_text())['graph']
        self.assertTrue(any(':' in n for n in animate))
        for node in animate.values():
            if node['class_type']=='ResizeImageMaskNode':
                self.assertEqual(node['inputs']['resize_type'],'scale dimensions')
        for workflow in self.inventory:
            g=json.loads((BASE/'workflows'/workflow).read_text())['graph']
            self.assertFalse(any(n['class_type']=='InstafySize' for n in g.values()))
            if workflow.startswith('pi-H3/'):
                for node in g.values():
                    if node['class_type']=='DWD Decode':
                        self.assertEqual(g[node['inputs']['samples'][0]]['class_type'],'SamplerCustomAdvanced')
                self.assertFalse(any(n['class_type']=='SteppeUpscaleLatent' for n in g.values()))


if __name__ == '__main__':
    unittest.main()
