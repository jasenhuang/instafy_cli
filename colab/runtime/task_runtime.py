#!/usr/bin/env python3
"""CPU task preflight/staging and sequential GPU execution of frozen task packages."""
import argparse
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from colab_comfyui import (comfy_server, confirm_gpu, digest, execute_graph, file_ok,
                          git_install, install_deps, path_in, prepare_graph)
from task_package import identifier, json_bytes, load_package


def require_drive():
    if not Path('/content/drive').is_mount() or not Path('/content/drive/MyDrive').is_dir():
        raise RuntimeError('Google Drive is not mounted; complete colab drivemount authorization first')


def resources(packages):
    core=packages[0]['sources']['core']; models={}; plugins={}
    for package in packages:
        source=package['sources']
        if source['core']!=core: raise ValueError('All tasks in one batch must pin the same ComfyUI core')
        for target,items in ((models,source['models']),(plugins,source['plugins'])):
            for name,spec in items.items():
                if name in target and target[name]!=spec: raise ValueError(f'Conflicting resource: {name}')
                target[name]=spec
    return core,models,plugins


def check_media(package, directory):
    for name in package['task']['references']['images']:
        from PIL import Image
        with Image.open(path_in(directory,name)) as image: image.load()
    for name in package['task']['references']['videos']:
        if not shutil.which('ffprobe'): raise ValueError('CPU media preflight requires ffprobe')
        result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_type',
                               '-of','json',str(path_in(directory,name))],capture_output=True,text=True,check=True)
        if not json.loads(result.stdout).get('streams'): raise ValueError(f'No video stream: {name}')


def preflight(archives, cache, stage, report):
    packages=[load_package(path) for path in archives]
    ids=[p['task']['id'] for p in packages]
    if len(ids)!=len({task_id.casefold() for task_id in ids}): raise ValueError('Duplicate task ids in batch')
    _,models,_=resources(packages)
    with tempfile.TemporaryDirectory(prefix='aigc-preflight-') as temp:
        for path,package in zip(archives,packages):
            directory=Path(temp)/package['task']['id']
            load_package(path,directory)
            check_media(package,directory)
    # Reject missing/incorrect-size files before spending time hashing any large model.
    for name,spec in models.items():
        path=path_in(cache,name)
        if not path.is_file() or path.stat().st_size!=spec['bytes']:
            raise ValueError(f'Missing or invalid Drive model cache: {name}; run CPU model download first')
    # Verify each shared model once, on CPU, before provisioning a GPU.
    for name,spec in models.items():
        if not file_ok(path_in(cache,name),spec):
            raise ValueError(f'Missing or invalid Drive model cache: {name}; run CPU model download first')
        print('CACHE_VERIFIED:',name,flush=True)
    rows=[]
    for path,package in zip(archives,packages):
        sha=digest(path)
        destination=path_in(stage,package['task']['id']+'/'+sha+'.zip')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            if digest(destination)!=sha: raise ValueError('Existing staged task checksum mismatch')
        else:
            part=destination.with_suffix('.part')
            shutil.copyfile(path,part)
            if digest(part)!=sha: raise ValueError('Drive task copy checksum mismatch')
            part.replace(destination)
        rows.append({'id':package['task']['id'],'workflow':package['task']['workflow'],'path':str(destination),'sha256':sha})
    result={'status':'ready','packages':rows,'cache':str(cache),'models':models,'updated_at':time.time()}
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_bytes(json_bytes(result))
    return result


def absolute_references(package, directory):
    graph=copy.deepcopy(package['graph'])
    declared={name for values in package['task']['references'].values() for name in values}
    def path(name):
        if name not in declared: raise ValueError('Graph references an undeclared task file')
        return str(path_in(directory,name))
    for node in graph.values():
        media={'LoadImage':'image','LoadVideo':'file','LoadAudio':'audio'}.get(node['class_type'])
        if media: node['inputs'][media]=path(node['inputs'][media])
    return graph


def run_script_task(runtime_dir, root, package, directory, stage_dir, prefix, timeout, log_path):
    task = package['task']
    script = task.get('script')
    if not script:
        raise ValueError('Script task is missing script')
    runtime_dir = Path(runtime_dir)
    script_path = path_in(runtime_dir, script)
    if not script_path.is_file():
        raise ValueError(f'Workflow script not found: {script}')
    expected = task.get('script_sha256')
    if not expected or digest(script_path) != expected:
        raise ValueError(f'Workflow script checksum mismatch: {script}')
    stage_dir = Path(stage_dir)
    result_path = stage_dir.with_name(stage_dir.name + '.result.json')
    runner = path_in(runtime_dir, 'workflow_runner.py')
    command = [
        sys.executable, str(runner),
        '--root', str(root),
        '--runtime-dir', str(runtime_dir),
        '--workflow', task['workflow'],
        '--task', str(Path(directory) / 'task.json'),
        '--package-dir', str(directory),
        '--output-dir', str(stage_dir),
        '--prefix', prefix,
        '--result', str(result_path),
    ]
    env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}
    env.pop('CIVITAI_TOKEN', None)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('ab') as log:
        proc = subprocess.Popen(command, cwd=str(root), env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise TimeoutError(f'Script workflow timeout; inspect {log_path}')
    if returncode != 0:
        tail = log_path.read_bytes()[-4000:].decode(errors='replace')
        raise RuntimeError(f'Script workflow failed (exit {returncode}): {tail}; inspect {log_path}')
    if not result_path.is_file():
        raise RuntimeError(f'Script workflow produced no result manifest; inspect {log_path}')
    details = json.loads(result_path.read_text())
    stage_root = stage_dir.resolve()
    files = []
    for raw in details.get('files', []):
        path = Path(raw)
        if not path.is_absolute():
            path = stage_root / path
        path = path.resolve()
        if not path.is_relative_to(stage_root) or not path.is_file():
            raise RuntimeError(f'Script workflow produced an invalid output: {raw}')
        files.append(path)
    if not files:
        raise RuntimeError('Script workflow produced no output files')
    return {'files': files, 'result': details}


def run_batch(staged, root, output, run_id, timeout=3600, port=8188):
    identifier(run_id)
    stage=json.loads(staged.read_text())
    if stage.get('status')!='ready': raise ValueError('CPU preflight has not succeeded')
    archives=[]; packages=[]
    for row in stage['packages']:
        path=Path(row['path'])
        if digest(path)!=row['sha256']: raise ValueError('Staged task changed after CPU preflight')
        archives.append(path); packages.append(load_package(path))
    if not packages: raise ValueError('Empty batch')
    ids=[p['task']['id'] for p in packages]
    if len(ids)!=len({task_id.casefold() for task_id in ids}): raise ValueError('Duplicate task ids')
    core,models,plugins=resources(packages)
    # Only prepare dependencies actually used in this batch. No public model downloads.
    confirm_gpu(root,models)
    git_install(root,core)
    for name,spec in plugins.items(): git_install(path_in(root/'custom_nodes',name),spec)
    install_deps(root,plugins)
    for name,spec in models.items():
        destination=path_in(root/'models',name)
        if destination.exists():
            if not file_ok(destination,spec): raise ValueError(f'Invalid existing local model: {name}')
            continue
        print('MODEL_COPY:',name,flush=True)
        source=path_in(Path(stage['cache']),name)
        destination.parent.mkdir(parents=True,exist_ok=True)
        part=destination.with_name(destination.name+'.part')
        shutil.copyfile(source,part)
        if not file_ok(part,spec): raise ValueError(f'Model copy checksum mismatch: {name}')
        part.replace(destination)
        print('MODEL_READY:',name,flush=True)
    output.mkdir(parents=True,exist_ok=True)
    report=output/f'batch-{run_id}.json'
    result={'run_id':run_id,'status':'running','task_ids':ids,'tasks':[],'log':str(output/f'batch-{run_id}.log'),'core':core,'models':models,
            'plugins':{name:spec['ref'] for name,spec in plugins.items()}}
    def save(): report.write_bytes(json_bytes(result))
    save()
    runtime_dir=Path(__file__).resolve().parent
    batch_log=output/f'batch-{run_id}.log'
    comfy_logfile=None
    script_logs=[]
    with tempfile.TemporaryDirectory(prefix='aigc-run-') as temp:
        temp=Path(temp)
        try:
            with ExitStack() as stack:
                comfy=None
                for staged_task,archive,package in zip(stage['packages'],archives,packages):
                    task=package['task']; task_id=task['id']; started=time.monotonic()
                    mode=task.get('execution','graph')
                    directory=temp/task_id; load_package(archive,directory)
                    target=path_in(output,task_id+'/'+run_id)
                    target.mkdir(parents=True,exist_ok=False)
                    row={'id':task_id,'workflow':task['workflow'],'mode':mode,'task':task,'files':[],
                         'package':{'path':str(archive),'sha256':staged_task['sha256']}}
                    try:
                        prefix=f'novel_colab/{task_id}/{run_id}/result'
                        if mode=='graph':
                            if comfy is None:
                                comfy=stack.enter_context(comfy_server(root,port))
                                comfy_logfile=comfy[2]
                            endpoint,info,logfile,proc=comfy
                            graph=absolute_references(package,directory)
                            graph=prepare_graph(root,{'graph':graph},info,prefix)
                            response=execute_graph(root,endpoint,graph,prefix,timeout,logfile,proc)
                        else:
                            stage_dir=temp/(task_id+'-stage')
                            task_log=temp/(task_id+'.script.log')
                            script_logs.append(task_log)
                            response=run_script_task(runtime_dir,root,package,directory,stage_dir,prefix,timeout,task_log)
                        for source in response['files']:
                            destination=target/source.name
                            shutil.copyfile(source,destination)
                            sha=digest(source)
                            if digest(destination)!=sha: raise ValueError('Output copy checksum mismatch')
                            row['files'].append({'path':str(destination),'bytes':destination.stat().st_size,'sha256':sha})
                        row['status']='success'
                        if response.get('prompt_id'):
                            row['prompt_id']=response['prompt_id']
                    except Exception as error:
                        row.update(status='failed',error_type=type(error).__name__,error=str(error))
                    row['seconds']=round(time.monotonic()-started,2)
                    metadata=target/'result.json'; metadata.write_bytes(json_bytes(row))
                    row['metadata']=str(metadata)
                    result['tasks'].append(row); save()
                    print('TASK_RESULT:',task_id,row['status'],flush=True)
                    # A timeout leaves an active sampler; do not queue another task behind it.
                    if row.get('error_type')=='TimeoutError': break
        finally:
            if comfy_logfile and Path(comfy_logfile).exists():
                shutil.copyfile(comfy_logfile,batch_log)
            else:
                batch_log.write_bytes(b'')
            for part in script_logs:
                if Path(part).exists():
                    with open(batch_log,'ab') as out, open(part,'rb') as inp:
                        shutil.copyfileobj(inp,out)
    result['skipped']=[task_id for task_id in ids if task_id not in {r['id'] for r in result['tasks']}]
    result['status']='completed' if not result['skipped'] and all(row['status']=='success' for row in result['tasks']) else 'failed'
    save()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    check=commands.add_parser('preflight')
    check.add_argument('archives',type=Path,nargs='+')
    check.add_argument('--cache',type=Path,required=True)
    check.add_argument('--stage',type=Path,required=True)
    check.add_argument('--report',type=Path,required=True)
    run=commands.add_parser('run')
    run.add_argument('--staged',type=Path,required=True)
    run.add_argument('--root',type=Path,default=Path('/content/novel-comfyui'))
    run.add_argument('--output',type=Path,required=True)
    run.add_argument('--run-id',required=True)
    run.add_argument('--timeout',type=int,default=3600)
    args=p.parse_args()
    if args.command=='preflight':
        require_drive()
        preflight(args.archives,args.cache,args.stage,args.report)
    else:
        try:
            require_drive()
            result=run_batch(args.staged,args.root,args.output,args.run_id,args.timeout)
        except Exception as error:
            if not Path('/content/drive').is_mount(): raise
            identifier(args.run_id)
            args.output.mkdir(parents=True,exist_ok=True)
            failure={'run_id':args.run_id,'status':'failed','tasks':[],'error_type':type(error).__name__,'error':str(error)}
            logs=sorted(args.root.glob('colab-comfy-*.log'),key=lambda p:p.stat().st_mtime)
            if logs:
                destination=args.output/f'batch-{args.run_id}.log'
                shutil.copyfile(logs[-1],destination); failure['log']=str(destination)
            (args.output/f'batch-{args.run_id}.json').write_bytes(json_bytes(failure))
            raise
        if result['skipped'] or any(row['status']!='success' for row in result['tasks']): raise SystemExit(1)


if __name__=='__main__': main()
