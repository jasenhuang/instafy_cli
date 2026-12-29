"""Script implementation of minimax_h3_director/minimax_h3_singularity_ic.json (imported from ComfyUI workflow)."""
import json
import shutil
import subprocess
from pathlib import Path

NAME = "minimax_h3_director/minimax_h3_singularity_ic.json"
SPEC = json.loads(r"""
{
  "negative_prompt": false,
  "params": {
    "width": {
      "type": "integer",
      "min": 32,
      "max": 8192,
      "multiple_of": 32
    },
    "height": {
      "type": "integer",
      "min": 32,
      "max": 8192,
      "multiple_of": 32
    },
    "seed": {
      "type": "integer",
      "min": 0,
      "max": 9007199254740991
    },
    "steps": {
      "type": "integer",
      "min": 1,
      "max": 10000
    },
    "cfg": {
      "type": "number",
      "min": 0,
      "max": 100
    },
    "fps": {
      "type": "number",
      "min": 1,
      "max": 120
    },
    "seconds": {
      "type": "number",
      "min": 0.1,
      "max": 600
    },
    "max_segment_frames": {
      "type": "integer",
      "min": 39,
      "max": 260
    }
  },
  "references": {
    "images": {
      "min": 0,
      "max": 9
    },
    "videos": {
      "min": 1,
      "max": 3
    }
  },
  "models": [
    "diffusion_models/Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
    "frame_interpolation/rife_v4.26.safetensors",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    "loras/Motion_Repair_V2.safetensors",
    "loras/MysticXXX_MMH3-V5-ref2va.safetensors",
    "loras/h3_character_swap_v1.5.safetensors",
    "loras/minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors",
    "loras/minimax_h3_lms_v1.0_r64.safetensors",
    "loras/minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors",
    "loras/pika_h3_flex_ref2va_comfy_bf16.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
    "ComfyUI-OpenH3Regenerate2KIC",
    "ComfyUI-piFlow",
    "ComfyUI_MiniMaxH3_Director",
    "comfyui-kjnodes"
  ]
}
""")

def _snap_dim32(value):
    return max(32, int(round(value / 32.0)) * 32)


def _snap_17k5(frames):
    clamped = max(5, int(round(frames)))
    k = max(0, int(round((clamped - 5) / 17.0)))
    return 17 * k + 5


def _round_fps(fps):
    nearest = round(fps)
    return float(nearest) if abs(fps - nearest) < 0.01 else round(fps, 3)


def _unwrap_director_images(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return value[0]
        if len(value) > 1 and all(hasattr(item, 'shape') for item in value):
            import torch
            return torch.cat(list(value), dim=0)
    return value


def _unwrap_director_audio(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _parse_rate(raw):
    if not raw or raw in ('0/0', 'N/A'):
        return 0.0
    if '/' in str(raw):
        num, den = str(raw).split('/', 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 0.0
    return float(raw)


def probe_video_meta(video_path):
    if not shutil.which('ffprobe'):
        raise RuntimeError('ffprobe is required to inspect the primary reference video for MiniMaxH3Director')
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_format', '-of', 'json', str(video_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    streams = data.get('streams') or []
    if not streams:
        raise ValueError(f'No video stream found in {video_path}')
    stream = streams[0]
    width, height = int(stream.get('width') or 0), int(stream.get('height') or 0)
    rotation = 0
    tags = stream.get('tags') or {}
    if 'rotate' in tags:
        try:
            rotation = int(float(tags['rotate']))
        except (TypeError, ValueError):
            rotation = 0
    for side in stream.get('side_data_list') or []:
        if 'rotation' in side:
            try:
                rotation = int(float(side['rotation']))
            except (TypeError, ValueError):
                pass
    if abs(rotation) % 180 == 90:
        width, height = height, width
    fps = _parse_rate(stream.get('avg_frame_rate')) or _parse_rate(stream.get('r_frame_rate')) or 24.0
    duration_raw = stream.get('duration') or (data.get('format') or {}).get('duration')
    duration = float(duration_raw) if duration_raw not in (None, '', 'N/A') else 0.0
    nb_raw = stream.get('nb_frames')
    frame_count = int(nb_raw) if nb_raw not in (None, '', 'N/A') else 0
    if frame_count <= 0 and duration > 0 and fps > 0:
        frame_count = max(1, int(round(duration * fps)))
    if duration <= 0 and frame_count > 0 and fps > 0:
        duration = frame_count / fps
    if width <= 0 or height <= 0 or frame_count <= 0:
        raise ValueError(f'Unable to determine video dimensions/frame_count from {video_path}')
    return {'width': width, 'height': height, 'fps': fps, 'duration': duration, 'frame_count': frame_count}


def build_video_segments(total_frames, max_segment_frames=260, ref_image_size='max'):
    safe_total = max(1, int(round(total_frames)))
    safe_max = max(39, int(round(max_segment_frames)))
    count = 1 if safe_total <= safe_max else (safe_total + safe_max - 1) // safe_max
    segments, cursor = [], 0
    for i in range(count):
        remaining, left_count = safe_total - cursor, count - i
        if left_count == 1:
            length = remaining
        else:
            target = remaining / left_count
            min_allowed = max(22, remaining - safe_max * (left_count - 1))
            max_allowed = min(safe_max, remaining - 22 * (left_count - 1))
            snapped = _snap_17k5(target)
            length = snapped if min_allowed <= snapped <= max_allowed else max(min_allowed, min(max_allowed, int(round(target))))
        segments.append({
            'id': f'seg-{i}', 'start': cursor, 'length': length, 'frameCount': length,
            'taskType': '', 'prompt': '', 'negativePrompt': '', 'refs': [], 'refAudios': [], 'refVideos': [],
            'referenceVideo': {'videoFile': '', 'fileName': '', 'type': 'input', 'subfolder': ''},
            'genImage': {'imageFile': '', 'fileName': ''}, 'refImageSize': ref_image_size,
        })
        cursor += length
    return segments


def build_director_timeline(base_timeline, task_type, prompt, width, height, fps, total_frames, primary_video, video_meta, ref_images, extra_videos, max_segment_frames=260):
    tl = json.loads(json.dumps(base_timeline)) if isinstance(base_timeline, dict) else {'version': 4}
    ref_max_size = max(width, height)
    segments = build_video_segments(total_frames, max_segment_frames, 'max')
    image_refs = [{'index': i, 'imageFile': p, 'fileName': Path(p).name, 'type': 'input', 'subfolder': ''} for i, p in enumerate(ref_images)]
    video_refs = [{'index': i, 'videoFile': p, 'fileName': Path(p).name, 'type': 'input', 'subfolder': ''} for i, p in enumerate(extra_videos)]
    tl.update({'version': 4, 'editMode': 'global', 'totalFrames': total_frames, 'frameRate': fps, 'width': width, 'height': height, 'refMaxSize': ref_max_size})
    out_cfg = dict(tl.get('output') or {})
    out_cfg.update({'mode': 'fixed', 'multiple': 32, 'longEdge': ref_max_size, 'width': width, 'height': height, 'exportMode': 'all'})
    tl['output'] = out_cfg
    glob = dict(tl.get('global') or {})
    glob.update({'taskType': task_type, 'prompt': prompt, 'refs': image_refs, 'refVideos': video_refs})
    tl['global'] = glob
    tl['segments'] = segments
    if primary_video and video_meta:
        tl['timelineMode'] = 'video'
        clip = {
            'id': 'clip-0', 'fileName': Path(primary_video).name, 'videoFile': primary_video, 'subfolder': '', 'type': 'input',
            'width': video_meta['width'], 'height': video_meta['height'], 'storageWidth': width, 'storageHeight': height,
            'duration': video_meta['duration'], 'nativeFps': fps, 'nativeFrameCount': video_meta['frame_count'],
            'sourceFrameCount': video_meta['frame_count'], 'frames': [], 'frameMap': [], 'deletedSourceRanges': [],
        }
        tl['video'] = clip
        tl['videoClips'] = [dict(clip)]
        ws = dict((tl.get('videoWorkspaces') or {}).get('rv2v') or {})
        ws.update({
            'selectedIndex': 0, 'currentFrame': 0, 'editMode': 'global', 'totalFrames': total_frames,
            'frameRate': fps, 'storageWidth': width, 'storageHeight': height,
            'video': dict(clip), 'videoClips': [dict(clip)], 'segments': [dict(s) for s in segments],
            'globalCommon': {'commonEnabled': False, 'commonCollapsed': False, 'prompt': prompt, 'refs': image_refs, 'refAudios': [], 'refVideos': video_refs},
        })
        tl['videoWorkspaces'] = {'rv2v': ws}
    return tl



def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    ref_images = refs.get("images", [])
    ref_videos = refs.get("videos", [])
    width = params.get("width", 640)
    height = params.get("height", 1152)
    seed = params.get("seed", 42)
    steps = params.get("steps", 6)
    cfg = params.get("cfg", 1)
    fps = params.get("fps", 24.27)
    seconds = params.get("seconds", None)
    max_segment_frames = params.get("max_segment_frames", None)
    _dir_staged_images = [ctx.stage_input(p, 'images', i) for i, p in enumerate(ref_images)]
    _dir_staged_videos = [ctx.stage_input(p, 'videos', i) for i, p in enumerate(ref_videos)]
    if not _dir_staged_videos:
        raise ValueError("minimax_h3_director/minimax_h3_singularity_ic.json requires at least one reference video")
    _dir_video_meta = probe_video_meta(ref_videos[0])
    _dir_fps = float(params.get('fps', _round_fps(_dir_video_meta['fps'])))
    _dir_total_frames = max(5, min(_dir_video_meta['frame_count'], int(round(float(seconds) * _dir_fps)))) if seconds is not None else _dir_video_meta['frame_count']
    _dir_width = _snap_dim32(width)
    _dir_height = _snap_dim32(height)
    _dir_default_seg = 260
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory <= 28 * (1024 ** 3):
            _dir_default_seg = 124
    except Exception:
        pass
    _dir_max_seg = int(max_segment_frames) if max_segment_frames is not None else _dir_default_seg
    _dir_timeline_json = json.dumps(build_director_timeline({"version": 4, "editMode": "global", "timelineMode": "video", "totalFrames": 1040, "frameRate": 24.27, "width": 640, "height": 1152, "refMaxSize": 1152, "output": {"mode": "fixed", "aspectRatio": "自定义", "megapixels": 0.4, "multiple": 32, "longEdge": 1152, "width": 640, "height": 1152, "maxExportFrames": 0, "exportMode": "all", "audioMode": "source", "exportSourceImages": False, "exportPreFaceRefine": False, "refImageSize": "max", "continuityEnabled": True, "continuityOverlapFrames": 5, "continuityMode": "guide", "continuityRedraw": 0.1, "continuityKeepTail": False}, "videoClips": [{"id": "mxybatlwretvb", "fileName": "video2.mp4", "videoFile": "video2.mp4", "subfolder": "", "type": "input", "width": 480, "height": 864, "duration": 42.845961, "nativeFps": 24.273, "nativeFrameCount": 1040, "sourceFrameCount": 1040, "storageWidth": 640, "storageHeight": 1152, "frames": []}], "video": {"fileName": "video2.mp4", "videoFile": "video2.mp4", "subfolder": "", "type": "input", "frames": [], "frameMap": [], "storageWidth": 640, "storageHeight": 1152, "sourceFrameCount": 1040, "deletedSourceRanges": [], "id": "mxybatlwretvb", "width": 480, "height": 864, "duration": 42.845961, "nativeFps": 24.273, "nativeFrameCount": 1040}, "global": {"taskType": "rv2v — 参考素材改视频(Reference Video Edit)", "prompt": "Replace the person in <Video 1> with the subject from <Picture 1> (face, hair, jewelry, full-body proportions and outfit,no underwear). Keep motion, pose, and camera framing from <Video 1>. Clean daylight beach background, neutral cool white balance, accurate natural color, fair natural skin tone, crisp facial details. No yellow tint, no green cast, no oversaturation, no text or logos.", "refs": [{"index": 0, "imageFile": "image_01 (1).jpg", "fileName": "", "type": "input", "subfolder": ""}], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "continuousReference": False, "genImage": {"imageFile": ""}, "refAudios": [], "refVideos": [], "commonEnabled": False, "commonCollapsed": False}, "segments": [{"id": "mxybb4sqrgt6x", "start": 0, "length": 260, "prompt": "", "taskType": "", "refs": [{"index": 0, "imageFile": "01_正脸上半身特写.png", "fileName": "", "type": "input", "subfolder": ""}, {"index": 1, "imageFile": "02_正面全身.png", "fileName": "", "type": "input", "subfolder": ""}], "refImageSize": "max", "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": ""}, {"id": "mxybb4sq94u4d", "start": 260, "length": 260, "prompt": "", "taskType": "", "refs": [], "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": "", "refImageSize": "max"}, {"id": "mxybb4sq6uuld", "start": 520, "length": 260, "prompt": "", "taskType": "", "refs": [], "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": "", "refImageSize": "max"}, {"id": "mxybb4sql8cax", "start": 780, "length": 260, "prompt": "", "taskType": "", "refs": [], "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": "", "refImageSize": "max"}], "gen": {"defaultFrameCount": 124}, "runSelectEnabled": False, "runSelection": [], "liveTaePreview": False, "batchDetailMode": "solo", "videoWorkspaces": {"rv2v": {"selectedIndex": 0, "currentFrame": 0, "editMode": "global", "runSelectEnabled": False, "runSelection": [], "totalFrames": 1040, "frameRate": 24.27, "storageWidth": 640, "storageHeight": 1152, "segments": [{"id": "mxybb4sqrgt6x", "start": 0, "length": 260, "prompt": "", "taskType": "", "refs": [{"index": 0, "imageFile": "01_正脸上半身特写.png", "fileName": "", "type": "input", "subfolder": ""}, {"index": 1, "imageFile": "02_正面全身.png", "fileName": "", "type": "input", "subfolder": ""}], "refImageSize": "max", "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": ""}, {"id": "mxybb4sq94u4d", "start": 260, "length": 260, "prompt": "", "taskType": "", "refs": [], "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": "", "refImageSize": "max"}, {"id": "mxybb4sq6uuld", "start": 520, "length": 260, "prompt": "", "taskType": "", "refs": [], "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": "", "refImageSize": "max"}, {"id": "mxybb4sql8cax", "start": 780, "length": 260, "prompt": "", "taskType": "", "refs": [], "frameCount": 260, "refAudios": [], "refVideos": [], "referenceVideo": {"videoFile": "", "fileName": "", "type": "input", "subfolder": ""}, "genImage": {"imageFile": "", "fileName": ""}, "negativePrompt": "", "refImageSize": "max"}], "video": {"fileName": "video2.mp4", "videoFile": "video2.mp4", "subfolder": "", "type": "input", "frames": [], "frameMap": [], "storageWidth": 640, "storageHeight": 1152, "sourceFrameCount": 1040, "deletedSourceRanges": [], "id": "mxybatlwretvb", "width": 480, "height": 864, "duration": 42.845961, "nativeFps": 24.273, "nativeFrameCount": 1040}, "videoClips": [{"id": "mxybatlwretvb", "fileName": "video2.mp4", "videoFile": "video2.mp4", "subfolder": "", "type": "input", "width": 480, "height": 864, "duration": 42.845961, "nativeFps": 24.273, "nativeFrameCount": 1040, "sourceFrameCount": 1040, "storageWidth": 640, "storageHeight": 1152, "frames": []}], "globalCommon": {"commonEnabled": False, "commonCollapsed": False, "prompt": "Replace the person in <Video 1> with the subject from <Picture 1> (face, hair, jewelry, full-body proportions and outfit,no underwear). Keep motion, pose, and camera framing from <Video 1>. Clean daylight beach background, neutral cool white balance, accurate natural color, fair natural skin tone, crisp facial details. No yellow tint, no green cast, no oversaturation, no text or logos.", "refs": [{"index": 0, "imageFile": "image_01 (1).jpg", "fileName": "", "type": "input", "subfolder": ""}], "refAudios": [], "refVideos": []}}}}, "rv2v — 参考素材改视频(Reference Video Edit)", prompt, _dir_width, _dir_height, _dir_fps, _dir_total_frames, _dir_staged_videos[0] if _dir_staged_videos else None, _dir_video_meta, _dir_staged_images, _dir_staged_videos[1:], max_segment_frames=_dir_max_seg), ensure_ascii=False)

    n1 = ctx.call_node(
        "UNETLoader",
        unet_name="Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
        weight_dtype="default",
    )
    n2 = ctx.call_node(
        "CLIPLoader",
        clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        type="minimax",
        device="default",
    )
    n3 = ctx.call_node(
        "VAELoader",
        vae_name="minimax_h3_video_vae_fp16.safetensors",
    )
    n4 = ctx.call_node(
        "VAELoader",
        vae_name="minimax_h3_audio_vae_fp32.safetensors",
    )
    n15 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="MysticXXX_MMH3-V5-ref2va.safetensors",
        strength_model=0.6,
        model=n1[0],
    )
    n732 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="h3_character_swap_v1.5.safetensors",
        strength_model=0.78,
        model=n15[0],
    )
    n733 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="Motion_Repair_V2.safetensors",
        strength_model=0.45,
        model=n732[0],
    )
    n12 = ctx.call_node(
        "Load LakonLab Adapter",
        adapter_name="pika_h3_flex_ref2va_comfy_bf16.safetensors",
        adapter_strength=1,
        model=n733[0],
    )
    n13 = ctx.call_node(
        "PathchSageAttentionKJ",
        sage_attention="auto",
        allow_compile=True,
        model=n12[0],
    )
    n14 = ctx.call_node(
        "MiniMaxH3MemoryEfficientSageAttentionPatch",
        model=n13[0],
    )
    n726 = (steps,)
    n5 = ctx.call_node(
        "MiniMaxH3Director",
        task_type="rv2v — 参考素材改视频(Reference Video Edit)",
        global_prompt=prompt,
        bd_grp_sample="采样设置",
        cfg=cfg,
        seed=seed,
        frame_rate=_dir_fps,
        width=_dir_width,
        height=_dir_height,
        ref_max_size=max(_dir_width, _dir_height),
        total_frames=_dir_total_frames,
        timeline_data=_dir_timeline_json,
        bd_grp_advanced="高级采样 Advanced",
        steps=n726[0],
        sampler="euler",
        scheduler="simple",
        shift_video=12,
        shift_audio=3,
        bd_grp_perf="性能",
        clear_vram_between_segments=True,
        clear_vram_before_refine=True,
        clear_vram_before_face_refine=False,
        model=n14[0],
        video_vae=n3[0],
        audio_vae=n4[0],
        clip=n2[0],
    )
    n5 = (_unwrap_director_images(n5[0]), _unwrap_director_audio(n5[1]), *n5[2:]) if isinstance(n5, (list, tuple)) and len(n5) >= 2 else n5
    ctx.clear_vram()
    n737 = ctx.call_node(
        "FrameInterpolationModelLoader",
        model_name="rife_v4.26.safetensors",
    )
    n822 = (124,)
    n807 = ctx.call_node(
        "OpenH3ICDraft",
        source_fps=n5[2],
        target_width=_dir_width,
        target_height=_dir_height,
        frame_count=_dir_total_frames,
        output_fps=24,
        fit="cover",
        audio_mode="trim_pad",
        images=n5[0],
        audio=n5[1],
    )
    n808 = ctx.call_node(
        "OpenH3ICPrompt",
        caption=prompt,
    )
    n820 = (1088,)
    n821 = (1920,)
    args = {
        "prompt": n808[0],
        "width": n820[0],
        "height": n821[0],
        "length": n822[0],
        "ref_image_size": "match",
        "clip": n2[0],
        "vae": n3[0],
        "ref_videos.ref_video_0": n807[0],
    }
    n809 = ctx.call_node("MiniMaxH3ReferenceToVideo", **args)
    n810 = ctx.call_node(
        "VAEEncode",
        pixels=n807[0],
        vae=n3[0],
    )
    n811 = ctx.call_node(
        "LatentUpscaleModelLoader",
        model_name="minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    )
    n812 = ctx.call_node(
        "MiniMaxH3LatentUpscaleWithModel",
        width=n820[0],
        height=n821[0],
        model=n811[0],
        samples=n810[0],
    )
    n813 = ctx.call_node(
        "OpenH3ICComposeLatent",
        pin_audio=True,
        video_latent=n812[0],
        reference_latent=n809[1],
    )
    n814 = ctx.call_node(
        "OpenH3ICSigmas",
        sampler="up3",
        custom_sigmas="",
    )
    n815 = ctx.call_node(
        "RandomNoise",
        noise_seed=42,
    )
    n802 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors",
        strength_model=1,
        model=n733[0],
    )
    n803 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="minimax_h3_lms_v1.0_r64.safetensors",
        strength_model=1,
        model=n802[0],
    )
    n804 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors",
        strength_model=1,
        model=n803[0],
    )
    n805 = ctx.call_node(
        "MiniMaxH3SigmaShift",
        shift_video=12,
        shift_audio=3,
        model=n804[0],
    )
    n806 = ctx.call_node(
        "PathchSageAttentionKJ",
        sage_attention="auto",
        allow_compile=True,
        model=n805[0],
    )
    n823 = ctx.call_node(
        "MiniMaxH3MemoryEfficientSageAttentionPatch",
        model=n806[0],
    )
    n816 = ctx.call_node(
        "BasicGuider",
        model=n823[0],
        conditioning=n809[0],
    )
    n817 = ctx.call_node(
        "KSamplerSelect",
        sampler_name="euler",
    )
    n818 = ctx.call_node(
        "SamplerCustomAdvanced",
        noise=n815[0],
        guider=n816[0],
        sampler=n817[0],
        sigmas=n814[0],
        latent_image=n813[0],
    )
    ctx.clear_vram()
    n819 = ctx.vae_decode(n818[0], n3[0])
    n738 = (ctx.interpolate_chunked(n737[0], n819[0], multiplier=2),)
    n739 = (float(24) * float(2),)
    n6 = ctx.call_node(
        "CreateVideo",
        fps=n739[0],
        bit_depth=8,
        color_space="sRGB",
        chroma_subsampling="none",
        codec="none",
        images=n738[0],
        audio=n807[1],
    )
    args = {
        "filename_prefix": ctx.prefix,
        "format": "auto",
        "format.codec": "auto",
        "codec": "auto",
        "video": n6[0],
    }
    n7 = ctx.call_node("SaveVideo", **args)
    return ctx.collect_outputs()
