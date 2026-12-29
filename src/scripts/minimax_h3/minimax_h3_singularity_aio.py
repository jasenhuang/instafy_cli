"""Script implementation of minimax_h3/minimax_h3_singularity_aio.json (MiniMax H3 Director RV2V Singularity V3 + Regenerate 2K + RIFE 2x).

Optimized for Colab A100 (SM80): uses ComfyUI v0.46.0 built-in BlockSparseAttention (sol-attn with MiniMax-H3
chunked QKV producer via comfy-kitchen), first-pass 640x1152 (8 steps, TurboFusion8s), second-pass Open-H3
Regenerate 2K with enable_tiling=False and enable_latent_chunking=True, followed by RIFE v4.26 2x interpolation.
"""
import json
from pathlib import Path
import shutil
import subprocess

NAME = 'minimax_h3/minimax_h3_singularity_aio.json'
SPEC = json.loads(r"""
{
  "negative_prompt": false,
  "params": {
    "cfg": {
      "max": 30,
      "min": 0,
      "type": "number"
    },
    "fps": {
      "max": 120,
      "min": 1,
      "type": "number"
    },
    "height": {
      "max": 8192,
      "min": 32,
      "multiple_of": 32,
      "type": "integer"
    },
    "megapixels": {
      "max": 16,
      "min": 0.1,
      "type": "number"
    },
    "refine_denoise": {
      "max": 1,
      "min": 0.01,
      "type": "number"
    },
    "refine_passes": {
      "max": 4,
      "min": 1,
      "type": "integer"
    },
    "refine_steps": {
      "max": 100,
      "min": 1,
      "type": "integer"
    },
    "seconds": {
      "min": 0.1,
      "type": "number"
    },
    "seed": {
      "max": 18446744073709551615,
      "min": 0,
      "type": "integer"
    },
    "sol_tau": {
      "max": 4,
      "min": 0,
      "type": "number"
    },
    "steps": {
      "max": 10000,
      "min": 1,
      "type": "integer"
    },
    "width": {
      "max": 8192,
      "min": 32,
      "multiple_of": 32,
      "type": "integer"
    }
  },
  "references": {
    "images": {
      "max": 9,
      "min": 0
    },
    "videos": {
      "max": 3,
      "min": 1
    }
  },
  "models": [
    "diffusion_models/Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors",
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "frame_interpolation/rife_v4.26.safetensors",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16.safetensors",
    "loras/Motion_Repair_V2.safetensors",
    "loras/MysticXXX_MMH3-V5-ref2va.safetensors",
    "loras/h3_character_swap_v1.5.safetensors",
    "loras/minimax_h3_open_regenerate_2k_r128_comfyui_bf16.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
    "ComfyUI_MiniMaxH3_Director"
  ]
}
""")
TASK_TYPE = 'rv2v — 参考素材改视频(Reference Video Edit)'
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 1152
DEFAULT_MAX_SEGMENT_FRAMES = 260


def _snap_dim32(value):
    return max(32, int(round(value / 32.0)) * 32)


def _snap_17k5(frames):
    clamped = max(5, int(round(frames)))
    k = max(0, int(round((clamped - 5) / 17.0)))
    return 17 * k + 5


def _round_fps(fps):
    nearest = round(fps)
    if abs(fps - nearest) < 0.01:
        return float(nearest)
    return round(fps, 3)


def _unwrap_director_images(value):
    """Unwrap MiniMaxH3Director OUTPUT_IS_LIST image output into a single [F, H, W, C] tensor."""
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return value[0]
        if len(value) > 1 and all(hasattr(item, 'shape') for item in value):
            import torch
            return torch.cat(list(value), dim=0)
    return value


def _unwrap_director_audio(value):
    """Unwrap MiniMaxH3Director OUTPUT_IS_LIST audio output into a single AUDIO dict."""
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
    """Probe width, height, fps, duration, and frame_count of a reference video via ffprobe."""
    if not shutil.which('ffprobe'):
        raise RuntimeError('ffprobe is required to inspect the primary reference video for MiniMaxH3Director')
    cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_streams', '-show_format',
        '-of', 'json',
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    streams = data.get('streams') or []
    if not streams:
        raise ValueError(f'No video stream found in {video_path}')
    stream = streams[0]
    width = int(stream.get('width') or 0)
    height = int(stream.get('height') or 0)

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
    return {
        'width': width,
        'height': height,
        'fps': fps,
        'duration': duration,
        'frame_count': frame_count,
    }


def build_video_segments(total_frames, max_segment_frames=DEFAULT_MAX_SEGMENT_FRAMES, ref_image_size='max'):
    """Split total_frames into balanced contiguous segments, snapping non-final segments to 17k+5."""
    safe_total = max(1, int(round(total_frames)))
    safe_max = max(39, int(round(max_segment_frames)))
    count = 1 if safe_total <= safe_max else (safe_total + safe_max - 1) // safe_max

    segments = []
    cursor = 0
    for i in range(count):
        remaining = safe_total - cursor
        left_count = count - i
        if left_count == 1:
            length = remaining
        else:
            target = remaining / left_count
            min_allowed = max(22, remaining - safe_max * (left_count - 1))
            max_allowed = min(safe_max, remaining - 22 * (left_count - 1))
            snapped = _snap_17k5(target)
            if min_allowed <= snapped <= max_allowed:
                length = snapped
            else:
                length = max(min_allowed, min(max_allowed, int(round(target))))

        segments.append({
            'id': f'colab-seg-{i}',
            'start': cursor,
            'length': length,
            'frameCount': length,
            'taskType': '',
            'prompt': '',
            'negativePrompt': '',
            'refs': [],
            'refAudios': [],
            'refVideos': [],
            'referenceVideo': {'videoFile': '', 'fileName': '', 'type': 'input', 'subfolder': ''},
            'genImage': {'imageFile': '', 'fileName': ''},
            'refImageSize': ref_image_size,
        })
        cursor += length
    return segments


def build_timeline_data(prompt, width, height, fps, total_frames, primary_video, video_meta, ref_images, extra_videos):
    """Build MiniMaxH3Director v4 timeline_data JSON for RV2V editing."""
    ref_max_size = max(width, height)
    segments = build_video_segments(total_frames, DEFAULT_MAX_SEGMENT_FRAMES, 'max')
    clip_record = {
        'id': 'colab-clip-0',
        'fileName': Path(primary_video).name,
        'videoFile': primary_video,
        'subfolder': '',
        'type': 'input',
        'width': video_meta['width'],
        'height': video_meta['height'],
        'storageWidth': width,
        'storageHeight': height,
        'duration': video_meta['duration'],
        'nativeFps': fps,
        'nativeFrameCount': video_meta['frame_count'],
        'sourceFrameCount': video_meta['frame_count'],
        'frames': [],
        'frameMap': [],
        'deletedSourceRanges': [],
    }
    image_refs = [
        {
            'index': index,
            'imageFile': rel_path,
            'fileName': Path(rel_path).name,
            'type': 'input',
            'subfolder': '',
        }
        for index, rel_path in enumerate(ref_images)
    ]
    video_refs = [
        {
            'index': index,
            'videoFile': rel_path,
            'fileName': Path(rel_path).name,
            'type': 'input',
            'subfolder': '',
        }
        for index, rel_path in enumerate(extra_videos)
    ]
    return {
        'version': 4,
        'editMode': 'global',
        'timelineMode': 'video',
        'totalFrames': total_frames,
        'frameRate': fps,
        'width': width,
        'height': height,
        'refMaxSize': ref_max_size,
        'output': {
            'mode': 'fixed',
            'aspectRatio': '自定义',
            'megapixels': 0.4,
            'multiple': 32,
            'longEdge': ref_max_size,
            'width': width,
            'height': height,
            'maxExportFrames': 0,
            'exportMode': 'all',
            'audioMode': 'source',
            'exportSourceImages': False,
            'exportPreFaceRefine': False,
            'refImageSize': 'max',
            'continuityEnabled': True,
            'continuityOverlapFrames': 5,
            'continuityMode': 'guide',
            'continuityRedraw': 0.1,
            'continuityKeepTail': False,
        },
        'video': clip_record,
        'videoClips': [dict(clip_record)],
        'global': {
            'taskType': TASK_TYPE,
            'prompt': prompt,
            'refs': image_refs,
            'referenceVideo': {'videoFile': '', 'fileName': '', 'type': 'input', 'subfolder': ''},
            'continuousReference': False,
            'genImage': {'imageFile': ''},
            'refAudios': [],
            'refVideos': video_refs,
            'commonEnabled': False,
            'commonCollapsed': False,
        },
        'segments': segments,
        'gen': {'defaultFrameCount': 124},
        'runSelectEnabled': False,
        'runSelection': [],
        'liveTaePreview': False,
        'batchDetailMode': 'solo',
        'videoWorkspaces': {
            'rv2v': {
                'selectedIndex': 0,
                'currentFrame': 0,
                'editMode': 'global',
                'runSelectEnabled': False,
                'runSelection': [],
                'totalFrames': total_frames,
                'frameRate': fps,
                'storageWidth': width,
                'storageHeight': height,
                'video': dict(clip_record),
                'videoClips': [dict(clip_record)],
                'segments': [dict(seg) for seg in segments],
                'globalCommon': {
                    'commonEnabled': False,
                    'commonCollapsed': False,
                    'prompt': prompt,
                    'refs': image_refs,
                    'refAudios': [],
                    'refVideos': video_refs,
                },
            },
        },
    }


def _apply_sol_attention(ctx, model, tau=1.3, start_percent=0.2):
    args = {
        'model': model,
        'selection': 'sol-attn',
        'selection.tau': tau,
        'start_percent': start_percent,
        'end_percent': 1.0,
        'dense_blocks': '',
        'min_tokens': 12288,
        'extra_tokens': 256,
        'sink_conditioning': 'exact_kv_and_rows',
        'verbose': True,
    }
    return ctx.call_node('BlockSparseAttention', **args)


def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params['prompt']
    ref_images = refs.get('images', [])
    ref_videos = refs.get('videos', [])
    if not ref_videos:
        raise ValueError('minimax_h3_singularity_aio requires at least one reference video (rv2v primary source)')

    staged_images = [ctx.stage_input(path, 'images', i) for i, path in enumerate(ref_images)]
    staged_videos = [ctx.stage_input(path, 'videos', i) for i, path in enumerate(ref_videos)]
    primary_video = staged_videos[0]
    extra_videos = staged_videos[1:]

    video_meta = probe_video_meta(ref_videos[0])
    width = _snap_dim32(params.get('width', DEFAULT_WIDTH))
    height = _snap_dim32(params.get('height', DEFAULT_HEIGHT))
    ref_max_size = max(width, height)
    seed = int(params.get('seed', 42))
    steps = int(params.get('steps', 8))
    cfg = float(params.get('cfg', 1.0))
    fps = float(params.get('fps', _round_fps(video_meta['fps'])))
    seconds = params.get('seconds')
    if seconds is not None:
        total_frames = max(5, min(video_meta['frame_count'], int(round(float(seconds) * fps))))
    else:
        total_frames = video_meta['frame_count']
    megapixels = float(params.get('megapixels', 1.4))
    refine_steps = int(params.get('refine_steps', 2))
    refine_denoise = float(params.get('refine_denoise', 0.2))
    refine_passes = int(params.get('refine_passes', 1))
    sol_tau = float(params.get('sol_tau', 1.3))

    timeline = build_timeline_data(
        prompt=prompt,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        primary_video=primary_video,
        video_meta=video_meta,
        ref_images=staged_images,
        extra_videos=extra_videos,
    )

    # Shared encoders and VAEs
    n2 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
        type='minimax',
        device='default',
    )
    n3 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_video_vae_fp16.safetensors',
    )
    n4 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_audio_vae_fp32.safetensors',
    )

    # First-pass model chain: SingularityV3 x 10ErosMaxRaw TurboFusion8s + 3 LoRAs + Sol-Attn (ComfyUI built-in)
    n1 = ctx.call_node(
        'UNETLoader',
        unet_name='Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n15 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='MysticXXX_MMH3-V5-ref2va.safetensors',
        strength_model=0.6,
        model=n1[0],
    )
    n732 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='h3_character_swap_v1.5.safetensors',
        strength_model=0.78,
        model=n15[0],
    )
    n733 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='Motion_Repair_V2.safetensors',
        strength_model=0.45,
        model=n732[0],
    )
    n13 = _apply_sol_attention(ctx, n733[0], tau=sol_tau, start_percent=0.2)

    # Second-pass Refine chain: FL2VA + Open-H3 Regenerate 2K LoRA + Sol-Attn, enable_tiling=False
    n727 = ctx.call_node(
        'UNETLoader',
        unet_name='minimax_h3_fl2va_pruned_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n728 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='minimax_h3_open_regenerate_2k_r128_comfyui_bf16.safetensors',
        strength_model=1.0,
        model=n727[0],
    )
    n735 = _apply_sol_attention(ctx, n728[0], tau=sol_tau, start_percent=0.2)
    n734 = ctx.call_node(
        'BasicScheduler',
        scheduler='simple',
        steps=refine_steps,
        denoise=refine_denoise,
        model=n735[0],
    )
    n731 = ctx.call_node(
        'MiniMaxH3DirectorRefine',
        mode='upscale',
        upscale_method='h3_latent',
        latent_upscale_model='minimax_h3_latent_upscaler_3d_fp16.safetensors',
        sampler='euler',
        passes=refine_passes,
        seed_mode='inherit',
        seed=0,
        aspect_ratio='跟随导演台',
        megapixels=megapixels,
        width=2560,
        height=720,
        skip_fl2v=False,
        confirm_first_pass=False,
        enable_latent_chunking=True,
        enable_tiling=False,
        tile_count=3,
        tile_overlap=64,
        refine_model=n735[0],
        sigmas=n734[0],
    )

    # Director execution (first pass 640x1152 + second pass upscale refine)
    n726 = (steps,)
    ctx._current_node_id = '5'
    n5 = ctx.call_node(
        'MiniMaxH3Director',
        task_type=TASK_TYPE,
        global_prompt=prompt,
        bd_grp_sample='采样设置',
        cfg=cfg,
        seed=seed,
        frame_rate=fps,
        width=width,
        height=height,
        ref_max_size=ref_max_size,
        total_frames=total_frames,
        timeline_data=json.dumps(timeline, ensure_ascii=False),
        bd_grp_advanced='高级采样 Advanced',
        steps=n726[0],
        sampler='euler',
        scheduler='simple',
        shift_video=12.0,
        shift_audio=3.0,
        export_source_images=False,
        export_pre_face_refine=False,
        bd_grp_perf='性能',
        clear_vram_between_segments=True,
        clear_vram_before_refine=True,
        clear_vram_before_face_refine=False,
        model=n13[0],
        video_vae=n3[0],
        audio_vae=n4[0],
        clip=n2[0],
        refine=n731[0],
    )
    if isinstance(n5, (list, tuple)) and len(n5) > 5 and n5[5]:
        print(n5[5], flush=True)

    refined_images = _unwrap_director_images(n5[0])
    refined_audio = _unwrap_director_audio(n5[1])
    refined_fps = n5[2]

    # Release all Stage 1 & Stage 2 models before RIFE 2x frame interpolation
    del n5, n1, n15, n732, n733, n13, n727, n728, n735, n734, n731, n2, n3, n4
    ctx.clear_vram()

    # RIFE v4.26 2x frame interpolation (chunked for bounded RAM/VRAM) + video muxing
    n737 = ctx.call_node(
        'FrameInterpolationModelLoader',
        model_name='rife_v4.26.safetensors',
    )
    interp_images = ctx.interpolate_chunked(n737[0], refined_images, multiplier=2)
    del refined_images, n737
    ctx.clear_vram()

    args = {
        'expression': 'a * 2',
        'values.a': refined_fps,
    }
    n739 = ctx.call_node('ComfyMathExpression', **args)
    n6 = ctx.call_node(
        'CreateVideo',
        fps=n739[0],
        bit_depth=8,
        color_space='sRGB',
        chroma_subsampling='none',
        codec='none',
        images=interp_images,
        audio=refined_audio,
    )
    del interp_images
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'auto',
        'codec': 'auto',
        'video': n6[0],
    }
    ctx.call_node('SaveVideo', **args)
    return ctx.collect_outputs()
