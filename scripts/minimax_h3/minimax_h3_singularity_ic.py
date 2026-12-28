"""Script implementation of minimax_h3/minimax_h3_singularity_ic.json.

Stage 1: MiniMax H3 Director RV2V Singularity V3 (640x1152, 8 steps, TurboFusion8s + 3 LoRAs + built-in Sol-Attn).
Stage 2: Open-H3-Regenerate-2K-IC (In-Context Ref2VA 3-step up3 refiner on minimax_h3_ref2va_pruned_int8_convrot
         with HyperFlow 8-step + LMS Sharp + Open-H3-Regenerate-2K-IC LoRA + 3D Latent Upscaler + Sol-Attn; no fl2va).
         Automatically handles arbitrary clip lengths via 124f (17k+5) IC windows with 5-frame crossfade stitching.
Stage 3: RIFE v4.26 2x frame interpolation + source audio mux.
"""
import gc
import json
import math
from pathlib import Path
import shutil
import subprocess

NAME = 'minimax_h3/minimax_h3_singularity_ic.json'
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
    "ic_chunk_frames": {
      "max": 362,
      "min": 22,
      "multiple_of": 17,
      "remainder": 5,
      "type": "integer"
    },
    "ic_sampler": {
      "enum": [
        "up3",
        "up4",
        "hf8"
      ],
      "type": "string"
    },
    "ic_sharp_strength": {
      "max": 2,
      "min": 0,
      "type": "number"
    },
    "megapixels": {
      "max": 16,
      "min": 0.1,
      "type": "number"
    },
    "refine_height": {
      "max": 8192,
      "min": 32,
      "multiple_of": 32,
      "type": "integer"
    },
    "refine_width": {
      "max": 8192,
      "min": 32,
      "multiple_of": 32,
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
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "frame_interpolation/rife_v4.26.safetensors",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    "loras/Motion_Repair_V2.safetensors",
    "loras/MysticXXX_MMH3-V5-ref2va.safetensors",
    "loras/h3_character_swap_v1.5.safetensors",
    "loras/minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors",
    "loras/minimax_h3_lms_v1.0_r64.safetensors",
    "loras/minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
    "ComfyUI-OpenH3Regenerate2KIC",
    "ComfyUI_MiniMaxH3_Director"
  ]
}
""")
TASK_TYPE = 'rv2v — 参考素材改视频(Reference Video Edit)'
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 1152
DEFAULT_MEGAPIXELS = 2.07  # 1088x1920 (1080P portrait) for 640x1152 draft; 3.68 -> 1440x2560 (2K)
DEFAULT_MAX_SEGMENT_FRAMES = 260
DEFAULT_IC_CHUNK_FRAMES = 124
DEFAULT_IC_OVERLAP_FRAMES = 5
DEFAULT_RIFE_CHUNK_FRAMES = 64
VALID_IC_SAMPLERS = ('up3', 'up4', 'hf8')


def _snap_dim32(value):
    return max(32, int(round(value / 32.0)) * 32)


def _snap_17k5(frames):
    clamped = max(5, int(round(frames)))
    k = max(0, int(round((clamped - 5) / 17.0)))
    return 17 * k + 5


def align_up_17k5(frames):
    """Smallest MiniMax-H3 valid frame count (17k+5) >= max(5, frames)."""
    n = max(5, int(round(frames)))
    rem = (n - 5) % 17
    return n if rem == 0 else n + (17 - rem)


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


def compute_ic_target_size(draft_w, draft_h, megapixels=DEFAULT_MEGAPIXELS, refine_width=None, refine_height=None):
    """Compute multiple-of-32 target resolution for Open-H3-Regenerate-2K-IC."""
    if refine_width is not None and refine_height is not None:
        return _snap_dim32(refine_width), _snap_dim32(refine_height)
    aspect = float(draft_w) / float(max(1, draft_h))
    if refine_width is not None:
        tw = _snap_dim32(refine_width)
        return tw, _snap_dim32(tw / aspect)
    if refine_height is not None:
        th = _snap_dim32(refine_height)
        return _snap_dim32(th * aspect), th
    target_pixels = max(32 * 32, float(megapixels) * 1_000_000.0)
    scale = math.sqrt(target_pixels / float(max(1, draft_w * draft_h)))
    return _snap_dim32(draft_w * scale), _snap_dim32(draft_h * scale)


def plan_ic_chunks(total_frames, max_chunk_frames=DEFAULT_IC_CHUNK_FRAMES, overlap=DEFAULT_IC_OVERLAP_FRAMES):
    """Plan IC refinement windows (start, end, aligned_17k5_len, overlap_with_prev).

    Open-H3-Regenerate-2K-IC is trained at 124 frames (17*7+5). Clips <= max_chunk_frames run
    in a single pass (tail-padded up to 17k+5 if needed, then sliced back). Longer clips are
    split into overlapping 124f windows; the final window is shifted back to total - max_chunk
    so every chunk runs at the native max_chunk length without static tail padding.
    """
    total = max(1, int(total_frames))
    max_chunk = max(22, _snap_17k5(max_chunk_frames))
    ov = max(0, min(int(overlap), max_chunk - 17))
    if total <= max_chunk:
        return [(0, total, align_up_17k5(total), 0)]

    chunks = []
    start = 0
    prev_end = 0
    while start < total:
        end = min(total, start + max_chunk)
        if end == total and chunks and (end - start) < max_chunk:
            start = max(0, total - max_chunk)
        actual_ov = max(0, prev_end - start) if chunks else 0
        aligned = align_up_17k5(end - start)
        chunks.append((start, end, aligned, actual_ov))
        prev_end = end
        if end >= total:
            break
        start = end - ov
    return chunks


def _pad_frames_tail(frames, target_len):
    cur = int(frames.shape[0]) if hasattr(frames, 'shape') else len(frames)
    if cur == target_len:
        return frames
    if cur > target_len:
        return frames[:target_len]
    pad_n = target_len - cur
    if hasattr(frames, 'repeat'):
        import torch
        tail = frames[-1:].repeat(pad_n, 1, 1, 1)
        return torch.cat((frames, tail), dim=0)
    return list(frames) + [frames[-1]] * pad_n


def _stitch_chunks(pieces, max_blend_frames=DEFAULT_IC_OVERLAP_FRAMES):
    """Stitch [(tensor, overlap_with_prev), ...] along frame axis with preallocated crossfade.

    When overlap_with_prev exceeds max_blend_frames (e.g. a back-shifted full-window tail chunk),
    only the trailing max_blend_frames of the overlap are crossfaded and redundant leading frames
    are discarded so boundary blending stays crisp without multi-second ghosting.
    """
    if len(pieces) == 1:
        return pieces[0][0]
    first = pieces[0][0]
    if hasattr(first, 'shape') and hasattr(first, 'dtype'):
        import torch
        total_out = int(first.shape[0])
        for chunk, ov in pieces[1:]:
            total_out += max(0, int(chunk.shape[0]) - max(0, int(ov)))
        out = torch.empty((total_out, *first.shape[1:]), dtype=first.dtype, device=first.device)
        cursor = int(first.shape[0])
        out[:cursor].copy_(first)
        pieces[0] = None
        for idx in range(1, len(pieces)):
            chunk, ov = pieces[idx]
            pieces[idx] = None
            chunk_len = int(chunk.shape[0])
            ov_eff = max(0, min(int(ov), cursor, chunk_len))
            if ov_eff <= 0:
                out[cursor:cursor + chunk_len].copy_(chunk)
                cursor += chunk_len
                continue
            blend = min(ov_eff, max(0, int(max_blend_frames)))
            drop = ov_eff - blend
            if blend > 0:
                w = torch.linspace(0.0, 1.0, blend + 2, device=out.device, dtype=out.dtype)[1:-1].view(-1, 1, 1, 1)
                start_blend = cursor - blend
                out[start_blend:cursor].mul_(1.0 - w).add_(chunk[drop:drop + blend].to(device=out.device, dtype=out.dtype) * w)
            tail_len = chunk_len - ov_eff
            if tail_len > 0:
                out[cursor:cursor + tail_len].copy_(chunk[ov_eff:])
                cursor += tail_len
        return out
    # Lightweight list fallback for pure-Python unit tests without torch tensors
    acc = list(first)
    for chunk, ov in pieces[1:]:
        chunk_list = list(chunk)
        ov_eff = max(0, min(int(ov), len(acc), len(chunk_list)))
        acc = acc + chunk_list[ov_eff:] if ov_eff > 0 else acc + chunk_list
    return acc


def _soft_empty_cache():
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        pass
    gc.collect()


def _clear_comfy_vram():
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    gc.collect()


def _is_cuda_oom(exc):
    name = type(exc).__name__
    msg = str(exc).lower()
    return 'outofmemory' in name.lower() or 'out of memory' in msg


def _decode_ic_latent(ctx, samples, vae):
    """Decode IC latent with standard VAEDecode, falling back to VAEDecodeTiled on CUDA OOM."""
    try:
        return ctx.call_node('VAEDecode', samples=samples, vae=vae)
    except RuntimeError as exc:
        if not _is_cuda_oom(exc):
            raise
        print('[Open-H3-Regenerate-2K-IC] VAEDecode hit CUDA OOM; retrying with VAEDecodeTiled', flush=True)
        _soft_empty_cache()
        return ctx.call_node(
            'VAEDecodeTiled',
            samples=samples,
            vae=vae,
            tile_size=768,
            overlap=96,
            temporal_size=64,
            temporal_overlap=8,
        )


def _interpolate_chunked(ctx, interp_model, images, multiplier=2, chunk_frames=DEFAULT_RIFE_CHUNK_FRAMES):
    """Run FrameInterpolate in bounded frame chunks to control peak RAM/VRAM on long videos."""
    if not (hasattr(images, 'shape') and hasattr(images, 'dtype')):
        return ctx.call_node('FrameInterpolate', multiplier=multiplier, interp_model=interp_model, images=images)[0]
    total = int(images.shape[0])
    if total < 2 or total <= chunk_frames:
        return ctx.call_node('FrameInterpolate', multiplier=multiplier, interp_model=interp_model, images=images)[0]

    import torch
    step = max(2, int(chunk_frames) - 1)
    expected_out = (total - 1) * int(multiplier) + 1
    out = None
    write_pos = 0
    start = 0
    while start < total - 1:
        end = min(total, start + step + 1)
        part = ctx.call_node(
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
        _soft_empty_cache()
        if end >= total:
            break
        start = end - 1
    return out[:write_pos]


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
        raise ValueError('minimax_h3_singularity_ic requires at least one reference video (rv2v primary source)')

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

    megapixels = float(params.get('megapixels', DEFAULT_MEGAPIXELS))
    refine_width = params.get('refine_width')
    refine_height = params.get('refine_height')
    sol_tau = float(params.get('sol_tau', 1.3))
    ic_sampler = str(params.get('ic_sampler', 'up3'))
    if ic_sampler not in VALID_IC_SAMPLERS:
        raise ValueError(f'ic_sampler must be one of {VALID_IC_SAMPLERS}, got: {ic_sampler!r}')
    ic_sharp_strength = float(params.get('ic_sharp_strength', 1.0))
    ic_chunk_frames = int(params.get('ic_chunk_frames', DEFAULT_IC_CHUNK_FRAMES))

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

    # Stage 1: SingularityV3 x 10ErosMaxRaw TurboFusion8s + 3 LoRAs + built-in Sol-Attn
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

    # Director executes ONLY Stage 1 draft (no v1 MiniMaxH3DirectorRefine)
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
    )
    if isinstance(n5, (list, tuple)) and len(n5) > 5 and n5[5]:
        print(n5[5], flush=True)

    draft_images = _unwrap_director_images(n5[0])
    draft_audio = _unwrap_director_audio(n5[1])
    draft_fps = n5[2]

    # Free Stage 1 SingularityV3 UNet before loading Stage 2 Ref2VA IC stack
    del n1, n15, n732, n733, n13
    _clear_comfy_vram()

    # Determine actual draft shape and IC target resolution
    if hasattr(draft_images, 'shape') and len(draft_images.shape) >= 3:
        draft_frames = int(draft_images.shape[0])
        draft_h = int(draft_images.shape[1])
        draft_w = int(draft_images.shape[2])
    else:
        draft_frames = len(draft_images) if hasattr(draft_images, '__len__') else total_frames
        draft_w, draft_h = width, height

    target_w, target_h = compute_ic_target_size(
        draft_w,
        draft_h,
        megapixels=megapixels,
        refine_width=refine_width,
        refine_height=refine_height,
    )
    chunks = plan_ic_chunks(draft_frames, max_chunk_frames=ic_chunk_frames, overlap=DEFAULT_IC_OVERLAP_FRAMES)
    print(
        f'[Open-H3-Regenerate-2K-IC] draft={draft_w}x{draft_h} ({draft_frames}f) -> '
        f'target={target_w}x{target_h}, sampler={ic_sampler}, chunks={len(chunks)}',
        flush=True,
    )

    # Stage 2: Open-H3-Regenerate-2K-IC model chain (official load order: HyperFlow -> LMS Sharp -> IC LoRA)
    n801 = ctx.call_node(
        'UNETLoader',
        unet_name='minimax_h3_ref2va_pruned_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n802 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors',
        strength_model=1.0,
        model=n801[0],
    )
    ic_chain = n802
    if ic_sharp_strength > 0.0:
        ic_chain = ctx.call_node(
            'LoraLoaderModelOnly',
            lora_name='minimax_h3_lms_v1.0_r64.safetensors',
            strength_model=ic_sharp_strength,
            model=ic_chain[0],
        )
    n804 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors',
        strength_model=1.0,
        model=ic_chain[0],
    )
    n805 = ctx.call_node(
        'MiniMaxH3SigmaShift',
        shift_video=12.0,
        shift_audio=3.0,
        model=n804[0],
    )
    n806 = _apply_sol_attention(ctx, n805[0], tau=sol_tau, start_percent=0.0)

    n807 = ctx.call_node(
        'OpenH3ICPrompt',
        caption=prompt,
    )
    n810 = ctx.call_node(
        'LatentUpscaleModelLoader',
        model_name='minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors',
    )
    n813 = ctx.call_node(
        'OpenH3ICSigmas',
        sampler=ic_sampler,
        custom_sigmas='',
    )
    n816 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='euler',
    )

    refined_pieces = []
    for idx, (start, end, aligned_len, ov) in enumerate(chunks):
        valid_len = end - start
        raw_chunk = draft_images[start:end]
        chunk_in = _pad_frames_tail(raw_chunk, aligned_len)

        ref_args = {
            'prompt': n807[0],
            'width': target_w,
            'height': target_h,
            'length': aligned_len,
            'ref_image_size': 'match',
            'clip': n2[0],
            'vae': n3[0],
            'ref_videos.ref_video_0': chunk_in,
        }
        n808 = ctx.call_node('MiniMaxH3ReferenceToVideo', **ref_args)
        n809 = ctx.call_node(
            'VAEEncode',
            pixels=chunk_in,
            vae=n3[0],
        )
        n811 = ctx.call_node(
            'MiniMaxH3LatentUpscaleWithModel',
            model=n810[0],
            samples=n809[0],
            width=target_w,
            height=target_h,
        )
        n812 = ctx.call_node(
            'OpenH3ICComposeLatent',
            video_latent=n811[0],
            reference_latent=n808[1],
            pin_audio=True,
        )
        n814 = ctx.call_node(
            'RandomNoise',
            noise_seed=seed + idx,
        )
        n815 = ctx.call_node(
            'BasicGuider',
            model=n806[0],
            conditioning=n808[0],
        )
        n817 = ctx.call_node(
            'SamplerCustomAdvanced',
            noise=n814[0],
            guider=n815[0],
            sampler=n816[0],
            sigmas=n813[0],
            latent_image=n812[0],
        )
        n818 = _decode_ic_latent(ctx, n817[0], n3[0])
        raw_decoded = n818[0]
        raw_len = int(raw_decoded.shape[0]) if hasattr(raw_decoded, 'shape') else len(raw_decoded)
        decoded = raw_decoded[:valid_len]
        if hasattr(decoded, 'detach'):
            decoded = decoded.detach().cpu()
        blend_ov = min(ov, DEFAULT_IC_OVERLAP_FRAMES) if idx > 0 else 0
        trim_lead = max(0, ov - blend_ov) if idx > 0 else 0
        if trim_lead > 0:
            decoded = decoded[trim_lead:]
        if hasattr(decoded, 'clone') and (trim_lead > 0 or valid_len < raw_len):
            decoded = decoded.clone()
        refined_pieces.append((decoded, blend_ov))

        del raw_chunk, chunk_in, raw_decoded, n808, n809, n811, n812, n814, n815, n817, n818
        _soft_empty_cache()

    # Release Stage 1 draft frames and Stage 2 models before stitching and RIFE 2x
    del n5, draft_images
    del n2, n3, n4, n801, n802, ic_chain, n804, n805, n806, n807, n810, n813, n816
    _clear_comfy_vram()

    refined_images = _stitch_chunks(refined_pieces)
    del refined_pieces
    gc.collect()

    # Stage 3: RIFE v4.26 2x frame interpolation (chunked for bounded RAM/VRAM) + source audio mux
    n737 = ctx.call_node(
        'FrameInterpolationModelLoader',
        model_name='rife_v4.26.safetensors',
    )
    interp_images = _interpolate_chunked(ctx, n737[0], refined_images, multiplier=2)
    del refined_images, n737
    _clear_comfy_vram()

    math_args = {
        'expression': 'a * 2',
        'values.a': draft_fps,
    }
    n739 = ctx.call_node('ComfyMathExpression', **math_args)
    n6 = ctx.call_node(
        'CreateVideo',
        fps=n739[0],
        bit_depth=8,
        color_space='sRGB',
        chroma_subsampling='none',
        codec='none',
        images=interp_images,
        audio=draft_audio,
    )
    del interp_images
    save_args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'auto',
        'codec': 'auto',
        'video': n6[0],
    }
    ctx.call_node('SaveVideo', **save_args)
    return ctx.collect_outputs()
