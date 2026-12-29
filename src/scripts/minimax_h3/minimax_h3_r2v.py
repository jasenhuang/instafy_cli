"""Script implementation of minimax_h3/minimax_h3_r2v.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'minimax_h3/minimax_h3_r2v.json'
SPEC = json.loads(r"""
{
  "negative_prompt": false,
  "params": {
    "fps": {
      "max": 24,
      "min": 24,
      "type": "number"
    },
    "height": {
      "max": 8192,
      "min": 32,
      "multiple_of": 32,
      "type": "integer"
    },
    "seconds": {
      "min": 0.001,
      "type": "number"
    },
    "seed": {
      "max": 18446744073709551615,
      "min": 0,
      "type": "integer"
    },
    "steps": {
      "max": 10000,
      "min": 1,
      "type": "integer"
    },
    "upscale_scale": {
      "max": 4,
      "min": 1,
      "type": "number"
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
      "max": 1,
      "min": 0
    },
    "videos": {
      "max": 1,
      "min": 1
    }
  },
  "models": [
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16.safetensors",
    "loras/MysticXXX_MMH3-V5-ref2va.safetensors",
    "loras/pika_h3_flex_ref2va_comfy_bf16.safetensors",
    "text_encoders/qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
    "ComfyUI-MAINodes",
    "Comfyui_Minimax_h3_latent_Upscaler"
  ]
}
""")


def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    ref_images = refs.get("images", [])
    ref_videos = refs.get("videos", [])
    width = params.get('width', 736)
    height = params.get('height', 1280)
    seed = params.get('seed', 42)
    steps = params.get('steps', 6)
    fps = params.get('fps', 24)
    seconds = params.get('seconds', 15)
    upscale_scale = float(params.get('upscale_scale', 1.5))
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None
    vid_0 = ctx.stage_input(ref_videos[0], 'videos', 0) if len(ref_videos) > 0 else None

    n181 = (fps,)
    n129 = ctx.call_node(
        'RandomNoise',
        noise_seed=seed,
    )
    n138 = (prompt,)
    n179_width = (width,)
    n179_height = (height,)
    n132 = (seconds,)
    args = {
        'expression': 'max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17',
        'values.a': n132[0],
    }
    n131 = ctx.call_node('ComfyMathExpression', **args)
    # Stage 1: Encode text & reference media, then release 32B CLIP + raw video frames before loading UNet
    n128 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors',
        type='minimax',
        device='default',
    )
    n119 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_video_vae_fp16.safetensors',
    )
    n120 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_audio_vae_fp32.safetensors',
    )
    n137 = None
    if img_0 is not None:
        n137 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    n156 = None
    if vid_0 is not None:
        n156 = ctx.call_node(
            'LoadVideo',
            file=vid_0,
        )

    args = {
    }
    if n156 is not None:
        args['video'] = n156[0]
    n172 = ctx.call_node('GetVideoComponents', **args)
    n173 = ctx.call_node(
        'H3VideoFit',
        mode='trim tail (default)',
        max_frames=150,
        fps=n172[2],
        images=n172[0],
        audio=n172[1],
    )
    args = {
        'prompt': n138[0],
        'width': n179_width[0],
        'height': n179_height[0],
        'length': n131[1],
        'ref_image_size': 'match',
        'clip': n128[0],
        'vae': n119[0],
        'audio_vae': n120[0],
        'ref_videos.ref_video_0': n173[0],
        'ref_video_audios.ref_video_audio_0': n173[2],
    }
    if n137 is not None:
        args['ref_images.ref_image_0'] = n137[0]
    n136 = ctx.call_node('MiniMaxH3ReferenceToVideo', **args)
    del n128, n137, n156, n172, n173
    ctx.clear_vram()

    # Stage 2: Load UNet + LoRAs and sample, then release before 3D upscale & VAE decode
    n127 = ctx.call_node(
        'UNETLoader',
        unet_name='minimax_h3_ref2va_pruned_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n151 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='MysticXXX_MMH3-V5-ref2va.safetensors',
        strength_model=0.7,
        model=n127[0],
    )
    n145 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='pika_h3_flex_ref2va_comfy_bf16.safetensors',
        strength_model=1,
        model=n151[0],
    )
    n126 = ctx.call_node(
        'BasicGuider',
        model=n145[0],
        conditioning=n136[0],
    )
    n123 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='res_multistep',
    )
    n146 = (True,)
    n143 = (20,)
    n144 = (steps,)
    n142 = (n144[0],) if n146[0] else (n143[0],)
    n124 = ctx.call_node(
        'BasicScheduler',
        scheduler='simple',
        steps=n142[0],
        denoise=1,
        model=n127[0],
    )
    n125 = ctx.call_node(
        'SamplerCustomAdvanced',
        noise=n129[0],
        guider=n126[0],
        sampler=n123[0],
        sigmas=n124[0],
        latent_image=n136[1],
    )
    del n127, n151, n145, n126, n123, n124, n129, n136
    ctx.clear_vram()

    # Stage 3: 3D latent upscale + video/audio decode
    n183 = ctx.call_node(
        'LTXVSeparateAVLatent',
        av_latent=n125[0],
    )
    del n125
    args = {
        'model_name': 'minimax_h3_latent_upscaler_3d_fp16.safetensors',
        'mode': 'scale by multiplier',
        'mode.scale': upscale_scale,
        'align': 32,
        'device': 'cuda',
        'precision': 'fp16',
        'latent': n183[0],
    }
    n182 = ctx.call_node('MinimaxH3LatentUpscaler3D', **args)
    n122 = ctx.vae_decode(n182[0], n119[0])
    del n119, n182
    ctx.clear_vram()

    n121 = ctx.call_node(
        'VAEDecodeAudio',
        samples=n183[1],
        vae=n120[0],
    )
    del n120, n183
    n130 = ctx.call_node(
        'CreateVideo',
        fps=n181[0],
        bit_depth=8,
        color_space='sRGB',
        chroma_subsampling='none',
        codec='none',
        images=n122[0],
        audio=n121[0],
    )
    del n122, n121
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'auto',
        'codec': 'auto',
        'video': n130[0],
    }
    n92 = ctx.call_node('SaveVideo', **args)
    return ctx.collect_outputs()
