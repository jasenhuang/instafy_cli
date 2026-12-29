"""Script implementation of minimax_h3/minimax_h3_i2v.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'minimax_h3/minimax_h3_i2v.json'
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
    "megapixels": {
      "max": 16,
      "min": 0.05,
      "type": "number"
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
      "min": 1
    },
    "videos": {
      "max": 0,
      "min": 0
    }
  },
  "models": [
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16.safetensors",
    "loras/MysticXXX_MMH3-V5.safetensors",
    "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors",
    "loras/s3_raw_lora.safetensors",
    "text_encoders/qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
    "ComfyUI-PlagueKind-Nodes",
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
    seed = params.get('seed', 42)
    steps = params.get('steps', 6)
    fps = params.get('fps', 24)
    seconds = params.get('seconds', 5)
    width_override = params.get('width')
    height_override = params.get('height')
    megapixels = float(params.get('megapixels', 1))
    upscale_scale = float(params.get('upscale_scale', 1.5))
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None

    n144 = (fps,)
    n131 = ctx.call_node(
        'RandomNoise',
        noise_seed=seed,
    )
    n114 = None
    if img_0 is not None:
        n114 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    args = {
    }
    if n114 is not None:
        args['image'] = n114[0]
    n143 = ctx.call_node('GetImageSize', **args)
    n153 = ctx.call_node(
        'H3UpscaleSizeLD',
        width=n143[0],
        height=n143[1],
        mode='megapixels',
        megapixels=megapixels,
        multiple=2,
        long_edge=1152,
        align=32,
    )
    target_w = width_override if width_override is not None else n153[0]
    target_h = height_override if height_override is not None else n153[1]
    n135 = (seconds,)
    args = {
        'expression': 'max(5, round(a * b)) + (5 - (max(5, round(a * b)) % 17)) % 17',
        'values.a': n135[0],
        'values.b': n144[0],
    }
    n134 = ctx.call_node('ComfyMathExpression', **args)
    # Stage 1: Encode text & reference image, then release 32B CLIP before loading 20 GiB UNet
    n130 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors',
        type='minimax',
        device='default',
    )
    n121 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_video_vae_fp16.safetensors',
    )
    args = {
        'prompt': prompt,
        'width': target_w,
        'height': target_h,
        'length': n134[1],
        'clip': n130[0],
        'vae': n121[0],
    }
    if n114 is not None:
        args['first_frame'] = n114[0]
    n133 = ctx.call_node('MiniMaxH3ImageToVideo', **args)
    del n130, n114
    ctx.clear_vram()

    # Stage 2: Load UNet + LoRAs and sample, then release before 3D upscale & VAE decode
    n129 = ctx.call_node(
        'UNETLoader',
        unet_name='minimax_h3_fl2va_pruned_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n154 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='s3_raw_lora.safetensors',
        strength_model=1,
        model=n129[0],
    )
    n137 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='MysticXXX_MMH3-V5.safetensors',
        strength_model=0.7,
        model=n154[0],
    )
    n136 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='pika_h3_flex_fl2va_comfy_bf16.safetensors',
        strength_model=1,
        model=n137[0],
    )
    n128 = ctx.call_node(
        'BasicGuider',
        model=n136[0],
        conditioning=n133[0],
    )
    n125 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='res_multistep',
    )
    n126 = ctx.call_node(
        'BasicScheduler',
        scheduler='simple',
        steps=steps,
        denoise=1,
        model=n136[0],
    )
    n127 = ctx.call_node(
        'SamplerCustomAdvanced',
        noise=n131[0],
        guider=n128[0],
        sampler=n125[0],
        sigmas=n126[0],
        latent_image=n133[1],
    )
    del n129, n154, n137, n136, n128, n125, n126, n131, n133
    ctx.clear_vram()

    # Stage 3: 3D latent upscale + video/audio decode
    n151 = ctx.call_node(
        'LTXVSeparateAVLatent',
        av_latent=n127[0],
    )
    del n127
    args = {
        'model_name': 'minimax_h3_latent_upscaler_3d_fp16.safetensors',
        'mode': 'scale by multiplier',
        'mode.scale': upscale_scale,
        'align': 32,
        'device': 'cuda',
        'precision': 'fp16',
        'latent': n151[0],
    }
    n149 = ctx.call_node('MinimaxH3LatentUpscaler3D', **args)
    n124 = ctx.vae_decode(n149[0], n121[0])
    del n121, n149
    ctx.clear_vram()

    n122 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_audio_vae_fp32.safetensors',
    )
    n123 = ctx.call_node(
        'VAEDecodeAudio',
        samples=n151[1],
        vae=n122[0],
    )
    del n122, n151
    n132 = ctx.call_node(
        'CreateVideo',
        fps=n144[0],
        bit_depth=8,
        color_space='sRGB',
        chroma_subsampling='none',
        codec='none',
        images=n124[0],
        audio=n123[0],
    )
    del n124, n123
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'auto',
        'codec': 'auto',
        'video': n132[0],
    }
    n92 = ctx.call_node('SaveVideo', **args)
    return ctx.collect_outputs()
