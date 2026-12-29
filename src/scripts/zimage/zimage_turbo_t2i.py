"""Script implementation of zimage/zimage_turbo_t2i.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'zimage/zimage_turbo_t2i.json'
SPEC = json.loads(r"""
{
  "negative_prompt": true,
  "params": {
    "cfg": {
      "max": 100,
      "min": 0,
      "type": "number"
    },
    "height": {
      "max": 8192,
      "min": 32,
      "multiple_of": 8,
      "type": "integer"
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
    "width": {
      "max": 8192,
      "min": 32,
      "multiple_of": 8,
      "type": "integer"
    }
  },
  "references": {
    "images": {
      "max": 0,
      "min": 0
    },
    "videos": {
      "max": 0,
      "min": 0
    }
  },
  "models": [
    "diffusion_models/pornmasterZImage_turboV35Fp8.safetensors",
    "loras/hina_ZImageTurbo_asianMix_v5.0-TQD-Lora.safetensors",
    "loras/zimage-girl.safetensors",
    "text_encoders/qwen_3_4b_fp8_mixed.safetensors",
    "vae/ae.safetensors"
  ],
  "plugins": []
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
    steps = params.get('steps', 8)
    cfg = params.get('cfg', 1)

    n472 = (steps,)
    n471 = (cfg,)
    # Stage 1: Encode text with Qwen3-4B CLIP, then release before loading UNet
    n99 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen_3_4b_fp8_mixed.safetensors',
        type='lumina2',
        device='default',
    )
    n96 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n99[0],
    )
    n103 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n99[0],
    )
    del n99
    ctx.clear_vram()

    # Stage 2: Load Z-Image UNet + LoRAs and sample, then release before VAE decode
    n102 = ctx.call_node(
        'UNETLoader',
        unet_name='pornmasterZImage_turboV35Fp8.safetensors',
        weight_dtype='default',
    )
    n106 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='hina_ZImageTurbo_asianMix_v5.0-TQD-Lora.safetensors',
        strength_model=0.7,
        model=n102[0],
    )
    n142 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='zimage-girl.safetensors',
        strength_model=0.7,
        model=n106[0],
    )
    n97 = ctx.call_node(
        'EmptySD3LatentImage',
        width=width,
        height=height,
        batch_size=1,
    )
    n131 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=n472[0],
        cfg=n471[0],
        sampler_name='res_multistep',
        scheduler='simple',
        denoise=1,
        model=n142[0],
        positive=n96[0],
        negative=n103[0],
        latent_image=n97[0],
    )
    del n102, n106, n142, n96, n103, n97
    ctx.clear_vram()

    # Stage 3: VAE decode (with OOM tiled fallback) + save
    n98 = ctx.call_node(
        'VAELoader',
        vae_name='ae.safetensors',
    )
    n100 = ctx.vae_decode(n131[0], n98[0])
    del n131, n98
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'png',
        'format.bit_depth': '8-bit',
        'format.input_color_space': 'sRGB',
        'format.channels': 'auto',
        'images': n100[0],
    }
    n95 = ctx.call_node('SaveImageAdvanced', **args)
    return ctx.collect_outputs()
