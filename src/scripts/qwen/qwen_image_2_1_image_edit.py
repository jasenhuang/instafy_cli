"""Script implementation of qwen/qwen_image_2_1_image_edit.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'qwen/qwen_image_2_1_image_edit.json'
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
      "max": 1,
      "min": 1
    },
    "videos": {
      "max": 0,
      "min": 0
    }
  },
  "models": [
    "loras/hina_QwenImage2.1_asianMix_v4.0-R4.safetensors",
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "unet/qwen-image-2.1-UC-Q8_0.gguf",
    "vae/qwen_image_2.1_vae_bf16.safetensors"
  ],
  "plugins": [
    "ComfyUI-GGUF"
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
    steps = params.get('steps', 20)
    cfg = params.get('cfg', 1)
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None

    n497 = (steps,)
    n498 = (cfg,)
    # Stage 1: Encode text & reference image with Qwen3-VL 8B, then release before loading GGUF UNet
    n478 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_8b_int8_convrot.safetensors',
        type='qwen_image',
        device='default',
    )
    n470 = None
    if img_0 is not None:
        n470 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    n479 = ctx.call_node(
        'VAELoader',
        vae_name='qwen_image_2.1_vae_bf16.safetensors',
    )
    args = {
        'prompt': prompt,
        'negative_prompt': negative_prompt,
        'resolution': 0,
        'clip': n478[0],
        'vae': n479[0],
    }
    if n470 is not None:
        args['images.image_1'] = n470[0]
    n485 = ctx.call_node('TextEncodeQwenImage21', **args)
    del n478, n470
    ctx.clear_vram()

    # Stage 2: Load Qwen Image 2.1 GGUF UNet + LoRA + Cache and sample, then release before VAE decode
    n486 = ctx.call_node(
        'UnetLoaderGGUF',
        unet_name='qwen-image-2.1-UC-Q8_0.gguf',
    )
    n499 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='hina_QwenImage2.1_asianMix_v4.0-R4.safetensors',
        strength_model=1,
        model=n486[0],
    )
    n484 = ctx.call_node(
        'QwenImage21Cache',
        device='auto',
        dtype='default',
        model=n499[0],
    )
    n480 = ctx.call_node(
        'EmptyLatentImage',
        width=width,
        height=height,
        batch_size=1,
    )
    n483 = (n480[0],)
    n482 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=n497[0],
        cfg=n498[0],
        sampler_name='euler',
        scheduler='simple',
        denoise=1,
        model=n484[0],
        positive=n485[0],
        negative=n485[1],
        latent_image=n483[0],
    )
    del n486, n499, n484, n480, n483, n485
    ctx.clear_vram()

    # Stage 3: VAE decode (with OOM tiled fallback) + save
    n481 = ctx.vae_decode(n482[0], n479[0])
    del n482, n479
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'png',
        'format.bit_depth': '8-bit',
        'format.input_color_space': 'sRGB',
        'format.channels': 'auto',
        'images': n481[0],
    }
    n461 = ctx.call_node('SaveImageAdvanced', **args)
    return ctx.collect_outputs()
