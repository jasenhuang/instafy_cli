"""Script implementation of qwen/qwen_image_2_1_t2i.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'qwen/qwen_image_2_1_t2i.json'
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
    "loras/hina_QwenImage2.1_asianMix_v4.0-R4.safetensors",
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "unet/qwen-image-2.1-turbo-Q8_0.gguf",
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
    steps = params.get('steps', 8)
    cfg = params.get('cfg', 1)

    n479 = (steps,)
    n481 = (cfg,)
    # Stage 1: Encode text with Qwen3-VL 8B, then release before loading GGUF UNet
    n472 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_8b_int8_convrot.safetensors',
        type='qwen_image',
        device='default',
    )
    n471 = ctx.call_node(
        'TextEncodeQwenImage21',
        prompt=prompt,
        negative_prompt=negative_prompt,
        resolution=1024,
        clip=n472[0],
    )
    del n472
    ctx.clear_vram()

    # Stage 2: Load Qwen Image 2.1 Turbo GGUF UNet + LoRA and sample, then release before VAE decode
    n470 = ctx.call_node(
        'UnetLoaderGGUF',
        unet_name='qwen-image-2.1-turbo-Q8_0.gguf',
    )
    n484 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='hina_QwenImage2.1_asianMix_v4.0-R4.safetensors',
        strength_model=0.75,
        model=n470[0],
    )
    n474 = ctx.call_node(
        'EmptyLatentImage',
        width=width,
        height=height,
        batch_size=1,
    )
    n476 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=n479[0],
        cfg=n481[0],
        sampler_name='euler',
        scheduler='simple',
        denoise=1,
        model=n484[0],
        positive=n471[0],
        negative=n471[1],
        latent_image=n474[0],
    )
    del n470, n484, n471, n474
    ctx.clear_vram()

    # Stage 3: VAE decode (with OOM tiled fallback) + save
    n473 = ctx.call_node(
        'VAELoader',
        vae_name='qwen_image_2.1_vae_bf16.safetensors',
    )
    n475 = ctx.vae_decode(n476[0], n473[0])
    del n476, n473
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'png',
        'format.bit_depth': '8-bit',
        'format.input_color_space': 'sRGB',
        'format.channels': 'auto',
        'images': n475[0],
    }
    n461 = ctx.call_node('SaveImageAdvanced', **args)
    return ctx.collect_outputs()
