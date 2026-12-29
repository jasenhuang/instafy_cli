"""Script implementation of flux/flux1_dev_t2i.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'flux/flux1_dev_t2i.json'
SPEC = json.loads(r"""
{
  "negative_prompt": false,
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
    "diffusion_models/flux1-dev-fp8.safetensors",
    "loras/MysticXXX-v7.safetensors",
    "loras/flux_asian_mix_v195.safetensors",
    "text_encoders/clip_l.safetensors",
    "text_encoders/t5xxl_fp8_e4m3fn.safetensors",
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
    steps = params.get('steps', 20)
    cfg = params.get('cfg', 1)

    n74 = (steps,)
    n75 = (cfg,)
    # Stage 1: Encode text with T5XXL + CLIP-L, then release before loading 17 GiB Flux1 UNet
    n59 = ctx.call_node(
        'DualCLIPLoader',
        clip_name1='t5xxl_fp8_e4m3fn.safetensors',
        clip_name2='clip_l.safetensors',
        type='flux',
        device='default',
    )
    n61 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n59[0],
    )
    n70 = ctx.call_node(
        'ConditioningZeroOut',
        conditioning=n61[0],
    )
    del n59
    ctx.clear_vram()

    # Stage 2: Load Flux1 UNet + LoRAs and sample, then release before VAE decode
    n58 = ctx.call_node(
        'UNETLoader',
        unet_name='flux1-dev-fp8.safetensors',
        weight_dtype='default',
    )
    n71 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='MysticXXX-v7.safetensors',
        strength_model=0.7,
        model=n58[0],
    )
    n66 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='flux_asian_mix_v195.safetensors',
        strength_model=0.7,
        model=n71[0],
    )
    n60 = ctx.call_node(
        'EmptySD3LatentImage',
        width=width,
        height=height,
        batch_size=1,
    )
    n62 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=n74[0],
        cfg=n75[0],
        sampler_name='euler',
        scheduler='simple',
        denoise=1,
        model=n66[0],
        positive=n61[0],
        negative=n70[0],
        latent_image=n60[0],
    )
    del n58, n71, n66, n60, n61, n70
    ctx.clear_vram()

    # Stage 3: VAE decode (with OOM tiled fallback) + save
    n57 = ctx.call_node(
        'VAELoader',
        vae_name='ae.safetensors',
    )
    n63 = ctx.vae_decode(n62[0], n57[0])
    del n62, n57
    n9 = ctx.call_node(
        'SaveImage',
        filename_prefix=ctx.prefix or 'novel_colab/test',
        images=n63[0],
    )
    return ctx.collect_outputs()
