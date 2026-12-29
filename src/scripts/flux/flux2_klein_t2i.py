"""Script implementation of flux/flux2_klein_t2i.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'flux/flux2_klein_t2i.json'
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
    "diffusion_models/flux-2-klein-9b-fp8.safetensors",
    "loras/MysticXXX-v7.safetensors",
    "loras/hina_flux2Klein9b_asianMix_v1.4.safetensors",
    "text_encoders/qwen_3_8b_fp8mixed.safetensors",
    "vae/full_encoder_small_decoder.safetensors"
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
    width = params.get('width', 1280)
    height = params.get('height', 736)
    seed = params.get('seed', 42)
    steps = params.get('steps', 8)
    cfg = params.get('cfg', 2.5)

    n123 = ctx.call_node(
        'RandomNoise',
        noise_seed=seed,
    )
    # Stage 1: Encode text with Qwen3-8B CLIP, then release before loading UNet
    n125 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen_3_8b_fp8mixed.safetensors',
        type='flux2',
        device='default',
    )
    n127 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n125[0],
    )
    n120 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n125[0],
    )
    del n125
    ctx.clear_vram()

    # Stage 2: Load Flux2 Klein UNet + LoRAs and sample, then release before VAE decode
    n124 = ctx.call_node(
        'UNETLoader',
        unet_name='flux-2-klein-9b-fp8.safetensors',
        weight_dtype='default',
    )
    n129 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='hina_flux2Klein9b_asianMix_v1.4.safetensors',
        strength_model=0.75,
        model=n124[0],
    )
    n130 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='MysticXXX-v7.safetensors',
        strength_model=0.7,
        model=n129[0],
    )
    n116 = ctx.call_node(
        'CFGGuider',
        cfg=cfg,
        model=n130[0],
        positive=n127[0],
        negative=n120[0],
    )
    n114 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='euler',
    )
    n132 = (steps,)
    n135_width = (width,)
    n135_height = (height,)
    n115 = ctx.call_node(
        'Flux2Scheduler',
        steps=n132[0],
        width=n135_width[0],
        height=n135_height[0],
    )
    n119 = ctx.call_node(
        'EmptyFlux2LatentImage',
        width=n135_width[0],
        height=n135_height[0],
        batch_size=1,
    )
    n117 = ctx.call_node(
        'SamplerCustomAdvanced',
        noise=n123[0],
        guider=n116[0],
        sampler=n114[0],
        sigmas=n115[0],
        latent_image=n119[0],
    )
    del n124, n129, n130, n116, n114, n115, n119, n123, n127, n120
    ctx.clear_vram()

    # Stage 3: VAE decode (with OOM tiled fallback) + save
    n126 = ctx.call_node(
        'VAELoader',
        vae_name='full_encoder_small_decoder.safetensors',
    )
    n118 = ctx.vae_decode(n117[0], n126[0])
    del n117, n126
    n9 = ctx.call_node(
        'SaveImage',
        filename_prefix=ctx.prefix or 'novel_colab/test',
        images=n118[0],
    )
    return ctx.collect_outputs()
