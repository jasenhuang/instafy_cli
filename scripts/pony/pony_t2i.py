"""Script implementation of pony/pony_t2i.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'pony/pony_t2i.json'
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
    "refine_denoise": {
      "max": 1,
      "min": 0,
      "type": "number"
    },
    "refine_scale": {
      "max": 4,
      "min": 1,
      "type": "number"
    },
    "refine_steps": {
      "max": 10000,
      "min": 1,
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
    "checkpoints/YouR_Asian_GF_V4.safetensors",
    "vae/sdxl_vae.safetensors"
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
    seed = params.get('seed', 42)
    steps = params.get('steps', 20)
    cfg = params.get('cfg', 7)
    refine_steps = int(params.get('refine_steps', 15))
    refine_denoise = float(params.get('refine_denoise', 0.5))
    refine_scale = float(params.get('refine_scale', 1.5))

    n10 = (cfg,)
    n1 = ctx.call_node(
        'CheckpointLoaderSimple',
        ckpt_name='YouR_Asian_GF_V4.safetensors',
    )
    n2 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n1[1],
    )
    n3 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n1[1],
    )
    n11 = (steps,)
    n16 = ctx.call_node(
        'ResolutionSelector',
        aspect_ratio='9:16 (Portrait Widescreen)',
        megapixels=0.7,
        multiple=8,
    )
    width = params.get('width', n16[0])
    height = params.get('height', n16[1])
    n4 = ctx.call_node(
        'EmptyLatentImage',
        width=width,
        height=height,
        batch_size=1,
    )
    n5 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=n11[0],
        cfg=n10[0],
        sampler_name='euler',
        scheduler='normal',
        denoise=1,
        model=n1[0],
        positive=n2[0],
        negative=n3[0],
        latent_image=n4[0],
    )
    n12 = ctx.call_node(
        'LatentUpscaleBy',
        upscale_method='nearest-exact',
        scale_by=refine_scale,
        samples=n5[0],
    )
    n13 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=refine_steps,
        cfg=n10[0],
        sampler_name='euler',
        scheduler='normal',
        denoise=refine_denoise,
        model=n1[0],
        positive=n2[0],
        negative=n3[0],
        latent_image=n12[0],
    )
    del n1, n2, n3, n4, n5, n12
    ctx.clear_vram()

    n15 = ctx.call_node(
        'VAELoader',
        vae_name='sdxl_vae.safetensors',
    )
    n6 = ctx.vae_decode(n13[0], n15[0])
    del n13, n15
    n7 = ctx.call_node(
        'SaveImage',
        filename_prefix=ctx.prefix or 'novel_colab/test',
        images=n6[0],
    )
    return ctx.collect_outputs()
