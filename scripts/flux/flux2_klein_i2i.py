"""Script implementation of flux/flux2_klein_i2i.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'flux/flux2_klein_i2i.json'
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
      "max": 2,
      "min": 2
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
    width = params.get('width', 1024)
    height = params.get('height', 1024)
    seed = params.get('seed', 42)
    steps = params.get('steps', 8)
    cfg = params.get('cfg', 1)
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None
    img_1 = ctx.stage_input(ref_images[1], 'images', 1) if len(ref_images) > 1 else None

    n156 = ctx.call_node(
        'RandomNoise',
        noise_seed=seed,
    )
    # Stage 1: Encode text & reference images, then release Qwen3-8B CLIP + raw images before loading UNet
    n158 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen_3_8b_fp8mixed.safetensors',
        type='flux2',
        device='default',
    )
    n167 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n158[0],
    )
    n76 = None
    if img_0 is not None:
        n76 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    args = {
        'upscale_method': 'lanczos',
        'megapixels': 1,
        'resolution_steps': 1,
    }
    if n76 is not None:
        args['image'] = n76[0]
    n189 = ctx.call_node('ImageScaleToTotalPixels', **args)
    n165 = ctx.call_node(
        'VAELoader',
        vae_name='full_encoder_small_decoder.safetensors',
    )
    n182 = ctx.call_node(
        'VAEEncode',
        pixels=n189[0],
        vae=n165[0],
    )
    n187 = ctx.call_node(
        'ReferenceLatent',
        conditioning=n167[0],
        latent=n182[0],
    )
    n121 = None
    if img_1 is not None:
        n121 = ctx.call_node(
            'LoadImage',
            image=img_1,
        )

    args = {
        'upscale_method': 'lanczos',
        'megapixels': 1,
        'resolution_steps': 1,
    }
    if n121 is not None:
        args['image'] = n121[0]
    n190 = ctx.call_node('ImageScaleToTotalPixels', **args)
    n185 = ctx.call_node(
        'VAEEncode',
        pixels=n190[0],
        vae=n165[0],
    )
    n184 = ctx.call_node(
        'ReferenceLatent',
        conditioning=n187[0],
        latent=n185[0],
    )
    n199 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n158[0],
    )
    n188 = ctx.call_node(
        'ReferenceLatent',
        conditioning=n199[0],
        latent=n182[0],
    )
    n183 = ctx.call_node(
        'ReferenceLatent',
        conditioning=n188[0],
        latent=n185[0],
    )
    del n158, n167, n199, n76, n189, n121, n190, n182, n185, n187, n188
    ctx.clear_vram()

    # Stage 2: Load Flux2 Klein UNet + LoRAs and sample, then release before VAE decode
    n157 = ctx.call_node(
        'UNETLoader',
        unet_name='flux-2-klein-9b-fp8.safetensors',
        weight_dtype='default',
    )
    n151 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='hina_flux2Klein9b_asianMix_v1.4.safetensors',
        strength_model=0.75,
        model=n157[0],
    )
    n152 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='MysticXXX-v7.safetensors',
        strength_model=0.75,
        model=n151[0],
    )
    n160 = ctx.call_node(
        'CFGGuider',
        cfg=cfg,
        model=n152[0],
        positive=n184[0],
        negative=n183[0],
    )
    n153 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='euler',
    )
    n195 = (steps,)
    n161 = ctx.call_node(
        'Flux2Scheduler',
        steps=n195[0],
        width=width,
        height=height,
    )
    n159 = ctx.call_node(
        'EmptyFlux2LatentImage',
        width=width,
        height=height,
        batch_size=1,
    )
    n154 = ctx.call_node(
        'SamplerCustomAdvanced',
        noise=n156[0],
        guider=n160[0],
        sampler=n153[0],
        sigmas=n161[0],
        latent_image=n159[0],
    )
    del n157, n151, n152, n160, n153, n161, n159, n156, n184, n183
    ctx.clear_vram()

    # Stage 3: VAE decode (with OOM tiled fallback) + save
    n155 = ctx.vae_decode(n154[0], n165[0])
    del n154, n165
    n9 = ctx.call_node(
        'SaveImage',
        filename_prefix=ctx.prefix or 'novel_colab/test',
        images=n155[0],
    )
    return ctx.collect_outputs()
