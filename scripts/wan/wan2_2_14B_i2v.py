"""Script implementation of wan/wan2_2_14B_i2v.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'wan/wan2_2_14B_i2v.json'
SPEC = json.loads(r"""
{
  "negative_prompt": true,
  "params": {
    "fps": {
      "min": 0.001,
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
    "diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    "diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
    "loras/wan2.2_lightning_i2v_a14b_4steps_lora_high_fp16.safetensors",
    "loras/wan2.2_lightning_i2v_a14b_4steps_lora_low_fp16.safetensors",
    "loras/wan2.2_t2v_doggy_style_high_14b.safetensors",
    "loras/wan2.2_t2v_doggy_style_low_14b.safetensors",
    "text_encoders/nsfw_wan_umt5-xxl_fp8_scaled.safetensors",
    "vae/wan_2.1_vae.safetensors"
  ],
  "plugins": [
    "ComfyUI-PlagueKind-Nodes"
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
    fps = params.get('fps', 24)
    seconds = params.get('seconds', 5)
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None

    n193 = (fps,)
    n172 = (True,)
    n169 = (20,)
    n185 = (4,)
    n188 = (n185[0],) if n172[0] else (n169[0],)
    n178 = (3.5,)
    n183 = (1,)
    n189 = (n183[0],) if n172[0] else (n178[0],)
    n177 = (10,)
    n184 = (2,)
    n187 = (n184[0],) if n172[0] else (n177[0],)

    # Stage 1: Encode text & start image, then release UMT5 CLIP before loading 14B UNets
    n97 = None
    if img_0 is not None:
        n97 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    args = {
    }
    if n97 is not None:
        args['image'] = n97[0]
    n196 = ctx.call_node('GetImageSize', **args)
    n197 = ctx.call_node(
        'H3UpscaleSizeLD',
        width=n196[0],
        height=n196[1],
        mode='megapixels',
        megapixels=1,
        multiple=2,
        long_edge=1440,
        align=32,
    )
    n192 = (seconds,)
    args = {
        'expression': 'floor (a * b + 1)',
        'values.a': n192[0],
        'values.b': n193[0],
    }
    n194 = ctx.call_node('ComfyMathExpression', **args)
    n174 = ctx.call_node(
        'CLIPLoader',
        clip_name='nsfw_wan_umt5-xxl_fp8_scaled.safetensors',
        type='wan',
        device='default',
    )
    n171 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n174[0],
    )
    n168 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n174[0],
    )
    n173 = ctx.call_node(
        'VAELoader',
        vae_name='wan_2.1_vae.safetensors',
    )
    args = {
        'width': n197[0],
        'height': n197[1],
        'length': n194[1],
        'batch_size': 1,
        'positive': n171[0],
        'negative': n168[0],
        'vae': n173[0],
    }
    if n97 is not None:
        args['start_image'] = n97[0]
    n165 = ctx.call_node('WanImageToVideo', **args)
    del n174, n171, n168, n97
    ctx.clear_vram()

    # Stage 2: High-noise 14B UNet only -> sample -> unload before loading low-noise 14B UNet
    n176 = ctx.call_node(
        'UNETLoader',
        unet_name='wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors',
        weight_dtype='default',
    )
    n199 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='wan2.2_t2v_doggy_style_high_14b.safetensors',
        strength_model=1,
        model=n176[0],
    )
    n180 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='wan2.2_lightning_i2v_a14b_4steps_lora_high_fp16.safetensors',
        strength_model=1.0000000000000002,
        model=n199[0],
    )
    n186 = (n180[0],) if n172[0] else (n199[0],)
    n167 = ctx.call_node(
        'ModelSamplingSD3',
        shift=5.000000000000001,
        model=n186[0],
    )
    n181 = ctx.call_node(
        'KSamplerAdvanced',
        add_noise='enable',
        noise_seed=seed,
        steps=n188[0],
        cfg=n189[0],
        sampler_name='euler',
        scheduler='simple',
        start_at_step=0,
        end_at_step=n187[0],
        return_with_leftover_noise='enable',
        model=n167[0],
        positive=n165[0],
        negative=n165[1],
        latent_image=n165[2],
    )
    del n176, n199, n180, n186, n167
    ctx.clear_vram()

    # Stage 3: Low-noise 14B UNet only -> sample -> unload before VAE decode
    n175 = ctx.call_node(
        'UNETLoader',
        unet_name='wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors',
        weight_dtype='default',
    )
    n200 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='wan2.2_t2v_doggy_style_low_14b.safetensors',
        strength_model=1,
        model=n175[0],
    )
    n179 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='wan2.2_lightning_i2v_a14b_4steps_lora_low_fp16.safetensors',
        strength_model=1.0000000000000002,
        model=n200[0],
    )
    n191 = (n179[0],) if n172[0] else (n200[0],)
    n190 = ctx.call_node(
        'ModelSamplingSD3',
        shift=5.000000000000001,
        model=n191[0],
    )
    n182 = ctx.call_node(
        'KSamplerAdvanced',
        add_noise='disable',
        noise_seed=42,
        steps=n188[0],
        cfg=n189[0],
        sampler_name='euler',
        scheduler='simple',
        start_at_step=n187[0],
        end_at_step=n188[0],
        return_with_leftover_noise='disable',
        model=n190[0],
        positive=n165[0],
        negative=n165[1],
        latent_image=n181[0],
    )
    del n175, n200, n179, n191, n190, n181, n165
    ctx.clear_vram()

    # Stage 4: VAE decode (with OOM tiled fallback) + video mux
    n170 = ctx.vae_decode(n182[0], n173[0])
    del n182, n173
    n166 = ctx.call_node(
        'CreateVideo',
        fps=n193[0],
        bit_depth=8,
        color_space='sRGB',
        chroma_subsampling='none',
        codec='none',
        images=n170[0],
    )
    del n170
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'auto',
        'codec': 'auto',
        'video': n166[0],
    }
    n108 = ctx.call_node('SaveVideo', **args)
    return ctx.collect_outputs()
