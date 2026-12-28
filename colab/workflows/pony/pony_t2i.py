"""Script implementation of pony/pony_t2i.json (explicit in-process ComfyUI node calls)."""

NAME = 'pony/pony_t2i.json'


def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    ref_images = refs.get("images", [])
    ref_videos = refs.get("videos", [])
    seed = params.get('seed', 42)
    steps = params.get('steps', 20)
    cfg = params.get('cfg', 7)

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
        scale_by=1.5,
        samples=n5[0],
    )
    n13 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=15,
        cfg=n10[0],
        sampler_name='euler',
        scheduler='normal',
        denoise=0.5,
        model=n1[0],
        positive=n2[0],
        negative=n3[0],
        latent_image=n12[0],
    )
    n15 = ctx.call_node(
        'VAELoader',
        vae_name='sdxl_vae.safetensors',
    )
    n6 = ctx.call_node(
        'VAEDecode',
        samples=n13[0],
        vae=n15[0],
    )
    n7 = ctx.call_node(
        'SaveImage',
        filename_prefix='novel_colab/test',
        images=n6[0],
    )
    return ctx.collect_outputs()
