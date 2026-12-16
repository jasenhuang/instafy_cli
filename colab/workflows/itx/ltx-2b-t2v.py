"""Script implementation of itx/ltx-2b-t2v.json (explicit in-process ComfyUI node calls)."""

NAME = 'itx/ltx-2b-t2v.json'


def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    ref_images = refs.get("images", [])
    ref_videos = refs.get("videos", [])
    width = params.get('width', 768)
    height = params.get('height', 512)
    seed = params.get('seed', 42)
    steps = params.get('steps', 20)
    cfg = params.get('cfg', 3)
    fps = params.get('fps', 24)
    seconds = params.get('seconds', 5)

    n17 = (fps,)
    n9 = ctx.call_node(
        'RandomNoise',
        noise_seed=seed,
    )
    n1 = ctx.call_node(
        'CheckpointLoaderSimple',
        ckpt_name='ltxv-2b-0.9.6-dev-04-25.safetensors',
    )
    n2 = ctx.call_node(
        'CLIPLoader',
        clip_name='t5xxl_fp8_e4m3fn.safetensors',
        type='ltxv',
        device='default',
    )
    n4 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n2[0],
    )
    n5 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n2[0],
    )
    n7 = ctx.call_node(
        'CFGGuider',
        cfg=cfg,
        model=n1[0],
        positive=n4[0],
        negative=n5[0],
    )
    n8 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='euler',
    )
    n19 = (steps,)
    n10 = ctx.call_node(
        'LTXVScheduler',
        steps=n19[0],
        max_shift=2.05,
        base_shift=0.95,
        stretch=True,
        terminal=0.1,
    )
    n16 = (seconds,)
    args = {
        'expression': 'floor (a * b + 1)',
        'values.a': n16[0],
        'values.b': n17[0],
    }
    n18 = ctx.call_node('ComfyMathExpression', **args)
    n6 = ctx.call_node(
        'EmptyLTXVLatentVideo',
        width=width,
        height=height,
        length=n18[1],
        batch_size=1,
    )
    n11 = ctx.call_node(
        'SamplerCustomAdvanced',
        noise=n9[0],
        guider=n7[0],
        sampler=n8[0],
        sigmas=n10[0],
        latent_image=n6[0],
    )
    n12 = ctx.call_node(
        'VAEDecode',
        samples=n11[0],
        vae=n1[2],
    )
    n13 = ctx.call_node(
        'CreateVideo',
        fps=n17[0],
        bit_depth=8,
        color_space='sRGB',
        codec='none',
        images=n12[0],
    )
    args = {
        'filename_prefix': 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'h264',
        'format.codec.encoding': 'auto',
        'codec': 'auto',
        'video': n13[0],
    }
    n14 = ctx.call_node('SaveVideo', **args)
    return ctx.collect_outputs()
