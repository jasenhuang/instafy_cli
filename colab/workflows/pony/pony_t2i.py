"""Script implementation of pony/pony_t2i.json (Pony SDXL two-pass generation)."""

NAME = "pony/pony_t2i.json"


def run(ctx, params, refs):
    ctx.prepare_comfy()
    width = params.get("width", 512)
    height = params.get("height", 768)
    seed = params.get("seed", 42)
    steps = params.get("steps", 28)
    cfg = params.get("cfg", 7)
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")

    model, clip, _embedded_vae = ctx.call_node(
        "CheckpointLoaderSimple",
        ckpt_name="YouR_Asian_GF_V4.safetensors",
    )
    vae = ctx.call_node("VAELoader", vae_name="sdxl_vae.safetensors")[0]
    clip = ctx.call_node("CLIPSetLastLayer", clip=clip, stop_at_clip_layer=-2)[0]
    positive = ctx.call_node("CLIPTextEncode", clip=clip, text=prompt)[0]
    negative = ctx.call_node("CLIPTextEncode", clip=clip, text=negative_prompt)[0]
    latent = ctx.call_node("EmptyLatentImage", width=width, height=height, batch_size=1)[0]

    latent = ctx.call_node(
        "KSampler",
        model=model,
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name="euler",
        scheduler="normal",
        positive=positive,
        negative=negative,
        latent_image=latent,
        denoise=1.0,
    )[0]
    latent = ctx.call_node(
        "LatentUpscaleBy",
        samples=latent,
        upscale_method="nearest-exact",
        scale_by=1.5,
    )[0]
    latent = ctx.call_node(
        "KSampler",
        model=model,
        seed=seed,
        steps=15,
        cfg=cfg,
        sampler_name="euler",
        scheduler="normal",
        positive=positive,
        negative=negative,
        latent_image=latent,
        denoise=0.5,
    )[0]
    images = ctx.call_node("VAEDecode", samples=latent, vae=vae)[0]
    return ctx.save_image(images)
