"""Script implementation of qwen/qwen_image_2_1_t2i.json (explicit in-process ComfyUI node calls)."""

NAME = 'qwen/qwen_image_2_1_t2i.json'


def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    ref_images = refs.get("images", [])
    ref_videos = refs.get("videos", [])
    seed = params.get('seed', 42)
    steps = params.get('steps', 8)
    cfg = params.get('cfg', 1)

    n479 = (steps,)
    n481 = (cfg,)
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
    n483 = ctx.call_node(
        'ResolutionSelector',
        aspect_ratio='9:16 (Portrait Widescreen)',
        megapixels=1,
        multiple=8,
    )
    n474 = ctx.call_node(
        'EmptyLatentImage',
        width=n483[0],
        height=n483[1],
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
    n473 = ctx.call_node(
        'VAELoader',
        vae_name='qwen_image_2.1_vae_bf16.safetensors',
    )
    n475 = ctx.call_node(
        'VAEDecode',
        samples=n476[0],
        vae=n473[0],
    )
    args = {
        'filename_prefix': 'novel_colab/test',
        'format': 'png',
        'format.bit_depth': '8-bit',
        'format.input_color_space': 'sRGB',
        'format.channels': 'auto',
        'images': n475[0],
    }
    n461 = ctx.call_node('SaveImageAdvanced', **args)
    return ctx.collect_outputs()
