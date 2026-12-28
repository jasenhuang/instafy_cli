"""Script implementation of wan/wan2_2_14B_t2v.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'wan/wan2_2_14B_t2v.json'
SPEC = json.loads(r"""
{
  "negative_prompt": true,
  "params": {
    "cfg": {
      "max": 30,
      "min": 0,
      "type": "number"
    },
    "fps": {
      "min": 0.001,
      "type": "number"
    },
    "height": {
      "max": 8192,
      "min": 32,
      "multiple_of": 8,
      "type": "integer"
    },
    "seconds": {
      "min": 0.001,
      "type": "number"
    },
    "seed": {
      "max": 18446744073709551615,
      "min": 0,
      "type": "integer"
    },
    "split_step": {
      "max": 1000,
      "min": 1,
      "type": "integer"
    },
    "steps": {
      "max": 1000,
      "min": 2,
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
    "diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
    "diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
    "loras/wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors",
    "loras/wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors",
    "text_encoders/nsfw_wan_umt5-xxl_fp8_scaled.safetensors",
    "vae/wan_2.1_vae.safetensors"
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
    width = params.get('width', 640)
    height = params.get('height', 640)
    seed = params.get('seed', 42)
    fps = params.get('fps', 24)
    seconds = params.get('seconds', 5)
    steps = int(params.get('steps', 4))
    split_step = min(steps - 1, max(1, int(params.get('split_step', max(1, steps // 2)))))
    cfg = float(params.get('cfg', 1))

    n187 = (fps,)
    n189 = (True,)
    n184 = (steps,)
    n186 = (cfg,)
    n185 = (split_step,)

    # Stage 1: Encode text with UMT5 CLIP, then release before loading 14B UNets
    n161 = ctx.call_node(
        'CLIPLoader',
        clip_name='nsfw_wan_umt5-xxl_fp8_scaled.safetensors',
        type='wan',
        device='default',
    )
    n169 = ctx.call_node(
        'CLIPTextEncode',
        text=prompt,
        clip=n161[0],
    )
    n173 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n161[0],
    )
    del n161
    ctx.clear_vram()

    # Stage 2: High-noise 14B UNet only -> sample -> unload before loading low-noise 14B UNet
    n164 = ctx.call_node(
        'UNETLoader',
        unet_name='wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors',
        weight_dtype='default',
    )
    n165 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors',
        strength_model=1.0000000000000002,
        model=n164[0],
    )
    n182 = (n165[0],) if n189[0] else (n164[0],)
    n168 = ctx.call_node(
        'ModelSamplingSD3',
        shift=5.000000000000001,
        model=n182[0],
    )
    n188 = (seconds,)
    args = {
        'expression': 'floor(a * b) + 1',
        'values.a': n188[0],
        'values.b': n187[0],
    }
    n190 = ctx.call_node('ComfyMathExpression', **args)
    n174 = ctx.call_node(
        'EmptyHunyuanLatentVideo',
        width=width,
        height=height,
        length=n190[1],
        batch_size=1,
    )
    n170 = ctx.call_node(
        'KSamplerAdvanced',
        add_noise='enable',
        noise_seed=seed,
        steps=n184[0],
        cfg=n186[0],
        sampler_name='euler',
        scheduler='simple',
        start_at_step=0,
        end_at_step=n185[0],
        return_with_leftover_noise='enable',
        model=n168[0],
        positive=n169[0],
        negative=n173[0],
        latent_image=n174[0],
    )
    del n164, n165, n182, n168, n174
    ctx.clear_vram()

    # Stage 3: Low-noise 14B UNet only -> sample -> unload before VAE decode
    n163 = ctx.call_node(
        'UNETLoader',
        unet_name='wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors',
        weight_dtype='default',
    )
    n166 = ctx.call_node(
        'LoraLoaderModelOnly',
        lora_name='wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors',
        strength_model=1.0000000000000002,
        model=n163[0],
    )
    n183 = (n166[0],) if n189[0] else (n163[0],)
    n167 = ctx.call_node(
        'ModelSamplingSD3',
        shift=5.000000000000001,
        model=n183[0],
    )
    n175 = ctx.call_node(
        'KSamplerAdvanced',
        add_noise='disable',
        noise_seed=42,
        steps=n184[0],
        cfg=n186[0],
        sampler_name='euler',
        scheduler='simple',
        start_at_step=n185[0],
        end_at_step=n184[0],
        return_with_leftover_noise='disable',
        model=n167[0],
        positive=n169[0],
        negative=n173[0],
        latent_image=n170[0],
    )
    del n163, n166, n183, n167, n170, n169, n173
    ctx.clear_vram()

    # Stage 4: VAE decode (with OOM tiled fallback) + video mux
    n162 = ctx.call_node(
        'VAELoader',
        vae_name='wan_2.1_vae.safetensors',
    )
    n172 = ctx.vae_decode(n175[0], n162[0])
    del n175, n162
    n171 = ctx.call_node(
        'CreateVideo',
        fps=n187[0],
        bit_depth='auto',
        color_space='sRGB',
        codec='none',
        images=n172[0],
    )
    del n172
    args = {
        'filename_prefix': ctx.prefix or 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'auto',
        'codec': 'auto',
        'video': n171[0],
    }
    n80 = ctx.call_node('SaveVideo', **args)
    return ctx.collect_outputs()
