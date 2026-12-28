"""Script implementation of qwen/NoctQ_Anime_V1_workflow.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'qwen/NoctQ_Anime_V1_workflow.json'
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
      "max": 10,
      "min": 0
    },
    "videos": {
      "max": 0,
      "min": 0
    }
  },
  "models": [
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "unet/NoctQA_V1_int8_convrot.safetensors",
    "vae/qwen_image_2.1_vae_bf16.safetensors"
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
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None
    img_1 = ctx.stage_input(ref_images[1], 'images', 1) if len(ref_images) > 1 else None
    img_2 = ctx.stage_input(ref_images[2], 'images', 2) if len(ref_images) > 2 else None
    img_3 = ctx.stage_input(ref_images[3], 'images', 3) if len(ref_images) > 3 else None
    img_4 = ctx.stage_input(ref_images[4], 'images', 4) if len(ref_images) > 4 else None
    img_5 = ctx.stage_input(ref_images[5], 'images', 5) if len(ref_images) > 5 else None
    img_6 = ctx.stage_input(ref_images[6], 'images', 6) if len(ref_images) > 6 else None
    img_7 = ctx.stage_input(ref_images[7], 'images', 7) if len(ref_images) > 7 else None
    img_8 = ctx.stage_input(ref_images[8], 'images', 8) if len(ref_images) > 8 else None
    img_9 = ctx.stage_input(ref_images[9], 'images', 9) if len(ref_images) > 9 else None

    n24 = (steps,)
    n23 = (cfg,)
    n1 = ctx.call_node(
        'UNETLoader',
        unet_name='NoctQA_V1_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n2 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_8b_int8_convrot.safetensors',
        type='qwen_image',
        device='default',
    )
    n13 = None
    if img_0 is not None:
        n13 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    n14 = None
    if img_1 is not None:
        n14 = ctx.call_node(
            'LoadImage',
            image=img_1,
        )

    n15 = None
    if img_2 is not None:
        n15 = ctx.call_node(
            'LoadImage',
            image=img_2,
        )

    n16 = None
    if img_3 is not None:
        n16 = ctx.call_node(
            'LoadImage',
            image=img_3,
        )

    n17 = None
    if img_4 is not None:
        n17 = ctx.call_node(
            'LoadImage',
            image=img_4,
        )

    n18 = None
    if img_5 is not None:
        n18 = ctx.call_node(
            'LoadImage',
            image=img_5,
        )

    n19 = None
    if img_6 is not None:
        n19 = ctx.call_node(
            'LoadImage',
            image=img_6,
        )

    n20 = None
    if img_7 is not None:
        n20 = ctx.call_node(
            'LoadImage',
            image=img_7,
        )

    n21 = None
    if img_8 is not None:
        n21 = ctx.call_node(
            'LoadImage',
            image=img_8,
        )

    n22 = None
    if img_9 is not None:
        n22 = ctx.call_node(
            'LoadImage',
            image=img_9,
        )

    args = {
        'prompt': prompt,
        'negative_prompt': negative_prompt,
        'resolution': 1024,
        'clip': n2[0],
    }
    if n13 is not None:
        args['images.image_1'] = n13[0]
    if n14 is not None:
        args['images.image_2'] = n14[0]
    if n15 is not None:
        args['images.image_3'] = n15[0]
    if n16 is not None:
        args['images.image_4'] = n16[0]
    if n17 is not None:
        args['images.image_5'] = n17[0]
    if n18 is not None:
        args['images.image_6'] = n18[0]
    if n19 is not None:
        args['images.image_7'] = n19[0]
    if n20 is not None:
        args['images.image_8'] = n20[0]
    if n21 is not None:
        args['images.image_9'] = n21[0]
    if n22 is not None:
        args['images.image_10'] = n22[0]
    n4 = ctx.call_node('TextEncodeQwenImage21', **args)
    n5 = ctx.call_node(
        'EmptyLatentImage',
        width=width,
        height=height,
        batch_size=1,
    )
    n6 = ctx.call_node(
        'KSampler',
        seed=seed,
        steps=n24[0],
        cfg=n23[0],
        sampler_name='euler',
        scheduler='simple',
        denoise=1,
        model=n1[0],
        positive=n4[0],
        negative=n4[1],
        latent_image=n5[0],
    )
    n3 = ctx.call_node(
        'VAELoader',
        vae_name='qwen_image_2.1_vae_bf16.safetensors',
    )
    n7 = ctx.call_node(
        'VAEDecode',
        samples=n6[0],
        vae=n3[0],
    )
    n8 = ctx.call_node(
        'SaveImage',
        filename_prefix='novel_colab/test',
        images=n7[0],
    )
    return ctx.collect_outputs()
