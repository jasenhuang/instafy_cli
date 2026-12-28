"""Script implementation of wan/wan_animate2_v2v.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'wan/wan_animate2_v2v.json'
SPEC = json.loads(r"""
{
  "negative_prompt": true,
  "params": {
    "cfg": {
      "max": 100,
      "min": 0,
      "type": "number"
    },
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
    },
    "steps": {
      "max": 10000,
      "min": 1,
      "type": "integer"
    }
  },
  "references": {
    "images": {
      "max": 1,
      "min": 1
    },
    "videos": {
      "max": 1,
      "min": 1
    }
  },
  "models": [
    "clip_vision/clip_vision_h.safetensors",
    "diffusion_models/wan_animate_2_distill_int8_convrot.safetensors",
    "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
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
    steps = params.get('steps', 10)
    cfg = params.get('cfg', 1)
    fps = params.get('fps', 24)
    seconds = params.get('seconds', 5)
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None
    vid_0 = ctx.stage_input(ref_videos[0], 'videos', 0) if len(ref_videos) > 0 else None

    n240 = None
    if vid_0 is not None:
        n240 = ctx.call_node(
            'LoadVideo',
            file=vid_0,
        )

    args = {
    }
    if n240 is not None:
        args['video'] = n240[0]
    n288 = ctx.call_node('GetVideoComponents', **args)
    n261_297 = (False,)
    n608 = ctx.call_node(
        'GetImageSize',
        image=n288[0],
    )
    n866 = ctx.call_node(
        'H3UpscaleSizeLD',
        width=n608[0],
        height=n608[1],
        mode='megapixels',
        megapixels=1,
        multiple=2,
        long_edge=1152,
        align=32,
    )
    args = {
    }
    if n240 is not None:
        args['video'] = n240[0]
    n261_241 = ctx.call_node('GetVideoComponents', **args)
    args = {
        'resize_type': 'scale dimensions',
        'resize_type.width': n866[0],
        'resize_type.height': n866[1],
        'resize_type.crop': 'center',
        'scale_method': 'area',
        'input': n261_241[0],
    }
    n261_243 = ctx.call_node('ResizeImageMaskNode', **args)
    n261_256 = ctx.call_node(
        'GetImageSize',
        image=n261_243[0],
    )
    n864 = (seconds,)
    n865 = (fps,)
    args = {
        'expression': 'max(5, round(a * b)) + (5 - (max(5, round(a * b)) % 17)) % 17',
        'values.a': n864[0],
        'values.b': n865[0],
    }
    n867 = ctx.call_node('ComfyMathExpression', **args)
    n605 = (prompt,)
    n261_9 = ctx.call_node(
        'CLIPLoader',
        clip_name='umt5_xxl_fp8_e4m3fn_scaled.safetensors',
        type='wan',
        device='default',
    )
    n261_3 = ctx.call_node(
        'CLIPTextEncode',
        text=n605[0],
        clip=n261_9[0],
    )
    n261_4 = ctx.call_node(
        'CLIPTextEncode',
        text=negative_prompt,
        clip=n261_9[0],
    )
    n261_7 = ctx.call_node(
        'VAELoader',
        vae_name='wan_2.1_vae.safetensors',
    )
    n189 = None
    if img_0 is not None:
        n189 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    args = {
        'resize_type': 'scale dimensions',
        'resize_type.width': n261_256[0],
        'resize_type.height': n261_256[1],
        'resize_type.crop': 'center',
        'scale_method': 'area',
    }
    if n189 is not None:
        args['input'] = n189[0]
    n261_244 = ctx.call_node('ResizeImageMaskNode', **args)
    n261_75 = ctx.call_node(
        'CLIPVisionLoader',
        clip_name='clip_vision_h.safetensors',
    )
    n261_76 = ctx.call_node(
        'CLIPVisionEncode',
        crop='none',
        clip_vision=n261_75[0],
        image=n261_244[0],
    )
    n604 = ('An origami bird moves gently in soft daylight, fixed camera, natural ambience.',)
    n261_222 = ctx.call_node(
        'CLIPTextEncode',
        text=n604[0],
        clip=n261_9[0],
    )
    n261_236 = ctx.call_node(
        'ImageFromBatch',
        batch_index=0,
        length=1,
        image=n261_243[0],
    )
    n261_220 = ctx.call_node(
        'CLIPVisionEncode',
        crop='none',
        clip_vision=n261_75[0],
        image=n261_236[0],
    )
    n261_247 = ctx.call_node(
        'WanAnimate2ToVideo',
        width=n261_256[0],
        height=n261_256[1],
        length=n867[1],
        batch_size=1,
        video_frame_offset=0,
        pose_strength=1,
        pose_start_percent=0,
        pose_end_percent=1,
        reference_image_strength=1,
        positive=n261_3[0],
        negative=n261_4[0],
        vae=n261_7[0],
        reference_image=n261_244[0],
        pose_video=n261_243[0],
        clip_vision_output=n261_76[0],
        positive_pose=n261_222[0],
        clip_vision_output_pose=n261_220[0],
    )
    n261_239 = ctx.call_node(
        'UNETLoader',
        unet_name='wan_animate_2_distill_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n261_257 = ctx.call_node(
        'ContextWindowsManual',
        context_length=21,
        context_overlap=8,
        context_schedule='standard_static',
        context_stride=1,
        closed_loop=False,
        fuse_method='pyramid',
        dim=2,
        freenoise=True,
        cond_retain_index_list='0',
        split_conds_to_windows=False,
        latent_retain_index_list='',
        causal_window_fix=True,
        model=n261_239[0],
    )
    n261_258 = (n261_239[0],)
    n261_224 = ctx.call_node(
        'WanAnimate2Cache',
        device='gpu',
        dtype='int8',
        model=n261_258[0],
    )
    n261_95 = ctx.call_node(
        'ModelSamplingSD3',
        shift=5,
        model=n261_224[0],
    )
    n261_27 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='lcm',
    )
    n261_18 = ctx.call_node(
        'BasicScheduler',
        scheduler='simple',
        steps=steps,
        denoise=1,
        model=n261_224[0],
    )
    n261_19 = ctx.call_node(
        'SamplerCustom',
        add_noise=True,
        noise_seed=seed,
        cfg=cfg,
        model=n261_95[0],
        positive=n261_247[0],
        negative=n261_247[1],
        sampler=n261_27[0],
        sigmas=n261_18[0],
        latent_image=n261_247[2],
    )
    n261_223 = ctx.call_node(
        'TrimVideoLatent',
        trim_amount=n261_247[3],
        samples=n261_19[0],
    )
    n261_6 = ctx.call_node(
        'VAEDecode',
        samples=n261_223[0],
        vae=n261_7[0],
    )
    n261_298 = ctx.call_node(
        'ImageFromBatch',
        batch_index=1,
        length=4096,
        image=n261_6[0],
    )
    n261_299 = (n261_298[0],) if n261_297[0] else (n261_6[0],)
    args = {
        'images.image0': n261_299[0],
    }
    n289 = ctx.call_node('BatchImagesNode', **args)
    n245 = ctx.call_node(
        'CreateVideo',
        fps=n288[2],
        bit_depth=8,
        color_space='sRGB',
        chroma_subsampling='none',
        codec='none',
        images=n289[0],
        audio=n288[1],
    )
    args = {
        'filename_prefix': 'novel_colab/test',
        'format': 'auto',
        'format.codec': 'auto',
        'codec': 'auto',
        'video': n245[0],
    }
    n610 = ctx.call_node('SaveVideo', **args)
    return ctx.collect_outputs()
