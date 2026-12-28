"""Script implementation of pi-H3/pi_h3_r2v.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'pi-H3/pi_h3_r2v.json'
SPEC = json.loads(r"""
{
  "negative_prompt": false,
  "params": {
    "frames": {
      "max": 362,
      "min": 124,
      "multiple_of": 17,
      "remainder": 5,
      "type": "integer"
    },
    "height": {
      "max": 8192,
      "min": 32,
      "multiple_of": 32,
      "type": "integer"
    },
    "seed": {
      "max": 18446744073709551615,
      "min": 0,
      "type": "integer"
    },
    "width": {
      "max": 8192,
      "min": 32,
      "multiple_of": 32,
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
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
    "ComfyUI-MAINodes",
    "ComfyUI-VideoHelperSuite",
    "ComfyUI-piFlow"
  ]
}
""")


def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    ref_images = refs.get("images", [])
    ref_videos = refs.get("videos", [])
    width = params.get('width', 864)
    height = params.get('height', 480)
    frames = params.get('frames', 124)
    seed = params.get('seed', 42)
    img_0 = ctx.stage_input(ref_images[0], 'images', 0) if len(ref_images) > 0 else None
    vid_0 = ctx.stage_input(ref_videos[0], 'videos', 0) if len(ref_videos) > 0 else None

    n13 = ctx.call_node(
        'RandomNoise',
        noise_seed=seed,
    )
    # Stage 1: Encode text & reference video/image, then release 32B CLIP + video VAE + raw video frames
    n2 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors',
        type='minimax',
        device='default',
    )
    n3 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_video_vae_fp16.safetensors',
    )
    n4 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_audio_vae_fp32.safetensors',
    )
    n7 = None
    if img_0 is not None:
        n7 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    n8 = None
    if vid_0 is not None:
        n8 = ctx.call_node(
            'LoadVideo',
            file=vid_0,
        )

    args = {
    }
    if n8 is not None:
        args['video'] = n8[0]
    n9 = ctx.call_node('GetVideoComponents', **args)
    n10 = ctx.call_node(
        'H3VideoFit',
        images=n9[0],
        mode='trim tail (default)',
        max_frames=frames,
        fps=24,
    )
    args = {
        'clip': n2[0],
        'vae': n3[0],
        'prompt': prompt,
        'width': width,
        'height': height,
        'length': frames,
        'audio_vae': n4[0],
        'ref_image_size': 'match',
        'ref_videos.ref_video_0': n10[0],
    }
    if n7 is not None:
        args['ref_images.ref_image_0'] = n7[0]
    n11 = ctx.call_node('MiniMaxH3ReferenceToVideo', **args)
    del n2, n3, n7, n8, n9, n10
    ctx.clear_vram()

    # Stage 2: Load UNet + pi-Flow 2-step adapter and sample, then release before DWD Decode
    n1 = ctx.call_node(
        'UNETLoader',
        unet_name='minimax_h3_ref2va_pruned_int8_convrot.safetensors',
        weight_dtype='default',
    )
    n5 = ctx.call_node(
        'Load LakonLab Adapter',
        model=n1[0],
        adapter_name='pi_h3_2step_dwd_adapter_int8_convrot.safetensors',
        adapter_strength=1,
    )
    n6 = ctx.call_node(
        'MiniMaxH3SigmaShift',
        model=n5[0],
        shift_video=12,
        shift_audio=3,
    )
    n12 = ctx.call_node(
        'BasicGuider',
        model=n6[0],
        conditioning=n11[0],
    )
    n14 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='euler',
    )
    n15 = ctx.call_node(
        'pi-Flow Scheduler',
        model=n6[0],
        steps=2,
        min_raw_t=0,
        max_raw_t=0.93,
        final_step_size_scale=0.6,
    )
    n16 = ctx.call_node(
        'SamplerCustomAdvanced',
        noise=n13[0],
        guider=n12[0],
        sampler=n14[0],
        sigmas=n15[0],
        latent_image=n11[1],
    )
    del n1, n5, n6, n11, n12, n13, n14, n15
    ctx.clear_vram()

    # Stage 3: DWD Decode + audio decode + mux
    n18 = ctx.call_node(
        'DWD Decode',
        samples=n16[0],
    )
    n17 = ctx.call_node(
        'LTXVSeparateAVLatent',
        av_latent=n16[0],
    )
    del n16
    n19 = ctx.call_node(
        'VAEDecodeAudio',
        samples=n17[1],
        vae=n4[0],
    )
    del n4, n17
    n20 = ctx.call_node(
        'VHS_VideoCombine',
        images=n18[0],
        audio=n19[0],
        frame_rate=24,
        loop_count=0,
        filename_prefix=ctx.prefix or 'novel_colab/test',
        format='video/h264-mp4',
        pingpong=False,
        save_output=True,
    )
    return ctx.collect_outputs()
