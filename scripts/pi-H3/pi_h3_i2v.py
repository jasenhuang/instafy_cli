"""Script implementation of pi-H3/pi_h3_i2v.json (explicit in-process ComfyUI node calls)."""
import json

NAME = 'pi-H3/pi_h3_i2v.json'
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
      "max": 0,
      "min": 0
    }
  },
  "models": [
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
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

    n10 = ctx.call_node(
        'RandomNoise',
        noise_seed=seed,
    )
    # Stage 1: Encode text & first frame, then release 32B CLIP + video VAE (DWD Decode does not need video VAE)
    n7 = None
    if img_0 is not None:
        n7 = ctx.call_node(
            'LoadImage',
            image=img_0,
        )

    n2 = ctx.call_node(
        'CLIPLoader',
        clip_name='qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
        type='minimax',
        device='default',
    )
    n3 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_video_vae_fp16.safetensors',
    )
    args = {
        'clip': n2[0],
        'vae': n3[0],
        'prompt': prompt,
        'width': width,
        'height': height,
        'length': frames,
    }
    if n7 is not None:
        args['first_frame'] = n7[0]
    n8 = ctx.call_node('MiniMaxH3ImageToVideo', **args)
    del n2, n3, n7
    ctx.clear_vram()

    # Stage 2: Load UNet + pi-Flow 2-step adapter and sample, then release before DWD Decode
    n1 = ctx.call_node(
        'UNETLoader',
        unet_name='minimax_h3_fl2va_pruned_int8_convrot.safetensors',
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
    n9 = ctx.call_node(
        'BasicGuider',
        model=n6[0],
        conditioning=n8[0],
    )
    n11 = ctx.call_node(
        'KSamplerSelect',
        sampler_name='euler',
    )
    n12 = ctx.call_node(
        'pi-Flow Scheduler',
        model=n6[0],
        steps=2,
        min_raw_t=0,
        max_raw_t=0.93,
        final_step_size_scale=0.6,
    )
    n13 = ctx.call_node(
        'SamplerCustomAdvanced',
        noise=n10[0],
        guider=n9[0],
        sampler=n11[0],
        sigmas=n12[0],
        latent_image=n8[1],
    )
    del n1, n5, n6, n8, n9, n10, n11, n12
    ctx.clear_vram()

    # Stage 3: DWD Decode + audio decode + mux
    n15 = ctx.call_node(
        'DWD Decode',
        samples=n13[0],
    )
    n14 = ctx.call_node(
        'LTXVSeparateAVLatent',
        av_latent=n13[0],
    )
    del n13
    n4 = ctx.call_node(
        'VAELoader',
        vae_name='minimax_h3_audio_vae_fp32.safetensors',
    )
    n16 = ctx.call_node(
        'VAEDecodeAudio',
        samples=n14[1],
        vae=n4[0],
    )
    del n4, n14
    n17 = ctx.call_node(
        'VHS_VideoCombine',
        images=n15[0],
        audio=n16[0],
        frame_rate=24,
        loop_count=0,
        filename_prefix=ctx.prefix or 'novel_colab/test',
        format='video/h264-mp4',
        pingpong=False,
        save_output=True,
    )
    return ctx.collect_outputs()
