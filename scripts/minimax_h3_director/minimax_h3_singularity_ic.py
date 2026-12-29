"""Script implementation of minimax_h3_director/minimax_h3_singularity_ic.json (imported from ComfyUI workflow)."""
import json

NAME = "minimax_h3_director/minimax_h3_singularity_ic.json"
SPEC = json.loads(r"""
{
  "negative_prompt": false,
  "params": {
    "width": {
      "type": "integer",
      "min": 32,
      "max": 8192,
      "multiple_of": 8
    },
    "height": {
      "type": "integer",
      "min": 32,
      "max": 8192,
      "multiple_of": 8
    },
    "seed": {
      "type": "integer",
      "min": 0,
      "max": 9007199254740991
    },
    "steps": {
      "type": "integer",
      "min": 1,
      "max": 10000
    },
    "cfg": {
      "type": "number",
      "min": 0,
      "max": 100
    },
    "fps": {
      "type": "number",
      "min": 1,
      "max": 120
    }
  },
  "references": {
    "images": {
      "min": 0,
      "max": 0
    },
    "videos": {
      "min": 0,
      "max": 0
    }
  },
  "models": [
    "diffusion_models/Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
    "frame_interpolation/rife_v4.26.safetensors",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    "loras/Motion_Repair_V2.safetensors",
    "loras/MysticXXX_MMH3-V5-ref2va.safetensors",
    "loras/h3_character_swap_v1.5.safetensors",
    "loras/minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors",
    "loras/minimax_h3_lms_v1.0_r64.safetensors",
    "loras/minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors",
    "loras/pika_h3_flex_ref2va_comfy_bf16.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors"
  ],
  "plugins": [
    "ComfyUI-OpenH3Regenerate2KIC",
    "ComfyUI-piFlow",
    "ComfyUI_MiniMaxH3_Director",
    "comfyui-kjnodes"
  ]
}
""")


def run(ctx, params, refs):
    ctx.prepare_comfy()
    prompt = params["prompt"]
    negative_prompt = params.get("negative_prompt", "")
    ref_images = refs.get("images", [])
    ref_videos = refs.get("videos", [])
    width = params.get("width", 640)
    height = params.get("height", 1152)
    seed = params.get("seed", 42)
    steps = params.get("steps", 6)
    cfg = params.get("cfg", 1)
    fps = params.get("fps", 24.27)

    n1 = ctx.call_node(
        "UNETLoader",
        unet_name="Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
        weight_dtype="default",
    )
    n2 = ctx.call_node(
        "CLIPLoader",
        clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        type="minimax",
        device="default",
    )
    n3 = ctx.call_node(
        "VAELoader",
        vae_name="minimax_h3_video_vae_fp16.safetensors",
    )
    n4 = ctx.call_node(
        "VAELoader",
        vae_name="minimax_h3_audio_vae_fp32.safetensors",
    )
    n15 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="MysticXXX_MMH3-V5-ref2va.safetensors",
        strength_model=0.6,
        model=n1[0],
    )
    n732 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="h3_character_swap_v1.5.safetensors",
        strength_model=0.78,
        model=n15[0],
    )
    n733 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="Motion_Repair_V2.safetensors",
        strength_model=0.45,
        model=n732[0],
    )
    n12 = ctx.call_node(
        "Load LakonLab Adapter",
        adapter_name="pika_h3_flex_ref2va_comfy_bf16.safetensors",
        adapter_strength=1,
        model=n733[0],
    )
    n13 = ctx.call_node(
        "PathchSageAttentionKJ",
        sage_attention="auto",
        allow_compile=True,
        model=n12[0],
    )
    n14 = ctx.call_node(
        "MiniMaxH3MemoryEfficientSageAttentionPatch",
        model=n13[0],
    )
    n726 = (steps,)
    n5 = ctx.call_node(
        "MiniMaxH3Director",
        task_type="rv2v — 参考素材改视频(Reference Video Edit)",
        global_prompt=prompt,
        bd_grp_sample="采样设置",
        cfg=cfg,
        seed=seed,
        frame_rate=fps,
        width=width,
        height=height,
        ref_max_size=1152,
        total_frames=1040,
        timeline_data="{\"version\":4,\"editMode\":\"global\",\"timelineMode\":\"video\",\"totalFrames\":1040,\"frameRate\":24.27,\"width\":640,\"height\":1152,\"refMaxSize\":1152,\"output\":{\"mode\":\"fixed\",\"aspectRatio\":\"自定义\",\"megapixels\":0.4,\"multiple\":32,\"longEdge\":1152,\"width\":640,\"height\":1152,\"maxExportFrames\":0,\"exportMode\":\"all\",\"audioMode\":\"source\",\"exportSourceImages\":false,\"exportPreFaceRefine\":false,\"refImageSize\":\"max\",\"continuityEnabled\":true,\"continuityOverlapFrames\":5,\"continuityMode\":\"guide\",\"continuityRedraw\":0.1,\"continuityKeepTail\":false},\"videoClips\":[{\"id\":\"mxybatlwretvb\",\"fileName\":\"video2.mp4\",\"videoFile\":\"video2.mp4\",\"subfolder\":\"\",\"type\":\"input\",\"width\":480,\"height\":864,\"duration\":42.845961,\"nativeFps\":24.273,\"nativeFrameCount\":1040,\"sourceFrameCount\":1040,\"storageWidth\":640,\"storageHeight\":1152,\"frames\":[]}],\"video\":{\"fileName\":\"video2.mp4\",\"videoFile\":\"video2.mp4\",\"subfolder\":\"\",\"type\":\"input\",\"frames\":[],\"frameMap\":[],\"storageWidth\":640,\"storageHeight\":1152,\"sourceFrameCount\":1040,\"deletedSourceRanges\":[],\"id\":\"mxybatlwretvb\",\"width\":480,\"height\":864,\"duration\":42.845961,\"nativeFps\":24.273,\"nativeFrameCount\":1040},\"global\":{\"taskType\":\"rv2v — 参考素材改视频(Reference Video Edit)\",\"prompt\":\"Replace the person in <Video 1> with the subject from <Picture 1> (face, hair, jewelry, full-body proportions and outfit,no underwear). Keep motion, pose, and camera framing from <Video 1>. Clean daylight beach background, neutral cool white balance, accurate natural color, fair natural skin tone, crisp facial details. No yellow tint, no green cast, no oversaturation, no text or logos.\",\"refs\":[{\"index\":0,\"imageFile\":\"image_01 (1).jpg\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"}],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"continuousReference\":false,\"genImage\":{\"imageFile\":\"\"},\"refAudios\":[],\"refVideos\":[],\"commonEnabled\":false,\"commonCollapsed\":false},\"segments\":[{\"id\":\"mxybb4sqrgt6x\",\"start\":0,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[{\"index\":0,\"imageFile\":\"01_正脸上半身特写.png\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},{\"index\":1,\"imageFile\":\"02_正面全身.png\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"}],\"refImageSize\":\"max\",\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\"},{\"id\":\"mxybb4sq94u4d\",\"start\":260,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[],\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\",\"refImageSize\":\"max\"},{\"id\":\"mxybb4sq6uuld\",\"start\":520,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[],\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\",\"refImageSize\":\"max\"},{\"id\":\"mxybb4sql8cax\",\"start\":780,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[],\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\",\"refImageSize\":\"max\"}],\"gen\":{\"defaultFrameCount\":124},\"runSelectEnabled\":false,\"runSelection\":[],\"liveTaePreview\":false,\"batchDetailMode\":\"solo\",\"videoWorkspaces\":{\"rv2v\":{\"selectedIndex\":0,\"currentFrame\":0,\"editMode\":\"global\",\"runSelectEnabled\":false,\"runSelection\":[],\"totalFrames\":1040,\"frameRate\":24.27,\"storageWidth\":640,\"storageHeight\":1152,\"segments\":[{\"id\":\"mxybb4sqrgt6x\",\"start\":0,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[{\"index\":0,\"imageFile\":\"01_正脸上半身特写.png\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},{\"index\":1,\"imageFile\":\"02_正面全身.png\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"}],\"refImageSize\":\"max\",\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\"},{\"id\":\"mxybb4sq94u4d\",\"start\":260,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[],\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\",\"refImageSize\":\"max\"},{\"id\":\"mxybb4sq6uuld\",\"start\":520,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[],\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\",\"refImageSize\":\"max\"},{\"id\":\"mxybb4sql8cax\",\"start\":780,\"length\":260,\"prompt\":\"\",\"taskType\":\"\",\"refs\":[],\"frameCount\":260,\"refAudios\":[],\"refVideos\":[],\"referenceVideo\":{\"videoFile\":\"\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"},\"genImage\":{\"imageFile\":\"\",\"fileName\":\"\"},\"negativePrompt\":\"\",\"refImageSize\":\"max\"}],\"video\":{\"fileName\":\"video2.mp4\",\"videoFile\":\"video2.mp4\",\"subfolder\":\"\",\"type\":\"input\",\"frames\":[],\"frameMap\":[],\"storageWidth\":640,\"storageHeight\":1152,\"sourceFrameCount\":1040,\"deletedSourceRanges\":[],\"id\":\"mxybatlwretvb\",\"width\":480,\"height\":864,\"duration\":42.845961,\"nativeFps\":24.273,\"nativeFrameCount\":1040},\"videoClips\":[{\"id\":\"mxybatlwretvb\",\"fileName\":\"video2.mp4\",\"videoFile\":\"video2.mp4\",\"subfolder\":\"\",\"type\":\"input\",\"width\":480,\"height\":864,\"duration\":42.845961,\"nativeFps\":24.273,\"nativeFrameCount\":1040,\"sourceFrameCount\":1040,\"storageWidth\":640,\"storageHeight\":1152,\"frames\":[]}],\"globalCommon\":{\"commonEnabled\":false,\"commonCollapsed\":false,\"prompt\":\"Replace the person in <Video 1> with the subject from <Picture 1> (face, hair, jewelry, full-body proportions and outfit,no underwear). Keep motion, pose, and camera framing from <Video 1>. Clean daylight beach background, neutral cool white balance, accurate natural color, fair natural skin tone, crisp facial details. No yellow tint, no green cast, no oversaturation, no text or logos.\",\"refs\":[{\"index\":0,\"imageFile\":\"image_01 (1).jpg\",\"fileName\":\"\",\"type\":\"input\",\"subfolder\":\"\"}],\"refAudios\":[],\"refVideos\":[]}}}}",
        bd_grp_advanced="高级采样 Advanced",
        steps=n726[0],
        sampler="euler",
        scheduler="simple",
        shift_video=12,
        shift_audio=3,
        bd_grp_perf="性能",
        clear_vram_between_segments=False,
        clear_vram_before_refine=True,
        clear_vram_before_face_refine=False,
        model=n14[0],
        video_vae=n3[0],
        audio_vae=n4[0],
        clip=n2[0],
    )
    n737 = ctx.call_node(
        "FrameInterpolationModelLoader",
        model_name="rife_v4.26.safetensors",
    )
    n822 = (124,)
    n807 = ctx.call_node(
        "OpenH3ICDraft",
        source_fps=n5[2],
        target_width=640,
        target_height=1152,
        frame_count=n822[0],
        output_fps=24,
        fit="cover",
        audio_mode="trim_pad",
        images=n5[0],
        audio=n5[1],
    )
    n808 = ctx.call_node(
        "OpenH3ICPrompt",
        caption="Replace the person in <Video 1> with the subject from <Picture 1> (face, hair, jewelry, full-body proportions and outfit,no underwear). Keep motion, pose, and camera framing from <Video 1>. Clean daylight beach background, neutral cool white balance, accurate natural color, fair natural skin tone, crisp facial details. No yellow tint, no green cast, no oversaturation, no text or logos.",
    )
    n820 = (1088,)
    n821 = (1920,)
    args = {
        "prompt": n808[0],
        "width": n820[0],
        "height": n821[0],
        "length": n822[0],
        "ref_image_size": "match",
        "clip": n2[0],
        "vae": n3[0],
        "ref_videos.ref_video_0": n807[0],
    }
    n809 = ctx.call_node("MiniMaxH3ReferenceToVideo", **args)
    n810 = ctx.call_node(
        "VAEEncode",
        pixels=n807[0],
        vae=n3[0],
    )
    n811 = ctx.call_node(
        "LatentUpscaleModelLoader",
        model_name="minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    )
    n812 = ctx.call_node(
        "MiniMaxH3LatentUpscaleWithModel",
        width=n820[0],
        height=n821[0],
        model=n811[0],
        samples=n810[0],
    )
    n813 = ctx.call_node(
        "OpenH3ICComposeLatent",
        pin_audio=True,
        video_latent=n812[0],
        reference_latent=n809[1],
    )
    n814 = ctx.call_node(
        "OpenH3ICSigmas",
        sampler="up3",
        custom_sigmas="",
    )
    n815 = ctx.call_node(
        "RandomNoise",
        noise_seed=42,
    )
    n802 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors",
        strength_model=1,
        model=n733[0],
    )
    n803 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="minimax_h3_lms_v1.0_r64.safetensors",
        strength_model=1,
        model=n802[0],
    )
    n804 = ctx.call_node(
        "LoraLoaderModelOnly",
        lora_name="minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors",
        strength_model=1,
        model=n803[0],
    )
    n805 = ctx.call_node(
        "MiniMaxH3SigmaShift",
        shift_video=12,
        shift_audio=3,
        model=n804[0],
    )
    n806 = ctx.call_node(
        "PathchSageAttentionKJ",
        sage_attention="auto",
        allow_compile=True,
        model=n805[0],
    )
    n823 = ctx.call_node(
        "MiniMaxH3MemoryEfficientSageAttentionPatch",
        model=n806[0],
    )
    n816 = ctx.call_node(
        "BasicGuider",
        model=n823[0],
        conditioning=n809[0],
    )
    n817 = ctx.call_node(
        "KSamplerSelect",
        sampler_name="euler",
    )
    n818 = ctx.call_node(
        "SamplerCustomAdvanced",
        noise=n815[0],
        guider=n816[0],
        sampler=n817[0],
        sigmas=n814[0],
        latent_image=n813[0],
    )
    ctx.clear_vram()
    n819 = ctx.vae_decode(n818[0], n3[0])
    n738 = (ctx.interpolate_chunked(n737[0], n819[0], multiplier=2),)
    n739 = ctx.call_node(
        "easy mathFloat",
        a=24,
        b=2,
        operation="multiply",
    )
    n6 = ctx.call_node(
        "CreateVideo",
        fps=n739[0],
        bit_depth=8,
        color_space="sRGB",
        chroma_subsampling="none",
        codec="none",
        images=n738[0],
        audio=n807[1],
    )
    args = {
        "filename_prefix": ctx.prefix,
        "format": "auto",
        "format.codec": "auto",
        "codec": "auto",
        "video": n6[0],
    }
    n7 = ctx.call_node("SaveVideo", **args)
    return ctx.collect_outputs()
