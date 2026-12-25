import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, it } from "node:test";
import { convertWorkflow, type NodeSchema } from "../dist/convert.js";
import {
  applyDirectorInputs,
  buildVideoSegments,
  directorMediaSlotCounts,
} from "../dist/director.js";
import { bindByTitles } from "../dist/sync.js";
import { probeVideoBuffer, probeVideoFile } from "../dist/video-probe.js";
import { buildGraph, type Workflow } from "../dist/workflows.js";
import type { PromptGraph } from "../dist/client.js";

function mp4Box(type: string, ...parts: Buffer[]): Buffer {
  const payload = Buffer.concat(parts);
  const header = Buffer.alloc(8);
  header.writeUInt32BE(8 + payload.length, 0);
  header.write(type, 4, 4, "ascii");
  return Buffer.concat([header, payload]);
}

function makeSyntheticMp4(opts: {
  width: number;
  height: number;
  timescale: number;
  frameDelta: number;
  frameCount: number;
  rotated90?: boolean;
  moovAtEnd?: boolean;
}): Buffer {
  const duration = opts.frameDelta * opts.frameCount;
  const ftyp = mp4Box("ftyp", Buffer.from("isom\x00\x00\x02\x00isommp41", "binary"));

  // mvhd v0
  const mvhdPayload = Buffer.alloc(100);
  mvhdPayload.writeUInt32BE(opts.timescale, 12);
  mvhdPayload.writeUInt32BE(duration, 16);
  const mvhd = mp4Box("mvhd", mvhdPayload);

  // tkhd v0
  const tkhdPayload = Buffer.alloc(84);
  if (opts.rotated90) {
    // 90° rotation matrix: [0, 1<<16, 0, -1<<16, 0, 0, 0, 0, 1<<30]
    tkhdPayload.writeInt32BE(0, 40);
    tkhdPayload.writeInt32BE(0x00010000, 44);
    tkhdPayload.writeInt32BE(-0x00010000, 52);
    tkhdPayload.writeInt32BE(0, 56);
    tkhdPayload.writeInt32BE(0x40000000, 72);
  } else {
    tkhdPayload.writeInt32BE(0x00010000, 40);
    tkhdPayload.writeInt32BE(0x00010000, 56);
    tkhdPayload.writeInt32BE(0x40000000, 72);
  }
  tkhdPayload.writeUInt32BE(opts.width << 16, 76);
  tkhdPayload.writeUInt32BE(opts.height << 16, 80);
  const tkhd = mp4Box("tkhd", tkhdPayload);

  // mdhd v0
  const mdhdPayload = Buffer.alloc(24);
  mdhdPayload.writeUInt32BE(opts.timescale, 12);
  mdhdPayload.writeUInt32BE(duration, 16);
  const mdhd = mp4Box("mdhd", mdhdPayload);

  // hdlr (vide)
  const hdlrPayload = Buffer.alloc(24);
  hdlrPayload.write("vide", 8, 4, "ascii");
  const hdlr = mp4Box("hdlr", hdlrPayload);

  // stts
  const sttsPayload = Buffer.alloc(16);
  sttsPayload.writeUInt32BE(1, 4);
  sttsPayload.writeUInt32BE(opts.frameCount, 8);
  sttsPayload.writeUInt32BE(opts.frameDelta, 12);
  const stts = mp4Box("stts", sttsPayload);

  const stbl = mp4Box("stbl", stts);
  const minf = mp4Box("minf", stbl);
  const mdia = mp4Box("mdia", mdhd, hdlr, minf);
  const trak = mp4Box("trak", tkhd, mdia);
  const moov = mp4Box("moov", mvhd, trak);
  const mdat = mp4Box("mdat", Buffer.alloc(64));

  return opts.moovAtEnd ? Buffer.concat([ftyp, mdat, moov]) : Buffer.concat([ftyp, moov, mdat]);
}

function ebmlSize(n: number): Buffer {
  if (n < 0x7f) return Buffer.from([0x80 | n]);
  if (n < 0x3fff) return Buffer.from([0x40 | (n >> 8), n & 0xff]);
  throw new Error("test helper only supports small sizes");
}

function ebmlEl(idBytes: number[], payload: Buffer): Buffer {
  return Buffer.concat([Buffer.from(idBytes), ebmlSize(payload.length), payload]);
}

function makeSyntheticWebm(opts: { width: number; height: number; durationMs: number; fps: number }): Buffer {
  const ebmlHeader = ebmlEl([0x1a, 0x45, 0xdf, 0xa3], Buffer.alloc(4));

  const scaleBuf = Buffer.alloc(4);
  scaleBuf.writeUInt32BE(1_000_000, 0);
  const durBuf = Buffer.alloc(4);
  durBuf.writeFloatBE(opts.durationMs, 0);
  const info = ebmlEl(
    [0x15, 0x49, 0xa9, 0x66],
    Buffer.concat([ebmlEl([0x2a, 0xd7, 0xb1], scaleBuf), ebmlEl([0x44, 0x89], durBuf)]),
  );

  const wBuf = Buffer.alloc(2);
  wBuf.writeUInt16BE(opts.width, 0);
  const hBuf = Buffer.alloc(2);
  hBuf.writeUInt16BE(opts.height, 0);
  const video = ebmlEl([0xe0], Buffer.concat([ebmlEl([0xb0], wBuf), ebmlEl([0xba], hBuf)]));

  const defaultDurBuf = Buffer.alloc(4);
  defaultDurBuf.writeUInt32BE(Math.round(1e9 / opts.fps), 0);
  const trackEntry = ebmlEl(
    [0xae],
    Buffer.concat([
      ebmlEl([0x83], Buffer.from([1])),
      ebmlEl([0x23, 0xe3, 0x83], defaultDurBuf),
      video,
    ]),
  );
  const tracks = ebmlEl([0x16, 0x54, 0xae, 0x6b], trackEntry);
  const segment = ebmlEl([0x18, 0x53, 0x80, 0x67], Buffer.concat([info, tracks]));
  return Buffer.concat([ebmlHeader, segment]);
}

const tempDirs: string[] = [];
afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe("video-probe (纯本地视频头解析)", () => {
  it("解析标准 MP4 宽高、帧率、总帧数与时长", () => {
    const buf = makeSyntheticMp4({ width: 1280, height: 720, timescale: 24000, frameDelta: 1000, frameCount: 240 });
    const meta = probeVideoBuffer(buf);
    assert.ok(meta);
    assert.equal(meta.width, 1280);
    assert.equal(meta.height, 720);
    assert.equal(meta.frameCount, 240);
    assert.equal(meta.fps, 24);
    assert.equal(meta.duration, 10);
  });

  it("90° 旋转的竖屏 MP4 自动交换显示宽高", () => {
    const buf = makeSyntheticMp4({
      width: 1280,
      height: 720,
      timescale: 30000,
      frameDelta: 1000,
      frameCount: 150,
      rotated90: true,
    });
    const meta = probeVideoBuffer(buf);
    assert.ok(meta);
    assert.equal(meta.width, 720);
    assert.equal(meta.height, 1280);
    assert.equal(meta.fps, 30);
    assert.equal(meta.frameCount, 150);
  });

  it("probeVideoFile 支持 moov 在文件尾部的 MP4", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-probe-"));
    tempDirs.push(dir);
    const file = path.join(dir, "tail_moov.mp4");
    fs.writeFileSync(
      file,
      makeSyntheticMp4({
        width: 480,
        height: 864,
        timescale: 24273,
        frameDelta: 1000,
        frameCount: 1040,
        moovAtEnd: true,
      }),
    );
    const meta = await probeVideoFile(file);
    assert.equal(meta.width, 480);
    assert.equal(meta.height, 864);
    assert.equal(meta.frameCount, 1040);
    assert.ok(Math.abs(meta.fps - 24.273) < 0.001);
  });

  it("解析 WebM / MKV 元数据", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-probe-"));
    tempDirs.push(dir);
    const file = path.join(dir, "clip.webm");
    fs.writeFileSync(file, makeSyntheticWebm({ width: 960, height: 540, durationMs: 5000, fps: 25 }));
    const meta = await probeVideoFile(file);
    assert.equal(meta.width, 960);
    assert.equal(meta.height, 540);
    assert.equal(meta.fps, 25);
    assert.equal(meta.duration, 5);
    assert.equal(meta.frameCount, 125);
  });

  it("不支持的容器抛出明确错误", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-probe-"));
    tempDirs.push(dir);
    const file = path.join(dir, "bad.avi");
    fs.writeFileSync(file, Buffer.from("RIFF\x24\x00\x00\x00AVI LISTxxxx", "binary"));
    await assert.rejects(() => probeVideoFile(file), /仅支持 MP4 \/ MOV \/ M4V \/ WebM \/ MKV/);
  });
});

describe("convert.ts (自定义连线类型与重排 widgets 对齐)", () => {
  it("跳过 MMX_DIR_* / UPSCALE_MODEL 等自定义连线类型并自动对齐重排的 widgets", () => {
    const schemas: Record<string, NodeSchema> = {
      MiniMaxH3Director: {
        input: {
          required: {
            model: ["MODEL"],
            task_type: [["rv2v — 参考素材改视频", "r2v — 参考主体生视频"]],
            global_prompt: ["STRING"],
            bd_grp_sample: ["BDGROUP", { default: "采样设置" }],
            cfg: ["FLOAT", { default: 1 }],
            seed: ["INT", { default: 0, control_after_generate: true }],
            frame_rate: ["FLOAT", { default: 24 }],
            timeline_data: ["STRING", { default: "" }],
          },
          optional: {
            i2v_groups: ["MMX_DIR_GROUP"],
            r2v_groups: ["MMX_DIR_GROUP"],
            refine: ["MMX_DIR_REFINE"],
            bd_grp_advanced: ["BDGROUP", { default: "高级采样" }],
            steps: ["INT", { default: 25 }],
            sampler: [["euler", "res_multistep"]],
            scheduler: [["simple", "beta"]],
            bd_grp_perf: ["BDGROUP", { default: "性能" }],
            clear_vram_between_segments: ["BOOLEAN", { default: true }],
            clear_vram_before_refine: ["BOOLEAN", { default: false }],
            export_source_images: ["BOOLEAN", { default: false }],
            pose_control_video: ["IMAGE"],
            pose_model_patch: ["MODEL_PATCH"],
            pose_strength: ["FLOAT", { default: 1.0 }],
          },
        },
      },
      MiniMaxH3DirectorRefine: {
        input: {
          required: {
            mode: [["refine", "upscale"]],
            passes: ["INT", { default: 1 }],
          },
          optional: {
            upscale_model: ["UPSCALE_MODEL"],
            seed_mode: [["inherit", "offset"]],
            aspect_ratio: [["跟随导演台", "16:9"]],
            width: ["INT", { default: 1088 }],
            skip_fl2v: ["BOOLEAN", { default: true }],
            seed: ["INT", { default: 0, control_after_generate: true }],
          },
        },
      },
    };

    const uiWf = {
      nodes: [
        {
          id: 5,
          type: "MiniMaxH3Director",
          inputs: [],
          widgets_values: [
            "rv2v — 参考素材改视频",
            "default prompt",
            "采样设置",
            1,
            42,
            "randomize",
            24.27,
            "{}",
            "高级采样 Advanced",
            6,
            "euler",
            "simple",
            // 模拟前端 moveDirectorPerfWidgetsBeforeTimeline 把 export_source_images 移到了 bd_grp_perf 之前
            false,
            "性能",
            false,
            true,
            // 末尾 DOM 控件占位
            "",
          ],
        },
        {
          id: 724,
          type: "MiniMaxH3DirectorRefine",
          inputs: [],
          // 模拟 seed + fixed 出现在 aspect_ratio 之前
          widgets_values: ["upscale", 1, "inherit", 0, "fixed", "跟随导演台", 1088, true],
        },
      ],
      links: [],
    };

    const graph = convertWorkflow(uiWf, (t) => schemas[t], { objectInfo: schemas });
    assert.equal(graph["5"].inputs.i2v_groups, undefined);
    assert.equal(graph["5"].inputs.steps, 6);
    assert.equal(graph["5"].inputs.sampler, "euler");
    assert.equal(graph["5"].inputs.scheduler, "simple");
    assert.equal(graph["5"].inputs.bd_grp_perf, "性能");
    assert.equal(graph["5"].inputs.clear_vram_between_segments, false);
    assert.equal(graph["5"].inputs.clear_vram_before_refine, true);
    assert.equal(graph["5"].inputs.export_source_images, undefined);
    assert.equal(graph["5"].inputs.pose_strength, undefined);

    assert.equal(graph["724"].inputs.upscale_model, undefined);
    assert.equal(graph["724"].inputs.seed_mode, "inherit");
    assert.equal(graph["724"].inputs.aspect_ratio, "跟随导演台");
    assert.equal(graph["724"].inputs.width, 1088);
    assert.equal(graph["724"].inputs.skip_fl2v, true);
  });
});

describe("director.ts (MiniMaxH3Director timeline_data 回填与分段)", () => {
  it("buildVideoSegments 保持连续覆盖且对齐 17k+5 网格", () => {
    const segs1040 = buildVideoSegments(1040, 260, "max");
    assert.equal(segs1040.length, 4);
    assert.deepEqual(
      segs1040.map((s) => [s.start, s.length]),
      [
        [0, 260],
        [260, 260],
        [520, 260],
        [780, 260],
      ],
    );

    const segs500 = buildVideoSegments(500, 260, "max");
    assert.equal(segs500.length, 2);
    assert.equal(segs500[0].start, 0);
    assert.equal(segs500[1].start, segs500[0].length);
    assert.equal(segs500[0].length + segs500[1].length, 500);
    assert.equal((segs500[0].length - 5) % 17, 0);

    const segsShort = buildVideoSegments(96, 260, "match");
    assert.equal(segsShort.length, 1);
    assert.equal(segsShort[0].length, 96);
  });

  it("rv2v + instafy:pose 工作流无 prompt 仅传参考视频/人物图/音频时同步更新 pose 与 timeline_data", () => {
    const graph: PromptGraph = {
      "5": {
        class_type: "MiniMaxH3Director",
        inputs: {
          task_type: "rv2v — 参考素材改视频(Reference Video Edit)",
          global_prompt: "Replace person in <Video 1> with <Picture 1>.",
          frame_rate: 24.27,
          width: 480,
          height: 864,
          ref_max_size: 864,
          total_frames: 1040,
          pose_control_video: ["19:672", 0],
          timeline_data: JSON.stringify({
            version: 4,
            editMode: "global",
            timelineMode: "video",
            totalFrames: 1040,
            frameRate: 24.27,
            width: 480,
            height: 864,
            refMaxSize: 864,
            output: { mode: "fixed", longEdge: 864, width: 480, height: 864, audioMode: "source" },
            video: { videoFile: "old.mp4", fileName: "old.mp4", subfolder: "", type: "input" },
            videoClips: [{ videoFile: "old.mp4", fileName: "old.mp4" }],
            global: {
              taskType: "rv2v — 参考素材改视频(Reference Video Edit)",
              prompt: "Replace person in <Video 1> with <Picture 1>.",
              refs: [{ index: 0, imageFile: "stale.png", fileName: "", type: "input", subfolder: "" }],
              refAudios: [],
              refVideos: [],
            },
            segments: [
              { id: "s0", start: 0, length: 260, frameCount: 260, refs: [{ index: 0, imageFile: "stale_seg.png" }], refImageSize: "max" },
            ],
            runSelectEnabled: true,
            runSelection: [0],
            videoWorkspaces: {
              rv2v: {
                video: { videoFile: "old.mp4" },
                videoClips: [{ videoFile: "old.mp4" }],
                segments: [{ id: "s0", start: 0, length: 260, refs: [{ index: 0, imageFile: "stale.png" }] }],
                globalCommon: { prompt: "Replace person in <Video 1> with <Picture 1>.", refs: [{ index: 0, imageFile: "stale.png" }] },
              },
            },
          }),
        },
      },
      "7": {
        class_type: "SaveVideo",
        inputs: { filename_prefix: "video/out", video: ["5", 0] },
      },
      "18": {
        class_type: "LoadVideo",
        inputs: { file: "old.mp4" },
        _meta: { title: "instafy:pose" },
      },
      "19:692": {
        class_type: "GetVideoComponents",
        inputs: { video: ["18", 0] },
      },
      "19:672": {
        class_type: "SDPoseDrawKeypoints",
        inputs: { images: ["19:692", 0] },
      },
    };

    const guess = bindByTitles(graph);
    assert.deepEqual(guess.bindings.pose, ["18", "file"]);
    assert.deepEqual(guess.warnings, []);
    assert.deepEqual(directorMediaSlotCounts(graph), { image: 9, video: 3, audio: 3 });

    const workflow: Workflow = {
      name: "minimax_h3_director_rv2v_pose",
      kind: "video",
      bindings: guess.bindings,
      graph,
    };

    // 模拟只传 --ref-video（默认复用给 instafy:pose）
    const built = buildGraph(workflow, { pose: "instafy/dance.mp4" });
    applyDirectorInputs(built, {
      images: ["instafy/char_face.png", "instafy/char_body.png"],
      videos: ["instafy/dance.mp4"],
      videoMetas: [{ width: 1280, height: 720, duration: 20, fps: 24, frameCount: 480 }],
      audios: ["instafy/bgm.mp3"],
    });

    // instafy:pose 节点同步更新
    assert.equal(built["18"].inputs.file, "instafy/dance.mp4");
    // 未传 prompt 时保留原默认 prompt
    assert.equal(built["5"].inputs.global_prompt, "Replace person in <Video 1> with <Picture 1>.");
    // 横屏输入按 longEdge=864 等比算成 864×480
    assert.equal(built["5"].inputs.width, 864);
    assert.equal(built["5"].inputs.height, 480);
    assert.equal(built["5"].inputs.total_frames, 480);
    assert.equal(built["5"].inputs.frame_rate, 24);

    const td = JSON.parse(built["5"].inputs.timeline_data as string);
    assert.equal(td.video.videoFile, "instafy/dance.mp4");
    assert.equal(td.video.subfolder, "");
    assert.equal(td.video.nativeFrameCount, 480);
    assert.equal(td.videoClips[0].videoFile, "instafy/dance.mp4");
    assert.equal(td.output.audioMode, "generate");
    assert.equal(td.runSelectEnabled, false);
    assert.deepEqual(td.runSelection, []);

    assert.equal(td.global.refs.length, 2);
    assert.equal(td.global.refs[0].imageFile, "instafy/char_face.png");
    assert.equal(td.global.refs[1].imageFile, "instafy/char_body.png");
    assert.equal(td.global.refAudios.length, 1);
    assert.equal(td.global.refAudios[0].audioFile, "instafy/bgm.mp3");

    // segments 已按 480 帧重新切分且清掉了旧的 stale_seg.png
    assert.equal(td.segments.length, 2);
    assert.equal(td.segments[0].length + td.segments[1].length, 480);
    assert.deepEqual(td.segments[0].refs, []);
    assert.equal(td.segments[0].refImageSize, "max");
    assert.equal(td.videoWorkspaces.rv2v.video.videoFile, "instafy/dance.mp4");
    assert.equal(td.videoWorkspaces.rv2v.globalCommon.refs[0].imageFile, "instafy/char_face.png");

    // 未打 instafy:pose 标记的 LoadVideo 不会被隐式修改，且 sync 会给出提醒
    delete graph["18"]._meta;
    const untagged = bindByTitles(graph);
    assert.equal(untagged.bindings.pose, undefined);
    assert.ok(untagged.warnings.some((w) => w.includes("instafy:pose")));
  });
});
