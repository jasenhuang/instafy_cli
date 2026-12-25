import path from "node:path";
import type { PromptGraph, PromptNode } from "./client.js";
import type { VideoMeta } from "./video-probe.js";

const DIRECTOR_CLASS_TYPES = new Set(["MiniMaxH3Director", "ComfyMiniMaxH3Director"]);

export interface DirectorNodeRef {
  id: string;
  node: PromptNode;
}

export interface DirectorSlotCounts {
  image: number;
  video: number;
  audio: number;
}

export interface DirectorInputPatch {
  prompt?: string;
  width?: number;
  height?: number;
  fps?: number;
  seconds?: number;
  images: string[];
  videos: string[];
  videoMetas: VideoMeta[];
  audios: string[];
}

function isLink(value: unknown): value is [string, number] {
  return Array.isArray(value) && value.length === 2 && typeof value[0] === "string" && typeof value[1] === "number";
}

/** 找到工作流图中的 MiniMaxH3Director 节点（若有多个取排序靠前的）。 */
export function findDirectorNode(graph: PromptGraph): DirectorNodeRef | undefined {
  const ids = Object.keys(graph)
    .filter((id) => DIRECTOR_CLASS_TYPES.has(graph[id]?.class_type))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  if (ids.length === 0) return undefined;
  return { id: ids[0], node: graph[ids[0]] };
}

/** 是否通过外部 Group 节点（r2v_groups / i2v_groups）覆盖 UI 面板。 */
export function hasExternalDirectorGroups(node: PromptNode): boolean {
  return isLink(node.inputs.r2v_groups) || isLink(node.inputs.i2v_groups);
}

/** 工作流是否使用 MiniMaxH3Director 内置 timeline_data 传递参考素材。 */
export function usesDirectorTimeline(graph: PromptGraph): boolean {
  const found = findDirectorNode(graph);
  return Boolean(found && !hasExternalDirectorGroups(found.node));
}

/** 从 task_type（如 "rv2v — 参考素材改视频..."）解析任务标识。 */
export function directorTaskKey(node: PromptNode): string {
  const raw = String(node.inputs.task_type ?? "").trim().toLowerCase();
  const match = /^[a-z0-9]+/.exec(raw);
  return match ? match[0] : "t2v";
}

/** v2v / rv2v 是基于源视频时间线的编辑模式，必须提供主参考视频。 */
export function isVideoTimelineTask(taskKey: string): boolean {
  return taskKey === "v2v" || taskKey === "rv2v";
}

/** 根据 Director 的 task_type 返回 timeline_data 支持的参考槽位数。 */
export function directorMediaSlotCounts(graph: PromptGraph): DirectorSlotCounts {
  const found = findDirectorNode(graph);
  if (!found || hasExternalDirectorGroups(found.node)) {
    return { image: 0, video: 0, audio: 0 };
  }
  const task = directorTaskKey(found.node);
  switch (task) {
    case "rv2v":
    case "r2v":
    case "mixed":
      return { image: 9, video: 3, audio: 3 };
    case "v2v":
      return { image: 0, video: 3, audio: 3 };
    case "i2v":
      return { image: 1, video: 0, audio: 3 };
    case "fl2v":
      return { image: 2, video: 0, audio: 3 };
    default:
      return { image: 0, video: 0, audio: 3 };
  }
}

/** 宽高对齐到 32 的倍数（MiniMax H3 Director 画布步长）。 */
export function snapDim32(value: number): number {
  const rounded = Math.round(value / 32) * 32;
  return Math.max(32, rounded);
}

/** 对齐到 MiniMax H3 帧网格 17k + 5（最小 5 帧）。 */
export function snap17k5(frames: number): number {
  const clamped = Math.max(5, Math.round(frames));
  const k = Math.max(0, Math.round((clamped - 5) / 17));
  return 17 * k + 5;
}

function roundFps(fps: number): number {
  const nearestInt = Math.round(fps);
  if (Math.abs(fps - nearestInt) < 0.01) return nearestInt;
  return Math.round(fps * 1000) / 1000;
}

function resolveCanvasDims(
  meta: VideoMeta,
  templateLongEdge: number,
  widthOverride?: number,
  heightOverride?: number,
): { width: number; height: number } {
  if (widthOverride !== undefined && heightOverride !== undefined) {
    return { width: snapDim32(widthOverride), height: snapDim32(heightOverride) };
  }
  const ratio = meta.width > 0 && meta.height > 0 ? meta.width / meta.height : 16 / 9;
  if (widthOverride !== undefined) {
    const width = snapDim32(widthOverride);
    return { width, height: snapDim32(width / ratio) };
  }
  if (heightOverride !== undefined) {
    const height = snapDim32(heightOverride);
    return { width: snapDim32(height * ratio), height };
  }
  const longEdge = snapDim32(templateLongEdge > 0 ? templateLongEdge : 864);
  if (ratio >= 1) {
    return { width: longEdge, height: snapDim32(longEdge / ratio) };
  }
  return { width: snapDim32(longEdge * ratio), height: longEdge };
}

export interface TimelineSegmentSpec {
  id: string;
  start: number;
  length: number;
  frameCount: number;
  taskType: string;
  prompt: string;
  negativePrompt: string;
  refs: unknown[];
  refAudios: unknown[];
  refVideos: unknown[];
  referenceVideo: { videoFile: string; fileName: string; type: string; subfolder: string };
  genImage: { imageFile: string; fileName: string };
  refImageSize: string;
}

/** 按目标单段上限把总帧数切分成连续分段，非末段尽量贴合 17k+5 网格。 */
export function buildVideoSegments(
  totalFrames: number,
  maxSegmentFrames: number,
  refImageSize = "match",
): TimelineSegmentSpec[] {
  const safeTotal = Math.max(1, Math.round(totalFrames));
  const safeMax = Math.max(39, Math.round(maxSegmentFrames));
  const count = safeTotal <= safeMax ? 1 : Math.ceil(safeTotal / safeMax);

  const segments: TimelineSegmentSpec[] = [];
  let cursor = 0;

  for (let i = 0; i < count; i += 1) {
    const remaining = safeTotal - cursor;
    const leftCount = count - i;
    let length: number;
    if (leftCount === 1) {
      length = remaining;
    } else {
      const target = remaining / leftCount;
      // 尽量对齐 17k+5，同时保证剩余段不会超出 safeMax 或过短
      const minAllowed = Math.max(22, remaining - safeMax * (leftCount - 1));
      const maxAllowed = Math.min(safeMax, remaining - 22 * (leftCount - 1));
      const snapped = snap17k5(target);
      if (snapped >= minAllowed && snapped <= maxAllowed) {
        length = snapped;
      } else {
        length = Math.max(minAllowed, Math.min(maxAllowed, Math.round(target)));
      }
    }

    segments.push({
      id: `instafy-seg-${i}`,
      start: cursor,
      length,
      frameCount: length,
      taskType: "",
      prompt: "",
      negativePrompt: "",
      refs: [],
      refAudios: [],
      refVideos: [],
      referenceVideo: { videoFile: "", fileName: "", type: "input", subfolder: "" },
      genImage: { imageFile: "", fileName: "" },
      refImageSize,
    });
    cursor += length;
  }

  return segments;
}

function makeRefImages(images: string[]) {
  return images.map((relPath, index) => ({
    index,
    imageFile: relPath,
    fileName: path.basename(relPath),
    type: "input",
    subfolder: "",
  }));
}

function makeRefVideos(videos: string[]) {
  return videos.map((relPath, index) => ({
    index,
    videoFile: relPath,
    fileName: path.basename(relPath),
    type: "input",
    subfolder: "",
  }));
}

function makeRefAudios(audios: string[]) {
  return audios.map((relPath, index) => ({
    index,
    audioFile: relPath,
    fileName: path.basename(relPath),
    type: "input",
    subfolder: "",
  }));
}

function parseTimelineData(raw: unknown): Record<string, any> {
  if (typeof raw === "string" && raw.trim() !== "") {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, any>;
    } catch {
      // 回退为空对象
    }
  }
  return { version: 4 };
}

/**
 * 将 CLI 参数与上传后的参考素材写入 MiniMaxH3Director 的 inputs 与 timeline_data。
 */
export function applyDirectorInputs(graph: PromptGraph, patch: DirectorInputPatch): void {
  const found = findDirectorNode(graph);
  if (!found || hasExternalDirectorGroups(found.node)) return;

  const { node } = found;
  const taskKey = directorTaskKey(node);
  const videoTask = isVideoTimelineTask(taskKey);
  const timeline = parseTimelineData(node.inputs.timeline_data);

  const templateLongEdge =
    Number(timeline.output?.longEdge) ||
    Math.max(Number(node.inputs.width) || 864, Number(node.inputs.height) || 480);

  const existingSegs: Array<Record<string, any>> = Array.isArray(timeline.segments) ? timeline.segments : [];
  const firstSegLen = Number(existingSegs[0]?.length ?? existingSegs[0]?.frameCount);
  const templateMaxSeg = firstSegLen >= 64 && firstSegLen <= 300 ? firstSegLen : 243;
  const templateRefImageSize =
    typeof existingSegs[0]?.refImageSize === "string" && existingSegs[0].refImageSize
      ? existingSegs[0].refImageSize
      : typeof timeline.output?.refImageSize === "string" && timeline.output.refImageSize
        ? timeline.output.refImageSize
        : "match";

  const refImages = makeRefImages(patch.images);
  const refAudios = makeRefAudios(patch.audios);
  const extraRefVideos = makeRefVideos(videoTask ? patch.videos.slice(1) : patch.videos);

  // 确保 global 存在
  const globalObj: Record<string, any> =
    timeline.global && typeof timeline.global === "object"
      ? timeline.global
      : {
          taskType: String(node.inputs.task_type ?? ""),
          prompt: String(node.inputs.global_prompt ?? ""),
          refs: [],
          referenceVideo: { videoFile: "", fileName: "", type: "input", subfolder: "" },
          continuousReference: false,
          genImage: { imageFile: "" },
          refAudios: [],
          refVideos: [],
          commonEnabled: false,
          commonCollapsed: false,
        };
  timeline.global = globalObj;

  if (patch.prompt !== undefined) {
    node.inputs.global_prompt = patch.prompt;
    globalObj.prompt = patch.prompt;
  }

  if (videoTask && patch.videos.length > 0) {
    const primaryVideo = patch.videos[0];
    const meta = patch.videoMetas[0];
    if (!meta) throw new Error(`缺少参考视频元数据: ${primaryVideo}`);

    const fps = patch.fps ?? roundFps(meta.fps);
    const totalFrames =
      patch.seconds !== undefined
        ? Math.max(5, Math.min(meta.frameCount, Math.round(patch.seconds * fps)))
        : meta.frameCount;
    const { width: outW, height: outH } = resolveCanvasDims(meta, templateLongEdge, patch.width, patch.height);
    const refMaxSize = Math.max(outW, outH);

    node.inputs.frame_rate = fps;
    node.inputs.total_frames = totalFrames;
    node.inputs.width = outW;
    node.inputs.height = outH;
    node.inputs.ref_max_size = refMaxSize;

    timeline.editMode = "global";
    timeline.timelineMode = "video";
    timeline.totalFrames = totalFrames;
    timeline.frameRate = fps;
    timeline.width = outW;
    timeline.height = outH;
    timeline.refMaxSize = refMaxSize;
    timeline.runSelectEnabled = false;
    timeline.runSelection = [];

    const clipRecord = {
      id: "instafy-clip-0",
      fileName: path.basename(primaryVideo),
      videoFile: primaryVideo,
      subfolder: "",
      type: "input",
      width: meta.width,
      height: meta.height,
      storageWidth: outW,
      storageHeight: outH,
      duration: meta.duration,
      nativeFps: fps,
      nativeFrameCount: meta.frameCount,
      sourceFrameCount: meta.frameCount,
      frames: [],
      frameMap: [],
      deletedSourceRanges: [],
    };
    timeline.video = clipRecord;
    timeline.videoClips = [{ ...clipRecord }];

    if (timeline.output && typeof timeline.output === "object") {
      timeline.output.width = outW;
      timeline.output.height = outH;
      timeline.output.longEdge = refMaxSize;
      if (patch.audios.length > 0) {
        timeline.output.audioMode = "generate";
      }
    }

    const segments = buildVideoSegments(totalFrames, templateMaxSeg, templateRefImageSize);
    timeline.segments = segments;

    globalObj.refs = refImages;
    globalObj.refVideos = extraRefVideos;
    globalObj.refAudios = refAudios;

    // 同步 videoWorkspaces 快照，避免残留旧视频/旧参考图
    if (timeline.videoWorkspaces && typeof timeline.videoWorkspaces === "object") {
      const ws = timeline.videoWorkspaces[taskKey];
      if (ws && typeof ws === "object") {
        ws.editMode = "global";
        ws.runSelectEnabled = false;
        ws.runSelection = [];
        ws.totalFrames = totalFrames;
        ws.frameRate = fps;
        ws.storageWidth = outW;
        ws.storageHeight = outH;
        ws.video = { ...clipRecord };
        ws.videoClips = [{ ...clipRecord }];
        ws.segments = segments.map((seg) => ({ ...seg }));
        ws.globalCommon = {
          ...(ws.globalCommon ?? {}),
          prompt: globalObj.prompt,
          refs: refImages,
          refVideos: extraRefVideos,
          refAudios,
        };
      }
    }
  } else {
    // 非视频时间线模式（r2v / i2v / fl2v / t2v / mixed）
    const fps = patch.fps ?? (Number(node.inputs.frame_rate) || 24);
    if (patch.fps !== undefined) {
      node.inputs.frame_rate = fps;
      timeline.frameRate = fps;
    }
    if (patch.width !== undefined) {
      const w = snapDim32(patch.width);
      node.inputs.width = w;
      timeline.width = w;
      if (timeline.output) timeline.output.width = w;
    }
    if (patch.height !== undefined) {
      const h = snapDim32(patch.height);
      node.inputs.height = h;
      timeline.height = h;
      if (timeline.output) timeline.output.height = h;
    }
    if (patch.width !== undefined || patch.height !== undefined) {
      const refMax = Math.max(Number(node.inputs.width) || 864, Number(node.inputs.height) || 480);
      node.inputs.ref_max_size = refMax;
      timeline.refMaxSize = refMax;
      if (timeline.output) timeline.output.longEdge = refMax;
    }

    const totalFrames =
      patch.seconds !== undefined ? snap17k5(patch.seconds * fps) : Number(node.inputs.total_frames) || 124;
    if (patch.seconds !== undefined) {
      node.inputs.total_frames = totalFrames;
      timeline.totalFrames = totalFrames;
    }

    if (timeline.output && typeof timeline.output === "object" && patch.audios.length > 0) {
      timeline.output.audioMode = "generate";
    }

    if (timeline.editMode === "segment" && existingSegs.length > 0) {
      const seg0: Record<string, any> = {
        ...existingSegs[0],
        start: 0,
        length: patch.seconds !== undefined ? totalFrames : existingSegs[0].length,
        frameCount: patch.seconds !== undefined ? totalFrames : existingSegs[0].frameCount,
        durationSec: patch.seconds ?? existingSegs[0].durationSec,
        prompt: patch.prompt ?? existingSegs[0].prompt ?? "",
        refs: refImages,
        refVideos: extraRefVideos,
        refAudios,
      };
      timeline.segments = [seg0];
      timeline.runSelectEnabled = false;
      timeline.runSelection = [];
      globalObj.refs = [];
      globalObj.refVideos = [];
      globalObj.refAudios = [];

      if (timeline.batchWorkspaces?.[taskKey]) {
        const ws = timeline.batchWorkspaces[taskKey];
        ws.segments = [{ ...seg0 }];
        ws.runSelectEnabled = false;
        ws.runSelection = [];
        if (ws.globalCommon) {
          ws.globalCommon.refs = [];
          ws.globalCommon.refVideos = [];
          ws.globalCommon.refAudios = [];
        }
      }
    } else {
      globalObj.refs = refImages;
      globalObj.refVideos = extraRefVideos;
      globalObj.refAudios = refAudios;
      if (patch.seconds !== undefined && existingSegs.length > 0) {
        existingSegs[0].length = totalFrames;
        existingSegs[0].frameCount = totalFrames;
      }
      for (const seg of existingSegs) {
        seg.refs = [];
        seg.refVideos = [];
        seg.refAudios = [];
      }
    }
  }

  node.inputs.timeline_data = JSON.stringify(timeline);
}
