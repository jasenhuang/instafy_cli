/**
 * Compile a synced local `instafy` workflow under `workflows/` into a self-describing
 * executable Python script (`scripts/<group>/<name>.py`) containing `NAME`, `SPEC`,
 * and `def run(ctx, params, refs):`.
 */
import fs from "node:fs";
import path from "node:path";
import type { PromptGraph, PromptNode } from "./client.js";
import {
  cwdScriptsDir,
  DEFAULT_COLAB_DIR,
  parseWorkflowScript,
  pathIn,
  type ScriptParamSpec,
  type SourcesConfig,
} from "./colab-package.js";
import { findWorkflow, loadLocalWorkflows, MEDIA_PARAMS, workflowsDir, type Binding, type ParamKey } from "./workflows.js";

const VIDEO_SAVE_NODES = new Set(["SaveVideo", "VHS_VideoCombine", "SaveAnimatedWEBP", "SaveAnimatedWEBM"]);
const MODEL_LOADER_NODES = new Set(["UNETLoader", "UnetLoaderGGUF", "UnetLoaderGGUFAdvanced", "CheckpointLoaderSimple"]);
const SAMPLER_NODES = new Set(["KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced", "MiniMaxH3Director"]);
const PRIMITIVE_NODES = new Set([
  "PrimitiveInt",
  "PrimitiveFloat",
  "PrimitiveBoolean",
  "PrimitiveString",
  "PrimitiveStringMultiline",
]);

const MODEL_FIELD_DIRS: Record<string, string[]> = {
  ckpt_name: ["checkpoints"],
  unet_name: ["diffusion_models", "unet"],
  vae_name: ["vae"],
  lora_name: ["loras"],
  adapter_name: ["loras"],
  latent_upscale_model: ["latent_upscale_models"],
  model_name: ["latent_upscale_models", "frame_interpolation"],
  clip_name: ["text_encoders", "clip_vision"],
  clip_name1: ["text_encoders"],
  clip_name2: ["text_encoders"],
};

const KNOWN_NODE_PLUGINS: Record<string, string> = {
  UnetLoaderGGUF: "ComfyUI-GGUF",
  UnetLoaderGGUFAdvanced: "ComfyUI-GGUF",
  CLIPLoaderGGUF: "ComfyUI-GGUF",
  DualCLIPLoaderGGUF: "ComfyUI-GGUF",
  H3VideoFit: "ComfyUI-MAINodes",
  H3UpscaleSizeLD: "ComfyUI-PlagueKind-Nodes",
  MinimaxH3LatentUpscaler3D: "Comfyui_Minimax_h3_latent_Upscaler",
  MiniMaxH3Director: "ComfyUI_MiniMaxH3_Director",
  MiniMaxH3DirectorRefine: "ComfyUI_MiniMaxH3_Director",
  ComfyMiniMaxH3Director: "ComfyUI_MiniMaxH3_Director",
  OpenH3ICDraft: "ComfyUI-OpenH3Regenerate2KIC",
  OpenH3ICComposeLatent: "ComfyUI-OpenH3Regenerate2KIC",
  OpenH3ICPrompt: "ComfyUI-OpenH3Regenerate2KIC",
  OpenH3ICSigmas: "ComfyUI-OpenH3Regenerate2KIC",
  MiniMaxH3LatentUpscaleWithModel: "ComfyUI-OpenH3Regenerate2KIC",
  "DWD Decode": "ComfyUI-piFlow",
  "Load LakonLab Adapter": "ComfyUI-piFlow",
  "pi-Flow Scheduler": "ComfyUI-piFlow",
  VHS_VideoCombine: "ComfyUI-VideoHelperSuite",
  VHS_LoadVideo: "ComfyUI-VideoHelperSuite",
  VHS_LoadVideoPath: "ComfyUI-VideoHelperSuite",
  VHS_LoadAudio: "ComfyUI-VideoHelperSuite",
  PathchSageAttentionKJ: "comfyui-kjnodes",
  PatchSageAttentionKJ: "comfyui-kjnodes",
  MiniMaxH3MemoryEfficientSageAttentionPatch: "comfyui-kjnodes",
  "easy mathFloat": "comfyui-easy-use",
};

const DIRECTOR_HELPERS_PY = `
def _snap_dim32(value):
    return max(32, int(round(value / 32.0)) * 32)


def _snap_17k5(frames):
    clamped = max(5, int(round(frames)))
    k = max(0, int(round((clamped - 5) / 17.0)))
    return 17 * k + 5


def _round_fps(fps):
    nearest = round(fps)
    return float(nearest) if abs(fps - nearest) < 0.01 else round(fps, 3)


def _unwrap_director_images(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return value[0]
        if len(value) > 1 and all(hasattr(item, 'shape') for item in value):
            import torch
            return torch.cat(list(value), dim=0)
    return value


def _unwrap_director_audio(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _parse_rate(raw):
    if not raw or raw in ('0/0', 'N/A'):
        return 0.0
    if '/' in str(raw):
        num, den = str(raw).split('/', 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 0.0
    return float(raw)


def probe_video_meta(video_path):
    if not shutil.which('ffprobe'):
        raise RuntimeError('ffprobe is required to inspect the primary reference video for MiniMaxH3Director')
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_format', '-of', 'json', str(video_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    streams = data.get('streams') or []
    if not streams:
        raise ValueError(f'No video stream found in {video_path}')
    stream = streams[0]
    width, height = int(stream.get('width') or 0), int(stream.get('height') or 0)
    rotation = 0
    tags = stream.get('tags') or {}
    if 'rotate' in tags:
        try:
            rotation = int(float(tags['rotate']))
        except (TypeError, ValueError):
            rotation = 0
    for side in stream.get('side_data_list') or []:
        if 'rotation' in side:
            try:
                rotation = int(float(side['rotation']))
            except (TypeError, ValueError):
                pass
    if abs(rotation) % 180 == 90:
        width, height = height, width
    fps = _parse_rate(stream.get('avg_frame_rate')) or _parse_rate(stream.get('r_frame_rate')) or 24.0
    duration_raw = stream.get('duration') or (data.get('format') or {}).get('duration')
    duration = float(duration_raw) if duration_raw not in (None, '', 'N/A') else 0.0
    nb_raw = stream.get('nb_frames')
    frame_count = int(nb_raw) if nb_raw not in (None, '', 'N/A') else 0
    if frame_count <= 0 and duration > 0 and fps > 0:
        frame_count = max(1, int(round(duration * fps)))
    if duration <= 0 and frame_count > 0 and fps > 0:
        duration = frame_count / fps
    if width <= 0 or height <= 0 or frame_count <= 0:
        raise ValueError(f'Unable to determine video dimensions/frame_count from {video_path}')
    return {'width': width, 'height': height, 'fps': fps, 'duration': duration, 'frame_count': frame_count}


def build_video_segments(total_frames, max_segment_frames=260, ref_image_size='max'):
    safe_total = max(1, int(round(total_frames)))
    safe_max = max(39, int(round(max_segment_frames)))
    count = 1 if safe_total <= safe_max else (safe_total + safe_max - 1) // safe_max
    segments, cursor = [], 0
    for i in range(count):
        remaining, left_count = safe_total - cursor, count - i
        if left_count == 1:
            length = remaining
        else:
            target = remaining / left_count
            min_allowed = max(22, remaining - safe_max * (left_count - 1))
            max_allowed = min(safe_max, remaining - 22 * (left_count - 1))
            snapped = _snap_17k5(target)
            length = snapped if min_allowed <= snapped <= max_allowed else max(min_allowed, min(max_allowed, int(round(target))))
        segments.append({
            'id': f'seg-{i}', 'start': cursor, 'length': length, 'frameCount': length,
            'taskType': '', 'prompt': '', 'negativePrompt': '', 'refs': [], 'refAudios': [], 'refVideos': [],
            'referenceVideo': {'videoFile': '', 'fileName': '', 'type': 'input', 'subfolder': ''},
            'genImage': {'imageFile': '', 'fileName': ''}, 'refImageSize': ref_image_size,
        })
        cursor += length
    return segments


def build_director_timeline(base_timeline, task_type, prompt, width, height, fps, total_frames, primary_video, video_meta, ref_images, extra_videos, max_segment_frames=260):
    tl = json.loads(json.dumps(base_timeline)) if isinstance(base_timeline, dict) else {'version': 4}
    ref_max_size = max(width, height)
    segments = build_video_segments(total_frames, max_segment_frames, 'max')
    image_refs = [{'index': i, 'imageFile': p, 'fileName': Path(p).name, 'type': 'input', 'subfolder': ''} for i, p in enumerate(ref_images)]
    video_refs = [{'index': i, 'videoFile': p, 'fileName': Path(p).name, 'type': 'input', 'subfolder': ''} for i, p in enumerate(extra_videos)]
    tl.update({'version': 4, 'editMode': 'global', 'totalFrames': total_frames, 'frameRate': fps, 'width': width, 'height': height, 'refMaxSize': ref_max_size})
    out_cfg = dict(tl.get('output') or {})
    out_cfg.update({'mode': 'fixed', 'multiple': 32, 'longEdge': ref_max_size, 'width': width, 'height': height, 'exportMode': 'all'})
    tl['output'] = out_cfg
    glob = dict(tl.get('global') or {})
    glob.update({'taskType': task_type, 'prompt': prompt, 'refs': image_refs, 'refVideos': video_refs})
    tl['global'] = glob
    tl['segments'] = segments
    if primary_video and video_meta:
        tl['timelineMode'] = 'video'
        clip = {
            'id': 'clip-0', 'fileName': Path(primary_video).name, 'videoFile': primary_video, 'subfolder': '', 'type': 'input',
            'width': video_meta['width'], 'height': video_meta['height'], 'storageWidth': width, 'storageHeight': height,
            'duration': video_meta['duration'], 'nativeFps': fps, 'nativeFrameCount': video_meta['frame_count'],
            'sourceFrameCount': video_meta['frame_count'], 'frames': [], 'frameMap': [], 'deletedSourceRanges': [],
        }
        tl['video'] = clip
        tl['videoClips'] = [dict(clip)]
        ws = dict((tl.get('videoWorkspaces') or {}).get('rv2v') or {})
        ws.update({
            'selectedIndex': 0, 'currentFrame': 0, 'editMode': 'global', 'totalFrames': total_frames,
            'frameRate': fps, 'storageWidth': width, 'storageHeight': height,
            'video': dict(clip), 'videoClips': [dict(clip)], 'segments': [dict(s) for s in segments],
            'globalCommon': {'commonEnabled': False, 'commonCollapsed': False, 'prompt': prompt, 'refs': image_refs, 'refAudios': [], 'refVideos': video_refs},
        })
        tl['videoWorkspaces'] = {'rv2v': ws}
    return tl
`;

const SCALAR_PARAM_KEYS = ["width", "height", "seed", "steps", "cfg", "seconds", "fps"] as const;
type ScalarParamKey = (typeof SCALAR_PARAM_KEYS)[number];

export interface CompileWorkflowOptions {
  /** Colab directory containing `sources.json` (defaults to package `colab/`). */
  colabDir?: string;
  /** Source workflows directory for `compileAllWorkflows` (defaults to `./workflows`). */
  workflowsDir?: string;
  /** Target scripts directory (defaults to `./scripts` in current working directory). */
  scriptsDir?: string;
  /** Overwrite an existing `.py` workflow file. */
  force?: boolean;
  /** Generate and validate in memory without writing to disk. */
  dryRun?: boolean;
}

export interface CompileWorkflowResult {
  workflow: string;
  scriptPath: string;
  scriptRel: string;
  code: string;
  params: string[];
  references: { images: { min: number; max: number }; videos: { min: number; max: number } };
  models: string[];
  missingModels: string[];
  plugins: string[];
  warnings: string[];
}

export interface CompileAllResult {
  compiled: CompileWorkflowResult[];
  skipped: Array<{ workflow: string; scriptPath: string; reason: string }>;
  failed: Array<{ workflow: string; error: string }>;
}

function isLink(value: unknown): value is [string, number] {
  return (
    Array.isArray(value) &&
    value.length === 2 &&
    typeof value[0] === "string" &&
    typeof value[1] === "number" &&
    Number.isInteger(value[1])
  );
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isSaveNode(classType: string): boolean {
  return classType.startsWith("Save") || VIDEO_SAVE_NODES.has(classType);
}

function pyVar(nodeId: string): string {
  return "n" + nodeId.replace(/[^A-Za-z0-9_]/g, "_");
}

function isPyIdentifier(key: string): boolean {
  return /^[A-Za-z_][A-Za-z0-9_]*$/.test(key) && !PY_KEYWORDS.has(key);
}

const PY_KEYWORDS = new Set([
  "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
  "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
  "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
  "return", "try", "while", "with", "yield",
]);

function pyLiteral(value: unknown): string {
  if (value === null || value === undefined) return "None";
  if (typeof value === "boolean") return value ? "True" : "False";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "0";
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(pyLiteral).join(", ")}]`;
  if (isPlainObject(value)) {
    const entries = Object.entries(value).map(([k, v]) => `${JSON.stringify(k)}: ${pyLiteral(v)}`);
    return `{${entries.join(", ")}}`;
  }
  return JSON.stringify(String(value));
}

function normalizeWorkflowName(raw: string): string {
  const cleaned = raw.trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
  if (!cleaned || cleaned.includes("..")) {
    throw new Error(`非法的目标工作流名称: "${raw}"`);
  }
  const withoutExt = cleaned.replace(/\.(json|py)$/i, "");
  const segments = withoutExt.split("/").filter(Boolean);
  if (segments.length === 0 || segments.some((s) => !/^[A-Za-z0-9._-]+$/.test(s))) {
    throw new Error(`工作流名称只能包含字母、数字、点、下划线、连字符和目录斜杠: "${raw}"`);
  }
  return `${segments.join("/")}.json`;
}

function loadSyncedWorkflow(spec: string, customWorkflowsDir?: string): {
  graph: PromptGraph;
  bindings: Partial<Record<ParamKey, Binding>>;
  workflowName: string;
} {
  let synced = customWorkflowsDir
    ? loadLocalWorkflows(customWorkflowsDir).find(
        (w) =>
          w.name === spec ||
          w.source === spec ||
          (w.source && w.source.replace(/\.json$/i, "") === spec.replace(/\.json$/i, "")),
      )
    : findWorkflow(spec);
  if (!synced) {
    throw new Error(`在本地 workflows/ 中找不到工作流 "${spec}"，请先运行 instafy sync 或用 instafy workflows 查看可用名称`);
  }
  return {
    graph: synced.graph,
    bindings: synced.bindings,
    workflowName: normalizeWorkflowName(synced.source ?? `${synced.name}.json`),
  };
}

function reachableAndSorted(graph: PromptGraph): string[] {
  const saves = Object.keys(graph).filter((id) => isSaveNode(graph[id].class_type));
  const roots = saves.length > 0 ? saves : Object.keys(graph);
  const reachable = new Set<string>();
  const stack = [...roots];
  while (stack.length > 0) {
    const id = stack.pop()!;
    if (reachable.has(id) || !graph[id]) continue;
    reachable.add(id);
    for (const value of Object.values(graph[id].inputs)) {
      if (isLink(value) && graph[value[0]]) stack.push(value[0]);
    }
  }

  const ordered: string[] = [];
  const state = new Map<string, 1 | 2>(); // 1=visiting, 2=done
  const sortedIds = [...reachable].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

  const visit = (id: string) => {
    const s = state.get(id);
    if (s === 2) return;
    if (s === 1) throw new Error(`工作流存在循环依赖（节点 ${id}）`);
    state.set(id, 1);
    const deps: string[] = [];
    for (const value of Object.values(graph[id].inputs)) {
      if (isLink(value) && reachable.has(value[0]) && !deps.includes(value[0])) {
        deps.push(value[0]);
      }
    }
    deps.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    for (const dep of deps) visit(dep);
    state.set(id, 2);
    ordered.push(id);
  };

  for (const id of sortedIds) visit(id);
  return ordered;
}

function defaultParamSpec(key: ScalarParamKey, isH3: boolean): ScriptParamSpec {
  switch (key) {
    case "width":
    case "height":
      return { type: "integer", min: 32, max: 8192, multiple_of: isH3 ? 32 : 8 };
    case "seed":
      return { type: "integer", min: 0, max: Number.MAX_SAFE_INTEGER };
    case "steps":
      return { type: "integer", min: 1, max: 10000 };
    case "cfg":
      return { type: "number", min: 0, max: 100 };
    case "seconds":
      return { type: "number", min: 0.1, max: 600 };
    case "fps":
      return { type: "number", min: 1, max: 120 };
  }
}

const INLINED_MATH_OPS: Record<string, string> = {
  multiply: "*",
  add: "+",
  subtract: "-",
  divide: "/",
};

function isInlinedEasyMathFloat(node: PromptNode): boolean {
  return (
    node.class_type === "easy mathFloat" &&
    typeof node.inputs.operation === "string" &&
    node.inputs.operation in INLINED_MATH_OPS &&
    "a" in node.inputs &&
    "b" in node.inputs
  );
}

function detectModelsAndPlugins(
  graph: PromptGraph,
  nodeIds: string[],
  sourcesCfg: SourcesConfig,
): { models: string[]; missingModels: string[]; plugins: string[] } {
  const knownModels = sourcesCfg.models ?? {};
  const byBasename = new Map<string, string[]>();
  for (const rel of Object.keys(knownModels)) {
    const base = path.posix.basename(rel);
    const list = byBasename.get(base) ?? [];
    list.push(rel);
    byBasename.set(base, list);
  }

  const models = new Set<string>();
  const missingModels = new Set<string>();
  const plugins = new Set<string>();

  for (const id of nodeIds) {
    const node = graph[id];
    if (!isInlinedEasyMathFloat(node)) {
      const plugin = KNOWN_NODE_PLUGINS[node.class_type];
      if (plugin) plugins.add(plugin);
    }

    for (const [field, value] of Object.entries(node.inputs)) {
      if (typeof value !== "string" || value.trim() === "") continue;
      const dirs = MODEL_FIELD_DIRS[field];
      if (!dirs) continue;
      const normalized = value.replace(/\\/g, "/");
      const base = path.posix.basename(normalized);

      // 1. Exact path match in sources.json
      let matched: string | undefined;
      if (normalized in knownModels) {
        matched = normalized;
      } else {
        // 2. Try <dir>/<normalized> or <dir>/<basename>
        for (const dir of dirs) {
          const cand1 = `${dir}/${normalized}`;
          const cand2 = `${dir}/${base}`;
          if (cand1 in knownModels) {
            matched = cand1;
            break;
          }
          if (cand2 in knownModels) {
            matched = cand2;
            break;
          }
        }
      }
      // 3. Fallback: unique basename match anywhere in sources.json
      if (!matched) {
        const candidates = byBasename.get(base) ?? [];
        if (candidates.length === 1) matched = candidates[0];
      }

      if (matched) {
        models.add(matched);
      } else {
        const guessed = normalized.includes("/") ? normalized : `${dirs[0]}/${normalized}`;
        models.add(guessed);
        missingModels.add(guessed);
      }
    }
  }

  return {
    models: [...models].sort(),
    missingModels: [...missingModels].sort(),
    plugins: [...plugins].sort(),
  };
}

/**
 * Compile a synced local workflow under `workflows/` into a self-describing
 * Python workflow script (`scripts/<source>.py`).
 */
export function compileWorkflow(sourceSpec: string, opts: CompileWorkflowOptions = {}): CompileWorkflowResult {
  const { graph, bindings, workflowName } = loadSyncedWorkflow(sourceSpec, opts.workflowsDir);
  const warnings: string[] = [];
  const scriptRel = workflowName.replace(/\.json$/i, ".py");
  const colabDir = opts.colabDir ?? DEFAULT_COLAB_DIR;
  const scriptsRoot = opts.scriptsDir ?? cwdScriptsDir();
  const scriptPath = pathIn(scriptsRoot, scriptRel);

  if (!opts.dryRun && !opts.force && fs.existsSync(scriptPath)) {
    throw new Error(`目标脚本已存在: ${scriptPath}（加 --force 可覆盖）`);
  }

  const sourcesPath = path.join(colabDir, "sources.json");
  const sourcesCfg: SourcesConfig = fs.existsSync(sourcesPath)
    ? (JSON.parse(fs.readFileSync(sourcesPath, "utf8")) as SourcesConfig)
    : { schema_version: 1, core: {}, plugins: {}, models: {}, workflows: {} };

  const ordered = reachableAndSorted(graph);
  const reachableSet = new Set(ordered);
  const unreachableImportant = Object.keys(graph)
    .filter(
      (id) =>
        !reachableSet.has(id) &&
        /^(MiniMaxH3DirectorRefine|MiniMaxH3Director|UNETLoader|LoraLoaderModelOnly|ManualSigmas)$/.test(
          graph[id].class_type,
        ),
    )
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  if (unreachableImportant.length > 0) {
    const preview = unreachableImportant
      .slice(0, 8)
      .map((id) => `${id} (${graph[id].class_type})`)
      .join(", ");
    const suffix = unreachableImportant.length > 8 ? ` 等共 ${unreachableImportant.length} 个` : "";
    warnings.push(`发现不可达节点（可能未连线，已跳过）: ${preview}${suffix}`);
  }
  const directorNodeId = ordered.find((id) => graph[id].class_type === "MiniMaxH3Director");
  const directorNode = directorNodeId ? graph[directorNodeId] : undefined;
  const directorTimelineRaw =
    directorNode && typeof directorNode.inputs.timeline_data === "string" ? directorNode.inputs.timeline_data : "";
  let directorBaseTimeline: Record<string, unknown> = {};
  if (directorTimelineRaw) {
    try {
      const parsed = JSON.parse(directorTimelineRaw);
      if (isPlainObject(parsed)) directorBaseTimeline = parsed;
    } catch {
      directorBaseTimeline = {};
    }
  }
  const directorTaskType =
    directorNode && typeof directorNode.inputs.task_type === "string"
      ? directorNode.inputs.task_type
      : "rv2v — 参考素材改视频(Reference Video Edit)";
  const directorIsVideoTimeline =
    Boolean(directorNode) &&
    (directorBaseTimeline.timelineMode === "video" || /^(rv2v|v2v|r2v)\b/i.test(directorTaskType));
  const isH3 =
    workflowName.startsWith("pi-H3/") ||
    workflowName.startsWith("minimax_h3/") ||
    workflowName.startsWith("minimax_h3_director/") ||
    Boolean(directorNode) ||
    ordered.some((id) => /^(MiniMaxH3|H3Upscale|H3VideoFit|OpenH3|pi-Flow)/i.test(graph[id].class_type));

  // Filter bindings to reachable nodes
  const activeBinding = (key: ParamKey): Binding | undefined => {
    const b = bindings[key];
    return b && reachableSet.has(b[0]) ? b : undefined;
  };

  // Collect media slot bindings (image1..10 or legacy image; video1..3)
  const imageSlots: Array<{ key: ParamKey; nodeId: string; field: string; index: number }> = [];
  for (const key of MEDIA_PARAMS.image) {
    const b = activeBinding(key);
    if (b) imageSlots.push({ key, nodeId: b[0], field: b[1], index: imageSlots.length });
  }
  if (imageSlots.length === 0) {
    const legacy = activeBinding("image");
    if (legacy) imageSlots.push({ key: "image", nodeId: legacy[0], field: legacy[1], index: 0 });
  }

  const videoSlots: Array<{ key: ParamKey; nodeId: string; field: string; index: number }> = [];
  for (const key of MEDIA_PARAMS.video) {
    const b = activeBinding(key);
    if (b) videoSlots.push({ key, nodeId: b[0], field: b[1], index: videoSlots.length });
  }

  if (MEDIA_PARAMS.audio.some((k) => Boolean(activeBinding(k)))) {
    warnings.push("检测到参考音频槽位（Colab script 规范目前仅支持 images/videos，请按需在脚本中手动补充）");
  }

  const mediaNodeMap = new Map<string, { kind: "images" | "videos"; index: number; varName: string; field: string }>();
  for (const slot of imageSlots) {
    mediaNodeMap.set(slot.nodeId, { kind: "images", index: slot.index, varName: `img_${slot.index}`, field: slot.field });
  }
  for (const slot of videoSlots) {
    mediaNodeMap.set(slot.nodeId, { kind: "videos", index: slot.index, varName: `vid_${slot.index}`, field: slot.field });
  }

  // Infer minimum required references: slots feeding regular (non-dotted) inputs are treated as required;
  // slots feeding dotted autogrow inputs (e.g. `images.image_1`) are optional.
  const inferMinRefs = (slots: typeof imageSlots): number => {
    let requiredCount = 0;
    for (const slot of slots) {
      let feedsAutogrow = false;
      let feedsRegular = false;
      for (const nid of ordered) {
        for (const [k, v] of Object.entries(graph[nid].inputs)) {
          if (isLink(v) && v[0] === slot.nodeId) {
            if (k.includes(".")) feedsAutogrow = true;
            else feedsRegular = true;
          }
        }
      }
      if (feedsRegular && !feedsAutogrow) requiredCount += 1;
    }
    return requiredCount;
  };

  // Map (nodeId, field) -> Python variable name for bound scalar / prompt / negative parameters
  const overrideMap = new Map<string, string>();
  const registerOverride = (binding: Binding | undefined, varName: string) => {
    if (binding) overrideMap.set(`${binding[0]}\0${binding[1]}`, varName);
  };

  const promptBinding = activeBinding("prompt");
  const negativeBinding = activeBinding("negative");
  registerOverride(promptBinding, "prompt");
  registerOverride(negativeBinding, "negative_prompt");

  const paramSpecs: Record<string, ScriptParamSpec> = {};
  const scalarDecls: Array<{ key: string; defaultVal: unknown }> = [];
  const declareParam = (key: string, spec: ScriptParamSpec, defaultVal: unknown) => {
    if (!(key in paramSpecs)) {
      paramSpecs[key] = spec;
      scalarDecls.push({ key, defaultVal });
    }
  };
  const bindNumericTarget = (nodeId: string, field: string, key: string, spec: ScriptParamSpec): boolean => {
    const node = graph[nodeId];
    if (!node || !(field in node.inputs)) return false;
    const rawVal = node.inputs[field];
    let targetNode = nodeId;
    let targetField = field;
    let literal: unknown = rawVal;
    if (isLink(rawVal)) {
      const upstream = graph[rawVal[0]];
      if (upstream && PRIMITIVE_NODES.has(upstream.class_type) && "value" in upstream.inputs && !isLink(upstream.inputs.value)) {
        targetNode = rawVal[0];
        targetField = "value";
        literal = upstream.inputs.value;
      } else if (reachableSet.has(rawVal[0])) {
        const mapKey = `${nodeId}\0${field}`;
        if (overrideMap.has(mapKey)) return false;
        declareParam(key, spec, null);
        overrideMap.set(mapKey, `(${key} if ${key} is not None else ${pyVar(rawVal[0])}[${rawVal[1]}])`);
        return true;
      } else {
        return false;
      }
    }
    if (typeof literal !== "number" || !Number.isFinite(literal)) return false;
    const mapKey = `${targetNode}\0${targetField}`;
    if (overrideMap.has(mapKey) && overrideMap.get(mapKey) !== key) return false;
    declareParam(key, spec, literal);
    overrideMap.set(mapKey, key);
    return true;
  };

  for (const key of SCALAR_PARAM_KEYS) {
    const b = activeBinding(key);
    if (!b) continue;
    const rawVal = graph[b[0]].inputs[b[1]];
    const defaultVal = typeof rawVal === "number" && Number.isFinite(rawVal) ? rawVal : key === "seed" ? 42 : 1;
    declareParam(key, defaultParamSpec(key, isH3), defaultVal);
    registerOverride(b, key);
  }

  // Auto-detect common 2-pass / upscale / split-step parameters so compiled scripts
  // read both 1st-pass and 2nd-pass settings directly from task.json without manual edits.
  const ksamplers = ordered.filter((id) => graph[id].class_type === "KSampler");
  if (ksamplers.length >= 2) {
    const second = ksamplers[1];
    bindNumericTarget(second, "steps", "refine_steps", { type: "integer", min: 1, max: 10000 });
    bindNumericTarget(second, "denoise", "refine_denoise", { type: "number", min: 0, max: 1 });
    const upscaleNode = ordered.find(
      (id) => graph[id].class_type === "LatentUpscaleBy" || graph[id].class_type === "ImageScaleBy",
    );
    if (upscaleNode) {
      bindNumericTarget(upscaleNode, "scale_by", "refine_scale", { type: "number", min: 1, max: 4 });
    }
  }

  const advSamplers = ordered.filter((id) => graph[id].class_type === "KSamplerAdvanced");
  if (advSamplers.length >= 2) {
    for (const id of advSamplers) {
      bindNumericTarget(id, "steps", "steps", { type: "integer", min: 2, max: 1000 });
      bindNumericTarget(id, "cfg", "cfg", { type: "number", min: 0, max: 30 });
    }
    bindNumericTarget(advSamplers[0], "end_at_step", "split_step", { type: "integer", min: 1, max: 1000 });
    bindNumericTarget(advSamplers[1], "start_at_step", "split_step", { type: "integer", min: 1, max: 1000 });
  }

  for (const id of ordered) {
    const ct = graph[id].class_type;
    if (ct === "MiniMaxH3DirectorRefine") {
      bindNumericTarget(id, "megapixels", "megapixels", { type: "number", min: 0.1, max: 16 });
      bindNumericTarget(id, "passes", "refine_passes", { type: "integer", min: 1, max: 4 });
      bindNumericTarget(id, "refine_passes", "refine_passes", { type: "integer", min: 1, max: 4 });
      bindNumericTarget(id, "denoise", "refine_denoise", { type: "number", min: 0.01, max: 1 });
      const sigmasLink = graph[id].inputs.sigmas;
      if (isLink(sigmasLink) && graph[sigmasLink[0]]?.class_type === "BasicScheduler") {
        bindNumericTarget(sigmasLink[0], "steps", "refine_steps", { type: "integer", min: 1, max: 100 });
        bindNumericTarget(sigmasLink[0], "denoise", "refine_denoise", { type: "number", min: 0.01, max: 1 });
      }
    } else if (ct === "OpenH3ICPrompt") {
      if ("caption" in graph[id].inputs) {
        overrideMap.set(`${id}\0caption`, "prompt");
      }
    } else if (ct === "OpenH3ICDraft" && directorNodeId) {
      if ("target_width" in graph[id].inputs) {
        overrideMap.set(`${id}\0target_width`, "_dir_width");
      }
      if ("target_height" in graph[id].inputs) {
        overrideMap.set(`${id}\0target_height`, "_dir_height");
      }
      if ("frame_count" in graph[id].inputs) {
        overrideMap.set(`${id}\0frame_count`, "_dir_total_frames");
      }
    } else if (ct === "H3UpscaleSizeLD") {
      bindNumericTarget(id, "megapixels", "megapixels", { type: "number", min: 0.05, max: 16 });
    } else if (ct === "MinimaxH3LatentUpscaler3D") {
      bindNumericTarget(id, "scale", "upscale_scale", { type: "number", min: 1, max: 4 });
    }
  }

  // Also detect InstafySize nodes even if width/height wasn't explicitly bound
  const instafySizeNodes = ordered.filter((id) => graph[id].class_type === "InstafySize");
  if (instafySizeNodes.length > 0) {
    const first = graph[instafySizeNodes[0]];
    declareParam("width", defaultParamSpec("width", isH3), Number(first.inputs.width) || 1024);
    declareParam("height", defaultParamSpec("height", isH3), Number(first.inputs.height) || 1024);
  }

  // Fallback auto-bind common 1st-pass width/height/seed/steps/cfg when workflow omitted instafy:* titles
  if (!("width" in paramSpecs) || !("height" in paramSpecs)) {
    const latentNode = ordered.find((id) =>
      /^(Empty.*Latent.*|Flux2Scheduler|LatentImage)$/i.test(graph[id].class_type) &&
      "width" in graph[id].inputs &&
      "height" in graph[id].inputs,
    );
    if (latentNode) {
      if (!("width" in paramSpecs)) bindNumericTarget(latentNode, "width", "width", defaultParamSpec("width", isH3));
      if (!("height" in paramSpecs)) bindNumericTarget(latentNode, "height", "height", defaultParamSpec("height", isH3));
    }
  }
  if (!("seed" in paramSpecs)) {
    const seedNode = ordered.find(
      (id) =>
        (graph[id].class_type === "KSampler" && "seed" in graph[id].inputs) ||
        (graph[id].class_type === "KSamplerAdvanced" && "noise_seed" in graph[id].inputs) ||
        (graph[id].class_type === "RandomNoise" && "noise_seed" in graph[id].inputs),
    );
    if (seedNode) {
      const seedField = "seed" in graph[seedNode].inputs ? "seed" : "noise_seed";
      bindNumericTarget(seedNode, seedField, "seed", defaultParamSpec("seed", isH3));
    }
  }
  if (ksamplers.length >= 1) {
    if (!("steps" in paramSpecs)) bindNumericTarget(ksamplers[0], "steps", "steps", defaultParamSpec("steps", isH3));
    if (!("cfg" in paramSpecs)) bindNumericTarget(ksamplers[0], "cfg", "cfg", defaultParamSpec("cfg", isH3));
  }

  if (directorNodeId && directorNode) {
    declareParam("width", defaultParamSpec("width", true), Number(directorNode.inputs.width) || 640);
    declareParam("height", defaultParamSpec("height", true), Number(directorNode.inputs.height) || 1152);
    declareParam("fps", defaultParamSpec("fps", true), Number(directorNode.inputs.frame_rate) || 24);
    declareParam("seconds", { type: "number", min: 0.1, max: 600 }, null);
    declareParam("max_segment_frames", { type: "integer", min: 39, max: 260 }, null);
    overrideMap.set(`${directorNodeId}\0width`, "_dir_width");
    overrideMap.set(`${directorNodeId}\0height`, "_dir_height");
    overrideMap.set(`${directorNodeId}\0ref_max_size`, "max(_dir_width, _dir_height)");
    overrideMap.set(`${directorNodeId}\0frame_rate`, "_dir_fps");
    overrideMap.set(`${directorNodeId}\0total_frames`, "_dir_total_frames");
    overrideMap.set(`${directorNodeId}\0timeline_data`, "_dir_timeline_json");
    overrideMap.set(`${directorNodeId}\0clear_vram_between_segments`, "True");
    overrideMap.set(`${directorNodeId}\0clear_vram_before_refine`, "True");
  }

  const { models, missingModels, plugins } = detectModelsAndPlugins(graph, ordered, sourcesCfg);

  const references = {
    images: {
      min: inferMinRefs(imageSlots),
      max: directorNode ? Math.max(imageSlots.length, 9) : imageSlots.length,
    },
    videos: {
      min: directorIsVideoTimeline ? Math.max(inferMinRefs(videoSlots), 1) : inferMinRefs(videoSlots),
      max: directorIsVideoTimeline ? Math.max(videoSlots.length, 3) : videoSlots.length,
    },
  };

  const specObj = {
    negative_prompt: Boolean(negativeBinding),
    params: paramSpecs,
    references,
    models,
    plugins,
  };

  // Build Python `run(ctx, params, refs)` body
  const lines: string[] = [
    `"""Script implementation of ${workflowName} (imported from ComfyUI workflow)."""`,
    "import json",
    ...(directorNode ? ["import shutil", "import subprocess", "from pathlib import Path"] : []),
    "",
    `NAME = ${JSON.stringify(workflowName)}`,
    `SPEC = json.loads(r"""`,
    JSON.stringify(specObj, null, 2),
    `""")`,
    ...(directorNode ? [DIRECTOR_HELPERS_PY] : []),
    "",
    "",
    "def run(ctx, params, refs):",
    "    ctx.prepare_comfy()",
    '    prompt = params["prompt"]',
    '    negative_prompt = params.get("negative_prompt", "")',
    '    ref_images = refs.get("images", [])',
    '    ref_videos = refs.get("videos", [])',
  ];

  for (const { key, defaultVal } of scalarDecls) {
    const cleanDefault = key === "seed" ? 42 : defaultVal;
    lines.push(`    ${key} = params.get(${JSON.stringify(key)}, ${pyLiteral(cleanDefault)})`);
  }

  if (directorNode) {
    const defaultTotalFrames = Number(directorNode.inputs.total_frames) || 124;
    lines.push("    _dir_staged_images = [ctx.stage_input(p, 'images', i) for i, p in enumerate(ref_images)]");
    lines.push("    _dir_staged_videos = [ctx.stage_input(p, 'videos', i) for i, p in enumerate(ref_videos)]");
    if (directorIsVideoTimeline) {
      lines.push("    if not _dir_staged_videos:");
      lines.push(`        raise ValueError(${JSON.stringify(`${workflowName} requires at least one reference video`)})`);
      lines.push("    _dir_video_meta = probe_video_meta(ref_videos[0])");
      lines.push("    _dir_fps = float(params.get('fps', _round_fps(_dir_video_meta['fps'])))");
      lines.push("    _dir_total_frames = max(5, min(_dir_video_meta['frame_count'], int(round(float(seconds) * _dir_fps)))) if seconds is not None else _dir_video_meta['frame_count']");
    } else {
      lines.push("    _dir_video_meta = probe_video_meta(ref_videos[0]) if ref_videos else None");
      lines.push("    _dir_fps = float(fps)");
      lines.push(`    _dir_total_frames = max(5, int(round(float(seconds) * _dir_fps))) if seconds is not None else (${defaultTotalFrames})`);
    }
    lines.push("    _dir_width = _snap_dim32(width)");
    lines.push("    _dir_height = _snap_dim32(height)");
    lines.push("    _dir_default_seg = 260");
    lines.push("    try:");
    lines.push("        import torch");
    lines.push("        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory <= 28 * (1024 ** 3):");
    lines.push("            _dir_default_seg = 124");
    lines.push("    except Exception:");
    lines.push("        pass");
    lines.push("    _dir_max_seg = int(max_segment_frames) if max_segment_frames is not None else _dir_default_seg");
    lines.push(
      `    _dir_timeline_json = json.dumps(build_director_timeline(${pyLiteral(directorBaseTimeline)}, ${pyLiteral(directorTaskType)}, prompt, _dir_width, _dir_height, _dir_fps, _dir_total_frames, _dir_staged_videos[0] if _dir_staged_videos else None, _dir_video_meta, _dir_staged_images, _dir_staged_videos[1:], max_segment_frames=_dir_max_seg), ensure_ascii=False)`,
    );
  }

  for (const slot of imageSlots) {
    lines.push(
      `    img_${slot.index} = ctx.stage_input(ref_images[${slot.index}], 'images', ${slot.index}) if len(ref_images) > ${slot.index} else None`,
    );
  }
  for (const slot of videoSlots) {
    lines.push(
      `    vid_${slot.index} = ctx.stage_input(ref_videos[${slot.index}], 'videos', ${slot.index}) if len(ref_videos) > ${slot.index} else None`,
    );
  }
  lines.push("");

  // Track nodes whose Python variable may be None (optional media loaders)
  const optionalNodes = new Set<string>();
  let seenSampler = false;
  let clearedSinceLastSampler = false;

  for (const id of ordered) {
    const node: PromptNode = graph[id];
    const v = pyVar(id);

    // Auto-insert VRAM cleanup between heavy stages (2nd model load, VAE decode, RIFE)
    if (
      seenSampler &&
      !clearedSinceLastSampler &&
      (MODEL_LOADER_NODES.has(node.class_type) ||
        node.class_type === "VAEDecode" ||
        node.class_type === "VAEDecodeTiled" ||
        node.class_type === "FrameInterpolationModelLoader")
    ) {
      lines.push("    ctx.clear_vram()");
      clearedSinceLastSampler = true;
    }

    // 1. InstafySize -> pure Python tuple (width, height)
    if (node.class_type === "InstafySize") {
      lines.push(`    ${v} = (width, height)`);
      continue;
    }

    // 2. Primitive nodes -> inline tuple
    if (PRIMITIVE_NODES.has(node.class_type) && "value" in node.inputs && !isLink(node.inputs.value)) {
      const override = overrideMap.get(`${id}\0value`);
      const expr = override ?? pyLiteral(node.inputs.value);
      lines.push(`    ${v} = (${expr},)`);
      continue;
    }

    // 2b. Inline `easy mathFloat` arithmetic to avoid depending on `comfyui-easy-use`
    if (isInlinedEasyMathFloat(node)) {
      const op = INLINED_MATH_OPS[node.inputs.operation as string];
      const aVal = node.inputs.a;
      const bVal = node.inputs.b;
      const aExpr = isLink(aVal) ? `${pyVar(aVal[0])}[${aVal[1]}]` : pyLiteral(aVal);
      const bExpr = isLink(bVal) ? `${pyVar(bVal[0])}[${bVal[1]}]` : pyLiteral(bVal);
      lines.push(`    ${v} = (float(${aExpr}) ${op} float(${bExpr}),)`);
      continue;
    }

    // 3. Optional media loader nodes
    const mediaSlot = mediaNodeMap.get(id);
    if (mediaSlot) {
      optionalNodes.add(id);
      lines.push(`    ${v} = None`);
      lines.push(`    if ${mediaSlot.varName} is not None:`);
      lines.push(`        ${v} = ctx.call_node(`);
      lines.push(`            ${JSON.stringify(node.class_type)},`);
      for (const [field, val] of Object.entries(node.inputs)) {
        const expr = field === mediaSlot.field ? mediaSlot.varName : isLink(val) ? `${pyVar(val[0])}[${val[1]}]` : pyLiteral(val);
        if (isPyIdentifier(field)) {
          lines.push(`            ${field}=${expr},`);
        } else {
          lines.push(`            **{${JSON.stringify(field)}: ${expr}},`);
        }
      }
      lines.push("        )");
      continue;
    }

    // 4. General ComfyUI node call
    const requiredPairs: Array<{ field: string; expr: string }> = [];
    const optionalPairs: Array<{ field: string; srcVar: string; expr: string }> = [];

    for (const [field, val] of Object.entries(node.inputs)) {
      const override = overrideMap.get(`${id}\0${field}`);
      if (override) {
        requiredPairs.push({ field, expr: override });
        continue;
      }
      if (isSaveNode(node.class_type) && field === "filename_prefix" && !isLink(val)) {
        requiredPairs.push({ field, expr: "ctx.prefix" });
        continue;
      }
      if (isLink(val)) {
        const srcVar = pyVar(val[0]);
        const expr = `${srcVar}[${val[1]}]`;
        if (optionalNodes.has(val[0])) {
          optionalPairs.push({ field, srcVar, expr });
        } else {
          requiredPairs.push({ field, expr });
        }
        continue;
      }
      requiredPairs.push({ field, expr: pyLiteral(val) });
    }

    // Emit OOM-safe helpers for VAEDecode and FrameInterpolate
    if (
      node.class_type === "VAEDecode" &&
      optionalPairs.length === 0 &&
      requiredPairs.some((p) => p.field === "samples") &&
      requiredPairs.some((p) => p.field === "vae")
    ) {
      const samplesExpr = requiredPairs.find((p) => p.field === "samples")!.expr;
      const vaeExpr = requiredPairs.find((p) => p.field === "vae")!.expr;
      lines.push(`    ${v} = ctx.vae_decode(${samplesExpr}, ${vaeExpr})`);
      continue;
    }

    if (
      node.class_type === "FrameInterpolate" &&
      optionalPairs.length === 0 &&
      requiredPairs.some((p) => p.field === "interp_model") &&
      requiredPairs.some((p) => p.field === "images")
    ) {
      const modelExpr = requiredPairs.find((p) => p.field === "interp_model")!.expr;
      const imagesExpr = requiredPairs.find((p) => p.field === "images")!.expr;
      const multExpr = requiredPairs.find((p) => p.field === "multiplier")?.expr ?? "2";
      lines.push(`    ${v} = (ctx.interpolate_chunked(${modelExpr}, ${imagesExpr}, multiplier=${multExpr}),)`);
      continue;
    }

    const needsDict =
      optionalPairs.length > 0 || requiredPairs.some((p) => !isPyIdentifier(p.field));

    if (needsDict) {
      lines.push("    args = {");
      for (const { field, expr } of requiredPairs) {
        lines.push(`        ${JSON.stringify(field)}: ${expr},`);
      }
      lines.push("    }");
      for (const { field, srcVar, expr } of optionalPairs) {
        lines.push(`    if ${srcVar} is not None:`);
        lines.push(`        args[${JSON.stringify(field)}] = ${expr}`);
      }
      lines.push(`    ${v} = ctx.call_node(${JSON.stringify(node.class_type)}, **args)`);
    } else if (requiredPairs.length === 0) {
      lines.push(`    ${v} = ctx.call_node(${JSON.stringify(node.class_type)})`);
    } else {
      lines.push(`    ${v} = ctx.call_node(`);
      lines.push(`        ${JSON.stringify(node.class_type)},`);
      for (const { field, expr } of requiredPairs) {
        lines.push(`        ${field}=${expr},`);
      }
      lines.push("    )");
    }

    if (node.class_type === "MiniMaxH3Director") {
      lines.push(
        `    ${v} = (_unwrap_director_images(${v}[0]), _unwrap_director_audio(${v}[1]), *${v}[2:]) if isinstance(${v}, (list, tuple)) and len(${v}) >= 2 else ${v}`,
      );
    }

    if (SAMPLER_NODES.has(node.class_type)) {
      seenSampler = true;
      clearedSinceLastSampler = false;
    }
  }

  lines.push("    return ctx.collect_outputs()");
  const code = lines.join("\n") + "\n";

  if (!opts.dryRun) {
    fs.mkdirSync(path.dirname(scriptPath), { recursive: true });
    fs.writeFileSync(scriptPath, code, "utf8");
    // Self-check that the written script parses cleanly via loadScriptCatalog / parseWorkflowScript
    try {
      parseWorkflowScript(scriptPath, scriptRel);
    } catch (err) {
      fs.rmSync(scriptPath, { force: true });
      throw err;
    }
  }

  return {
    workflow: workflowName,
    scriptPath,
    scriptRel,
    code,
    params: Object.keys(paramSpecs).sort(),
    references,
    models,
    missingModels,
    plugins,
    warnings,
  };
}

/**
 * Compile all synced local workflows under current `./workflows` into `./scripts`.
 * Existing scripts are skipped unless `opts.force` is true.
 */
export function compileAllWorkflows(opts: CompileWorkflowOptions = {}): CompileAllResult {
  const wfDir = opts.workflowsDir ?? workflowsDir();
  const scriptsRoot = opts.scriptsDir ?? cwdScriptsDir();
  const workflows = loadLocalWorkflows(wfDir);
  if (workflows.length === 0) {
    throw new Error(`在 ${wfDir} 下找不到可编译的工作流（请先运行 instafy sync）`);
  }
  const compiled: CompileWorkflowResult[] = [];
  const skipped: Array<{ workflow: string; scriptPath: string; reason: string }> = [];
  const failed: Array<{ workflow: string; error: string }> = [];

  for (const wf of workflows) {
    const spec = wf.source ?? `${wf.name}.json`;
    let workflowName: string;
    try {
      workflowName = normalizeWorkflowName(spec);
    } catch (err) {
      failed.push({ workflow: spec, error: (err as Error).message });
      continue;
    }
    const scriptRel = workflowName.replace(/\.json$/i, ".py");
    const scriptPath = pathIn(scriptsRoot, scriptRel);
    if (!opts.force && fs.existsSync(scriptPath)) {
      skipped.push({ workflow: workflowName, scriptPath, reason: "already exists (use --force to overwrite)" });
      continue;
    }
    try {
      compiled.push(compileWorkflow(spec, { ...opts, scriptsDir: scriptsRoot }));
    } catch (err) {
      failed.push({ workflow: workflowName, error: (err as Error).message });
    }
  }

  return { compiled, skipped, failed };
}
