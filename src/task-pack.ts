/**
 * Unified local task packer for portable ComfyUI task packages.
 *
 * Uses the exact same ZIP_STORED schema as `instafy colab pack`:
 *   task.json, graph.json, sources.json, manifest.json, inputs/{images,videos,audios,pose}/...
 * By default also bundles a zero-dependency standalone `run.py` so the user can
 * upload the archive to any ComfyUI host, unzip it, and run `python3 run.py`.
 * Pass `includeRunner: false` (--no-runner) to emit a pure-data Colab archive.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  MAX_PACKAGE_BYTES,
  PACKAGE_ALLOWED_EXTS,
  digestBuffer,
  digestFile,
  jsonBytes,
  loadPackage,
  loadScriptCatalog,
  packTask,
  pathIn,
  snapshotSources,
  validateIdentifier,
  type NormalizedTask,
  type SourcesConfig,
  type SourcesSnapshot,
  type TaskReferences,
} from "./colab-package.js";
import { writeStoredZip, type ZipWriteEntry } from "./colab-zip.js";
import {
  applyDirectorInputs,
  directorTaskKey,
  findDirectorNode,
  isVideoTimelineTask,
  usesDirectorTimeline,
} from "./director.js";
import { probeVideoFile, type VideoMeta } from "./video-probe.js";
import {
  MEDIA_KINDS,
  buildGraph,
  findWorkflow,
  mediaSlots,
  type MediaKind,
  type Params,
  type Workflow,
} from "./workflows.js";

const PKG_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DEFAULT_COLAB_DIR = path.join(PKG_ROOT, "colab");
export const STANDALONE_RUNNER_PATH = path.join(PKG_ROOT, "templates", "run.py");

export interface TaskMedia {
  images?: string[];
  videos?: string[];
  audios?: string[];
  pose?: string;
}

export interface PackWorkflowTaskInput {
  workflow: Workflow;
  outputPath: string;
  id?: string;
  prompt?: string;
  negative?: string;
  params?: {
    width?: number;
    height?: number;
    seed?: number;
    steps?: number;
    cfg?: number;
    seconds?: number;
    fps?: number;
  };
  media?: TaskMedia;
  /** Bundle standalone `run.py` so the unzipped archive can be executed directly (default: true). */
  includeRunner?: boolean;
  colabDir?: string;
  log?: (message: string) => void;
}

export interface PackWorkflowTaskResult {
  archivePath: string;
  task: NormalizedTask;
  seed?: number;
}

export function generateTaskId(workflowName: string): string {
  const cleaned = workflowName
    .replace(/\.json$/i, "")
    .replace(/[^A-Za-z0-9_-]+/g, "-")
    .replace(/^[^A-Za-z0-9]+|-+$/g, "")
    .slice(0, 48);
  const base = cleaned || "task";
  const suffix = crypto.randomBytes(4).toString("hex");
  return validateIdentifier(`${base}-${suffix}`);
}

function tryColabSourcesSnapshot(workflowRel: string, colabDir: string): SourcesSnapshot {
  const empty: SourcesSnapshot = { core: {}, plugins: {}, models: {} };
  try {
    const sourcesPath = path.join(colabDir, "sources.json");
    if (!fs.existsSync(sourcesPath)) return empty;
    const scripts = loadScriptCatalog(colabDir);
    const spec = scripts.workflows[workflowRel];
    if (!spec) return empty;
    const cfg = JSON.parse(fs.readFileSync(sourcesPath, "utf8")) as SourcesConfig;
    return snapshotSources({ models: spec.models, plugins: spec.plugins }, cfg);
  } catch {
    return empty;
  }
}

function assertLocalMediaFile(filePath: string, kind: "images" | "videos" | "audios" | "pose"): string {
  const resolved = path.resolve(filePath);
  if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile() || fs.statSync(resolved).size === 0) {
    throw new Error(`找不到或空的参考文件: ${filePath}`);
  }
  const suffix = path.extname(resolved).toLowerCase();
  if (!PACKAGE_ALLOWED_EXTS[kind].has(suffix)) {
    throw new Error(`不支持的 ${kind} 文件扩展名 "${suffix}": ${filePath}`);
  }
  return resolved;
}

/**
 * Pack a resolved instafy Workflow + CLI parameters + local media files into a
 * unified ZIP_STORED task package (Colab-aligned schema + optional standalone `run.py`).
 */
export async function packWorkflowTask(input: PackWorkflowTaskInput): Promise<PackWorkflowTaskResult> {
  const { workflow, outputPath, log } = input;
  const colabDir = input.colabDir ?? DEFAULT_COLAB_DIR;
  const includeRunner = input.includeRunner ?? true;
  const id = input.id ? validateIdentifier(input.id) : generateTaskId(workflow.name);
  const images = input.media?.images ?? [];
  const videos = input.media?.videos ?? [];
  const audios = input.media?.audios ?? [];
  const pose = input.media?.pose;

  const provided: Record<MediaKind, string[]> = { image: images, video: videos, audio: audios };
  const slots = mediaSlots(workflow);
  const mediaLabels: Record<MediaKind, string> = { image: "图", video: "视频", audio: "音频" };

  for (const media of MEDIA_KINDS) {
    const given = provided[media].length;
    const declared = slots[media].length;
    if (given > 0 && declared === 0) {
      throw new Error(`工作流 ${workflow.name} 不支持参考${mediaLabels[media]}`);
    }
    if (given > declared) {
      throw new Error(`工作流 ${workflow.name} 最多支持 ${declared} 个参考${mediaLabels[media]}，收到 ${given} 个`);
    }
  }
  if (pose && !workflow.bindings.pose) {
    throw new Error(`工作流 ${workflow.name} 不支持 --pose（未声明 instafy:pose 节点标题）`);
  }

  const directorMode = usesDirectorTimeline(workflow.graph);
  const directorRef = directorMode ? findDirectorNode(workflow.graph) : undefined;
  const directorTask = directorRef ? directorTaskKey(directorRef.node) : undefined;

  if (directorMode && directorTask && isVideoTimelineTask(directorTask) && videos.length === 0) {
    throw new Error(`工作流 ${workflow.name} 是 ${directorTask} 模式，请提供参考视频`);
  }

  // Stage normalized package entries (inputs/images/01.png, inputs/videos/01.mp4, ...)
  const mediaEntries = new Map<string, string>();
  const normalizedRefs: TaskReferences = { images: [], videos: [] };
  const resolvedPaths: Record<MediaKind, string[]> = { image: [], video: [], audio: [] };

  const kindMap: Array<[MediaKind, "images" | "videos" | "audios"]> = [
    ["image", "images"],
    ["video", "videos"],
    ["audio", "audios"],
  ];

  for (const [mediaKind, refKey] of kindMap) {
    const files = provided[mediaKind];
    const targetList: string[] = [];
    for (let i = 0; i < files.length; i++) {
      const resolved = assertLocalMediaFile(files[i], refKey);
      resolvedPaths[mediaKind].push(resolved);
      const suffix = path.extname(resolved).toLowerCase();
      const member = `inputs/${refKey}/${String(i + 1).padStart(2, "0")}${suffix}`;
      mediaEntries.set(member, resolved);
      targetList.push(member);
    }
    if (refKey === "images" || refKey === "videos") {
      normalizedRefs[refKey] = targetList;
    } else if (targetList.length > 0) {
      normalizedRefs.audios = targetList;
    }
  }

  let poseMember: string | undefined;
  if (workflow.bindings.pose) {
    if (pose) {
      const resolvedPose = assertLocalMediaFile(pose, "pose");
      if (resolvedPaths.video[0] && resolvedPose === resolvedPaths.video[0]) {
        poseMember = normalizedRefs.videos[0];
      } else {
        const suffix = path.extname(resolvedPose).toLowerCase();
        poseMember = `inputs/pose/01${suffix}`;
        mediaEntries.set(poseMember, resolvedPose);
      }
      normalizedRefs.pose = poseMember;
    } else if (normalizedRefs.videos[0]) {
      poseMember = normalizedRefs.videos[0];
      normalizedRefs.pose = poseMember;
    }
  }

  // Probe primary video header locally for Director v2v/rv2v workflows.
  const videoMetas: VideoMeta[] = [];
  if (directorMode && directorTask && isVideoTimelineTask(directorTask)) {
    for (const file of resolvedPaths.video.slice(0, 1)) {
      const meta = await probeVideoFile(file);
      videoMetas.push(meta);
      log?.(
        `解析参考视频 ${file}：${meta.width}×${meta.height}，${meta.fps.toFixed(2)} fps，${meta.frameCount} 帧（${meta.duration.toFixed(1)} 秒）`,
      );
    }
  }

  const seed =
    input.params?.seed ?? (workflow.bindings.seed ? Math.floor(Math.random() * 2 ** 32) : undefined);

  const boundParams: Params = {
    prompt: input.prompt,
    negative: input.negative,
    width: input.params?.width,
    height: input.params?.height,
    steps: input.params?.steps,
    cfg: input.params?.cfg,
    seed,
    seconds: input.params?.seconds,
    fps: input.params?.fps,
  };

  for (let i = 0; i < normalizedRefs.images.length; i++) {
    boundParams[slots.image[i]] = normalizedRefs.images[i];
  }
  for (let i = 0; i < normalizedRefs.videos.length; i++) {
    boundParams[slots.video[i]] = normalizedRefs.videos[i];
  }
  for (let i = 0; i < (normalizedRefs.audios ?? []).length; i++) {
    boundParams[slots.audio[i]] = normalizedRefs.audios![i];
  }
  if (poseMember) {
    boundParams.pose = poseMember;
  }

  const graph = buildGraph(workflow, boundParams);

  // Clear unused media loader slots to "" so `run.py` prunes them cleanly
  // (never falling back to stale default filenames embedded in workflow templates).
  const directorId = directorRef?.id;
  const unusedSlots = MEDIA_KINDS.flatMap((media) =>
    slots[media].slice(provided[media].length).filter((key) => Boolean(workflow.bindings[key])),
  );
  if (workflow.bindings.pose && !poseMember) {
    unusedSlots.push("pose");
  }
  for (const key of unusedSlots) {
    const binding = workflow.bindings[key];
    if (!binding || binding[0] === directorId) continue;
    const [nodeId, field] = binding;
    if (graph[nodeId]) {
      graph[nodeId].inputs[field] = "";
    }
  }

  if (directorMode) {
    applyDirectorInputs(graph, {
      prompt: input.prompt,
      width: input.params?.width,
      height: input.params?.height,
      fps: input.params?.fps,
      seconds: input.params?.seconds,
      images: normalizedRefs.images,
      videos: normalizedRefs.videos,
      videoMetas,
      audios: normalizedRefs.audios ?? [],
    });
  }

  const workflowRel = workflow.source ?? `${workflow.name}.json`;
  const taskParams: Record<string, number | string | boolean> = {};
  for (const [k, v] of Object.entries({
    width: input.params?.width,
    height: input.params?.height,
    steps: input.params?.steps,
    cfg: input.params?.cfg,
    seed,
    seconds: input.params?.seconds,
    fps: input.params?.fps,
  })) {
    if (v !== undefined) taskParams[k] = v;
  }

  const task: NormalizedTask = {
    schema_version: 1,
    id,
    workflow: workflowRel,
    prompt: input.prompt ?? "",
    negative_prompt: input.negative ?? "",
    references: normalizedRefs,
    params: taskParams,
  };

  const sources = tryColabSourcesSnapshot(workflowRel, colabDir);
  const payloads: Record<string, Buffer> = {
    "task.json": jsonBytes(task),
    "graph.json": jsonBytes(graph),
    "sources.json": jsonBytes(sources),
  };
  if (includeRunner) {
    payloads["run.py"] = fs.readFileSync(STANDALONE_RUNNER_PATH);
  }

  let totalBytes = Object.values(payloads).reduce((sum, b) => sum + b.length, 0);
  for (const filePath of mediaEntries.values()) totalBytes += fs.statSync(filePath).size;
  if (totalBytes > MAX_PACKAGE_BYTES) {
    throw new Error("任务包大小超过 2 GiB 安全上限");
  }

  const manifestFiles: Record<string, { bytes: number; sha256: string }> = {};
  for (const [name, data] of Object.entries(payloads)) {
    manifestFiles[name] = { bytes: data.length, sha256: digestBuffer(data) };
  }
  for (const [name, filePath] of mediaEntries.entries()) {
    manifestFiles[name] = { bytes: fs.statSync(filePath).size, sha256: digestFile(filePath) };
  }

  const entries: ZipWriteEntry[] = [
    ...Object.entries(payloads).map(([name, data]) => ({ name, data })),
    ...[...mediaEntries.entries()].map(([name, filePath]) => ({ name, filePath })),
    { name: "manifest.json", data: jsonBytes({ schema_version: 1, files: manifestFiles }) },
  ];

  const absOut = path.resolve(outputPath);
  fs.mkdirSync(path.dirname(absOut), { recursive: true });
  writeStoredZip(absOut, entries);
  try {
    loadPackage(absOut, undefined, { allowRunner: includeRunner });
  } catch (err) {
    fs.rmSync(absOut, { force: true });
    throw err;
  }

  return { archivePath: absOut, task, seed };
}

export interface PackTaskFileOptions {
  mode?: "graph" | "script";
  includeRunner?: boolean;
  colabDir?: string;
  log?: (message: string) => void;
}

/**
 * Pack a task.json file into a unified task archive.
 * - For `script` mode (or `script_only` workflows), delegates to `colab-package.ts#packTask`.
 * - For `graph` workflows present in `workflows/`, packs via `packWorkflowTask` (bundling `run.py` by default).
 * - If not found in `workflows/` but present in `colab/script_catalog.json`, packs as a Colab script package.
 */
export async function packTaskFile(
  taskJsonPath: string,
  outputPath: string,
  options: PackTaskFileOptions = {},
): Promise<string> {
  const absTask = path.resolve(taskJsonPath);
  const colabDir = options.colabDir ?? DEFAULT_COLAB_DIR;
  const includeRunner = options.includeRunner ?? true;
  const raw = JSON.parse(fs.readFileSync(absTask, "utf8")) as Record<string, unknown>;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("task.json 必须是 JSON 对象");
  }
  const workflowSpec = raw.workflow;
  if (typeof workflowSpec !== "string" || workflowSpec.trim() === "") {
    throw new Error("task.json 缺少 workflow 字段");
  }

  const scripts = loadScriptCatalog(colabDir);
  const scriptSpec = scripts.workflows[workflowSpec];
  const requestedMode = options.mode ?? (raw.execution as "graph" | "script" | undefined);
  const wantsScript = requestedMode === "script" || Boolean(scriptSpec?.script_only);

  const loadSources = (): SourcesConfig =>
    JSON.parse(fs.readFileSync(path.join(colabDir, "sources.json"), "utf8")) as SourcesConfig;

  if (wantsScript) {
    return packTask(absTask, outputPath, path.join(colabDir, "workflows"), loadSources(), scripts);
  }

  const novelWorkflow = findWorkflow(workflowSpec);
  if (novelWorkflow) {
    const taskDir = path.dirname(absTask);
    const rawRefs = (raw.references ?? {}) as Record<string, unknown>;
    const resolveRelList = (list: unknown): string[] => {
      if (list === undefined) return [];
      if (!Array.isArray(list)) throw new Error("references 列表格式错误");
      return list.map((item) => {
        if (typeof item !== "string" || item.length === 0 || path.isAbsolute(item)) {
          throw new Error("task.json 中的参考素材路径必须是相对路径");
        }
        return pathIn(taskDir, item);
      });
    };
    const poseRaw = rawRefs.pose;
    let posePath: string | undefined;
    if (poseRaw !== undefined) {
      if (typeof poseRaw !== "string" || poseRaw.length === 0 || path.isAbsolute(poseRaw)) {
        throw new Error("task.json 中的 references.pose 必须是相对路径");
      }
      posePath = pathIn(taskDir, poseRaw);
    }

    const rawParams = (raw.params ?? {}) as Record<string, unknown>;
    const numParam = (k: string): number | undefined => {
      const v = rawParams[k];
      if (v === undefined) return undefined;
      if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`参数 ${k} 必须是数字`);
      return v;
    };

    const result = await packWorkflowTask({
      workflow: novelWorkflow,
      outputPath,
      id: typeof raw.id === "string" ? raw.id : undefined,
      prompt: typeof raw.prompt === "string" ? raw.prompt : undefined,
      negative: typeof raw.negative_prompt === "string" ? raw.negative_prompt : undefined,
      params: {
        width: numParam("width"),
        height: numParam("height"),
        seed: numParam("seed"),
        steps: numParam("steps"),
        cfg: numParam("cfg"),
        seconds: numParam("seconds"),
        fps: numParam("fps"),
      },
      media: {
        images: resolveRelList(rawRefs.images),
        videos: resolveRelList(rawRefs.videos),
        audios: resolveRelList(rawRefs.audios),
        pose: posePath,
      },
      includeRunner,
      colabDir,
      log: options.log,
    });
    return result.archivePath;
  }

  if (workflowSpec in scripts.workflows) {
    return packTask(absTask, outputPath, path.join(colabDir, "workflows"), loadSources(), scripts);
  }

  throw new Error(`找不到工作流 "${workflowSpec}"（本地 workflows/ 和 colab/ 中均不存在）`);
}
