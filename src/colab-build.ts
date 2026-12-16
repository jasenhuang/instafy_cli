/**
 * Pure TypeScript sync pipeline for Colab Task assets:
 *   - default (offline): validate colab/workflows/*.json + rebuild colab/task_catalog.json
 *   - --online: fetch raw ComfyUI canvases & /object_info via ComfyClient -> colab/workflows/*.json + task_catalog.json
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { ComfyClient } from "./client.js";
import { loadConfig, resolveBaseUrl } from "./config.js";
import { convertWorkflow, type NodeSchema as ConvertNodeSchema } from "./convert.js";
import {
  materializeTask,
  validateGraph,
  type Graph,
  type GraphBundle,
  type NodeSchema,
  type SourcesConfig,
  type TaskCatalog,
  type WorkflowMapping,
} from "./colab-package.js";

const NEUTRAL = "An origami bird moves gently in soft daylight, fixed camera, natural ambience.";

const MODEL_DIRS: Record<string, string[]> = {
  ckpt_name: ["checkpoints"],
  unet_name: ["diffusion_models", "unet"],
  vae_name: ["vae"],
  lora_name: ["loras"],
  adapter_name: ["loras"],
  latent_upscale_model: ["latent_upscale_models"],
  model_name: ["latent_upscale_models"],
  clip_name: ["text_encoders", "clip_vision"],
  clip_name1: ["text_encoders"],
  clip_name2: ["text_encoders"],
};

const FILE_FIELDS = new Set([
  "image",
  "file",
  "audio",
  "ckpt_name",
  "unet_name",
  "vae_name",
  "lora_name",
  "adapter_name",
  "model_name",
  "latent_upscale_model",
  "clip_name",
  "clip_name1",
  "clip_name2",
]);

export interface ObjectInfoEntry extends NodeSchema {
  python_module?: string;
}

export type ObjectInfo = Record<string, ObjectInfoEntry>;

export function convertRawWorkflow(rawInput: unknown, info: ObjectInfo, label = "<workflow>"): Graph {
  const raw = structuredClone(rawInput) as {
    nodes?: Array<Record<string, unknown>>;
    definitions?: { subgraphs?: Array<{ nodes?: Array<Record<string, unknown>> }> };
  };
  const nodes = [
    ...(raw.nodes ?? []),
    ...(raw.definitions?.subgraphs ?? []).flatMap((sub) => sub.nodes ?? []),
  ];
  for (const node of nodes) {
    const named = node.widgets_values_named as Record<string, unknown> | undefined;
    if (
      Array.isArray(node.widgets_values) &&
      node.widgets_values.length > 0 &&
      !named &&
      node.mode !== 2 &&
      node.mode !== 4
    ) {
      throw new Error(`${label}: ${String(node.id)} lacks named widgets; review positional mapping first`);
    }
    if (named) {
      node.widgets_values = Object.fromEntries(
        Object.entries(named).filter(([name]) => name !== "control_after_generate" && name !== "videopreview"),
      );
    }
  }
  const convertInfo = info as unknown as Record<string, ConvertNodeSchema>;
  const graph = convertWorkflow(raw, (type) => convertInfo[type], { objectInfo: convertInfo });
  return graph as unknown as Graph;
}

export function portableH3Graph(rel: string, cfg: SourcesConfig): Graph {
  const name = rel.includes("r2v") ? "pi_h3_r2v_dwd" : "pi_h3_i2v_dwd";
  const profile = cfg.workflows[name] as {
    models: string[];
    direction: string;
    mode: string;
  };
  const [model, clip, videoVae, audioVae, adapter, ...extra] = profile.models;
  const r2v = profile.direction === "r2v";
  const steppe = profile.mode === "steppe";
  const g: Graph = {};
  const add = (classType: string, inputs: Record<string, unknown>): [string, number] => {
    const id = String(Object.keys(g).length + 1);
    g[id] = { class_type: classType, inputs };
    return [id, 0];
  };

  let m = add("UNETLoader", { unet_name: path.posix.basename(model), weight_dtype: "default" });
  const clipOut = add("CLIPLoader", { clip_name: path.posix.basename(clip), type: "minimax", device: "default" });
  const vv = add("VAELoader", { vae_name: path.posix.basename(videoVae) });
  const av = add("VAELoader", { vae_name: path.posix.basename(audioVae) });
  m = add("Load LakonLab Adapter", { model: m, adapter_name: path.posix.basename(adapter), adapter_strength: 1.0 });
  m = add("MiniMaxH3SigmaShift", { model: m, shift_video: 12.0, shift_audio: 3.0 });
  const img = add("LoadImage", { image: "" });

  const condParams: Record<string, unknown> = {
    clip: clipOut,
    vae: vv,
    prompt: NEUTRAL,
    width: 864,
    height: 480,
    length: 124,
  };
  let conditioning: [string, number];
  if (r2v) {
    const vid = add("LoadVideo", { file: "" });
    const comp = add("GetVideoComponents", { video: vid });
    const fitted = add("H3VideoFit", { images: comp, mode: "trim tail (default)", max_frames: 124, fps: 24.0 });
    conditioning = add("MiniMaxH3ReferenceToVideo", {
      ...condParams,
      audio_vae: av,
      ref_image_size: "match",
      "ref_images.ref_image_0": img,
      "ref_videos.ref_video_0": fitted,
    });
  } else {
    conditioning = add("MiniMaxH3ImageToVideo", { first_frame: img, ...condParams });
  }

  const guider = add("BasicGuider", { model: m, conditioning });
  const noise = add("RandomNoise", { noise_seed: 42 });
  const sampler = add("KSamplerSelect", { sampler_name: "euler" });
  const sigmas = add("pi-Flow Scheduler", {
    model: m,
    steps: 2,
    min_raw_t: 0.0,
    max_raw_t: 0.93,
    final_step_size_scale: 0.6,
  });
  const sampled = add("SamplerCustomAdvanced", {
    noise,
    guider,
    sampler,
    sigmas,
    latent_image: [conditioning[0], 1],
  });
  const va = add("LTXVSeparateAVLatent", { av_latent: sampled });
  let framesOut: [string, number];
  if (steppe) {
    const sr = add("SteppeLoadUpscaler", {
      model_name: path.posix.basename(extra[0]),
      dtype: "auto",
      compile: false,
      h3_tiling: "tiled",
    });
    const latent = add("SteppeUpscaleLatent", {
      upscaler: sr,
      latent: va,
      spatial: true,
      temporal: false,
      hff: -1.0,
      guidance: 1.0,
      steps: 0,
      seed: 42,
    });
    framesOut = add("VAEDecodeTiled", {
      samples: latent,
      vae: vv,
      tile_size: 512,
      overlap: 64,
      temporal_size: 32,
      temporal_overlap: 8,
    });
  } else {
    framesOut = add("DWD Decode", { samples: sampled });
  }
  const audio = add("VAEDecodeAudio", { samples: [va[0], 1], vae: av });
  add("VHS_VideoCombine", {
    images: framesOut,
    audio,
    frame_rate: 24.0,
    loop_count: 0,
    filename_prefix: "novel_colab/test",
    format: "video/h264-mp4",
    pingpong: false,
    save_output: true,
  });
  return g;
}

export function sanitizeGraph(g: Graph, info: ObjectInfo, bindings: Record<string, [string, string]>): string[] {
  const negative = new Set<string>();
  if (bindings.negative) negative.add(`${bindings.negative[0]}\0${bindings.negative[1]}`);
  const changes: string[] = ["默认提示词、种子和素材名已清理；不复制 novel 的参考素材。"];

  for (const [nid, node] of Object.entries(g)) {
    const inputs = node.inputs;
    delete (node as Record<string, unknown>)._meta;
    if (node.class_type === "InstafySize") {
      const width = inputs.width;
      const height = inputs.height;
      const wid = `${nid}_width`;
      const hid = `${nid}_height`;
      g[wid] = { class_type: "PrimitiveInt", inputs: { value: width } };
      g[hid] = { class_type: "PrimitiveInt", inputs: { value: height } };
      for (const other of Object.values(g)) {
        for (const [key, value] of Object.entries(other.inputs)) {
          if (Array.isArray(value) && value.length === 2 && value[0] === nid) {
            other.inputs[key] = [value[1] === 0 ? wid : hid, 0];
          }
        }
      }
      delete g[nid];
      changes.push("InstafySize 已用两个内置 PrimitiveInt 替代，保留原宽高和连线。");
      continue;
    }

    const schema = info[node.class_type].input;
    const allowed = new Set([...Object.keys(schema.required ?? {}), ...Object.keys(schema.optional ?? {})]);
    for (const [key, value] of Object.entries(inputs)) {
      if (!allowed.has(key.split(".")[0]) && node.class_type !== "VHS_VideoCombine") {
        delete inputs[key];
        continue;
      }
      if (Array.isArray(value)) continue;
      if (key === "seed" || key === "noise_seed") {
        inputs[key] = 42;
      } else if (
        key === "text" ||
        key === "prompt" ||
        key === "global_prompt" ||
        key === "negative_prompt" ||
        ((node.class_type === "PrimitiveString" || node.class_type === "PrimitiveStringMultiline") && key === "value")
      ) {
        inputs[key] = negative.has(`${nid}\0${key}`) || key.includes("negative") ? "" : NEUTRAL;
      } else if (
        (key === "image" || key === "file" || key === "audio") &&
        (node.class_type === "LoadImage" || node.class_type === "LoadVideo" || node.class_type === "LoadAudio")
      ) {
        inputs[key] = "";
      } else if (key === "filename_prefix") {
        inputs[key] = "novel_colab/test";
      }
    }
    if (node.class_type === "VHS_VideoCombine") {
      delete inputs.videopreview;
    }
  }
  return [...new Set(changes)];
}

export function extractDependencies(
  g: Graph,
  cfg: SourcesConfig,
  info: ObjectInfo,
): Pick<GraphBundle, "models" | "nodes" | "missing_model_names" | "ambiguous_model_paths"> {
  const models = new Set<string>();
  const plugins = new Set<string>();
  const missing = new Set<string>();
  const ambiguous: Record<string, string[]> = {};

  for (const node of Object.values(g)) {
    const t = node.class_type;
    const matchedPlugins = Object.entries(cfg.plugins)
      .filter(([, spec]) => Array.isArray(spec.types) && (spec.types as string[]).includes(t))
      .map(([name]) => name);
    if (info[t]?.python_module?.startsWith("custom_nodes.")) {
      if (matchedPlugins.length !== 1) throw new Error(`Unmapped custom node: ${t}`);
      plugins.add(matchedPlugins[0]);
    } else if (matchedPlugins.length === 1) {
      plugins.add(matchedPlugins[0]);
    }
    for (const [key, value] of Object.entries(node.inputs)) {
      if (!(key in MODEL_DIRS) || typeof value !== "string" || !value) continue;
      const matches = Object.keys(cfg.models).filter(
        (name) => MODEL_DIRS[key].includes(name.split("/")[0]) && path.posix.basename(name) === value,
      );
      if (matches.length === 1) models.add(matches[0]);
      else if (matches.length === 0) missing.add(value);
      else ambiguous[value] = matches;
    }
  }

  return {
    models: [...models].sort(),
    nodes: [...plugins].sort(),
    missing_model_names: [...missing].sort(),
    ambiguous_model_paths: ambiguous,
  };
}

export function computeBlockers(bundle: GraphBundle, cfg: SourcesConfig): Record<string, unknown> {
  const raw: Record<string, unknown> = {
    model_sources: bundle.models.filter((n) => !cfg.models[n]?.sources?.length || !cfg.models[n]?.sha256),
    plugin_sources: bundle.nodes.filter((n) => !cfg.plugins[n]?.git || !cfg.plugins[n]?.ref),
    missing_model_names: bundle.missing_model_names ?? [],
    ambiguous_model_paths: bundle.ambiguous_model_paths ?? {},
  };
  const issues: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(raw)) {
    if ((Array.isArray(v) && v.length > 0) || (!Array.isArray(v) && Object.keys(v as object).length > 0)) {
      issues[k] = v;
    }
  }
  return issues;
}

function cleanSpec(spec: unknown[], field: string): unknown[] {
  const kind = spec[0];
  const meta =
    spec.length > 1 && spec[1] !== null && typeof spec[1] === "object" && !Array.isArray(spec[1])
      ? (spec[1] as Record<string, unknown>)
      : {};
  if (FILE_FIELDS.has(field)) return ["STRING"];
  const kept: Record<string, unknown> = {};
  for (const k of ["min", "max", "default", "forceInput"]) {
    if (k in meta) kept[k] = meta[k];
  }
  if (kind === "COMFY_DYNAMICCOMBO_V3") {
    const opts = Array.isArray(meta.options) ? (meta.options as Array<Record<string, unknown>>) : [];
    kept.options = opts.map((item) => ({
      key: item.key,
      inputs: cleanInputs((item.inputs ?? {}) as NodeSchema["input"]),
    }));
  }
  return Object.keys(kept).length > 0 ? [kind, kept] : [kind];
}

function cleanInputs(inputs: NodeSchema["input"]): NodeSchema["input"] {
  const out: NodeSchema["input"] = {};
  for (const group of ["required", "optional"] as const) {
    const fields = inputs[group];
    if (!fields) continue;
    const cleaned: Record<string, unknown[]> = {};
    for (const [name, spec] of Object.entries(fields)) {
      cleaned[name] = cleanSpec(spec, name);
    }
    out[group] = cleaned;
  }
  return out;
}

function findWorkflowFile(rel: string, dirs: string[]): string | undefined {
  for (const dir of dirs) {
    const candidate = path.join(dir, rel);
    if (fs.existsSync(candidate)) return candidate;
  }
  return undefined;
}

export function buildBindings(rel: string, graph: Graph, workflowsDirs: string | string[]): WorkflowMapping {
  const dirs = Array.isArray(workflowsDirs) ? workflowsDirs : [workflowsDirs];
  const local = findWorkflowFile(rel, dirs);
  const original: Record<string, [string, string]> = local
    ? (JSON.parse(fs.readFileSync(local, "utf8")).bindings ?? {})
    : {};
  let bindings: Record<string, [string, string][]> = {};
  for (const [rawKey, [rawNid, rawField]] of Object.entries(original)) {
    if (rawKey === "output" || rawKey.startsWith("image") || rawKey.startsWith("video") || rawKey.startsWith("audio")) {
      continue;
    }
    const key = rawKey === "negative" ? "negative_prompt" : rawKey;
    let nid = rawNid;
    let field = rawField;
    if (!(nid in graph) && `${nid}_${field}` in graph) {
      nid = `${nid}_${field}`;
      field = "value";
    }
    if (nid in graph && field in graph[nid].inputs) {
      bindings[key] = [[nid, field]];
    }
  }
  if (rel === "pony/pony_t2i.json") {
    bindings = {
      prompt: [["2", "text"]],
      negative_prompt: [["3", "text"]],
      width: [["4", "width"]],
      height: [["4", "height"]],
      seed: [
        ["5", "seed"],
        ["13", "seed"],
      ],
      steps: [["11", "value"]],
      cfg: [["10", "value"]],
    };
  }
  if (rel.startsWith("pi-H3/")) {
    const r2v = rel.includes("r2v");
    const nid = r2v ? "11" : "8";
    bindings = {
      prompt: [[nid, "prompt"]],
      width: [[nid, "width"]],
      height: [[nid, "height"]],
      frames: [[nid, "length"]],
      seed: [[r2v ? "13" : "10", "noise_seed"]],
    };
    if (r2v) bindings.frames.push(["10", "max_frames"]);
  }

  const references: { images: [string, string][]; videos: [string, string][] } = { images: [], videos: [] };
  for (const [kind, classType, field] of [
    ["images", "LoadImage", "image"],
    ["videos", "LoadVideo", "file"],
  ] as const) {
    const prefix = kind === "images" ? "image" : "video";
    for (let index = 1; index <= 16; index++) {
      const old = original[`${prefix}${index}`];
      if (old && old[0] in graph && graph[old[0]].class_type === classType) {
        references[kind].push([old[0], old[1]]);
      }
    }
    for (const [nid, node] of Object.entries(graph)) {
      if (node.class_type === classType && !references[kind].some(([id, f]) => id === nid && f === field)) {
        references[kind].push([nid, field]);
      }
    }
  }

  const stem = path.posix.basename(rel, path.posix.extname(rel));
  let minimum = {
    images: stem.endsWith("_i2v") || stem.endsWith("_i2i") || stem.endsWith("_image_edit") ? 1 : 0,
    videos: stem.endsWith("_v2v") ? 1 : 0,
  };
  if (rel === "pi-H3/pi_h3_r2v.json" || rel === "wan/wan_animate2_v2v.json") {
    minimum = { images: 1, videos: 1 };
  }
  return { bindings, references, minimum_references: minimum };
}

function listJsonFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) results.push(...listJsonFiles(full));
    else if (entry.name.endsWith(".json")) results.push(full);
  }
  return results.sort();
}

export function buildTaskCatalog(graphsDir: string, workflowsDirs: string | string[], info: ObjectInfo): TaskCatalog {
  const workflows: Record<string, WorkflowMapping> = {};
  const used = new Set<string>();
  const bundles = new Map<string, GraphBundle>();

  for (const file of listJsonFiles(graphsDir)) {
    const bundle: GraphBundle = JSON.parse(fs.readFileSync(file, "utf8"));
    bundles.set(bundle.profile, bundle);
    workflows[bundle.profile] = buildBindings(bundle.profile, bundle.graph, workflowsDirs);
    for (const node of Object.values(bundle.graph)) used.add(node.class_type);
  }

  const nodes: Record<string, NodeSchema> = {};
  for (const t of [...used].sort()) {
    if (!info[t]) {
      throw new Error(`Missing node schema for "${t}"; run with --online to fetch it from ComfyUI`);
    }
    nodes[t] = { input: cleanInputs(info[t].input), output: info[t].output };
  }

  for (const [rel, mapping] of Object.entries(workflows)) {
    const bundle = bundles.get(rel)!;
    const valid: Array<[number, number]> = [];
    for (let images = 0; images <= mapping.references.images.length; images++) {
      for (let videos = 0; videos <= mapping.references.videos.length; videos++) {
        const task = {
          id: "catalog-probe",
          workflow: rel,
          prompt: "Reference-count validation",
          references: {
            images: Array.from({ length: images }, (_, i) => `inputs/images/${String(i + 1).padStart(2, "0")}.png`),
            videos: Array.from({ length: videos }, (_, i) => `inputs/videos/${String(i + 1).padStart(2, "0")}.mp4`),
          },
        };
        try {
          materializeTask(task, bundle, mapping, nodes);
        } catch {
          continue;
        }
        valid.push([images, videos]);
      }
    }
    if (valid.length === 0) throw new Error(`No valid task reference combination: ${rel}`);
    mapping.minimum_references = {
      images: Math.min(...valid.map(([i]) => i)),
      videos: Math.min(...valid.map(([, v]) => v)),
    };
  }

  return { schema_version: 1, workflows, nodes };
}

export interface SyncColabClient {
  objectInfo(): Promise<Record<string, unknown>>;
  readUserData(filePath: string): Promise<Buffer>;
}

export interface SyncColabOptions {
  colabDir: string;
  workflowsDir?: string;
  workflowsDirs?: string[];
  online?: boolean;
  url?: string;
  remoteDir?: string;
  client?: SyncColabClient;
}

function normalizeRemoteDir(dir?: string): string {
  const raw = (dir ?? "").trim() || "workflows";
  const marker = "/user/default/";
  let rel = raw;
  const cut = raw.indexOf(marker);
  if (cut >= 0) rel = raw.slice(cut + marker.length);
  rel = rel.replace(/^~?\//, "").replace(/^\/+/, "").replace(/\/+$/, "");
  return rel || "workflows";
}

function structuralSchema(info: ObjectInfo): ObjectInfo {
  const copy: ObjectInfo = structuredClone(info);
  for (const spec of Object.values(copy)) {
    for (const group of Object.values(spec.input ?? {})) {
      if (!group) continue;
      for (const [key, field] of Object.entries(group)) {
        if (key in MODEL_DIRS && Array.isArray(field[0])) field[0] = "COMBO";
      }
    }
  }
  return copy;
}

export async function syncColabAssets(opts: SyncColabOptions): Promise<{ workflows: number; nodes: number }> {
  const graphsDir = path.join(opts.colabDir, "workflows");
  const workflowDirs = opts.workflowsDirs ?? (opts.workflowsDir ? [opts.workflowsDir] : []);
  const cfg: SourcesConfig = JSON.parse(fs.readFileSync(path.join(opts.colabDir, "sources.json"), "utf8"));
  const online = Boolean(opts.online || opts.url || opts.client);

  let client: SyncColabClient | undefined = opts.client;
  let info: ObjectInfo;
  if (online) {
    client ??= new ComfyClient(resolveBaseUrl(opts.url, process.env, loadConfig()));
    info = (await client.objectInfo()) as unknown as ObjectInfo;
  } else {
    const catalogPath = path.join(opts.colabDir, "task_catalog.json");
    if (!fs.existsSync(catalogPath)) {
      throw new Error("Missing colab/task_catalog.json; run with --online to fetch schema from ComfyUI");
    }
    info = (JSON.parse(fs.readFileSync(catalogPath, "utf8")) as TaskCatalog).nodes;
  }

  const structuralInfo = structuralSchema(info);
  const inventory = Object.entries(cfg.workflows)
    .filter(([, profile]) => profile.kind === "inventory")
    .map(([rel]) => rel);

  if (online) {
    const remoteDir = normalizeRemoteDir(opts.remoteDir);
    for (const rel of inventory) {
      const rawBytes = await client!.readUserData(`${remoteDir}/${rel}`);
      let g: Graph;
      let changes: string[];
      if (rel.startsWith("pi-H3/")) {
        g = portableH3Graph(rel, cfg);
        changes = [
          "默认提示词、种子和素材名已清理；不复制 novel 的参考素材。",
          ...(rel.includes("r2v") ? ["InstafySize 已用两个内置 PrimitiveInt 替代，保留原宽高和连线。"] : []),
          "使用已评审的两步 DWD 可移植链路（864×480、124 帧），不保留超分后 DWD 解码或附加 LoRA；Steppe 可通过公共脚本选择 pi_h3_i2v_steppe 或 pi_h3_r2v_steppe 配置。",
        ];
      } else {
        g = convertRawWorkflow(JSON.parse(rawBytes.toString("utf8")), info, rel);
        const localWf = findWorkflowFile(rel, workflowDirs);
        const bindings: Record<string, [string, string]> = localWf
          ? (JSON.parse(fs.readFileSync(localWf, "utf8")).bindings ?? {})
          : rel === "pony/pony_t2i.json"
            ? { negative: ["3", "text"] }
            : {};
        changes = sanitizeGraph(g, info, bindings);
      }
      validateGraph(g, structuralInfo);
      const deps = extractDependencies(g, cfg, info);
      const bundle = {
        profile: rel,
        graph: g,
        ...deps,
        changes,
        source_sha256: crypto.createHash("sha256").update(rawBytes).digest("hex"),
      };
      const graphTarget = path.join(graphsDir, rel);
      fs.mkdirSync(path.dirname(graphTarget), { recursive: true });
      fs.writeFileSync(graphTarget, JSON.stringify(bundle, null, 2) + "\n");

      const issues = computeBlockers(bundle, cfg);
      process.stdout.write(`${rel} ${Object.keys(issues).length > 0 ? "BLOCKED" : "READY_FOR_GPU_TEST"} ${JSON.stringify(bundle.nodes)}\n`);
    }
  } else {
    for (const rel of inventory) {
      const graphTarget = path.join(graphsDir, rel);
      if (!fs.existsSync(graphTarget)) {
        throw new Error(`Missing colab/workflows/${rel}; run with --online to fetch and generate it`);
      }
      const bundle: GraphBundle = JSON.parse(fs.readFileSync(graphTarget, "utf8"));
      validateGraph(bundle.graph, structuralInfo);
    }
  }

  const catalog = buildTaskCatalog(graphsDir, workflowDirs, info);
  fs.writeFileSync(path.join(opts.colabDir, "task_catalog.json"), JSON.stringify(catalog, null, 2) + "\n");
  const wfCount = Object.keys(catalog.workflows).length;
  const nodeCount = Object.keys(catalog.nodes).length;
  process.stdout.write(`Colab sync: ${wfCount} workflows, ${nodeCount} node schemas\n`);
  return { workflows: wfCount, nodes: nodeCount };
}
