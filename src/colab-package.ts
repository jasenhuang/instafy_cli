/**
 * Portable Colab task packages: data and reference media only, never models or secrets.
 * Pure TypeScript equivalent of colab/runtime/task_package.py + validate_graph.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { readZip, writeStoredZip, type ZipWriteEntry } from "./colab-zip.js";

export const MAX_PACKAGE_BYTES = 2 * 1024 ** 3;
const MAX_METADATA_BYTES = 2 * 1024 ** 2;
const TASK_KEYS = new Set([
  "schema_version", "id", "workflow", "prompt", "negative_prompt", "references", "params",
  "execution", "script", "script_sha256",
]);
const ALLOWED_EXTS: Record<"images" | "videos", Set<string>> = {
  images: new Set([".png", ".jpg", ".jpeg", ".webp", ".bmp"]),
  videos: new Set([".mp4", ".mov", ".webm", ".mkv", ".avi"]),
};
const GIT_FIELDS = new Set(["git", "ref", "commit", "tag", "sparse", "requirements_subdir"]);

export type GraphNode = { class_type: string; inputs: Record<string, unknown> };
export type Graph = Record<string, GraphNode>;

export interface NodeSchema {
  input: {
    required?: Record<string, unknown[]>;
    optional?: Record<string, unknown[]>;
  };
  output?: string[];
}

export interface WorkflowMapping {
  bindings: Record<string, [string, string][]>;
  references: { images: [string, string][]; videos: [string, string][] };
  minimum_references: { images: number; videos: number };
}

export type ExecutionMode = "graph" | "script";

export interface ScriptParamSpec {
  type: "number" | "integer" | "string" | "boolean";
  min?: number;
  max?: number;
  multiple_of?: number;
  remainder?: number;
}

export interface ScriptWorkflow {
  script: string;
  script_sha256: string;
  negative_prompt?: boolean;
  params: Record<string, ScriptParamSpec>;
  references: {
    images: { min: number; max: number };
    videos: { min: number; max: number };
  };
  models: string[];
  plugins: string[];
}

export interface ScriptCatalog {
  schema_version: number;
  workflows: Record<string, ScriptWorkflow>;
}

export interface TaskCatalog {
  schema_version: number;
  workflows: Record<string, WorkflowMapping>;
  nodes: Record<string, NodeSchema>;
}

export interface GraphBundle {
  profile: string;
  graph: Graph;
  models: string[];
  nodes: string[];
  missing_model_names?: string[];
  ambiguous_model_paths?: Record<string, unknown>;
}

export interface SourcesConfig {
  schema_version: number;
  core: Record<string, unknown>;
  plugins: Record<string, Record<string, unknown>>;
  models: Record<string, { bytes: number; sha256: string | null; sources?: unknown[] }>;
  workflows: Record<string, Record<string, unknown>>;
}

export interface NormalizedTask {
  schema_version: number;
  id: string;
  workflow: string;
  prompt: string;
  negative_prompt: string;
  references: { images: string[]; videos: string[] };
  params: Record<string, number>;
  execution?: "script";
  script?: string;
  script_sha256?: string;
}

export interface SourcesSnapshot {
  core: Record<string, unknown>;
  plugins: Record<string, Record<string, unknown>>;
  models: Record<string, { bytes: number; sha256: string }>;
}

export interface LoadedPackage {
  task: NormalizedTask;
  graph?: Graph;
  sources: SourcesSnapshot;
  manifest: { schema_version: number; files: Record<string, { bytes: number; sha256: string }> };
}

export function loadScriptCatalog(colabDir: string): ScriptCatalog {
  const catalogPath = path.join(colabDir, "script_catalog.json");
  if (!fs.existsSync(catalogPath)) return { schema_version: 1, workflows: {} };
  const value = JSON.parse(fs.readFileSync(catalogPath, "utf8")) as ScriptCatalog;
  if (!isPlainObject(value) || value.schema_version !== 1 || !isPlainObject(value.workflows)) {
    throw new Error("Invalid colab/script_catalog.json");
  }
  return value;
}

export function pathIn(base: string, name: string): string {
  const resolvedBase = path.resolve(base);
  const target = path.resolve(resolvedBase, name);
  const rel = path.relative(resolvedBase, target);
  if (rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(`Path outside target directory: ${name}`);
  }
  return target;
}

export function digestBuffer(data: Buffer): string {
  return crypto.createHash("sha256").update(data).digest("hex");
}

export function digestFile(filePath: string): string {
  const hash = crypto.createHash("sha256");
  const fd = fs.openSync(filePath, "r");
  const chunk = Buffer.allocUnsafe(8 * 1024 * 1024);
  try {
    let bytesRead: number;
    while ((bytesRead = fs.readSync(fd, chunk, 0, chunk.length, null)) > 0) {
      hash.update(chunk.subarray(0, bytesRead));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest("hex");
}

function sortKeysDeep(value: unknown): unknown {
  if (typeof value === "number" && !Number.isFinite(value)) {
    throw new Error("Non-finite numbers are not allowed in JSON");
  }
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      out[key] = sortKeysDeep((value as Record<string, unknown>)[key]);
    }
    return out;
  }
  return value;
}

export function jsonBytes(value: unknown): Buffer {
  return Buffer.from(JSON.stringify(sortKeysDeep(value), null, 2) + "\n", "utf8");
}

export function deepEqual(a: unknown, b: unknown): boolean {
  return jsonBytes(a).equals(jsonBytes(b));
}

export function validateIdentifier(value: unknown): string {
  if (typeof value !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(value)) {
    throw new Error("Task id must use 1-64 ASCII letters, digits, underscores or hyphens");
  }
  return value;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isLink(value: unknown): value is [string, number] {
  return Array.isArray(value) && value.length === 2 && typeof value[0] === "string" && Number.isInteger(value[1]);
}

export function validateGraph(graph: Graph, info: Record<string, NodeSchema>): void {
  const errors: string[] = [];
  for (const [nid, node] of Object.entries(graph)) {
    const schema = info[node.class_type];
    if (!schema) {
      errors.push(`${nid}: unregistered ${node.class_type}`);
      continue;
    }
    const inputs = node.inputs;
    const check = (group: Record<string, unknown[]> | undefined, prefix = "", required = true) => {
      if (!group) return;
      for (const [name, spec] of Object.entries(group)) {
        const key = prefix + name;
        const kind = spec[0];
        const meta = spec.length > 1 && isPlainObject(spec[1]) ? spec[1] : {};
        if (!(key in inputs)) {
          if (required && kind !== "COMFY_AUTOGROW_V3" && kind !== "BDGROUP") {
            errors.push(`${nid}.${key}: missing required input`);
          }
          continue;
        }
        const value = inputs[key];
        if (isLink(value)) {
          const target = graph[value[0]];
          const outputs = target ? info[target.class_type]?.output ?? [] : [];
          if (!target || value[1] < 0 || value[1] >= outputs.length) {
            errors.push(`${nid}.${key}: invalid link ${JSON.stringify(value)}`);
          }
          continue;
        }
        if (kind === "COMFY_DYNAMICCOMBO_V3") {
          const options = Array.isArray(meta.options) ? (meta.options as Record<string, unknown>[]) : [];
          const option = options.find((o) => o.key === value);
          if (!option) {
            errors.push(`${nid}.${key}: invalid dynamic option ${JSON.stringify(value)}`);
          } else {
            const optInputs = isPlainObject(option.inputs) ? option.inputs : {};
            check(optInputs.required as Record<string, unknown[]> | undefined, `${key}.`, true);
            check(optInputs.optional as Record<string, unknown[]> | undefined, `${key}.`, false);
          }
        } else if (kind === "INT" && (typeof value !== "number" || !Number.isInteger(value))) {
          errors.push(`${nid}.${key}: expected INT`);
        } else if (kind === "FLOAT" && (typeof value !== "number" || !Number.isFinite(value))) {
          errors.push(`${nid}.${key}: expected FLOAT`);
        } else if (kind === "BOOLEAN" && typeof value !== "boolean") {
          errors.push(`${nid}.${key}: expected BOOLEAN`);
        } else if (kind === "STRING" && typeof value !== "string") {
          errors.push(`${nid}.${key}: expected STRING`);
        } else if (Array.isArray(kind) && name !== "image" && name !== "file" && name !== "audio" && !kind.includes(value)) {
          errors.push(`${nid}.${key}: invalid choice ${JSON.stringify(value)}`);
        }
      }
    };
    check(schema.input?.required, "", true);
    check(schema.input?.optional, "", false);
    for (const [key, value] of Object.entries(inputs)) {
      if (isLink(value) && !(value[0] in graph)) {
        errors.push(`${nid}.${key}: dangling link`);
      }
    }
  }
  if (errors.length > 0) {
    throw new Error("Graph validation failed:\n" + errors.join("\n"));
  }
}

export function snapshotSources(bundle: GraphBundle, cfg: SourcesConfig): SourcesSnapshot {
  if ((bundle.missing_model_names?.length ?? 0) > 0 || Object.keys(bundle.ambiguous_model_paths ?? {}).length > 0) {
    throw new Error("Workflow has unresolved model names or ambiguous paths");
  }
  const gitSpec = (spec: Record<string, unknown>): Record<string, unknown> => {
    const value: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(spec)) {
      if (GIT_FIELDS.has(key)) value[key] = structuredClone(item);
    }
    let url: URL;
    try {
      url = new URL(typeof value.git === "string" ? value.git : "");
    } catch {
      throw new Error("Package Git sources must be HTTPS GitHub URLs without credentials or query strings");
    }
    if (
      url.protocol !== "https:" ||
      url.hostname !== "github.com" ||
      url.username ||
      url.password ||
      url.search ||
      url.hash
    ) {
      throw new Error("Package Git sources must be HTTPS GitHub URLs without credentials or query strings");
    }
    const rev = typeof value.commit === "string" ? value.commit : typeof value.ref === "string" ? value.ref : "";
    if (!/^[0-9a-f]{40}$/.test(rev)) {
      throw new Error("Package Git sources require pinned commits");
    }
    return value;
  };

  const plugins: Record<string, Record<string, unknown>> = {};
  for (const name of bundle.nodes) {
    const spec = cfg.plugins[name];
    if (!spec || typeof spec.git !== "string" || typeof spec.ref !== "string" || !/^[0-9a-f]{40}$/.test(spec.ref)) {
      throw new Error(`Plugin needs a pinned Git commit: ${name}`);
    }
    plugins[name] = gitSpec(spec);
  }

  const models: Record<string, { bytes: number; sha256: string }> = {};
  for (const name of bundle.models) {
    const spec = cfg.models[name];
    if (!spec || typeof spec.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(spec.sha256) || !(spec.bytes > 0)) {
      throw new Error(`Model needs exact size and SHA-256: ${name}`);
    }
    models[name] = { bytes: spec.bytes, sha256: spec.sha256 };
  }

  return { core: gitSpec(cfg.core), plugins, models };
}

export function materializeTask(
  rawTask: unknown,
  bundle: GraphBundle,
  mapping: WorkflowMapping,
  nodes: Record<string, NodeSchema>,
): [NormalizedTask, Graph] {
  if (!isPlainObject(rawTask) || Object.keys(rawTask).some((k) => !TASK_KEYS.has(k))) {
    throw new Error("Unknown task fields; credentials must not be placed in task data");
  }
  const schemaVersion = rawTask.schema_version ?? 1;
  if (typeof schemaVersion !== "number" || !Number.isInteger(schemaVersion) || schemaVersion !== 1) {
    throw new Error("Unsupported task schema");
  }
  if (rawTask.execution !== undefined && rawTask.execution !== "graph") {
    throw new Error("Graph workflow cannot use execution mode " + JSON.stringify(rawTask.execution));
  }
  const id = validateIdentifier(rawTask.id);
  if (rawTask.workflow !== bundle.profile) {
    throw new Error("Workflow does not match the task template");
  }
  if (typeof rawTask.prompt !== "string" || rawTask.prompt.trim() === "") {
    throw new Error("A non-empty prompt is required");
  }
  const negative = rawTask.negative_prompt ?? "";
  if (typeof negative !== "string") {
    throw new Error("negative_prompt must be a string");
  }
  const rawParams = rawTask.params ?? {};
  const rawRefs = rawTask.references ?? {};
  if (
    !isPlainObject(rawParams) ||
    !isPlainObject(rawRefs) ||
    Object.keys(rawRefs).some((k) => k !== "images" && k !== "videos")
  ) {
    throw new Error("Invalid params or references");
  }

  const refs: { images: string[]; videos: string[] } = { images: [], videos: [] };
  for (const kind of ["images", "videos"] as const) {
    const values = rawRefs[kind] ?? [];
    if (!Array.isArray(values) || values.some((v) => typeof v !== "string" || v.length === 0)) {
      throw new Error("References must be lists of non-empty file paths");
    }
    if (values.length < (mapping.minimum_references?.[kind] ?? 0)) {
      throw new Error(`Workflow requires reference ${kind}`);
    }
    refs[kind] = [...values];
  }

  const bindings = mapping.bindings;
  const unsupported = Object.keys(rawParams)
    .filter((k) => !(k in bindings) || k === "prompt" || k === "negative_prompt")
    .sort();
  if (unsupported.length > 0) {
    throw new Error(`Unsupported workflow parameters: ${JSON.stringify(unsupported)}`);
  }

  const params: Record<string, number> = {};
  const g: Graph = structuredClone(bundle.graph);
  const values: Record<string, unknown> = { prompt: rawTask.prompt, ...rawParams };
  if ("negative_prompt" in bindings || negative) {
    values.negative_prompt = negative;
  }

  const intKeys = new Set(["seed", "steps", "frames", "width", "height"]);
  const posKeys = new Set(["steps", "frames", "width", "height", "fps", "seconds"]);

  for (const [key, value] of Object.entries(values)) {
    if (!(key in bindings)) {
      throw new Error(`Workflow does not support ${key}`);
    }
    if (key in rawParams) {
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new Error(`${key} must be a finite number`);
      }
      if (intKeys.has(key) && !Number.isInteger(value)) {
        throw new Error(`${key} must be an integer`);
      }
      if ((posKeys.has(key) && value <= 0) || (key === "seed" && (value < 0 || value >= 2 ** 64))) {
        throw new Error(`Invalid ${key}`);
      }
      if ((key === "width" || key === "height") && (value < 32 || value > 8192 || value % 8 !== 0)) {
        throw new Error("Image dimensions must be multiples of 8 between 32 and 8192");
      }
      params[key] = value;
    }
    for (const [nid, field] of bindings[key]) {
      const schema = nodes[g[nid].class_type].input;
      const spec = schema.required?.[field] ?? schema.optional?.[field];
      if (spec && spec.length > 1 && isPlainObject(spec[1]) && typeof value === "number") {
        const meta = spec[1];
        if (
          (typeof meta.min === "number" && value < meta.min) ||
          (typeof meta.max === "number" && value > meta.max)
        ) {
          throw new Error(`${key} is outside the node input range`);
        }
      }
      g[nid].inputs[field] = value;
    }
  }

  const workflowName = rawTask.workflow;
  const h3 = workflowName.startsWith("pi-H3/") || workflowName.startsWith("minimax_h3/");
  if (h3 && (("width" in params && params.width % 32 !== 0) || ("height" in params && params.height % 32 !== 0))) {
    throw new Error("MiniMax H3 dimensions must be multiples of 32");
  }
  if (h3 && "fps" in params && params.fps !== 24) {
    throw new Error("These MiniMax H3 task templates require 24 fps");
  }
  if (
    workflowName.startsWith("pi-H3/") &&
    "frames" in params &&
    !(params.frames >= 124 && params.frames <= 362 && params.frames % 17 === 5)
  ) {
    throw new Error("H3 frames must be 17k+5 in the 124-362 range");
  }

  const omitted = new Set<string>();
  for (const kind of ["images", "videos"] as const) {
    const slots = mapping.references[kind];
    const list = refs[kind];
    if (list.length > slots.length) {
      throw new Error(`Workflow accepts at most ${slots.length} ${kind}`);
    }
    for (let i = 0; i < slots.length; i++) {
      const [nid, field] = slots[i];
      if (i < list.length) g[nid].inputs[field] = list[i];
      else omitted.add(nid);
    }
  }
  for (const nid of omitted) delete g[nid];
  for (const node of Object.values(g)) {
    for (const [key, value] of Object.entries(node.inputs)) {
      if (isLink(value) && omitted.has(value[0])) {
        delete node.inputs[key];
      }
    }
  }

  validateGraph(g, nodes);

  const normalized: NormalizedTask = {
    schema_version: 1,
    id,
    workflow: workflowName,
    prompt: rawTask.prompt,
    negative_prompt: negative,
    references: refs,
    params,
  };
  return [normalized, g];
}


export function materializeScriptTask(
  rawTask: unknown,
  workflow: string,
  spec: ScriptWorkflow,
): NormalizedTask {
  if (!isPlainObject(rawTask) || Object.keys(rawTask).some((k) => !TASK_KEYS.has(k))) {
    throw new Error("Unknown task fields; credentials must not be placed in task data");
  }
  const schemaVersion = rawTask.schema_version ?? 1;
  if (typeof schemaVersion !== "number" || !Number.isInteger(schemaVersion) || schemaVersion !== 1) {
    throw new Error("Unsupported task schema");
  }
  const id = validateIdentifier(rawTask.id);
  if (rawTask.workflow !== workflow) {
    throw new Error("Workflow does not match the task template");
  }
  if (typeof rawTask.prompt !== "string" || rawTask.prompt.trim() === "") {
    throw new Error("A non-empty prompt is required");
  }
  const negative = rawTask.negative_prompt ?? "";
  if (typeof negative !== "string") {
    throw new Error("negative_prompt must be a string");
  }
  if (negative !== "" && !spec.negative_prompt) {
    throw new Error("Workflow does not support negative_prompt");
  }
  const rawParams = rawTask.params ?? {};
  const rawRefs = rawTask.references ?? {};
  if (
    !isPlainObject(rawParams) ||
    !isPlainObject(rawRefs) ||
    Object.keys(rawRefs).some((k) => k !== "images" && k !== "videos")
  ) {
    throw new Error("Invalid params or references");
  }
  const refs: { images: string[]; videos: string[] } = { images: [], videos: [] };
  for (const kind of ["images", "videos"] as const) {
    const values = rawRefs[kind] ?? [];
    if (!Array.isArray(values) || values.some((v) => typeof v !== "string" || v.length === 0)) {
      throw new Error("References must be lists of non-empty file paths");
    }
    const limits = spec.references[kind];
    if (values.length < limits.min) {
      throw new Error(`Workflow requires reference ${kind}`);
    }
    if (values.length > limits.max) {
      throw new Error(`Workflow accepts at most ${limits.max} ${kind}`);
    }
    refs[kind] = [...values];
  }
  const unsupported = Object.keys(rawParams)
    .filter((k) => !(k in spec.params))
    .sort();
  if (unsupported.length > 0) {
    throw new Error(`Unsupported workflow parameters: ${JSON.stringify(unsupported)}`);
  }
  const params: Record<string, number> = {};
  for (const [key, value] of Object.entries(rawParams)) {
    const schema = spec.params[key];
    if (schema.type === "string") {
      if (typeof value !== "string") throw new Error(`${key} must be a string`);
      continue;
    }
    if (schema.type === "boolean") {
      if (typeof value !== "boolean") throw new Error(`${key} must be a boolean`);
      continue;
    }
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new Error(`${key} must be a finite number`);
    }
    if (schema.type === "integer" && !Number.isInteger(value)) {
      throw new Error(`${key} must be an integer`);
    }
    if ((schema.min !== undefined && value < schema.min) || (schema.max !== undefined && value > schema.max)) {
      throw new Error(`${key} is outside the supported range`);
    }
    if (schema.multiple_of !== undefined) {
      const remainder = schema.remainder ?? 0;
      if ((value - remainder) % schema.multiple_of !== 0) {
        throw new Error(
          schema.remainder === undefined
            ? `${key} must be a multiple of ${schema.multiple_of}`
            : `${key} must agree with ${schema.multiple_of}k+${schema.remainder}`,
        );
      }
    }
    params[key] = value;
  }
  return {
    schema_version: 1,
    id,
    workflow,
    prompt: rawTask.prompt,
    negative_prompt: negative,
    references: refs,
    params,
    execution: "script",
    script: `workflows/${spec.script}`,
    script_sha256: spec.script_sha256,
  };
}

export interface PackTaskOptions {
  mode?: ExecutionMode;
  colabDir?: string;
  scripts?: ScriptCatalog;
}

export function packTask(
  taskPath: string,
  outputPath: string,
  graphsDir: string,
  cfg: SourcesConfig,
  catalog: TaskCatalog,
  options: PackTaskOptions = {},
): string {
  const absTask = path.resolve(taskPath);
  const absOut = path.resolve(outputPath);
  const rawTask: unknown = JSON.parse(fs.readFileSync(absTask, "utf8"));
  if (!isPlainObject(rawTask) || (rawTask.references !== undefined && !isPlainObject(rawTask.references))) {
    throw new Error("Task and references must be JSON objects");
  }
  if ("script" in rawTask || "script_sha256" in rawTask) {
    throw new Error("Task must not specify script fields; the packer fills them from script_catalog.json");
  }
  const workflow = rawTask.workflow;
  if (typeof workflow !== "string" || !(workflow in catalog.workflows)) {
    throw new Error("Unknown workflow");
  }
  const colabDir = options.colabDir ?? path.dirname(path.resolve(graphsDir));
  const scripts = options.scripts ?? loadScriptCatalog(colabDir);
  const taskExecution = rawTask.execution;
  if (taskExecution !== undefined && taskExecution !== "graph" && taskExecution !== "script") {
    throw new Error("Unsupported task execution mode");
  }
  if (options.mode !== undefined && options.mode !== "graph" && options.mode !== "script") {
    throw new Error("Unsupported execution mode");
  }
  if (options.mode !== undefined && taskExecution !== undefined && options.mode !== taskExecution) {
    throw new Error("Execution mode conflicts with task.execution");
  }
  const mode: ExecutionMode = options.mode ?? taskExecution ?? "graph";

  const taskCopy = structuredClone(rawTask) as Record<string, unknown>;
  const origRefs = isPlainObject(rawTask.references) ? rawTask.references : {};
  const normalizedRefs: Record<"images" | "videos", string[]> = { images: [], videos: [] };
  const media = new Map<string, string>();
  const taskDir = path.dirname(absTask);

  for (const kind of ["images", "videos"] as const) {
    const values = origRefs[kind] ?? [];
    if (!Array.isArray(values)) throw new Error("Reference list is required");
    for (let i = 0; i < values.length; i++) {
      const name = values[i];
      if (typeof name !== "string" || path.isAbsolute(name)) {
        throw new Error("Reference paths must be relative to task.json");
      }
      const source = pathIn(taskDir, name);
      if (!fs.existsSync(source) || !fs.statSync(source).isFile() || fs.statSync(source).size === 0) {
        throw new Error(`Missing or empty reference file: ${name}`);
      }
      const suffix = path.extname(source).toLowerCase();
      if (!ALLOWED_EXTS[kind].has(suffix)) {
        throw new Error(`Unsupported ${kind} file type`);
      }
      const member = `inputs/${kind}/${String(i + 1).padStart(2, "0")}${suffix}`;
      media.set(member, source);
      normalizedRefs[kind].push(member);
    }
  }
  taskCopy.references = normalizedRefs;

  let task: NormalizedTask;
  let payloads: Record<string, Buffer>;
  if (mode === "script") {
    const scriptSpec = scripts.workflows[workflow];
    if (!scriptSpec) throw new Error(`Workflow has no script implementation: ${workflow}`);
    const scriptPath = pathIn(graphsDir, scriptSpec.script);
    if (!fs.existsSync(scriptPath) || digestFile(scriptPath) !== scriptSpec.script_sha256) {
      throw new Error(`Workflow script checksum mismatch: ${scriptSpec.script}`);
    }
    task = materializeScriptTask(taskCopy, workflow, scriptSpec);
    const sources = snapshotSources(
      { profile: workflow, graph: {}, models: scriptSpec.models, nodes: scriptSpec.plugins },
      cfg,
    );
    payloads = {
      "task.json": jsonBytes(task),
      "sources.json": jsonBytes(sources),
    };
  } else {
    const bundle: GraphBundle = JSON.parse(fs.readFileSync(pathIn(graphsDir, workflow), "utf8"));
    const sources = snapshotSources(bundle, cfg);
    const [graphTask, graph] = materializeTask(taskCopy, bundle, catalog.workflows[workflow], catalog.nodes);
    task = graphTask;
    payloads = {
      "task.json": jsonBytes(task),
      "graph.json": jsonBytes(graph),
      "sources.json": jsonBytes(sources),
    };
  }

  let totalBytes = Object.values(payloads).reduce((sum, b) => sum + b.length, 0);
  for (const filePath of media.values()) totalBytes += fs.statSync(filePath).size;
  if (totalBytes > MAX_PACKAGE_BYTES) {
    throw new Error("Task package exceeds the 2 GiB safety limit");
  }

  const manifestFiles: Record<string, { bytes: number; sha256: string }> = {};
  for (const [name, data] of Object.entries(payloads)) {
    manifestFiles[name] = { bytes: data.length, sha256: digestBuffer(data) };
  }
  for (const [name, filePath] of media.entries()) {
    manifestFiles[name] = { bytes: fs.statSync(filePath).size, sha256: digestFile(filePath) };
  }

  const entries: ZipWriteEntry[] = [
    ...Object.entries(payloads).map(([name, data]) => ({ name, data })),
    ...[...media.entries()].map(([name, filePath]) => ({ name, filePath })),
    { name: "manifest.json", data: jsonBytes({ schema_version: 1, files: manifestFiles }) },
  ];

  fs.mkdirSync(path.dirname(absOut), { recursive: true });
  writeStoredZip(absOut, entries);
  try {
    loadPackage(absOut);
  } catch (err) {
    fs.rmSync(absOut, { force: true });
    throw err;
  }
  return absOut;
}

export function loadPackage(zipPath: string, destination?: string): LoadedPackage {
  const zip = readZip(zipPath);
  const names = zip.entries.map((e) => e.name);
  const uniqueNames = new Set(names);
  const totalSize = zip.entries.reduce((sum, e) => sum + e.uncompressedSize, 0);
  if (names.length !== uniqueNames.size || names.length > 200 || totalSize > MAX_PACKAGE_BYTES) {
    throw new Error("Duplicate entries or oversized task package");
  }

  const entryMap = new Map(zip.entries.map((e) => [e.name, e]));
  for (const item of zip.entries) {
    const normalized = path.posix.normalize(item.name);
    const parts = item.name.split("/");
    if (
      item.name.startsWith("/") ||
      parts.includes("..") ||
      normalized !== item.name ||
      item.name.includes("\\") ||
      item.isDir ||
      item.isSymlink
    ) {
      throw new Error("Unsafe package entry");
    }
  }

  for (const name of ["task.json", "sources.json", "manifest.json"]) {
    const entry = entryMap.get(name);
    if (!entry || entry.uncompressedSize > MAX_METADATA_BYTES) {
      throw new Error("Missing or oversized package metadata");
    }
  }

  const readJson = (name: string): unknown => JSON.parse(zip.readEntry(entryMap.get(name)!).toString("utf8"));
  const task = readJson("task.json");
  if (!isPlainObject(task)) throw new Error("Package metadata must be JSON objects");
  const mode = task.execution ?? "graph";
  if (mode !== "graph" && mode !== "script") throw new Error("Unsupported task execution mode");
  if (mode === "script") {
    if (entryMap.has("graph.json")) throw new Error("Script package must not contain graph.json");
  } else {
    const graphEntry = entryMap.get("graph.json");
    if (!graphEntry || graphEntry.uncompressedSize > MAX_METADATA_BYTES) {
      throw new Error("Missing or oversized package metadata");
    }
  }
  const graph = mode === "graph" ? readJson("graph.json") : undefined;
  const sources = readJson("sources.json");
  const manifest = readJson("manifest.json");
  if (!isPlainObject(sources) || !isPlainObject(manifest) || (graph !== undefined && !isPlainObject(graph))) {
    throw new Error("Package metadata must be JSON objects");
  }

  const files = manifest.files;
  if (!isPlainObject(files)) throw new Error("Invalid package manifest");
  const nonManifest = new Set(names.filter((n) => n !== "manifest.json"));
  const manifestKeys = new Set(Object.keys(files));
  if (
    typeof manifest.schema_version !== "number" ||
    !Number.isInteger(manifest.schema_version) ||
    manifest.schema_version !== 1 ||
    manifestKeys.size !== nonManifest.size ||
    [...manifestKeys].some((k) => !nonManifest.has(k))
  ) {
    throw new Error("Package manifest does not match its files");
  }

  validateIdentifier(task.id);

  for (const [name, spec] of Object.entries(files)) {
    if (
      !isPlainObject(spec) ||
      Object.keys(spec).length !== 2 ||
      typeof spec.bytes !== "number" ||
      typeof spec.sha256 !== "string"
    ) {
      throw new Error("Invalid manifest file metadata");
    }
    const data = zip.readEntry(entryMap.get(name)!);
    if (data.length !== spec.bytes || digestBuffer(data) !== spec.sha256) {
      throw new Error(`Package checksum mismatch: ${name}`);
    }
  }

  const refs = task.references;
  if (
    !isPlainObject(refs) ||
    Object.keys(refs).length !== 2 ||
    !Array.isArray(refs.images) ||
    !Array.isArray(refs.videos) ||
    refs.images.some((n) => typeof n !== "string") ||
    refs.videos.some((n) => typeof n !== "string")
  ) {
    throw new Error("Invalid package reference lists");
  }

  const referenced = new Set<string>();
  for (const kind of ["images", "videos"] as const) {
    const values = refs[kind] as string[];
    for (let i = 0; i < values.length; i++) {
      const name = values[i];
      const suffix = path.posix.extname(name);
      if (name !== `inputs/${kind}/${String(i + 1).padStart(2, "0")}${suffix}` || !ALLOWED_EXTS[kind].has(suffix)) {
        throw new Error("Non-normalized package reference path");
      }
      referenced.add(name);
    }
  }

  const metadataNames = mode === "script"
    ? ["task.json", "sources.json", "manifest.json"]
    : ["task.json", "graph.json", "sources.json", "manifest.json"];
  const nonMeta = new Set(names.filter((n) => !metadataNames.includes(n)));
  if (
    referenced.size !== nonMeta.size ||
    [...referenced].some((n) => !nonMeta.has(n) || !n.startsWith("inputs/"))
  ) {
    throw new Error("Package reference files do not match the task");
  }

  if (destination !== undefined) {
    const destRoot = path.resolve(destination);
    fs.mkdirSync(destRoot, { recursive: false });
    for (const item of zip.entries) {
      const dest = pathIn(destRoot, item.name);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.writeFileSync(dest, zip.readEntry(item));
    }
  }

  const loaded: LoadedPackage = {
    task: task as unknown as NormalizedTask,
    sources: sources as unknown as SourcesSnapshot,
    manifest: manifest as LoadedPackage["manifest"],
  };
  if (graph !== undefined) loaded.graph = graph as Graph;
  return loaded;
}

export function verifyLocal(
  zipPath: string,
  graphsDir: string,
  cfg: SourcesConfig,
  catalog: TaskCatalog,
  scripts?: ScriptCatalog,
  colabDir?: string,
): LoadedPackage {
  const pkg = loadPackage(zipPath);
  const workflow = pkg.task.workflow;
  if (!(workflow in catalog.workflows)) throw new Error("Unknown package workflow");
  const mode = pkg.task.execution ?? "graph";
  if (mode === "script") {
    const dir = colabDir ?? path.dirname(path.resolve(graphsDir));
    const scriptCatalog = scripts ?? loadScriptCatalog(dir);
    const spec = scriptCatalog.workflows[workflow];
    if (!spec) throw new Error("Unknown script workflow");
    if (pkg.task.script !== `workflows/${spec.script}` || pkg.task.script_sha256 !== spec.script_sha256) {
      throw new Error("Package script differs from the trusted catalog; repack the task");
    }
    const scriptPath = pathIn(graphsDir, spec.script);
    if (!fs.existsSync(scriptPath) || digestFile(scriptPath) !== spec.script_sha256) {
      throw new Error("Workflow script checksum mismatch");
    }
    const task = materializeScriptTask(pkg.task, workflow, spec);
    const sources = snapshotSources(
      { profile: workflow, graph: {}, models: spec.models, nodes: spec.plugins },
      cfg,
    );
    if (!deepEqual(task, pkg.task) || !deepEqual(sources, pkg.sources)) {
      throw new Error("Package resources differ from the trusted templates; repack the task");
    }
    return pkg;
  }
  const bundle: GraphBundle = JSON.parse(fs.readFileSync(pathIn(graphsDir, workflow), "utf8"));
  const [, graph] = materializeTask(pkg.task, bundle, catalog.workflows[workflow], catalog.nodes);
  if (!deepEqual(graph, pkg.graph) || !deepEqual(snapshotSources(bundle, cfg), pkg.sources)) {
    throw new Error("Package graph/resources differ from the trusted templates; repack the task");
  }
  return pkg;
}
