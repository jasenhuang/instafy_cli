/**
 * Unified portable task packages for `instafy pack` and `instafy colab run`.
 *
 * Pure `script` mode using top-level `scripts/<group>/<name>.py` workflow scripts:
 *   task.json, sources.json, manifest.json, inputs/{images,videos,audios}/...
 * By default `instafy pack` also bundles `run.py` + `workflow.py` so the exact same
 * ZIP can run standalone on any ComfyUI host (`python3 run.py`) OR directly on Colab
 * (`instafy colab run`, which ignores bundled runner files and uses its verified copy).
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readZip, writeStoredZip, type ZipWriteEntry } from "./colab-zip.js";

const PKG_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const DEFAULT_SCRIPTS_DIR = path.join(PKG_ROOT, "scripts");
export const DEFAULT_COLAB_DIR = path.join(PKG_ROOT, "colab");
export const STANDALONE_RUNNER_PATH = path.join(PKG_ROOT, "templates", "run.py");

/** 当前目录下的 scripts/ 目录（instafy compile 默认输出目录）。 */
export function cwdScriptsDir(): string {
  return path.resolve("scripts");
}

/** 优先读取当前目录 ./scripts（存在且包含至少一个带 SPEC 的工作流脚本时），否则回退到内置 scripts/。 */
export function resolveScriptsDir(override?: string): string {
  if (override) return path.resolve(override);
  const local = cwdScriptsDir();
  if (fs.existsSync(local) && fs.statSync(local).isDirectory()) {
    const localCatalog = loadScriptCatalog(local);
    if (Object.keys(localCatalog.workflows).length > 0) {
      return local;
    }
  }
  return DEFAULT_SCRIPTS_DIR;
}

export const MAX_PACKAGE_BYTES = 2 * 1024 ** 3;
const MAX_METADATA_BYTES = 2 * 1024 ** 2;
const TASK_KEYS = new Set([
  "schema_version",
  "id",
  "workflow",
  "prompt",
  "negative_prompt",
  "references",
  "params",
  "execution",
  "script",
  "script_sha256",
]);
const ALLOWED_EXTS: Record<"images" | "videos" | "audios" | "pose", Set<string>> = {
  images: new Set([".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"]),
  videos: new Set([".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".mpg", ".mpeg"]),
  audios: new Set([".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".aiff", ".aif", ".wma"]),
  pose: new Set([".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".mpg", ".mpeg"]),
};
export const PACKAGE_ALLOWED_EXTS = ALLOWED_EXTS;
const GIT_FIELDS = new Set(["git", "ref", "commit", "tag", "sparse", "requirements_subdir"]);

export type GraphNode = { class_type: string; inputs: Record<string, unknown> };
export type Graph = Record<string, GraphNode>;

export interface ScriptParamSpec {
  type: "number" | "integer" | "string" | "boolean";
  min?: number;
  max?: number;
  multiple_of?: number;
  remainder?: number;
  enum?: string[];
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

export interface SourcesConfig {
  schema_version: number;
  core: Record<string, unknown>;
  plugins: Record<string, Record<string, unknown>>;
  models: Record<string, { bytes: number; sha256: string | null; sources?: unknown[] }>;
  workflows: Record<string, Record<string, unknown>>;
}

export interface TaskReferences {
  images: string[];
  videos: string[];
  audios?: string[];
  pose?: string;
}

export interface NormalizedTask {
  schema_version: number;
  id: string;
  workflow: string;
  prompt: string;
  negative_prompt: string;
  references: TaskReferences;
  params: Record<string, number | string | boolean>;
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

export interface PackTaskOptions {
  /** Bundle standalone `run.py` + `workflow.py` so the ZIP runs directly on any ComfyUI host (default: true). */
  includeRunner?: boolean;
  /** Override path to the standalone `run.py` template. */
  runnerPath?: string;
}

export interface LoadPackageOptions {
  /** Deprecated no-op kept for API compatibility; optional run.py / workflow.py are always verified when present. */
  allowRunner?: boolean;
}

/**
 * Parse embedded `NAME` and `SPEC = json.loads(r"""...""")` from a Colab workflow `.py` file.
 */
export function parseWorkflowScript(filePath: string, relScript: string): { name: string; spec: ScriptWorkflow } {
  const source = fs.readFileSync(filePath, "utf8");
  const nameMatch = /^NAME\s*=\s*(['"])([^'"]+)\1/m.exec(source);
  const name = nameMatch ? nameMatch[2] : relScript.replace(/\.py$/i, ".json");
  const specMatch = /^SPEC\s*=\s*json\.loads\(\s*r?"""([\s\S]*?)"""\s*\)/m.exec(source);
  if (!specMatch) {
    throw new Error(`Workflow script missing SPEC block: ${relScript}`);
  }
  const raw = JSON.parse(specMatch[1]) as Record<string, unknown>;
  if (
    !isPlainObject(raw) ||
    !isPlainObject(raw.params) ||
    !isPlainObject(raw.references) ||
    !Array.isArray(raw.models) ||
    !Array.isArray(raw.plugins)
  ) {
    throw new Error(`Invalid SPEC in workflow script: ${relScript}`);
  }
  return {
    name,
    spec: {
      script: relScript,
      script_sha256: digestFile(filePath),
      negative_prompt: Boolean(raw.negative_prompt),
      params: raw.params as Record<string, ScriptParamSpec>,
      references: raw.references as ScriptWorkflow["references"],
      models: raw.models as string[],
      plugins: raw.plugins as string[],
    },
  };
}

/** Auto-discover all workflow `.py` scripts under `scriptsDir` (default: `<pkg>/scripts`). */
export function loadScriptCatalog(scriptsDir = DEFAULT_SCRIPTS_DIR): ScriptCatalog {
  const workflows: Record<string, ScriptWorkflow> = {};
  if (!fs.existsSync(scriptsDir)) return { schema_version: 1, workflows };

  const visit = (dir: string) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (entry.name !== "__pycache__" && !entry.name.startsWith(".")) {
          visit(path.join(dir, entry.name));
        }
      } else if (entry.name.endsWith(".py") && !entry.name.startsWith("_")) {
        const full = path.join(dir, entry.name);
        const text = fs.readFileSync(full, "utf8");
        if (!/^SPEC\s*=\s*json\.loads\(/m.test(text)) continue;
        const rel = path.relative(scriptsDir, full).split(path.sep).join("/");
        const { name, spec } = parseWorkflowScript(full, rel);
        if (name in workflows) {
          throw new Error(`Duplicate workflow NAME "${name}" in ${rel}`);
        }
        workflows[name] = spec;
      }
    }
  };
  visit(scriptsDir);
  return { schema_version: 1, workflows };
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

export function snapshotSources(
  deps: { models: string[]; plugins: string[] },
  cfg: SourcesConfig,
): SourcesSnapshot {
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
  for (const name of deps.plugins) {
    const spec = cfg.plugins[name];
    if (!spec || typeof spec.git !== "string" || typeof spec.ref !== "string" || !/^[0-9a-f]{40}$/.test(spec.ref)) {
      throw new Error(`Plugin needs a pinned Git commit: ${name}`);
    }
    plugins[name] = gitSpec(spec);
  }

  const models: Record<string, { bytes: number; sha256: string }> = {};
  for (const name of deps.models) {
    const spec = cfg.models[name];
    if (!spec || typeof spec.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(spec.sha256) || !(spec.bytes > 0)) {
      throw new Error(`Model needs exact size and SHA-256: ${name}`);
    }
    models[name] = { bytes: spec.bytes, sha256: spec.sha256 };
  }

  return { core: gitSpec(cfg.core), plugins, models };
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
  if (rawTask.execution !== undefined && rawTask.execution !== "script") {
    throw new Error("Colab only supports script execution mode");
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
  const params: Record<string, number | string | boolean> = {};
  for (const [key, value] of Object.entries(rawParams)) {
    const schema = spec.params[key];
    if (schema.type === "string") {
      if (typeof value !== "string") throw new Error(`${key} must be a string`);
      if (schema.enum && !schema.enum.includes(value)) {
        throw new Error(`${key} must be one of ${JSON.stringify(schema.enum)}`);
      }
      params[key] = value;
      continue;
    }
    if (schema.type === "boolean") {
      if (typeof value !== "boolean") throw new Error(`${key} must be a boolean`);
      params[key] = value;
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
    script: `scripts/${spec.script}`,
    script_sha256: spec.script_sha256,
  };
}

export function packTask(
  taskPath: string,
  outputPath: string,
  scriptsDir: string,
  cfg: SourcesConfig,
  scripts: ScriptCatalog,
  options: PackTaskOptions = {},
): string {
  const absTask = path.resolve(taskPath);
  const absOut = path.resolve(outputPath);
  const rawTask: unknown = JSON.parse(fs.readFileSync(absTask, "utf8"));
  if (!isPlainObject(rawTask) || (rawTask.references !== undefined && !isPlainObject(rawTask.references))) {
    throw new Error("Task and references must be JSON objects");
  }
  if ("script" in rawTask || "script_sha256" in rawTask) {
    throw new Error("Task must not specify script fields; the packer fills them from the workflow script");
  }
  if (rawTask.execution !== undefined && rawTask.execution !== "script") {
    throw new Error("Only script execution mode is supported");
  }
  const workflow = rawTask.workflow;
  if (typeof workflow !== "string" || !(workflow in scripts.workflows)) {
    throw new Error(`Unknown workflow: ${String(workflow ?? "")}`);
  }
  const scriptSpec = scripts.workflows[workflow];
  const scriptPath = pathIn(scriptsDir, scriptSpec.script);
  if (!fs.existsSync(scriptPath) || digestFile(scriptPath) !== scriptSpec.script_sha256) {
    throw new Error(`Workflow script checksum mismatch: ${scriptSpec.script}`);
  }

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
      let source = pathIn(taskDir, name);
      if (!fs.existsSync(source)) {
        const cwdCandidate = pathIn(process.cwd(), name);
        if (fs.existsSync(cwdCandidate)) {
          source = cwdCandidate;
        }
      }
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

  const task = materializeScriptTask(taskCopy, workflow, scriptSpec);
  const sources = snapshotSources({ models: scriptSpec.models, plugins: scriptSpec.plugins }, cfg);
  const payloads: Record<string, Buffer> = {
    "task.json": jsonBytes(task),
    "sources.json": jsonBytes(sources),
  };

  if (options.includeRunner !== false) {
    const runnerPath = options.runnerPath ?? STANDALONE_RUNNER_PATH;
    if (!fs.existsSync(runnerPath)) {
      throw new Error(`Missing standalone runner template: ${runnerPath}`);
    }
    payloads["run.py"] = fs.readFileSync(runnerPath);
    payloads["workflow.py"] = fs.readFileSync(scriptPath);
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

export function loadPackage(zipPath: string, destination?: string, _options: LoadPackageOptions = {}): LoadedPackage {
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
  if (task.execution !== "script") throw new Error("Unsupported task execution mode");
  if (entryMap.has("graph.json")) throw new Error("Script package must not contain graph.json");
  const sources = readJson("sources.json");
  const manifest = readJson("manifest.json");
  if (!isPlainObject(sources) || !isPlainObject(manifest)) {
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

  const optionalRunners: string[] = [];
  for (const runnerFile of ["run.py", "workflow.py"]) {
    const entry = entryMap.get(runnerFile);
    if (entry) {
      if (entry.uncompressedSize > MAX_METADATA_BYTES) {
        throw new Error(`Oversized runner file: ${runnerFile}`);
      }
      optionalRunners.push(runnerFile);
    }
  }
  if (optionalRunners.includes("workflow.py")) {
    const wfSpec = files["workflow.py"] as { sha256: string };
    if (typeof task.script_sha256 !== "string" || wfSpec.sha256 !== task.script_sha256) {
      throw new Error("Bundled workflow.py does not match task script_sha256");
    }
  }

  const refs = task.references;
  const allowedRefKeys = new Set(["images", "videos", "audios", "pose"]);
  if (
    !isPlainObject(refs) ||
    !Array.isArray(refs.images) ||
    !Array.isArray(refs.videos) ||
    Object.keys(refs).some((k) => !allowedRefKeys.has(k)) ||
    refs.images.some((n) => typeof n !== "string") ||
    refs.videos.some((n) => typeof n !== "string") ||
    (refs.audios !== undefined && (!Array.isArray(refs.audios) || refs.audios.some((n) => typeof n !== "string"))) ||
    (refs.pose !== undefined && typeof refs.pose !== "string")
  ) {
    throw new Error("Invalid package reference lists");
  }

  const referenced = new Set<string>();
  for (const kind of ["images", "videos", "audios"] as const) {
    if (kind === "audios" && refs.audios === undefined) continue;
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
  if (typeof refs.pose === "string") {
    const poseName = refs.pose;
    const suffix = path.posix.extname(poseName);
    const matchesOwnPose = poseName === `inputs/pose/01${suffix}` && ALLOWED_EXTS.pose.has(suffix);
    const reusesVideo = (refs.videos as string[]).includes(poseName);
    if (!matchesOwnPose && !reusesVideo) {
      throw new Error("Non-normalized package reference path");
    }
    referenced.add(poseName);
  }

  const metadataNames = ["task.json", "sources.json", "manifest.json", ...optionalRunners];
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

  return {
    task: task as unknown as NormalizedTask,
    sources: sources as unknown as SourcesSnapshot,
    manifest: manifest as LoadedPackage["manifest"],
  };
}

export function verifyLocal(
  zipPath: string,
  scriptsDir: string,
  cfg: SourcesConfig,
  scripts: ScriptCatalog,
): LoadedPackage {
  const pkg = loadPackage(zipPath);
  if (pkg.task.execution !== "script") {
    throw new Error("Only script task packages are supported");
  }
  const workflow = pkg.task.workflow;
  const spec = scripts.workflows[workflow];
  if (!spec) throw new Error("Unknown package workflow");
  if (pkg.task.script !== `scripts/${spec.script}` || pkg.task.script_sha256 !== spec.script_sha256) {
    throw new Error("Package script differs from the trusted catalog; repack the task");
  }
  const scriptPath = pathIn(scriptsDir, spec.script);
  if (!fs.existsSync(scriptPath) || digestFile(scriptPath) !== spec.script_sha256) {
    throw new Error("Workflow script checksum mismatch");
  }
  const task = materializeScriptTask(pkg.task, workflow, spec);
  const sources = snapshotSources({ models: spec.models, plugins: spec.plugins }, cfg);
  if (!deepEqual(task, pkg.task) || !deepEqual(sources, pkg.sources)) {
    throw new Error("Package resources differ from the trusted templates; repack the task");
  }
  return pkg;
}
