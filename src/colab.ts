/**
 * Direct GPU Colab script-mode execution via `colab` CLI (no CPU session, no Google Drive).
 * Downloads required models directly from public URLs in `colab/sources.json` into the GPU VM.
 */
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  DEFAULT_COLAB_DIR,
  DEFAULT_SCRIPTS_DIR,
  digestFile,
  loadScriptCatalog,
  resolveScriptsDir,
  verifyLocal,
  type ScriptCatalog,
  type SourcesConfig,
} from "./colab-package.js";
import { resolveOutDir } from "./config.js";

export { DEFAULT_COLAB_DIR, DEFAULT_SCRIPTS_DIR };
export const RUNTIME_FILES = ["colab_comfyui.py", "task_package.py", "task_runtime.py", "workflow_runner.py"] as const;
export const SCRIPTS_DIR_NAME = "scripts";
export const ALLOWED_GPUS = new Set(["T4", "L4", "G4", "A100", "H100"]);

export class ColabUsageError extends Error {}

export interface ColabCommandResult {
  returncode: number;
}

export type ColabRunner = (args: string[], code?: string, check?: boolean) => ColabCommandResult;

export interface ExecuteOptions {
  gpu?: string;
  highMem?: boolean;
  output?: string;
  dryRun?: boolean;
  timeout?: number;
  mirror?: boolean;
}

export interface ExecuteDeps {
  colabDir?: string;
  scriptsDir?: string;
  colab?: ColabRunner;
  catalog?: () => [SourcesConfig, ScriptCatalog];
}

export interface BatchResult {
  run_id?: string;
  status?: string;
  error?: string;
  log?: string;
  skipped?: string[];
  tasks?: Array<{
    id: string;
    status: string;
    metadata: string;
    files?: Array<{ path: string; bytes: number; sha256: string }>;
  }>;
}

export function loadColabCatalog(
  colabDir = DEFAULT_COLAB_DIR,
  scriptsDir = DEFAULT_SCRIPTS_DIR,
): [SourcesConfig, ScriptCatalog] {
  const cfg: SourcesConfig = JSON.parse(fs.readFileSync(path.join(colabDir, "sources.json"), "utf8"));
  const scripts = loadScriptCatalog(scriptsDir);
  return [cfg, scripts];
}

export function describeColabWorkflow(
  workflow: string,
  colabDir = DEFAULT_COLAB_DIR,
  scriptsDir = DEFAULT_SCRIPTS_DIR,
): Record<string, unknown> {
  const [, scripts] = loadColabCatalog(colabDir, scriptsDir);
  const spec = scripts.workflows[workflow];
  if (!spec) throw new Error(`Unknown workflow: ${workflow}`);
  return {
    workflow,
    execution: "script",
    script: `${SCRIPTS_DIR_NAME}/${spec.script}`,
    params: Object.keys(spec.params).sort(),
    negative_prompt: Boolean(spec.negative_prompt),
    references: spec.references,
    models: spec.models.length,
    plugins: spec.plugins,
  };
}

export function defaultColabRunner(args: string[], code?: string, check = true): ColabCommandResult {
  const result = spawnSync("colab", args, {
    input: code,
    encoding: "utf8",
    stdio: [code !== undefined ? "pipe" : "inherit", "inherit", "inherit"],
  });
  if (result.error) throw result.error;
  const returncode = result.status ?? 1;
  if (check && returncode !== 0) {
    throw new Error(`colab ${args[0] ?? ""} exited with code ${returncode}`);
  }
  return { returncode };
}

export function buildRemoteWrapper(args: string[], runtimeDir = "/content", logFile?: string): string {
  const logLine = logFile ? `log_path = ${JSON.stringify(logFile)}\n` : "log_path = None\n";
  const runtimeScript = path.posix.join(runtimeDir, "task_runtime.py");
  return (
    "import subprocess, sys\nfrom pathlib import Path\n" +
    logLine +
    "log = None\n" +
    "if log_path:\n" +
    "    Path(log_path).parent.mkdir(parents=True, exist_ok=True)\n" +
    '    log = open(log_path, "w", buffering=1)\n' +
    `proc = subprocess.Popen([sys.executable, ${JSON.stringify(runtimeScript)}, *${JSON.stringify(args)}], ` +
    "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n" +
    "try:\n" +
    "    for line in proc.stdout:\n" +
    "        sys.stdout.write(line)\n" +
    "        sys.stdout.flush()\n" +
    "        if log:\n" +
    "            log.write(line)\n" +
    "finally:\n" +
    "    if log:\n" +
    "        log.close()\n" +
    "raise SystemExit(proc.wait())\n"
  );
}

function remote(
  colab: ColabRunner,
  session: string,
  args: string[],
  opts: { check?: boolean; logFile?: string; runtimeDir?: string } = {},
): ColabCommandResult {
  const wrapper = buildRemoteWrapper(args, opts.runtimeDir ?? "/content", opts.logFile);
  return colab(["exec", "-s", session], wrapper, opts.check ?? true);
}

function runtimeFiles(colabDir: string, scriptsDir: string): Array<{ local: string; remote: string }> {
  const files: Array<{ local: string; remote: string }> = RUNTIME_FILES.map((name) => ({
    local: path.join(colabDir, "runtime", name),
    remote: name,
  }));
  const visitScripts = (dir: string) => {
    if (!fs.existsSync(dir)) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isDirectory()) {
        if (entry.name !== "__pycache__" && !entry.name.startsWith(".")) visitScripts(path.join(dir, entry.name));
      } else if (entry.name.endsWith(".py") && !entry.name.startsWith("_")) {
        const full = path.join(dir, entry.name);
        if (!/^SPEC\s*=\s*json\.loads\(/m.test(fs.readFileSync(full, "utf8"))) continue;
        const rel = path.relative(scriptsDir, full).split(path.sep).join("/");
        files.push({ local: full, remote: path.posix.join(SCRIPTS_DIR_NAME, rel) });
      }
    }
  };
  visitScripts(scriptsDir);
  return files;
}

function uploadRuntime(
  colab: ColabRunner,
  colabDir: string,
  scriptsDir: string,
  session: string,
  remoteDir: string,
): void {
  const files = runtimeFiles(colabDir, scriptsDir);
  const dirs = [
    ...new Set(
      files
        .map((item) => path.posix.dirname(item.remote))
        .filter((dir) => dir !== ".")
        .map((dir) => path.posix.join(remoteDir, dir)),
    ),
  ].sort();
  if (dirs.length > 0) {
    colab(
      ["exec", "-s", session],
      `from pathlib import Path\nfor p in ${JSON.stringify(dirs)}:\n    Path(p).mkdir(parents=True, exist_ok=True)\n`,
    );
  }
  for (const item of files) {
    colab(["upload", "-s", session, item.local, path.posix.join(remoteDir, item.remote)]);
  }
}

export function executePackages(
  packagePaths: string[],
  opts: ExecuteOptions = {},
  deps: ExecuteDeps = {},
): BatchResult | undefined {
  const colabDir = deps.colabDir ?? DEFAULT_COLAB_DIR;
  const scriptsDir = resolveScriptsDir(deps.scriptsDir);
  const colab = deps.colab ?? defaultColabRunner;
  const [cfg, scripts] = deps.catalog ? deps.catalog() : loadColabCatalog(colabDir, scriptsDir);
  const gpu = opts.gpu ?? "T4";
  const timeout = opts.timeout ?? 3600;
  if (!ALLOWED_GPUS.has(gpu)) throw new Error(`Unsupported GPU: ${gpu}`);
  if (!Number.isInteger(timeout) || timeout <= 0) throw new Error("timeout must be a positive integer");

  const resolvedPaths = packagePaths.map((p) => path.resolve(p));
  const packages = resolvedPaths.map((p) => verifyLocal(p, scriptsDir, cfg, scripts));
  const ids = packages.map((p) => p.task.id);
  const uniqueIds = new Set(ids.map((id) => id.toLowerCase()));
  if (ids.length === 0 || ids.length !== uniqueIds.size) {
    throw new Error("Batch requires unique task ids (case-insensitive)");
  }

  const models = [...new Set(packages.flatMap((p) => Object.keys(p.sources.models)))].sort();
  const batchDownloadSources: Record<string, { bytes: number; sha256: string; sources: unknown[] }> = {};
  const missingPublicUrls: string[] = [];
  for (const name of models) {
    const entry = cfg.models[name];
    const srcs = Array.isArray(entry?.sources) ? entry.sources : [];
    if (!entry || !entry.sha256 || !(entry.bytes > 0) || srcs.length === 0) {
      missingPublicUrls.push(name);
    } else {
      batchDownloadSources[name] = { bytes: entry.bytes, sha256: entry.sha256, sources: srcs };
    }
  }
  if (missingPublicUrls.length > 0) {
    throw new Error(
      `Model(s) missing public download URL in colab/sources.json: ${missingPublicUrls.join(", ")}`,
    );
  }

  process.stdout.write(
    JSON.stringify(
      { tasks: ids, gpu, models, phase: "local validation passed; ready for direct GPU execution" },
      null,
      2,
    ) + "\n",
  );
  if (opts.dryRun) return undefined;

  const runId = "run-" + crypto.randomBytes(6).toString("hex");
  const gpuSession = "task-gpu-" + crypto.randomBytes(4).toString("hex");
  let gpuAttempted = false;
  const namespace = path.posix.join("/content", `${runId}-runtime`);
  const remoteOutputs = path.posix.join(namespace, "outputs");
  const outputDir = resolveOutDir(opts.output);
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "aigc-task-client-"));
  let primaryError: unknown = null;

  try {
    const localSourcesFile = path.join(tempDir, "sources.json");
    fs.writeFileSync(localSourcesFile, JSON.stringify({ schema_version: 1, models: batchDownloadSources }, null, 2));

    gpuAttempted = true;
    colab(["new", "-s", gpuSession, "--gpu", gpu, ...(opts.highMem ? ["--high-mem"] : [])]);
    colab(
      ["exec", "-s", gpuSession],
      `from pathlib import Path\nPath(${JSON.stringify(namespace)}).mkdir(parents=True, exist_ok=False)\nPath(${JSON.stringify(remoteOutputs)}).mkdir(exist_ok=True)\nPath(${JSON.stringify(namespace)}, ${JSON.stringify(SCRIPTS_DIR_NAME)}).mkdir(exist_ok=True)\n`,
    );
    uploadRuntime(colab, colabDir, scriptsDir, gpuSession, namespace);

    const remoteSources = path.posix.join(namespace, "sources.json");
    colab(["upload", "-s", gpuSession, localSourcesFile, remoteSources]);

    const archives: string[] = [];
    for (let i = 0; i < resolvedPaths.length; i++) {
      const target = path.posix.join(namespace, `${ids[i]}.zip`);
      colab(["upload", "-s", gpuSession, resolvedPaths[i], target]);
      archives.push(target);
    }

    const runArgs = [
      "run",
      ...archives,
      "--sources",
      remoteSources,
      "--output",
      remoteOutputs,
      "--run-id",
      runId,
      "--timeout",
      String(timeout),
      ...(opts.mirror ? ["--mirror"] : []),
    ];
    const execution = remote(colab, gpuSession, runArgs, {
      check: false,
      logFile: path.posix.join(remoteOutputs, `batch-${runId}.execution.log`),
      runtimeDir: namespace,
    });

    fs.mkdirSync(outputDir, { recursive: true });
    const statusFile = path.join(outputDir, `batch-${runId}.json`);
    colab(["download", "-s", gpuSession, path.posix.join(remoteOutputs, `batch-${runId}.json`), statusFile]);
    const result: BatchResult = JSON.parse(fs.readFileSync(statusFile, "utf8"));

    colab([
      "download",
      "-s",
      gpuSession,
      path.posix.join(remoteOutputs, `batch-${runId}.execution.log`),
      path.join(outputDir, `batch-${runId}.execution.log`),
    ]);
    if (result.log) {
      colab(["download", "-s", gpuSession, result.log, path.join(outputDir, `batch-${runId}.log`)]);
    }

    const outputsPrefix = `${remoteOutputs}/`;
    for (const task of result.tasks ?? []) {
      const remotePaths = [...(task.files ?? []).map((f) => f.path), task.metadata];
      for (const source of remotePaths) {
        if (!source.startsWith(outputsPrefix)) {
          throw new Error(`Unexpected remote output path: ${source}`);
        }
        const rel = source.slice(outputsPrefix.length);
        const dest = path.join(outputDir, rel);
        fs.mkdirSync(path.dirname(dest), { recursive: true });
        colab(["download", "-s", gpuSession, source, dest]);
      }
      for (const file of task.files ?? []) {
        const rel = file.path.slice(outputsPrefix.length);
        const local = path.join(outputDir, rel);
        if (fs.statSync(local).size !== file.bytes || digestFile(local) !== file.sha256) {
          throw new Error("Downloaded output checksum mismatch");
        }
      }
    }

    process.stdout.write(`Batch results: ${statusFile}\n`);
    if (
      execution.returncode !== 0 ||
      result.error ||
      (result.skipped?.length ?? 0) > 0 ||
      (result.tasks ?? []).some((t) => t.status !== "success")
    ) {
      throw new Error("Batch has failed tasks; inspect the saved result files");
    }
    return result;
  } catch (err) {
    primaryError = err;
    throw err;
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true });
    if (gpuAttempted) {
      let stopFailed = false;
      try {
        if (colab(["stop", "-s", gpuSession], undefined, false).returncode !== 0) {
          stopFailed = true;
        }
      } catch {
        stopFailed = true;
      }
      if (stopFailed) {
        const msg = `Could not clean up GPU session: ${gpuSession}`;
        process.stderr.write(msg + "\n");
        if (primaryError === null) {
          throw new Error(msg);
        }
      }
    }
  }
}

export const COLAB_HELP = `instafy colab — 直接在 Colab GPU 会话执行 instafy pack 任务包（免 Drive，按 sources.json 公网下载模型）

用法:
  instafy colab <zip...> [选项]

选项:
  --gpu <T4|L4|G4|A100|H100>   GPU 型号（默认 T4）
  --high-mem                   申请高内存 GPU 运行时
  --mirror                     优先使用 hf-mirror 镜像下载 HuggingFace 模型
  -o, --output <目录>          本地结果收回目录（默认 ./outputs）
  --dry-run                    仅做本地完整性、脚本哈希与下载源检查，不连 Colab
  --timeout <秒>               单任务超时秒数（默认 3600）
  -h, --help                   显示帮助

示例:
  instafy pack examples/pony/pony_t2i.json -o /tmp/task.zip
  instafy colab /tmp/task.zip --gpu T4 --dry-run
  instafy colab /tmp/task.zip --gpu A100 --high-mem
`;

export async function runColabCli(
  argv: string[],
  colabDir = DEFAULT_COLAB_DIR,
  scriptsDir?: string,
  deps: Omit<ExecuteDeps, "colabDir" | "scriptsDir"> = {},
): Promise<void> {
  if (argv.length === 0 || argv.includes("-h") || argv.includes("--help")) {
    process.stdout.write(COLAB_HELP);
    return;
  }

  const packages: string[] = [];
  const opts: ExecuteOptions = {};
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === "--gpu") {
      opts.gpu = argv[++i];
      if (!opts.gpu) throw new ColabUsageError("--gpu 缺少取值");
    } else if (token === "--high-mem") {
      opts.highMem = true;
    } else if (token === "--mirror") {
      opts.mirror = true;
    } else if (token === "-o" || token === "--output" || token === "--out") {
      opts.output = argv[++i];
      if (!opts.output) throw new ColabUsageError(`${token} 缺少取值`);
    } else if (token === "--dry-run") {
      opts.dryRun = true;
    } else if (token === "--timeout") {
      const raw = argv[++i];
      const num = Number(raw);
      if (!Number.isInteger(num) || num <= 0) throw new ColabUsageError(`--timeout 必须为正整数，收到 "${raw}"`);
      opts.timeout = num;
    } else if (token.startsWith("-")) {
      throw new ColabUsageError(`未知选项: ${token}`);
    } else {
      packages.push(token);
    }
  }
  if (packages.length === 0) throw new ColabUsageError("用法: instafy colab <zip...> [选项]");
  executePackages(packages, opts, { ...deps, colabDir, scriptsDir });
}
