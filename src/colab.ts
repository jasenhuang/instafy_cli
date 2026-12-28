/**
 * Colab script-mode execution via `colab` CLI (CPU preflight + GPU batch).
 * Shares the top-level `scripts/` workflow library and unified `instafy pack` ZIP format.
 */
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { importColabWorkflow } from "./colab-import.js";
import {
  DEFAULT_COLAB_DIR,
  DEFAULT_SCRIPTS_DIR,
  digestFile,
  loadScriptCatalog,
  verifyLocal,
  type ScriptCatalog,
  type SourcesConfig,
} from "./colab-package.js";

export { DEFAULT_COLAB_DIR, DEFAULT_SCRIPTS_DIR };
export const DRIVE = "/content/drive/MyDrive/aigc";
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
  cpuSession?: string;
  output?: string;
  dryRun?: boolean;
  timeout?: number;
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
    '    if not Path("/content/drive").is_mount():\n' +
    '        raise RuntimeError("Drive authorization did not complete")\n' +
    "    Path(log_path).parent.mkdir(parents=True, exist_ok=True)\n" +
    '    log = open(log_path, "w", buffering=1)\n' +
    `proc = subprocess.Popen([sys.executable, ${JSON.stringify(runtimeScript)}, *${JSON.stringify(args)}], ` +
    "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n" +
    "for line in proc.stdout:\n" +
    "    if log: log.write(line)\n" +
    '    print(line, end="", flush=True)\n' +
    "result = proc.wait()\n" +
    "if log: log.close()\n" +
    'if result: raise RuntimeError(f"Task runtime exited with code {result}")\n'
  );
}

function remote(
  colab: ColabRunner,
  session: string,
  args: string[],
  opts: { check?: boolean; logFile?: string; runtimeDir?: string } = {},
): ColabCommandResult {
  const code = buildRemoteWrapper(args, opts.runtimeDir ?? "/content", opts.logFile);
  return colab(["exec", "-s", session, "--timeout", "0"], code, opts.check ?? true);
}

function runtimeFiles(colabDir: string, scriptsDir: string): Array<{ local: string; remote: string }> {
  const runtimeRoot = path.join(colabDir, "runtime");
  const files: Array<{ local: string; remote: string }> = RUNTIME_FILES.map((name) => ({
    local: path.join(runtimeRoot, name),
    remote: name,
  }));
  const visitScripts = (dir: string) => {
    if (!fs.existsSync(dir)) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (entry.name !== "__pycache__" && !entry.name.startsWith(".")) visitScripts(path.join(dir, entry.name));
      } else if (entry.name.endsWith(".py") && !entry.name.startsWith("_")) {
        const full = path.join(dir, entry.name);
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
  const scriptsDir = deps.scriptsDir ?? DEFAULT_SCRIPTS_DIR;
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
  process.stdout.write(
    JSON.stringify(
      { tasks: ids, gpu, models, phase: "local validation passed; Drive cache not checked yet" },
      null,
      2,
    ) + "\n",
  );
  if (opts.dryRun) return undefined;

  const runId = "run-" + crypto.randomBytes(6).toString("hex");
  const cpu = opts.cpuSession ?? "task-cpu-" + crypto.randomBytes(4).toString("hex");
  const gpuSession = "task-gpu-" + crypto.randomBytes(4).toString("hex");
  let ownCpu = !opts.cpuSession;
  let gpuAttempted = false;
  let cpuTouched = false;
  const namespace = path.posix.join("/content", `${runId}-runtime`);
  const outputDir = path.resolve(opts.output ?? path.join(colabDir, "outputs"));
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "aigc-task-client-"));
  let primaryError: unknown = null;

  try {
    if (ownCpu) colab(["new", "-s", cpu]);
    colab(["drivemount", "-s", cpu]);
    colab(
      ["exec", "-s", cpu],
      `from pathlib import Path\nPath(${JSON.stringify(namespace)}).mkdir(exist_ok=False)\nPath(${JSON.stringify(namespace)}, ${JSON.stringify(SCRIPTS_DIR_NAME)}).mkdir(exist_ok=True)\n`,
    );
    cpuTouched = true;
    uploadRuntime(colab, colabDir, scriptsDir, cpu, namespace);

    const archives: string[] = [];
    for (let i = 0; i < resolvedPaths.length; i++) {
      const target = path.posix.join(namespace, `${ids[i]}.zip`);
      colab(["upload", "-s", cpu, resolvedPaths[i], target]);
      archives.push(target);
    }

    const report = path.posix.join(namespace, `${runId}-staged.json`);
    remote(
      colab,
      cpu,
      ["preflight", ...archives, "--cache", `${DRIVE}/models`, "--stage", `${DRIVE}/tasks`, "--report", report],
      { runtimeDir: namespace },
    );

    const staged = path.join(tempDir, "staged.json");
    colab(["download", "-s", cpu, report, staged]);
    if (JSON.parse(fs.readFileSync(staged, "utf8")).status !== "ready") {
      throw new Error("CPU preflight failed");
    }

    if (ownCpu) {
      colab(["stop", "-s", cpu]);
      ownCpu = false;
    } else {
      colab(["exec", "-s", cpu], `import shutil\nshutil.rmtree(${JSON.stringify(namespace)})\n`);
      cpuTouched = false;
    }

    // No GPU allocation occurs before all task assets and model caches pass CPU checks.
    gpuAttempted = true;
    colab(["new", "-s", gpuSession, "--gpu", gpu, ...(opts.highMem ? ["--high-mem"] : [])]);
    colab(["drivemount", "-s", gpuSession]);
    colab(
      ["exec", "-s", gpuSession],
      `from pathlib import Path\nPath(${JSON.stringify(namespace)}).mkdir(exist_ok=False)\nPath(${JSON.stringify(namespace)}, ${JSON.stringify(SCRIPTS_DIR_NAME)}).mkdir(exist_ok=True)\n`,
    );
    uploadRuntime(colab, colabDir, scriptsDir, gpuSession, namespace);

    const remoteStaged = path.posix.join(namespace, `${runId}-staged.json`);
    colab(["upload", "-s", gpuSession, staged, remoteStaged]);

    const execution = remote(
      colab,
      gpuSession,
      ["run", "--staged", remoteStaged, "--output", `${DRIVE}/outputs`, "--run-id", runId, "--timeout", String(timeout)],
      { check: false, logFile: `${DRIVE}/outputs/batch-${runId}.execution.log`, runtimeDir: namespace },
    );

    fs.mkdirSync(outputDir, { recursive: true });
    const statusFile = path.join(outputDir, `batch-${runId}.json`);
    colab(["download", "-s", gpuSession, `${DRIVE}/outputs/batch-${runId}.json`, statusFile]);
    const result: BatchResult = JSON.parse(fs.readFileSync(statusFile, "utf8"));

    colab([
      "download",
      "-s",
      gpuSession,
      `${DRIVE}/outputs/batch-${runId}.execution.log`,
      path.join(outputDir, `batch-${runId}.execution.log`),
    ]);
    if (result.log) {
      colab(["download", "-s", gpuSession, result.log, path.join(outputDir, `batch-${runId}.log`)]);
    }

    const driveOutputsPrefix = `${DRIVE}/outputs/`;
    for (const task of result.tasks ?? []) {
      const remotePaths = [...(task.files ?? []).map((f) => f.path), task.metadata];
      for (const source of remotePaths) {
        if (!source.startsWith(driveOutputsPrefix)) {
          throw new Error(`Unexpected remote output path: ${source}`);
        }
        const rel = source.slice(driveOutputsPrefix.length);
        const dest = path.join(outputDir, rel);
        fs.mkdirSync(path.dirname(dest), { recursive: true });
        colab(["download", "-s", gpuSession, source, dest]);
      }
      for (const file of task.files ?? []) {
        const rel = file.path.slice(driveOutputsPrefix.length);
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
    const cleanupFailed: string[] = [];
    if (opts.cpuSession && cpuTouched) {
      try {
        const r = colab(
          ["exec", "-s", cpu],
          `import shutil\nshutil.rmtree(${JSON.stringify(namespace)}, ignore_errors=True)\n`,
          false,
        );
        if (r.returncode !== 0) cleanupFailed.push(`${cpu}:${namespace}`);
      } catch {
        cleanupFailed.push(`${cpu}:${namespace}`);
      }
    }
    for (const [session, owned] of [
      [gpuSession, gpuAttempted],
      [cpu, ownCpu],
    ] as const) {
      if (!owned) continue;
      try {
        if (colab(["stop", "-s", session], undefined, false).returncode !== 0) {
          cleanupFailed.push(session);
        }
      } catch {
        cleanupFailed.push(session);
      }
    }
    if (cleanupFailed.length > 0) {
      const msg = `Could not clean up task resources: ${cleanupFailed.join(", ")}`;
      process.stderr.write(msg + "\n");
      if (primaryError === null) {
        throw new Error(msg);
      }
    }
  }
}

export const COLAB_HELP = `instafy colab — 在 Colab 上执行统一任务包（CPU 预检 + GPU 批处理）

说明:
  工作流脚本统一放在 scripts/，打包统一使用 instafy pack <task.json>；
  同一份 ZIP 既可解压到 novel 机器直接运行 python3 run.py，也可直接交给 instafy colab run。

用法:
  instafy colab workflows                    列出所有可用 script 工作流（scripts/）
  instafy colab describe <工作流>            查看工作流支持的参数和参考素材数量
  instafy colab import <工作流> [选项]       将本地 workflows/ 中已同步的工作流转为 scripts/*.py
  instafy colab run <zip...> [选项]          CPU 校验 Drive 缓存后申请 GPU 批量执行

import 选项:
  --force                      覆盖已存在的同名脚本
  --dry-run                    只预览转换结果与依赖检测，不写文件

run 选项:
  --gpu <T4|L4|G4|A100|H100>   GPU 型号（默认 T4）
  --high-mem                   申请高内存 GPU 运行时
  --cpu-session <名称>         复用已有 CPU 会话（执行后不停止）
  -o, --output <目录>          本地结果收回目录（默认 colab/outputs）
  --dry-run                    仅做本地完整性和脚本哈希复验，不连 Colab
  --timeout <秒>               单任务超时秒数（默认 3600）

示例:
  instafy colab workflows
  instafy colab describe pony/pony_t2i.json
  instafy colab import qwen/qwen_image_2_1_t2i
  instafy pack examples/pony/pony_t2i.json -o /tmp/task.zip
  instafy colab run /tmp/task.zip --gpu T4 --dry-run
  instafy colab run /tmp/task.zip --gpu T4
`;

export async function runColabCli(
  argv: string[],
  colabDir = DEFAULT_COLAB_DIR,
  scriptsDir = DEFAULT_SCRIPTS_DIR,
): Promise<void> {
  const sub = argv[0];
  if (!sub || sub === "-h" || sub === "--help") {
    process.stdout.write(COLAB_HELP);
    return;
  }

  const rest = argv.slice(1);
  if (rest.includes("-h") || rest.includes("--help")) {
    process.stdout.write(COLAB_HELP);
    return;
  }

  if (sub === "workflows") {
    const [, scripts] = loadColabCatalog(colabDir, scriptsDir);
    for (const [name, spec] of Object.entries(scripts.workflows).sort(([a], [b]) => a.localeCompare(b))) {
      const params = Object.keys(spec.params).sort().join(", ");
      const refs = `img:${spec.references.images.min}-${spec.references.images.max} vid:${spec.references.videos.min}-${spec.references.videos.max}`;
      process.stdout.write(`${name.padEnd(42)}  ${refs.padEnd(18)}  ${params}\n`);
    }
    return;
  }

  if (sub === "describe") {
    const workflow = rest[0];
    if (!workflow) throw new ColabUsageError("用法: instafy colab describe <工作流>");
    process.stdout.write(JSON.stringify(describeColabWorkflow(workflow, colabDir, scriptsDir), null, 2) + "\n");
    return;
  }

  if (sub === "run") {
    const packages: string[] = [];
    const opts: ExecuteOptions = {};
    for (let i = 0; i < rest.length; i++) {
      const token = rest[i];
      if (token === "--gpu") {
        opts.gpu = rest[++i];
        if (!opts.gpu) throw new ColabUsageError("--gpu 缺少取值");
      } else if (token === "--high-mem") {
        opts.highMem = true;
      } else if (token === "--cpu-session") {
        opts.cpuSession = rest[++i];
        if (!opts.cpuSession) throw new ColabUsageError("--cpu-session 缺少取值");
      } else if (token === "-o" || token === "--output" || token === "--out") {
        opts.output = rest[++i];
        if (!opts.output) throw new ColabUsageError(`${token} 缺少取值`);
      } else if (token === "--dry-run") {
        opts.dryRun = true;
      } else if (token === "--timeout") {
        const raw = rest[++i];
        const num = Number(raw);
        if (!Number.isInteger(num) || num <= 0) throw new ColabUsageError(`--timeout 必须为正整数，收到 "${raw}"`);
        opts.timeout = num;
      } else if (token.startsWith("-")) {
        throw new ColabUsageError(`未知选项: ${token}`);
      } else {
        packages.push(token);
      }
    }
    if (packages.length === 0) throw new ColabUsageError("用法: instafy colab run <zip...> [选项]");
    executePackages(packages, opts, { colabDir, scriptsDir });
    return;
  }

  if (sub === "import") {
    let source: string | undefined;
    let force = false;
    let dryRun = false;
    for (let i = 0; i < rest.length; i++) {
      const token = rest[i];
      if (token === "--force") {
        force = true;
      } else if (token === "--dry-run") {
        dryRun = true;
      } else if (token.startsWith("-")) {
        throw new ColabUsageError(`未知选项: ${token}`);
      } else if (!source) {
        source = token;
      } else {
        throw new ColabUsageError(`多余的参数: ${token}`);
      }
    }
    if (!source) {
      throw new ColabUsageError("用法: instafy colab import <工作流> [--force] [--dry-run]");
    }
    const res = importColabWorkflow(source, { colabDir, scriptsDir, force, dryRun });
    process.stdout.write(
      JSON.stringify(
        {
          workflow: res.workflow,
          script: res.scriptPath,
          written: !dryRun,
          params: res.params,
          references: res.references,
          models: res.models,
          missing_models_in_sources: res.missingModels,
          plugins: res.plugins,
          warnings: res.warnings,
        },
        null,
        2,
      ) + "\n",
    );
    if (res.missingModels.length > 0) {
      process.stderr.write(
        `提示：以下模型尚未在 colab/sources.json 中登记，请补齐 bytes/sha256/sources 后再打包运行：\n` +
          res.missingModels.map((m) => `  - ${m}`).join("\n") +
          "\n",
      );
    }
    for (const w of res.warnings) {
      process.stderr.write(`警告：${w}\n`);
    }
    return;
  }

  throw new ColabUsageError(`未知 colab 子命令 "${sub}"，可用: workflows / describe / import / run（打包请统一用 instafy pack）`);
}
