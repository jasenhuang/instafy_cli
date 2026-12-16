/**
 * Colab task packaging, CPU preflight, and GPU batch execution via `colab` CLI.
 * Pure TypeScript local orchestration; only Python files under colab/runtime and colab/workflows run on Colab.
 */
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { syncColabAssets } from "./colab-build.js";
import { loadConfig, resolveWorkflowsDir } from "./config.js";
import {
  digestFile,
  loadScriptCatalog,
  packTask,
  verifyLocal,
  type ScriptCatalog,
  type SourcesConfig,
  type TaskCatalog,
} from "./colab-package.js";

const PKG_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const DEFAULT_COLAB_DIR = path.join(PKG_ROOT, "colab");
export const DRIVE = "/content/drive/MyDrive/aigc";
export const RUNTIME_FILES = ["colab_comfyui.py", "task_package.py", "task_runtime.py", "workflow_runner.py"] as const;
export const WORKFLOWS_DIR_NAME = "workflows";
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
  colab?: ColabRunner;
  catalog?: () => [SourcesConfig, TaskCatalog];
  scripts?: () => ScriptCatalog;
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

export function loadColabCatalog(colabDir = DEFAULT_COLAB_DIR): [SourcesConfig, TaskCatalog] {
  const cfg: SourcesConfig = JSON.parse(fs.readFileSync(path.join(colabDir, "sources.json"), "utf8"));
  const catalog: TaskCatalog = JSON.parse(fs.readFileSync(path.join(colabDir, "task_catalog.json"), "utf8"));
  return [cfg, catalog];
}

export function describeColabWorkflow(workflow: string, colabDir = DEFAULT_COLAB_DIR): Record<string, unknown> {
  const [, catalog] = loadColabCatalog(colabDir);
  if (!(workflow in catalog.workflows)) throw new Error(`Unknown workflow: ${workflow}`);
  const spec = catalog.workflows[workflow];
  const scriptSpec = loadScriptCatalog(colabDir).workflows[workflow];
  const references = {
    images: { min: spec.minimum_references.images, max: spec.references.images.length },
    videos: { min: spec.minimum_references.videos, max: spec.references.videos.length },
  };
  const params = Object.keys(spec.bindings)
    .filter((k) => k !== "prompt" && k !== "negative_prompt")
    .sort();
  return {
    workflow,
    params,
    negative_prompt: "negative_prompt" in spec.bindings,
    references,
    reference_note: null,
    execution: "graph",
    modes: scriptSpec ? ["graph", "script"] : ["graph"],
    ...(scriptSpec ? { script: `workflows/${scriptSpec.script}` } : {}),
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

function runtimeFiles(colabDir: string): Array<{ local: string; remote: string }> {
  const runtimeRoot = path.join(colabDir, "runtime");
  const files: Array<{ local: string; remote: string }> = RUNTIME_FILES.map((name) => ({
    local: path.join(runtimeRoot, name),
    remote: name,
  }));
  const workflowsRoot = path.join(colabDir, WORKFLOWS_DIR_NAME);
  const visitWorkflows = (dir: string) => {
    if (!fs.existsSync(dir)) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (entry.name !== "__pycache__") visitWorkflows(path.join(dir, entry.name));
      } else if (entry.name.endsWith(".py")) {
        const full = path.join(dir, entry.name);
        const rel = path.relative(workflowsRoot, full).split(path.sep).join("/");
        files.push({ local: full, remote: path.posix.join(WORKFLOWS_DIR_NAME, rel) });
      }
    }
  };
  visitWorkflows(workflowsRoot);
  return files;
}

function uploadRuntime(colab: ColabRunner, colabDir: string, session: string, remoteDir: string): void {
  const files = runtimeFiles(colabDir);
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
  const colab = deps.colab ?? defaultColabRunner;
  const [cfg, catalog] = deps.catalog ? deps.catalog() : loadColabCatalog(colabDir);
  const scripts = deps.scripts ? deps.scripts() : loadScriptCatalog(colabDir);
  const workflowsDir = path.join(colabDir, WORKFLOWS_DIR_NAME);
  const gpu = opts.gpu ?? "T4";
  const timeout = opts.timeout ?? 3600;
  if (!ALLOWED_GPUS.has(gpu)) throw new Error(`Unsupported GPU: ${gpu}`);
  if (!Number.isInteger(timeout) || timeout <= 0) throw new Error("timeout must be a positive integer");

  const resolvedPaths = packagePaths.map((p) => path.resolve(p));
  const packages = resolvedPaths.map((p) => verifyLocal(p, workflowsDir, cfg, catalog, scripts, colabDir));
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
      `from pathlib import Path\nPath(${JSON.stringify(namespace)}).mkdir(exist_ok=False)\nPath(${JSON.stringify(namespace)}, "workflows").mkdir(exist_ok=True)\n`,
    );
    cpuTouched = true;
    uploadRuntime(colab, colabDir, cpu, namespace);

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
      `from pathlib import Path\nPath(${JSON.stringify(namespace)}).mkdir(exist_ok=False)\nPath(${JSON.stringify(namespace)}, "workflows").mkdir(exist_ok=True)\n`,
    );
    uploadRuntime(colab, colabDir, gpuSession, namespace);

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

export const COLAB_HELP = `instafy colab — 打包任务并在 Colab 上执行（CPU 预检 + GPU 批处理）

用法:
  instafy colab workflows                    列出所有可用 Colab 工作流模板
  instafy colab describe <工作流>            查看模板支持的参数和参考素材数量
  instafy colab pack <task.json> [-o <zip>] [--mode graph|script]  本地冻结并打包任务 ZIP
  instafy colab run <zip...> [选项]          CPU 校验 Drive 缓存后申请 GPU 批量执行
  instafy colab sync [选项]                  同步并校验 colab/workflows 与 task_catalog.json

run 选项:
  --gpu <T4|L4|G4|A100|H100>   GPU 型号（默认 T4）
  --high-mem                   申请高内存 GPU 运行时
  --cpu-session <名称>         复用已有 CPU 会话（执行后不停止）
  -o, --output <目录>          本地结果收回目录（默认 colab/outputs）
  --dry-run                    仅做本地完整性和模板复验，不连 Colab
  --timeout <秒>               单任务超时秒数（默认 3600）

sync 选项（默认离线：基于现有 colab/workflows/ 与 workflows/ 绑定重建 task_catalog.json）:
  --online                     在线连 ComfyUI 拉取原始画布与 /object_info 重建 workflows 与 catalog
  --url <地址>                 ComfyUI 地址（传入后自动启用 --online，否则读 ~/.instafy.json）
  --dir <相对目录>             ComfyUI user/default 下的画布目录（默认 workflows）
  -h, --help                   显示帮助

示例:
  instafy colab workflows
  instafy colab describe pony/pony_t2i.json
  instafy colab sync
  instafy colab sync --online
  instafy colab pack my-task.json -o /tmp/task.zip
  instafy colab run /tmp/task.zip --gpu T4 --dry-run
  instafy colab run /tmp/task.zip --gpu T4
`;

export async function runColabCli(argv: string[], colabDir = DEFAULT_COLAB_DIR): Promise<void> {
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
    const [, catalog] = loadColabCatalog(colabDir);
    for (const [name, spec] of Object.entries(catalog.workflows).sort(([a], [b]) => a.localeCompare(b))) {
      const params = Object.keys(spec.bindings)
        .filter((k) => k !== "prompt" && k !== "negative_prompt")
        .sort()
        .join(", ");
      const refs = `img:${spec.minimum_references.images}-${spec.references.images.length} vid:${spec.minimum_references.videos}-${spec.references.videos.length}`;
      const modes = loadScriptCatalog(colabDir).workflows[name] ? "graph,script" : "graph";
      process.stdout.write(`${name.padEnd(42)}  ${modes.padEnd(12)}  ${refs.padEnd(18)}  ${params}\n`);
    }
    return;
  }

  if (sub === "describe") {
    const workflow = rest[0];
    if (!workflow) throw new ColabUsageError("用法: instafy colab describe <工作流>");
    process.stdout.write(JSON.stringify(describeColabWorkflow(workflow, colabDir), null, 2) + "\n");
    return;
  }

  if (sub === "pack") {
    let taskFile: string | undefined;
    let outFile: string | undefined;
    let mode: "graph" | "script" | undefined;
    for (let i = 0; i < rest.length; i++) {
      const token = rest[i];
      if (token === "-o" || token === "--output" || token === "--out") {
        outFile = rest[++i];
        if (!outFile) throw new ColabUsageError(`${token} 缺少取值`);
      } else if (token === "--mode") {
        const value = rest[++i];
        if (value !== "graph" && value !== "script") {
          throw new ColabUsageError(`--mode 必须是 graph 或 script，收到 "${value ?? ""}"`);
        }
        mode = value;
      } else if (token.startsWith("-")) {
        throw new ColabUsageError(`未知选项: ${token}`);
      } else if (!taskFile) {
        taskFile = token;
      } else {
        throw new ColabUsageError(`多余的参数: ${token}`);
      }
    }
    if (!taskFile) throw new ColabUsageError("用法: instafy colab pack <task.json> [-o <out.zip>] [--mode graph|script]");
    const [cfg, catalog] = loadColabCatalog(colabDir);
    const target = outFile ?? taskFile.replace(/\.json$/i, "") + ".zip";
    packTask(taskFile, target, path.join(colabDir, WORKFLOWS_DIR_NAME), cfg, catalog, { mode, colabDir });
    process.stdout.write(`Task package: ${target}\n`);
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
    executePackages(packages, opts, { colabDir });
    return;
  }

  if (sub === "sync") {
    let online = false;
    let url: string | undefined;
    let remoteDir: string | undefined;
    for (let i = 0; i < rest.length; i++) {
      const token = rest[i];
      if (token === "--online") {
        online = true;
      } else if (token === "--url") {
        url = rest[++i];
        if (!url) throw new ColabUsageError("--url 缺少取值");
      } else if (token === "--dir") {
        remoteDir = rest[++i];
        if (!remoteDir) throw new ColabUsageError("--dir 缺少取值");
      } else {
        throw new ColabUsageError(`未知选项: ${token}`);
      }
    }
    const packagedDir = path.join(PKG_ROOT, "workflows");
    const userDir = resolveWorkflowsDir(undefined, loadConfig());
    const workflowsDirs = userDir === packagedDir ? [packagedDir] : [userDir, packagedDir];
    await syncColabAssets({
      colabDir,
      workflowsDirs,
      online,
      url,
      remoteDir,
    });
    return;
  }

  throw new ColabUsageError(`未知 colab 子命令 "${sub}"，可用: workflows / describe / pack / run / sync`);
}
