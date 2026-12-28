/**
 * Colab script-mode task packaging, CPU preflight, and GPU batch execution via `colab` CLI.
 * Pure TypeScript local orchestration; only Python files under colab/runtime and colab/workflows run on Colab.
 */
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  digestFile,
  loadScriptCatalog,
  packTask,
  pathIn,
  verifyLocal,
  type ScriptCatalog,
  type SourcesConfig,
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

export function loadColabCatalog(colabDir = DEFAULT_COLAB_DIR): [SourcesConfig, ScriptCatalog] {
  const cfg: SourcesConfig = JSON.parse(fs.readFileSync(path.join(colabDir, "sources.json"), "utf8"));
  const scripts = loadScriptCatalog(colabDir);
  return [cfg, scripts];
}

export function describeColabWorkflow(workflow: string, colabDir = DEFAULT_COLAB_DIR): Record<string, unknown> {
  const [, scripts] = loadColabCatalog(colabDir);
  const spec = scripts.workflows[workflow];
  if (!spec) throw new Error(`Unknown workflow: ${workflow}`);
  return {
    workflow,
    execution: "script",
    script: `workflows/${spec.script}`,
    params: Object.keys(spec.params).sort(),
    negative_prompt: Boolean(spec.negative_prompt),
    references: spec.references,
    models: spec.models.length,
    plugins: spec.plugins,
  };
}

/** Verify all script files registered in script_catalog.json and refresh their SHA-256 hashes. */
export function syncColabScripts(colabDir = DEFAULT_COLAB_DIR): { workflows: number; updated: string[] } {
  const [cfg, scripts] = loadColabCatalog(colabDir);
  const workflowsRoot = path.join(colabDir, WORKFLOWS_DIR_NAME);
  const updated: string[] = [];

  for (const [name, spec] of Object.entries(scripts.workflows)) {
    const scriptPath = pathIn(workflowsRoot, spec.script);
    if (!fs.existsSync(scriptPath) || !fs.statSync(scriptPath).isFile()) {
      throw new Error(`Missing workflow script for ${name}: ${spec.script}`);
    }
    for (const model of spec.models) {
      if (!(model in cfg.models)) {
        throw new Error(`Workflow ${name} references unknown model in sources.json: ${model}`);
      }
    }
    for (const plugin of spec.plugins) {
      if (!(plugin in cfg.plugins)) {
        throw new Error(`Workflow ${name} references unknown plugin in sources.json: ${plugin}`);
      }
    }
    const sha = digestFile(scriptPath);
    if (spec.script_sha256 !== sha) {
      spec.script_sha256 = sha;
      updated.push(name);
    }
  }

  if (updated.length > 0) {
    fs.writeFileSync(path.join(colabDir, "script_catalog.json"), JSON.stringify(scripts, null, 2) + "\n");
  }
  return { workflows: Object.keys(scripts.workflows).length, updated };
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
  const [cfg, scripts] = deps.catalog ? deps.catalog() : loadColabCatalog(colabDir);
  const workflowsDir = path.join(colabDir, WORKFLOWS_DIR_NAME);
  const gpu = opts.gpu ?? "T4";
  const timeout = opts.timeout ?? 3600;
  if (!ALLOWED_GPUS.has(gpu)) throw new Error(`Unsupported GPU: ${gpu}`);
  if (!Number.isInteger(timeout) || timeout <= 0) throw new Error("timeout must be a positive integer");

  const resolvedPaths = packagePaths.map((p) => path.resolve(p));
  const packages = resolvedPaths.map((p) => verifyLocal(p, workflowsDir, cfg, scripts));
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

export const COLAB_HELP = `instafy colab — 打包 script 任务并在 Colab 上执行（CPU 预检 + GPU 批处理）

用法:
  instafy colab workflows                    列出所有可用 Colab script 工作流
  instafy colab describe <工作流>            查看工作流支持的参数和参考素材数量
  instafy colab pack <task.json> [-o <zip>]  本地冻结并打包 script 任务 ZIP
  instafy colab run <zip...> [选项]          CPU 校验 Drive 缓存后申请 GPU 批量执行
  instafy colab sync                         校验 colab/workflows/*.py 并刷新 script_catalog.json 哈希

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
  instafy colab sync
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
    const [, scripts] = loadColabCatalog(colabDir);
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
    process.stdout.write(JSON.stringify(describeColabWorkflow(workflow, colabDir), null, 2) + "\n");
    return;
  }

  if (sub === "pack") {
    let taskFile: string | undefined;
    let outFile: string | undefined;
    for (let i = 0; i < rest.length; i++) {
      const token = rest[i];
      if (token === "-o" || token === "--output" || token === "--out") {
        outFile = rest[++i];
        if (!outFile) throw new ColabUsageError(`${token} 缺少取值`);
      } else if (token.startsWith("-")) {
        throw new ColabUsageError(`未知选项: ${token}`);
      } else if (!taskFile) {
        taskFile = token;
      } else {
        throw new ColabUsageError(`多余的参数: ${token}`);
      }
    }
    if (!taskFile) throw new ColabUsageError("用法: instafy colab pack <task.json> [-o <out.zip>]");
    const [cfg, scripts] = loadColabCatalog(colabDir);
    const target = outFile ?? taskFile.replace(/\.json$/i, "") + ".zip";
    packTask(taskFile, target, path.join(colabDir, WORKFLOWS_DIR_NAME), cfg, scripts);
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
    if (rest.length > 0) {
      throw new ColabUsageError(`未知选项: ${rest[0]}`);
    }
    const result = syncColabScripts(colabDir);
    process.stdout.write(
      `Colab sync: ${result.workflows} script workflows verified` +
        (result.updated.length > 0 ? ` (${result.updated.length} hashes updated: ${result.updated.join(", ")})` : "") +
        "\n",
    );
    return;
  }

  throw new ColabUsageError(`未知 colab 子命令 "${sub}"，可用: workflows / describe / pack / run / sync`);
}
