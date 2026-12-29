/**
 * Unified `instafy submit` shortcut: execute packed ZIP task(s) on Colab (`--colab`)
 * or on a remote GPU host via SSH (`--ssh <host>`).
 */
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { executePackages, type ExecuteDeps, type ExecuteOptions } from "./colab.js";
import { readZip } from "./colab-zip.js";
import { resolveOutDir } from "./config.js";

export class SubmitUsageError extends Error {}

export const SUBMIT_HELP = `instafy submit — 提交 instafy pack 任务包到 Colab 或 SSH 远程主机执行

用法:
  instafy submit <zip...> --colab [Colab选项]
  instafy submit <zip...> --ssh <host> [SSH选项]

目标（二选一，必填）:
  --colab                      在 Google Colab 执行（复用 instafy colab 流程）
  --ssh <host>                 上传 ZIP 到远程主机解压，运行 run.py 并收回结果

通用选项:
  -o, --out, --output <目录>   本地结果收回目录（--ssh 默认 ./outputs；--colab 默认 colab/outputs）
  --dry-run                    只做本地包校验并预览执行步骤，不连远端
  --json                       以 JSON 打印结果（--ssh 模式）
  -h, --help                   显示帮助

SSH 选项（仅 --ssh）:
  --comfy-root <目录>          远端 ComfyUI 目录（默认 /root/ComfyUI）
  --python <路径>              远端 Python 路径（默认优先 <comfy-root>/.venv/bin/python，否则 python3）
  --free-url <地址>            执行前释放显存的 ComfyUI 地址（默认 http://127.0.0.1:8188）
  --no-free                    执行前不调用 /free 释放显存
  --remote-dir <目录>          远端临时工作根目录（默认 /tmp/instafy-submit）
  --keep-remote                执行完成后保留远端临时目录
  --skip-model-check           透传给 run.py，跳过模型存在性预检

Colab 选项（仅 --colab）:
  --gpu <T4|L4|G4|A100|H100>   GPU 型号（默认 T4）
  --high-mem                   申请高内存 GPU 运行时
  --cpu-session <名称>         复用已有 CPU 会话（执行后不停止）
  --timeout <秒>               单任务超时秒数（默认 3600）

示例:
  instafy submit ./task.zip --ssh novel
  instafy submit ./task.zip --ssh novel -o ./outputs --comfy-root /root/ComfyUI
  instafy submit ./task.zip --colab --gpu A100 --high-mem
  instafy submit ./a.zip ./b.zip --colab --gpu T4 --dry-run
`;

export interface CommandOutput {
  status: number;
  stdout: string;
}

export type CommandRunner = (
  cmd: string,
  args: string[],
  opts?: { captureStdout?: boolean },
) => CommandOutput;

export interface SshSubmitOptions {
  host: string;
  comfyRoot?: string;
  python?: string;
  freeUrl?: string | null;
  remoteDir?: string;
  outDir?: string;
  keepRemote?: boolean;
  skipModelCheck?: boolean;
  dryRun?: boolean;
  json?: boolean;
}

export interface SshSubmitTaskResult {
  package: string;
  taskId: string;
  workflow: string;
  host: string;
  remoteWorkDir: string;
  files: string[];
  dryRun?: boolean;
}

export interface SubmitDeps extends ExecuteDeps {
  exec?: CommandRunner;
  log?: (msg: string) => void;
}

function defaultExec(cmd: string, args: string[], opts: { captureStdout?: boolean } = {}): CommandOutput {
  const res = spawnSync(cmd, args, {
    encoding: "utf8",
    stdio: opts.captureStdout ? ["inherit", "pipe", "inherit"] : "inherit",
  });
  if (res.error) throw res.error;
  return { status: res.status ?? 1, stdout: typeof res.stdout === "string" ? res.stdout : "" };
}

export function shellQuote(value: string): string {
  return "'" + value.replace(/'/g, "'\\''") + "'";
}

function validateHost(host: string): string {
  const trimmed = host.trim();
  if (!trimmed || trimmed.startsWith("-") || /\s/.test(trimmed)) {
    throw new SubmitUsageError(`非法的 SSH 主机名: "${host}"`);
  }
  return trimmed;
}

function inspectZipForSsh(zipPath: string): { taskId: string; workflow: string } {
  const resolved = path.resolve(zipPath);
  if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
    throw new Error(`找不到任务包文件: ${zipPath}`);
  }
  const zip = readZip(resolved);
  const byName = new Map(zip.entries.map((entry) => [entry.name, entry]));
  if (!byName.has("run.py")) {
    throw new Error(`任务包 ${path.basename(zipPath)} 缺少 run.py（打包时请勿使用 --no-runner）`);
  }
  const taskEntry = byName.get("task.json");
  if (!taskEntry) {
    throw new Error(`任务包 ${path.basename(zipPath)} 缺少 task.json`);
  }
  const task = JSON.parse(zip.readEntry(taskEntry).toString("utf8")) as { id?: unknown; workflow?: unknown };
  const rawId = typeof task.id === "string" && task.id.trim() ? task.id.trim() : path.basename(resolved, ".zip");
  const safeId = rawId.replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 48) || "task";
  const workflow = typeof task.workflow === "string" ? task.workflow : "unknown";
  return { taskId: safeId, workflow };
}

function uniqueLocalPath(dir: string, filename: string): string {
  const ext = path.extname(filename);
  const stem = path.basename(filename, ext);
  let candidate = path.join(dir, filename);
  let idx = 2;
  while (fs.existsSync(candidate)) {
    candidate = path.join(dir, `${stem}-${idx}${ext}`);
    idx += 1;
  }
  return candidate;
}

export function submitViaSsh(
  packages: string[],
  opts: SshSubmitOptions,
  deps: Pick<SubmitDeps, "exec" | "log"> = {},
): SshSubmitTaskResult[] {
  const host = validateHost(opts.host);
  const comfyRoot = opts.comfyRoot ?? "/root/ComfyUI";
  const remoteBase = (opts.remoteDir ?? "/tmp/instafy-submit").replace(/\/+$/, "") || "/tmp/instafy-submit";
  const freeUrl = opts.freeUrl === undefined ? "http://127.0.0.1:8188" : opts.freeUrl;
  const outDir = resolveOutDir(opts.outDir);
  const exec = deps.exec ?? defaultExec;
  const log = deps.log ?? ((msg: string) => process.stderr.write(msg + "\n"));

  const inspected = packages.map((pkg) => ({
    pkg: path.resolve(pkg),
    ...inspectZipForSsh(pkg),
  }));

  const pyExpr = opts.python
    ? `PY=${shellQuote(opts.python)}`
    : `if [ -x ${shellQuote(`${comfyRoot}/.venv/bin/python`)} ]; then PY=${shellQuote(`${comfyRoot}/.venv/bin/python`)}; else PY=python3; fi`;

  if (inspected.length > 1) {
    const runTag = crypto.randomBytes(4).toString("hex");
    const batchDir = `${remoteBase}/batch-${runTag}`;
    const slots = inspected.map((item, idx) => {
      const slotDir = `${batchDir}/t${String(idx + 1).padStart(2, "0")}`;
      return {
        ...item,
        slotDir,
        remoteZip: `${slotDir}/task.zip`,
        remoteOut: `${slotDir}/outputs`,
      };
    });

    if (opts.dryRun) {
      for (const slot of slots) {
        log(`[dry-run] SSH ${host} (同进程批跑): ${path.basename(slot.pkg)} (${slot.workflow}) -> ${slot.slotDir}`);
      }
      return slots.map((slot) => ({
        package: slot.pkg,
        taskId: slot.taskId,
        workflow: slot.workflow,
        host,
        remoteWorkDir: slot.slotDir,
        files: [],
        dryRun: true,
      }));
    }

    log(`准备远端批处理目录 ${host}:${batchDir}（共 ${slots.length} 个任务，同进程顺序执行）...`);
    const mkdirCmd = `mkdir -p ${slots.map((s) => shellQuote(s.slotDir)).join(" ")}`;
    const mk = exec("ssh", [host, mkdirCmd]);
    if (mk.status !== 0) {
      throw new Error(`在 ${host} 创建批处理目录失败（退出码 ${mk.status}）`);
    }

    let primaryError: unknown = null;
    try {
      for (const slot of slots) {
        log(`上传 ${path.basename(slot.pkg)} -> ${host}:${slot.remoteZip} ...`);
        const up = exec("scp", [slot.pkg, `${host}:${slot.remoteZip}`]);
        if (up.status !== 0) {
          throw new Error(`上传 ${path.basename(slot.pkg)} 到 ${host} 失败（退出码 ${up.status}）`);
        }
      }

      const runArgs = [
        shellQuote(`${slots[0].slotDir}/run.py`),
        "--comfy-root",
        shellQuote(comfyRoot),
      ];
      if (freeUrl) {
        runArgs.push("--free-url", shellQuote(freeUrl));
      }
      if (opts.skipModelCheck) {
        runArgs.push("--skip-model-check");
      }
      runArgs.push("--batch", ...slots.map((s) => shellQuote(s.slotDir)));

      const remoteCmd = [
        "set -e",
        ...slots.map((s) => `unzip -oq ${shellQuote(s.remoteZip)} -d ${shellQuote(s.slotDir)}`),
        pyExpr,
        `"$PY" ${runArgs.join(" ")}`,
      ].join(" && ");

      log(`在 ${host} 单进程批跑 ${slots.length} 个任务 ...`);
      const run = exec("ssh", [host, remoteCmd], { captureStdout: true });
      if (run.status !== 0) {
        throw new Error(`远端批处理执行失败（退出码 ${run.status}）`);
      }

      const allRemoteFiles = run.stdout
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean);

      fs.mkdirSync(outDir, { recursive: true });
      const batchResults: SshSubmitTaskResult[] = [];
      for (const slot of slots) {
        const remoteFiles = allRemoteFiles.filter((line) => line.startsWith(slot.remoteOut + "/"));
        if (remoteFiles.length === 0) {
          throw new Error(`远端任务 ${slot.taskId} 未返回有效输出文件路径`);
        }
        const downloaded: string[] = [];
        for (const remoteFile of remoteFiles) {
          const localTarget = uniqueLocalPath(outDir, path.posix.basename(remoteFile));
          log(`下载 ${path.posix.basename(remoteFile)} -> ${localTarget}`);
          const dl = exec("scp", [`${host}:${remoteFile}`, localTarget]);
          if (dl.status !== 0) {
            throw new Error(`下载远端输出失败: ${remoteFile}（退出码 ${dl.status}）`);
          }
          downloaded.push(localTarget);
        }
        batchResults.push({
          package: slot.pkg,
          taskId: slot.taskId,
          workflow: slot.workflow,
          host,
          remoteWorkDir: slot.slotDir,
          files: downloaded,
        });
      }
      return batchResults;
    } catch (err) {
      primaryError = err;
      throw err;
    } finally {
      if (!opts.keepRemote) {
        const rm = exec("ssh", [host, `rm -rf ${shellQuote(batchDir)}`]);
        if (rm.status !== 0 && primaryError === null) {
          log(`警告：清理远端目录 ${host}:${batchDir} 失败（退出码 ${rm.status}）`);
        }
      }
    }
  }

  const results: SshSubmitTaskResult[] = [];
  for (const item of inspected) {
    const runTag = crypto.randomBytes(4).toString("hex");
    const workDir = `${remoteBase}/${item.taskId}-${runTag}`;
    const remoteZip = `${workDir}/task.zip`;
    const remoteOut = `${workDir}/outputs`;

    const runArgs = [
      shellQuote(`${workDir}/run.py`),
      "--comfy-root",
      shellQuote(comfyRoot),
      "--out",
      shellQuote(remoteOut),
    ];
    if (freeUrl) {
      runArgs.push("--free-url", shellQuote(freeUrl));
    }
    if (opts.skipModelCheck) {
      runArgs.push("--skip-model-check");
    }
    const remoteCmd = [
      "set -e",
      `unzip -oq ${shellQuote(remoteZip)} -d ${shellQuote(workDir)}`,
      pyExpr,
      `"$PY" ${runArgs.join(" ")}`,
    ].join(" && ");

    if (opts.dryRun) {
      log(`[dry-run] SSH ${host}: ${path.basename(item.pkg)} (${item.workflow}) -> ${workDir}`);
      results.push({
        package: item.pkg,
        taskId: item.taskId,
        workflow: item.workflow,
        host,
        remoteWorkDir: workDir,
        files: [],
        dryRun: true,
      });
      continue;
    }

    log(`准备远端目录 ${host}:${workDir} ...`);
    const mk = exec("ssh", [host, `mkdir -p ${shellQuote(workDir)}`]);
    if (mk.status !== 0) {
      throw new Error(`在 ${host} 创建目录失败（退出码 ${mk.status}）`);
    }

    let primaryError: unknown = null;
    try {
      log(`上传 ${path.basename(item.pkg)} -> ${host}:${remoteZip} ...`);
      const up = exec("scp", [item.pkg, `${host}:${remoteZip}`]);
      if (up.status !== 0) {
        throw new Error(`上传 ${path.basename(item.pkg)} 到 ${host} 失败（退出码 ${up.status}）`);
      }

      log(`在 ${host} 解压并运行 ${item.taskId} (${item.workflow}) ...`);
      const run = exec("ssh", [host, remoteCmd], { captureStdout: true });
      if (run.status !== 0) {
        throw new Error(`远端执行 ${item.taskId} 失败（退出码 ${run.status}）`);
      }

      const remoteFiles = run.stdout
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter((line) => line.startsWith(remoteOut + "/"));

      if (remoteFiles.length === 0) {
        throw new Error(`远端任务 ${item.taskId} 未返回有效输出文件路径`);
      }

      fs.mkdirSync(outDir, { recursive: true });
      const downloaded: string[] = [];
      for (const remoteFile of remoteFiles) {
        const localTarget = uniqueLocalPath(outDir, path.posix.basename(remoteFile));
        log(`下载 ${path.posix.basename(remoteFile)} -> ${localTarget}`);
        const dl = exec("scp", [`${host}:${remoteFile}`, localTarget]);
        if (dl.status !== 0) {
          throw new Error(`下载远端输出失败: ${remoteFile}（退出码 ${dl.status}）`);
        }
        downloaded.push(localTarget);
      }

      results.push({
        package: item.pkg,
        taskId: item.taskId,
        workflow: item.workflow,
        host,
        remoteWorkDir: workDir,
        files: downloaded,
      });
    } catch (err) {
      primaryError = err;
      throw err;
    } finally {
      if (!opts.keepRemote) {
        const rm = exec("ssh", [host, `rm -rf ${shellQuote(workDir)}`]);
        if (rm.status !== 0 && primaryError === null) {
          log(`警告：清理远端目录 ${host}:${workDir} 失败（退出码 ${rm.status}）`);
        }
      }
    }
  }

  return results;
}

export async function runSubmitCli(argv: string[], deps: SubmitDeps = {}): Promise<void> {
  if (argv.length === 0 || argv.includes("-h") || argv.includes("--help")) {
    process.stdout.write(SUBMIT_HELP);
    return;
  }

  const packages: string[] = [];
  let useColab = false;
  let sshHost: string | undefined;
  let outDir: string | undefined;
  let dryRun = false;
  let json = false;

  // Colab options
  const colabOpts: ExecuteOptions = {};
  const colabOnlyUsed: string[] = [];

  // SSH options
  let comfyRoot: string | undefined;
  let pythonBin: string | undefined;
  let freeUrl: string | null | undefined;
  let remoteDir: string | undefined;
  let keepRemote = false;
  let skipModelCheck = false;
  const sshOnlyUsed: string[] = [];

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === "--colab") {
      useColab = true;
    } else if (token === "--ssh") {
      sshHost = argv[++i];
      if (!sshHost) throw new SubmitUsageError("--ssh 需要指定目标主机，例如 --ssh novel");
    } else if (token.startsWith("--ssh=")) {
      sshHost = token.slice("--ssh=".length);
      if (!sshHost) throw new SubmitUsageError("--ssh 需要指定目标主机，例如 --ssh novel");
    } else if (token === "-o" || token === "--out" || token === "--output") {
      outDir = argv[++i];
      if (!outDir) throw new SubmitUsageError(`${token} 缺少取值`);
    } else if (token === "--dry-run") {
      dryRun = true;
    } else if (token === "--json") {
      json = true;
    } else if (token === "--gpu") {
      colabOpts.gpu = argv[++i];
      if (!colabOpts.gpu) throw new SubmitUsageError("--gpu 缺少取值");
      colabOnlyUsed.push("--gpu");
    } else if (token === "--high-mem") {
      colabOpts.highMem = true;
      colabOnlyUsed.push("--high-mem");
    } else if (token === "--cpu-session") {
      colabOpts.cpuSession = argv[++i];
      if (!colabOpts.cpuSession) throw new SubmitUsageError("--cpu-session 缺少取值");
      colabOnlyUsed.push("--cpu-session");
    } else if (token === "--timeout") {
      const raw = argv[++i];
      const num = Number(raw);
      if (!Number.isInteger(num) || num <= 0) throw new SubmitUsageError(`--timeout 必须为正整数，收到 "${raw}"`);
      colabOpts.timeout = num;
      colabOnlyUsed.push("--timeout");
    } else if (token === "--comfy-root") {
      comfyRoot = argv[++i];
      if (!comfyRoot) throw new SubmitUsageError("--comfy-root 缺少取值");
      sshOnlyUsed.push("--comfy-root");
    } else if (token === "--python") {
      pythonBin = argv[++i];
      if (!pythonBin) throw new SubmitUsageError("--python 缺少取值");
      sshOnlyUsed.push("--python");
    } else if (token === "--free-url") {
      freeUrl = argv[++i];
      if (!freeUrl) throw new SubmitUsageError("--free-url 缺少取值");
      sshOnlyUsed.push("--free-url");
    } else if (token === "--no-free") {
      freeUrl = null;
      sshOnlyUsed.push("--no-free");
    } else if (token === "--remote-dir") {
      remoteDir = argv[++i];
      if (!remoteDir) throw new SubmitUsageError("--remote-dir 缺少取值");
      sshOnlyUsed.push("--remote-dir");
    } else if (token === "--keep-remote") {
      keepRemote = true;
      sshOnlyUsed.push("--keep-remote");
    } else if (token === "--skip-model-check") {
      skipModelCheck = true;
      sshOnlyUsed.push("--skip-model-check");
    } else if (token.startsWith("-")) {
      throw new SubmitUsageError(`未知选项: ${token}`);
    } else {
      packages.push(token);
    }
  }

  if (packages.length === 0) {
    throw new SubmitUsageError("请至少提供一个 .zip 任务包路径");
  }
  if (useColab && sshHost) {
    throw new SubmitUsageError("--colab 与 --ssh 不能同时使用，请二选一");
  }
  if (!useColab && !sshHost) {
    throw new SubmitUsageError("请指定执行目标：--colab 或 --ssh <host>");
  }

  if (useColab) {
    if (sshOnlyUsed.length > 0) {
      throw new SubmitUsageError(`--colab 模式不支持 SSH 专用选项: ${sshOnlyUsed.join(", ")}`);
    }
    colabOpts.output = outDir;
    colabOpts.dryRun = dryRun;
    executePackages(packages, colabOpts, deps);
    return;
  }

  if (colabOnlyUsed.length > 0) {
    throw new SubmitUsageError(`--ssh 模式不支持 Colab 专用选项: ${colabOnlyUsed.join(", ")}`);
  }
  const results = submitViaSsh(
    packages,
    {
      host: sshHost!,
      comfyRoot,
      python: pythonBin,
      freeUrl,
      remoteDir,
      outDir,
      keepRemote,
      skipModelCheck,
      dryRun,
      json,
    },
    deps,
  );
  if (json) {
    process.stdout.write(JSON.stringify({ host: sshHost, results }, null, 2) + "\n");
  } else {
    for (const r of results) {
      if (r.dryRun) {
        process.stdout.write(`[dry-run] ${r.taskId} -> ${r.host}:${r.remoteWorkDir}\n`);
      } else {
        for (const f of r.files) {
          process.stdout.write(f + "\n");
        }
      }
    }
  }
}
