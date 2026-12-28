/**
 * Unified local task packer (`instafy pack <task.json>`).
 *
 * Uses the single top-level `scripts/<group>/<name>.py` workflow library shared with
 * `instafy colab run`. By default bundles `run.py` + `workflow.py` so the exact same
 * ZIP can be:
 *   1. Uploaded to novel / any ComfyUI host, unzipped, and run via `python3 run.py`
 *   2. Executed directly on Colab via `instafy colab run <task.zip> --gpu A100`
 * Pass `includeRunner: false` (--no-runner) to omit `run.py` and `workflow.py`.
 */
import fs from "node:fs";
import path from "node:path";
import {
  DEFAULT_COLAB_DIR,
  DEFAULT_SCRIPTS_DIR,
  STANDALONE_RUNNER_PATH,
  loadPackage,
  loadScriptCatalog,
  packTask,
  type NormalizedTask,
  type SourcesConfig,
} from "./colab-package.js";

export { STANDALONE_RUNNER_PATH };

export interface PackTaskFileOptions {
  /** Bundle standalone `run.py` + `workflow.py` (default: true). */
  includeRunner?: boolean;
  scriptsDir?: string;
  colabDir?: string;
  runnerPath?: string;
  log?: (message: string) => void;
}

export interface PackTaskFileResult {
  archivePath: string;
  task: NormalizedTask;
  seed?: number;
}

/**
 * Pack a `task.json` file into a unified portable script task ZIP.
 */
export async function packTaskFile(
  taskFilePath: string,
  outputPath: string,
  opts: PackTaskFileOptions = {},
): Promise<PackTaskFileResult> {
  const absTask = path.resolve(taskFilePath);
  if (!fs.existsSync(absTask) || !fs.statSync(absTask).isFile()) {
    throw new Error(`找不到任务文件: ${taskFilePath}`);
  }
  const scriptsDir = opts.scriptsDir ?? DEFAULT_SCRIPTS_DIR;
  const colabDir = opts.colabDir ?? DEFAULT_COLAB_DIR;
  const sourcesPath = path.join(colabDir, "sources.json");
  if (!fs.existsSync(sourcesPath)) {
    throw new Error(`找不到资源清单: ${sourcesPath}`);
  }
  const cfg = JSON.parse(fs.readFileSync(sourcesPath, "utf8")) as SourcesConfig;
  const scripts = loadScriptCatalog(scriptsDir);

  const archivePath = packTask(absTask, outputPath, scriptsDir, cfg, scripts, {
    includeRunner: opts.includeRunner ?? true,
    runnerPath: opts.runnerPath ?? STANDALONE_RUNNER_PATH,
  });
  const loaded = loadPackage(archivePath);
  const seed = typeof loaded.task.params.seed === "number" ? loaded.task.params.seed : undefined;
  return { archivePath, task: loaded.task, seed };
}
