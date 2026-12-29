import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import zlib from "node:zlib";
import { compileAllWorkflows, compileWorkflow } from "../dist/compile.js";
import {
  DEFAULT_COLAB_DIR,
  DEFAULT_SCRIPTS_DIR,
  buildRemoteWrapper,
  describeColabWorkflow,
  executePackages,
  loadColabCatalog,
  runColabCli,
  type ColabRunner,
} from "../dist/colab.js";
import {
  digestBuffer,
  jsonBytes,
  loadPackage,
  packTask,
  verifyLocal,
  type ScriptCatalog,
  type SourcesConfig,
} from "../dist/colab-package.js";
import { readZip, writeStoredZip } from "../dist/colab-zip.js";

function pngChunk(kind: string, data: Buffer): Buffer {
  const typeBuf = Buffer.from(kind, "ascii");
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([typeBuf, data]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(zlib.crc32(body) >>> 0, 0);
  return Buffer.concat([lenBuf, body, crcBuf]);
}

const PNG = Buffer.concat([
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
  pngChunk("IHDR", Buffer.from([0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0])),
  pngChunk("IDAT", zlib.deflateSync(Buffer.from([0, 0, 0, 0]))),
  pngChunk("IEND", Buffer.alloc(0)),
]);

const SCRIPTS_DIR = DEFAULT_SCRIPTS_DIR;

describe("Colab TS script-mode packaging and orchestration", () => {
  let tmp: string;
  let cfg: SourcesConfig;
  let scripts: ScriptCatalog;

  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-colab-test-"));
    [cfg, scripts] = loadColabCatalog(DEFAULT_COLAB_DIR, SCRIPTS_DIR);
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  function pack(taskId = "task-1", changes: Record<string, unknown> = {}, includeRunner = true): string {
    const task: Record<string, unknown> = {
      id: taskId,
      workflow: "pony/pony_t2i.json",
      prompt: "A paper crane on a wooden desk.",
      negative_prompt: "blur",
      params: { seed: 42 },
      references: {},
      ...changes,
    };
    const source = path.join(tmp, `${taskId}.json`);
    const output = path.join(tmp, `${taskId}.zip`);
    fs.writeFileSync(source, JSON.stringify(task));
    packTask(source, output, SCRIPTS_DIR, cfg, scripts, { includeRunner });
    return output;
  }

  it("packs and verifies unified Pony script task (with and without run.py), readable by Python task_package.py", () => {
    const archive = pack("pony-1", { params: { seed: 99, width: 512, height: 768, steps: 20, cfg: 6 } });
    const zip = readZip(archive);
    assert.deepEqual(
      new Set(zip.entries.map((e) => e.name)),
      new Set(["task.json", "sources.json", "manifest.json", "run.py", "workflow.py"]),
    );
    const data = loadPackage(archive);
    assert.equal(data.task.execution, "script");
    assert.equal(data.task.script, "scripts/pony/pony_t2i.py");
    assert.equal(data.task.params.seed, 99);
    assert.equal(data.graph, undefined);
    assert.deepEqual(Object.keys(data.sources.models).sort(), [
      "checkpoints/YouR_Asian_GF_V4.safetensors",
      "vae/sdxl_vae.safetensors",
    ]);
    verifyLocal(archive, SCRIPTS_DIR, cfg, scripts);

    // Pure-data (--no-runner) mode also passes identically
    const pureArchive = pack("pony-pure", { params: { seed: 99 } }, false);
    assert.deepEqual(
      new Set(readZip(pureArchive).entries.map((e) => e.name)),
      new Set(["task.json", "sources.json", "manifest.json"]),
    );
    verifyLocal(pureArchive, SCRIPTS_DIR, cfg, scripts);

    const pyCheck = spawnSync(
      "python3",
      [
        "-B",
        "-c",
        `import sys; sys.path.insert(0, ${JSON.stringify(path.join(DEFAULT_COLAB_DIR, "runtime"))}); ` +
          `import task_package as p; d = p.load_package(${JSON.stringify(archive)}); ` +
          `assert d['task']['execution'] == 'script'; assert 'graph' not in d; assert d['task']['script_sha256']`,
      ],
      { encoding: "utf8" },
    );
    assert.equal(pyCheck.status, 0, pyCheck.stderr);
  });

  it("rejects graph execution mode, invalid params, unknown workflow, credentials, and tampered scripts", async () => {
    assert.throws(() => pack("bad-mode", { execution: "graph" }), /Only script execution mode/);
    assert.throws(() => pack("bad-wf", { workflow: "unknown.json" }), /Unknown workflow/);
    assert.throws(() => pack("bad-cred", { api_key: "secret" }), /credentials/);
    assert.throws(() => pack("bad-id", { id: "../bad" }), /Task id/);
    assert.throws(() => pack("bad-param", { params: { unknown: 1 } }), /Unsupported workflow parameters/);
    assert.throws(() => pack("bad-width", { params: { width: 513 } }), /multiple of 8/);
    assert.throws(() => pack("bad-steps", { params: { steps: 1.5 } }), /integer/);
    assert.throws(() => pack("bad-prompt", { prompt: "   " }), /non-empty prompt/);

    // `instafy colab` directly accepts `<zip...>` without nested subcommands
    const dryArchive = pack("cli-dry");
    await runColabCli([dryArchive, "--gpu", "T4", "--dry-run"], DEFAULT_COLAB_DIR, SCRIPTS_DIR, {
      colab: () => {
        throw new Error("should not call colab during dry-run");
      },
    });
    await assert.rejects(() => runColabCli(["--gpu", "T4"]), /instafy colab <zip\.\.\.>/);

    // No stale zip left behind on failure
    assert.equal(fs.existsSync(path.join(tmp, "bad-width.zip")), false);

    // Tampered script catalog hash fails pack & verify
    const archive = pack("ok-script");
    const tampered = structuredClone(scripts);
    tampered.workflows["pony/pony_t2i.json"].script_sha256 = "0".repeat(64);
    assert.throws(() => verifyLocal(archive, SCRIPTS_DIR, cfg, tampered), /trusted catalog/);
  });

  it("normalizes media paths, extracts cleanly, and passes Python task_package.py check", () => {
    fs.writeFileSync(path.join(tmp, "image.png"), PNG);
    fs.writeFileSync(path.join(tmp, "motion.mp4"), Buffer.from("video-fixture"));
    const archive = pack("r2v-1", {
      workflow: "pi-H3/pi_h3_r2v.json",
      negative_prompt: "",
      params: { frames: 124, seed: 7 },
      references: { images: ["image.png"], videos: ["motion.mp4"] },
    });
    const data = loadPackage(archive);
    assert.deepEqual(data.task.references.images, ["inputs/images/01.png"]);
    assert.deepEqual(data.task.references.videos, ["inputs/videos/01.mp4"]);

    const unpacked = path.join(tmp, "unpacked");
    loadPackage(archive, unpacked);
    assert.deepEqual(fs.readFileSync(path.join(unpacked, "inputs/images/01.png")), PNG);
    verifyLocal(archive, SCRIPTS_DIR, cfg, scripts);

    const pyCheck = spawnSync(
      "python3",
      [
        "-B",
        "-c",
        `import sys; sys.path.insert(0, ${JSON.stringify(path.join(DEFAULT_COLAB_DIR, "runtime"))}); ` +
          `import task_package as p; d = p.load_package(${JSON.stringify(archive)}); ` +
          `assert d['task']['id'] == 'r2v-1'; assert d['task']['references']['images'] == ['inputs/images/01.png']`,
      ],
      { encoding: "utf8" },
    );
    assert.equal(pyCheck.status, 0, pyCheck.stderr);
  });

  it("rejects unpinned plugins and strips credentials from sources snapshot", () => {
    cfg.plugins["ComfyUI-GGUF"].ref = null;
    assert.throws(() => pack("qwen-1", { workflow: "qwen/qwen_image_2_1_t2i.json" }), /pinned Git/);

    cfg.core.api_key = "synthetic-secret";
    const archive = pack("clean-1");
    const zip = readZip(archive);
    const srcEntry = zip.entries.find((e) => e.name === "sources.json")!;
    assert.equal(zip.readEntry(srcEntry).toString("utf8").includes("synthetic-secret"), false);

    cfg.core.git = "https://synthetic-secret@github.com/Comfy-Org/ComfyUI.git";
    assert.throws(() => pack("bad-src"), /credentials/);
  });

  it("rejects tampered task, corrupt checksums, zip traversal, duplicate entries, and overwrite", () => {
    const archive = pack("orig");
    const zip = readZip(archive);
    const files = new Map(zip.entries.map((e) => [e.name, zip.readEntry(e)]));

    const t = JSON.parse(files.get("task.json")!.toString("utf8"));
    t.script = "scripts/other.py";
    const tamperedTask = jsonBytes(t);
    const manifest = JSON.parse(files.get("manifest.json")!.toString("utf8"));
    manifest.files["task.json"] = { bytes: tamperedTask.length, sha256: digestBuffer(tamperedTask) };

    const changed = path.join(tmp, "changed.zip");
    writeStoredZip(changed, [
      { name: "task.json", data: tamperedTask },
      { name: "sources.json", data: files.get("sources.json")! },
      { name: "run.py", data: files.get("run.py")! },
      { name: "workflow.py", data: files.get("workflow.py")! },
      { name: "manifest.json", data: jsonBytes(manifest) },
    ]);
    assert.throws(() => verifyLocal(changed, SCRIPTS_DIR, cfg, scripts), /trusted catalog/);

    const badTraversal = path.join(tmp, "traversal.zip");
    writeStoredZip(badTraversal, [{ name: "../escape", data: Buffer.from("x") }]);
    assert.throws(() => loadPackage(badTraversal), /Unsafe/);

    const dup = path.join(tmp, "dup.zip");
    writeStoredZip(dup, [
      { name: "task.json", data: Buffer.from("{}") },
      { name: "task.json", data: Buffer.from("{}") },
    ]);
    assert.throws(() => loadPackage(dup), /Duplicate/);

    const existing = path.join(tmp, "exists.zip");
    fs.writeFileSync(existing, "keep");
    assert.throws(() => pack("exists"));
    assert.equal(fs.readFileSync(existing, "utf8"), "keep");
  });

  it("describes all script workflows accurately", () => {
    assert.ok(Object.keys(scripts.workflows).length >= 19);
    const desc = describeColabWorkflow("pony/pony_t2i.json");
    assert.equal(desc.execution, "script");
    assert.equal(desc.script, "scripts/pony/pony_t2i.py");
    assert.equal(desc.negative_prompt, true);
    assert.deepEqual(desc.params, ["cfg", "height", "refine_denoise", "refine_scale", "refine_steps", "seed", "steps", "width"]);

    const aioDesc = describeColabWorkflow("minimax_h3/minimax_h3_singularity_aio.json");
    assert.equal(aioDesc.execution, "script");
    assert.equal(aioDesc.script, "scripts/minimax_h3/minimax_h3_singularity_aio.py");
    assert.deepEqual(aioDesc.references, { images: { min: 0, max: 9 }, videos: { min: 1, max: 3 } });

    const icDesc = describeColabWorkflow("minimax_h3/minimax_h3_singularity_ic.json");
    assert.equal(icDesc.execution, "script");
    assert.equal(icDesc.script, "scripts/minimax_h3/minimax_h3_singularity_ic.py");
    assert.deepEqual(icDesc.references, { images: { min: 0, max: 9 }, videos: { min: 1, max: 3 } });
  });

  it("packs and verifies minimax_h3_singularity_aio and minimax_h3_singularity_ic", () => {
    fs.writeFileSync(path.join(tmp, "char.png"), PNG);
    fs.writeFileSync(path.join(tmp, "source.mp4"), Buffer.from("video-fixture"));

    const aioArchive = pack("singularity-aio-1", {
      workflow: "minimax_h3/minimax_h3_singularity_aio.json",
      negative_prompt: "",
      prompt: "Replace the person in <Video 1> with <Picture 1>.",
      params: { width: 640, height: 1152, steps: 8, cfg: 1, seed: 42, fps: 24.27, megapixels: 1.4, sol_tau: 1.3 },
      references: { images: ["char.png"], videos: ["source.mp4"] },
    });
    const aioData = loadPackage(aioArchive);
    assert.equal(aioData.task.execution, "script");
    assert.equal(Object.keys(aioData.sources.models).length, 11);
    assert.deepEqual(Object.keys(aioData.sources.plugins).sort(), ["ComfyUI_MiniMaxH3_Director"]);
    verifyLocal(aioArchive, SCRIPTS_DIR, cfg, scripts);

    const icArchive = pack("singularity-ic-1", {
      workflow: "minimax_h3/minimax_h3_singularity_ic.json",
      negative_prompt: "",
      prompt: "Replace the person in <Video 1> with <Picture 1>.",
      params: {
        width: 640,
        height: 1152,
        steps: 8,
        cfg: 1,
        seed: 42,
        megapixels: 2.07,
        ic_sampler: "up4",
        ic_sharp_strength: 0.9,
        sol_tau: 1.3,
      },
      references: { images: ["char.png"], videos: ["source.mp4"] },
    });
    const icData = loadPackage(icArchive);
    assert.equal(icData.task.params.ic_sampler, "up4");
    assert.equal(Object.keys(icData.sources.models).length, 13);
    assert.deepEqual(Object.keys(icData.sources.plugins).sort(), [
      "ComfyUI-OpenH3Regenerate2KIC",
      "ComfyUI_MiniMaxH3_Director",
    ]);
    verifyLocal(icArchive, SCRIPTS_DIR, cfg, scripts);

    assert.throws(
      () =>
        pack("ic-bad", {
          workflow: "minimax_h3/minimax_h3_singularity_ic.json",
          negative_prompt: "",
          params: { ic_sampler: "bogus" },
          references: { images: ["char.png"], videos: ["source.mp4"] },
        }),
      /ic_sampler must be one of/,
    );
  });

  it("dry-run never contacts colab and remote wrapper is valid Python", () => {
    const archive = pack("dry-1");
    let called = false;
    const fakeColab: ColabRunner = () => {
      called = true;
      return { returncode: 0 };
    };
    executePackages([archive], { gpu: "T4", dryRun: true }, { colab: fakeColab, catalog: () => [cfg, scripts] });
    assert.equal(called, false);

    const wrapper = buildRemoteWrapper(
      ["run", "/content/it's-a-task.zip"],
      "/content/runtime",
      "/content/runtime/outputs/log.txt",
    );
    const parse = spawnSync("python3", ["-B", "-c", `import ast, sys; ast.parse(sys.stdin.read())`], {
      input: wrapper,
      encoding: "utf8",
    });
    assert.equal(parse.status, 0, parse.stderr);
  });

  it("rejects models without public download URL before provisioning GPU", () => {
    const archive = pack("no-url-1");
    const cfgNoUrl = structuredClone(cfg);
    for (const m of Object.keys(cfgNoUrl.models)) {
      cfgNoUrl.models[m].sources = [];
    }
    let called = false;
    assert.throws(
      () =>
        executePackages([archive], { gpu: "T4" }, {
          colab: () => {
            called = true;
            return { returncode: 0 };
          },
          catalog: () => [cfgNoUrl, scripts],
        }),
      /missing public download URL/,
    );
    assert.equal(called, false);
  });

  it("rejects duplicate task ids (case-insensitive) before contacting colab", () => {
    const a = pack("v1", { id: "Task-A" });
    const b = pack("v2", { id: "task-a" });
    let called = false;
    assert.throws(
      () =>
        executePackages([a, b], { gpu: "T4" }, {
          colab: () => {
            called = true;
            return { returncode: 0 };
          },
          catalog: () => [cfg, scripts],
        }),
      /unique/,
    );
    assert.equal(called, false);
  });

  it("runs directly on GPU without CPU session or Drive mount, verifies outputs, and always stops GPU", () => {
    const archives = [pack("one"), pack("two")];
    for (const corrupt of [false, true]) {
      const calls: string[][] = [];
      const outDir = path.join(tmp, corrupt ? "corrupt" : "success");
      const fakeColab: ColabRunner = (args) => {
        calls.push([...args]);
        if (args[0] === "download") {
          const src = args[args.length - 2];
          const dest = args[args.length - 1];
          const base = path.posix.basename(src);
          const remoteOutputs = path.posix.dirname(src);
          if (base.startsWith("batch-") && base.endsWith(".json")) {
            const runId = base.replace(/^batch-/, "").replace(/\.json$/, "");
            const tasks = ["one", "two"].map((id) => ({
              id,
              status: "success",
              metadata: `${remoteOutputs}/${id}/${runId}/result.json`,
              files: [
                {
                  path: `${remoteOutputs}/${id}/${runId}/result.png`,
                  bytes: PNG.length,
                  sha256: digestBuffer(PNG),
                },
              ],
            }));
            fs.writeFileSync(dest, JSON.stringify({ tasks, skipped: [] }));
          } else if (base.endsWith(".png")) {
            fs.writeFileSync(dest, corrupt ? Buffer.from("corrupt") : PNG);
          } else {
            fs.writeFileSync(dest, "{}");
          }
        }
        return { returncode: 0 };
      };

      if (corrupt) {
        assert.throws(
          () =>
            executePackages(
              archives,
              { gpu: "T4", output: outDir },
              { colab: fakeColab, catalog: () => [cfg, scripts] },
            ),
          /checksum/,
        );
      } else {
        const result = executePackages(
          archives,
          { gpu: "T4", output: outDir },
          { colab: fakeColab, catalog: () => [cfg, scripts] },
        );
        assert.equal(result?.tasks?.length, 2);
        assert.ok(calls.some((a) => a[0] === "upload" && a[a.length - 1].endsWith("/scripts/pony/pony_t2i.py")));
        assert.ok(calls.some((a) => a[0] === "upload" && a[a.length - 1].endsWith("/sources.json")));
      }
      assert.equal(calls.filter((a) => a[0] === "new").length, 1);
      assert.equal(calls.filter((a) => a.includes("--gpu")).length, 1);
      assert.equal(calls.some((a) => a[0] === "drivemount"), false);
      assert.equal(calls.some((a) => a[0] === "stop" && a[a.length - 1].startsWith("task-gpu-")), true);
    }
  });

  it("auto-discovers workflow scripts in scripts/ and computes live SHA-256 without a central catalog file", () => {
    assert.equal(fs.existsSync(path.join(DEFAULT_COLAB_DIR, "script_catalog.json")), false);
    const tempColab = path.join(tmp, "colab");
    const tempScripts = path.join(tmp, "scripts");
    fs.cpSync(path.join(DEFAULT_COLAB_DIR, "sources.json"), path.join(tempColab, "sources.json"));
    fs.cpSync(SCRIPTS_DIR, tempScripts, { recursive: true });

    const [, before] = loadColabCatalog(tempColab, tempScripts);
    assert.ok(Object.keys(before.workflows).length >= 19);
    const oldSha = before.workflows["pony/pony_t2i.json"].script_sha256;

    const ponyPy = path.join(tempScripts, "pony", "pony_t2i.py");
    fs.appendFileSync(ponyPy, "\n# edit\n");
    const [, after] = loadColabCatalog(tempColab, tempScripts);
    assert.notEqual(after.workflows["pony/pony_t2i.json"].script_sha256, oldSha);
  });

  it("compiles a synced local workflow into scripts/ as a self-describing .py script that runs and packs cleanly", () => {
    const tempColab = path.join(tmp, "colab-compile");
    const tempScripts = path.join(tmp, "scripts-compile");
    fs.mkdirSync(tempScripts, { recursive: true });
    fs.cpSync(path.join(DEFAULT_COLAB_DIR, "sources.json"), path.join(tempColab, "sources.json"));

    // Dry-run does not write to disk
    const dry = compileWorkflow("qwen/qwen_image_2_1_image_edit", {
      colabDir: tempColab,
      scriptsDir: tempScripts,
      dryRun: true,
    });
    assert.equal(fs.existsSync(dry.scriptPath), false);
    assert.equal(dry.workflow, "qwen/qwen_image_2_1_image_edit.json");
    assert.deepEqual(dry.plugins, ["ComfyUI-GGUF"]);
    assert.deepEqual(dry.missingModels, []);
    assert.equal(dry.references.images.min, 0);
    assert.ok(dry.references.images.max >= 1);

    // Real compile writes valid Python script auto-discovered by loadColabCatalog
    const res = compileWorkflow("qwen/qwen_image_2_1_image_edit", {
      colabDir: tempColab,
      scriptsDir: tempScripts,
    });
    assert.equal(fs.existsSync(res.scriptPath), true);

    // Refuses overwrite without --force, allows with --force
    assert.throws(
      () => compileWorkflow("qwen/qwen_image_2_1_image_edit", { colabDir: tempColab, scriptsDir: tempScripts }),
      /已存在/,
    );
    compileWorkflow("qwen/qwen_image_2_1_image_edit", {
      colabDir: tempColab,
      scriptsDir: tempScripts,
      force: true,
    });

    // Unknown workflow throws clear error
    assert.throws(
      () => compileWorkflow("nonexistent_workflow_xyz", { colabDir: tempColab, scriptsDir: tempScripts }),
      /找不到工作流/,
    );

    // Pack & verify using the freshly imported script!
    const [importedCfg, importedScripts] = loadColabCatalog(tempColab, tempScripts);
    assert.ok("qwen/qwen_image_2_1_image_edit.json" in importedScripts.workflows);
    const taskPath = path.join(tmp, "imp-task.json");
    fs.writeFileSync(
      taskPath,
      JSON.stringify({
        id: "imp-1",
        workflow: "qwen/qwen_image_2_1_image_edit.json",
        prompt: "A blue lantern",
        negative_prompt: "blur",
        params: { seed: 7, steps: 10, cfg: 2, width: 512, height: 768 },
        references: {},
      }),
    );
    const outZip = path.join(tmp, "imp-1.zip");
    packTask(taskPath, outZip, tempScripts, importedCfg, importedScripts);
    verifyLocal(outZip, tempScripts, importedCfg, importedScripts);

    // Execute generated Python run() with a mock context to verify syntax & call graph
    const pyExec = spawnSync(
      "python3",
      [
        "-B",
        "-c",
        `import importlib.util
spec = importlib.util.spec_from_file_location('m', ${JSON.stringify(res.scriptPath)})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
calls = []
class Ctx:
    prefix = 'p'
    def prepare_comfy(self): pass
    def clear_vram(self): calls.append(('clear_vram', {}))
    def vae_decode(self, s, v):
        calls.append(('vae_decode', {'samples': s, 'vae': v}))
        return ('decoded_img',)
    def stage_input(self, p, k, i): return p
    def call_node(self, cls, **kw):
        calls.append((cls, kw))
        return tuple(f'{cls}_{i}' for i in range(4))
    def collect_outputs(self): return ['ok.png']
out = m.run(Ctx(), {'prompt': 'hi', 'negative_prompt': 'no', 'seed': 5, 'steps': 8, 'cfg': 2, 'width': 512, 'height': 768}, {'images': [], 'videos': []})
assert out == ['ok.png']
names = [c[0] for c in calls]
assert 'UnetLoaderGGUF' in names and 'TextEncodeQwenImage21' in names and 'KSampler' in names and 'clear_vram' in names and 'vae_decode' in names and 'SaveImageAdvanced' in names, names
`,
      ],
      { encoding: "utf8" },
    );
    assert.equal(pyExec.status, 0, pyExec.stderr);
  });

  it("supports compileAllWorkflows and auto-binds 2-pass params and VRAM cleanup", () => {
    const tempScripts = path.join(tmp, "all-scripts");
    fs.mkdirSync(tempScripts, { recursive: true });

    const first = compileAllWorkflows({ colabDir: DEFAULT_COLAB_DIR, scriptsDir: tempScripts });
    assert.ok(first.compiled.length >= 10, `expected >=10 compiled, got ${first.compiled.length}`);
    assert.equal(first.skipped.length, 0);
    assert.equal(first.failed.length, 0, JSON.stringify(first.failed));

    // Re-running without --force skips all existing scripts
    const second = compileAllWorkflows({ colabDir: DEFAULT_COLAB_DIR, scriptsDir: tempScripts });
    assert.equal(second.compiled.length, 0);
    assert.equal(second.skipped.length, first.compiled.length);

    // Check auto 2-pass params on pony_t2i and wan2_2_14B_t2v
    const pony = first.compiled.find((r) => r.workflow === "pony/pony_t2i.json");
    assert.ok(pony, "pony/pony_t2i.json should be compiled");
    assert.ok(pony.params.includes("refine_steps"), JSON.stringify(pony.params));
    assert.ok(pony.params.includes("refine_denoise"), JSON.stringify(pony.params));
    assert.ok(pony.params.includes("refine_scale"), JSON.stringify(pony.params));
    assert.ok(pony.code.includes("ctx.clear_vram()"));
    assert.ok(pony.code.includes("ctx.vae_decode("));

    const wan = first.compiled.find((r) => r.workflow === "wan/wan2_2_14B_t2v.json");
    assert.ok(wan, "wan/wan2_2_14B_t2v.json should be compiled");
    assert.ok(wan.params.includes("steps"), JSON.stringify(wan.params));
    assert.ok(wan.params.includes("split_step"), JSON.stringify(wan.params));
    assert.ok(wan.code.includes("ctx.clear_vram()"));

    // Check auto dynamic timeline + 2-pass refine + references on MiniMaxH3Director workflows
    const dirWf = first.compiled.find((r) => r.workflow === "minimax_h3_director/minimax_h3_singularity.json");
    assert.ok(dirWf, "minimax_h3_director/minimax_h3_singularity.json should be compiled");
    assert.deepEqual(dirWf.references, { images: { min: 0, max: 9 }, videos: { min: 1, max: 3 } });
    for (const key of ["width", "height", "megapixels", "refine_steps", "refine_denoise", "refine_passes", "seconds", "max_segment_frames"]) {
      assert.ok(dirWf.params.includes(key), `missing param ${key} in ${JSON.stringify(dirWf.params)}`);
    }
    assert.ok(dirWf.code.includes("build_director_timeline("));
    assert.ok(dirWf.code.includes("clear_vram_between_segments=True"));
    assert.ok(dirWf.code.includes("_unwrap_director_images("));
    assert.ok(dirWf.code.includes("_unwrap_director_audio("));
    assert.ok(dirWf.code.includes("tile_count=2"));

    const aioWf = first.compiled.find((r) => r.workflow === "minimax_h3_director/minimax_h3_singularity_aio.json");
    assert.ok(aioWf, "minimax_h3_director/minimax_h3_singularity_aio.json should be compiled");
    assert.ok(aioWf.warnings.some((w) => w.includes("731 (MiniMaxH3DirectorRefine)")));
    assert.ok(!aioWf.plugins.includes("comfyui-easy-use"));
    assert.ok(aioWf.code.includes("float(") && aioWf.code.includes(" * float("));

    const icWf = first.compiled.find((r) => r.workflow === "minimax_h3_director/minimax_h3_singularity_ic.json");
    assert.ok(icWf, "minimax_h3_director/minimax_h3_singularity_ic.json should be compiled");
    assert.ok(icWf.plugins.includes("ComfyUI-OpenH3Regenerate2KIC"));
    assert.ok(!icWf.plugins.includes("comfyui-easy-use"));
    assert.ok(icWf.code.includes("caption=prompt"));
    assert.ok(icWf.code.includes("target_width=_dir_width"));
    assert.ok(icWf.code.includes("target_height=_dir_height"));
    assert.ok(icWf.code.includes("frame_count=_dir_total_frames"));
  });
});
