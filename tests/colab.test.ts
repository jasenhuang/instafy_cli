import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import zlib from "node:zlib";
import {
  DEFAULT_COLAB_DIR,
  DRIVE,
  buildRemoteWrapper,
  describeColabWorkflow,
  executePackages,
  loadColabCatalog,
  type ColabRunner,
} from "../dist/colab.js";
import { buildTaskCatalog, sanitizeGraph, syncColabAssets } from "../dist/colab-build.js";
import {
  digestBuffer,
  jsonBytes,
  loadPackage,
  loadScriptCatalog,
  packTask,
  verifyLocal,
  type SourcesConfig,
  type TaskCatalog,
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

const WORKFLOWS_DIR = path.join(DEFAULT_COLAB_DIR, "workflows");

describe("Colab TS packaging and orchestration", () => {
  let tmp: string;
  let cfg: SourcesConfig;
  let catalog: TaskCatalog;

  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-colab-test-"));
    [cfg, catalog] = loadColabCatalog(DEFAULT_COLAB_DIR);
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  function pack(taskId = "task-1", changes: Record<string, unknown> = {}): string {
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
    packTask(source, output, WORKFLOWS_DIR, cfg, catalog);
    return output;
  }

  it("freezes Pony graph, contains no models, and passes local verification", () => {
    const archive = pack("pony-1", { params: { seed: 99, width: 512, height: 768, steps: 20, cfg: 6 } });
    const data = loadPackage(archive);
    assert.equal(data.graph["2"].inputs.text, "A paper crane on a wooden desk.");
    assert.equal(data.graph["3"].inputs.text, "blur");
    assert.equal(data.graph["5"].inputs.seed, 99);
    assert.equal(data.graph["13"].inputs.seed, 99);
    assert.equal(data.graph["11"].inputs.value, 20);
    const names = new Set(readZip(archive).entries.map((e) => e.name));
    assert.deepEqual(names, new Set(["task.json", "graph.json", "sources.json", "manifest.json"]));
    verifyLocal(archive, WORKFLOWS_DIR, cfg, catalog);
  });

  it("packs and verifies script-mode tasks without graph.json, alongside graph mode", () => {
    const scriptTask = {
      id: "script-1",
      workflow: "pony/pony_t2i.json",
      prompt: "A paper crane on a wooden desk.",
      negative_prompt: "blur",
      execution: "script",
      params: { seed: 7, width: 512, height: 768, steps: 20, cfg: 6 },
      references: {},
    };
    const source = path.join(tmp, "script-1.json");
    const archive = path.join(tmp, "script-1.zip");
    fs.writeFileSync(source, JSON.stringify(scriptTask));
    packTask(source, archive, WORKFLOWS_DIR, cfg, catalog, { mode: "script", colabDir: DEFAULT_COLAB_DIR });

    const zip = readZip(archive);
    assert.deepEqual(
      new Set(zip.entries.map((e) => e.name)),
      new Set(["task.json", "sources.json", "manifest.json"]),
    );
    const data = loadPackage(archive);
    assert.equal(data.task.execution, "script");
    assert.equal(data.task.script, "workflows/pony/pony_t2i.py");
    assert.equal(data.graph, undefined);
    assert.deepEqual(Object.keys(data.sources.models).sort(), [
      "checkpoints/YouR_Asian_GF_V4.safetensors",
      "vae/sdxl_vae.safetensors",
    ]);
    verifyLocal(archive, WORKFLOWS_DIR, cfg, catalog);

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

    // Same workflow still supports graph mode by default.
    const graphArchive = pack("graph-1");
    const graphData = loadPackage(graphArchive);
    assert.equal(graphData.task.execution, undefined);
    assert.ok(graphData.graph);
    verifyLocal(graphArchive, WORKFLOWS_DIR, cfg, catalog);
  });

  it("validates script params, modes, and workflow script checksums", () => {
    const make = (id: string, changes: Record<string, unknown> = {}) => {
      const task = {
        id,
        workflow: "pony/pony_t2i.json",
        prompt: "A paper crane.",
        negative_prompt: "blur",
        execution: "script",
        params: { seed: 1 },
        references: {},
        ...changes,
      };
      const source = path.join(tmp, `${id}.json`);
      const output = path.join(tmp, `${id}.zip`);
      fs.writeFileSync(source, JSON.stringify(task));
      return { source, output };
    };
    for (const [idx, params] of [{ width: 513 }, { steps: 0 }, { unknown: 1 }, { seed: "1" }].entries()) {
      const { source, output } = make(`bad-script-${idx}`, { params });
      assert.throws(() => packTask(source, output, WORKFLOWS_DIR, cfg, catalog, { colabDir: DEFAULT_COLAB_DIR }));
    }
    const conflict = make("conflict", { execution: "graph" });
    assert.throws(
      () => packTask(conflict.source, conflict.output, WORKFLOWS_DIR, cfg, catalog, { mode: "script", colabDir: DEFAULT_COLAB_DIR }),
      /conflicts/,
    );
    const badScripts = structuredClone(loadScriptCatalog(DEFAULT_COLAB_DIR));
    badScripts.workflows["pony/pony_t2i.json"].script_sha256 = "0".repeat(64);
    const bad = make("bad-sha");
    assert.throws(
      () => packTask(bad.source, bad.output, WORKFLOWS_DIR, cfg, catalog, { scripts: badScripts, colabDir: DEFAULT_COLAB_DIR }),
      /script checksum mismatch/,
    );
    const noScript = make("no-script");
    assert.throws(
      () =>
        packTask(noScript.source, noScript.output, WORKFLOWS_DIR, cfg, catalog, {
          mode: "script",
          scripts: { schema_version: 1, workflows: {} },
          colabDir: DEFAULT_COLAB_DIR,
        }),
      /no script implementation/,
    );
  });

  it("rejects invalid parameters without leaving output files", () => {
    const badParams = [
      { width: 513 },
      { seed: -1 },
      { steps: 0 },
      { seed: true },
      { unknown: 1 },
      { width: "512" },
    ];
    badParams.forEach((params, idx) => {
      assert.throws(() => pack(`invalid-${idx}`, { params }));
      assert.equal(fs.existsSync(path.join(tmp, `invalid-${idx}.zip`)), false);
    });
  });

  it("rejects unknown workflow, credentials in task, and unsafe ids", () => {
    assert.throws(() => pack("t1", { workflow: "unknown.json" }), /Unknown workflow/);
    assert.throws(() => pack("t2", { api_key: "secret" }), /credentials/);
    assert.throws(() => pack("t3", { id: "../bad" }), /Task id/);
  });

  it("normalizes media paths, extracts cleanly, and is readable by Python task_package.py", () => {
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
    assert.equal(data.graph["7"].inputs.image, "inputs/images/01.png");
    assert.equal(data.graph["8"].inputs.file, "inputs/videos/01.mp4");

    const unpacked = path.join(tmp, "unpacked");
    loadPackage(archive, unpacked);
    assert.deepEqual(fs.readFileSync(path.join(unpacked, "inputs/images/01.png")), PNG);
    verifyLocal(archive, WORKFLOWS_DIR, cfg, catalog);

    // Cross-language compatibility: Colab Python runtime must load TS-packed ZIP cleanly
    const pyCheck = spawnSync(
      "python3",
      [
        "-B",
        "-c",
        `import sys; sys.path.insert(0, ${JSON.stringify(path.join(DEFAULT_COLAB_DIR, "runtime"))}); ` +
          `import task_package as p; d = p.load_package(${JSON.stringify(archive)}); ` +
          `assert d['task']['id'] == 'r2v-1'; assert d['graph']['7']['inputs']['image'] == 'inputs/images/01.png'`,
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

  it("rejects modified graphs, corrupt checksums, zip traversal, and duplicate entries", () => {
    const archive = pack("orig");
    const zip = readZip(archive);
    const files = new Map(zip.entries.map((e) => [e.name, zip.readEntry(e)]));

    const g = JSON.parse(files.get("graph.json")!.toString("utf8"));
    g["2"].inputs.text = "tampered";
    const tamperedGraph = jsonBytes(g);
    const manifest = JSON.parse(files.get("manifest.json")!.toString("utf8"));
    manifest.files["graph.json"] = { bytes: tamperedGraph.length, sha256: digestBuffer(tamperedGraph) };

    const changed = path.join(tmp, "changed.zip");
    writeStoredZip(changed, [
      { name: "task.json", data: files.get("task.json")! },
      { name: "graph.json", data: tamperedGraph },
      { name: "sources.json", data: files.get("sources.json")! },
      { name: "manifest.json", data: jsonBytes(manifest) },
    ]);
    assert.throws(() => verifyLocal(changed, WORKFLOWS_DIR, cfg, catalog), /trusted templates/);

    const badTraversal = path.join(tmp, "traversal.zip");
    writeStoredZip(badTraversal, [{ name: "../escape", data: Buffer.from("x") }]);
    assert.throws(() => loadPackage(badTraversal), /Unsafe/);

    const dup = path.join(tmp, "dup.zip");
    writeStoredZip(dup, [
      { name: "task.json", data: Buffer.from("{}") },
      { name: "task.json", data: Buffer.from("{}") },
    ]);
    assert.throws(() => loadPackage(dup), /Duplicate/);
  });

  it("does not overwrite existing output archive", () => {
    const target = path.join(tmp, "task-1.zip");
    fs.writeFileSync(target, "keep");
    assert.throws(() => pack("task-1"));
    assert.equal(fs.readFileSync(target, "utf8"), "keep");
  });

  it("describes workflows accurately and covers all 17 graph templates", () => {
    const desc = describeColabWorkflow("pony/pony_t2i.json");
    assert.equal(desc.workflow, "pony/pony_t2i.json");
    assert.equal(desc.script, "workflows/pony/pony_t2i.py");
    assert.equal(desc.negative_prompt, true);
    assert.deepEqual(desc.params, ["cfg", "height", "seed", "steps", "width"]);
    assert.deepEqual(desc.modes, ["graph", "script"]);
    assert.equal(Object.keys(catalog.workflows).length, 17);
  });

  it("dry-run never contacts colab and remote wrapper is valid Python", () => {
    const archive = pack("dry-1");
    let called = false;
    const fakeColab: ColabRunner = () => {
      called = true;
      return { returncode: 0 };
    };
    executePackages([archive], { gpu: "T4", dryRun: true }, { colab: fakeColab, catalog: () => [cfg, catalog] });
    assert.equal(called, false);

    const wrapper = buildRemoteWrapper(["preflight", "/content/it's-a-task.zip"], "/content/runtime", "/content/drive/MyDrive/aigc/log.txt");
    const parse = spawnSync("python3", ["-B", "-c", `import ast, sys; ast.parse(sys.stdin.read())`], {
      input: wrapper,
      encoding: "utf8",
    });
    assert.equal(parse.status, 0, parse.stderr);
  });

  it("CPU preflight failure never provisions GPU and cleans up owned CPU", () => {
    const archive = pack("cpu-fail");
    const calls: string[][] = [];
    const fakeColab: ColabRunner = (args, code) => {
      calls.push([...args]);
      if (code && code.includes("preflight")) throw new Error("preflight failed");
      return { returncode: 0 };
    };
    assert.throws(() =>
      executePackages([archive], { gpu: "T4" }, { colab: fakeColab, catalog: () => [cfg, catalog] }),
    );
    assert.equal(calls.some((a) => a.includes("--gpu")), false);
    assert.equal(calls.some((a) => a[0] === "stop" && a[a.length - 1].startsWith("task-cpu-")), true);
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
          catalog: () => [cfg, catalog],
        }),
      /unique/,
    );
    assert.equal(called, false);
  });

  it("downloads and verifies outputs on success, detects corruption, and always releases owned GPU", () => {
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
          if (base.endsWith("-staged.json")) {
            fs.writeFileSync(dest, JSON.stringify({ status: "ready" }));
          } else if (base.startsWith("batch-") && base.endsWith(".json")) {
            const runId = base.replace(/^batch-/, "").replace(/\.json$/, "");
            const tasks = ["one", "two"].map((id) => ({
              id,
              status: "success",
              metadata: `${DRIVE}/outputs/${id}/${runId}/result.json`,
              files: [
                {
                  path: `${DRIVE}/outputs/${id}/${runId}/result.png`,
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
              { gpu: "T4", cpuSession: "user-cpu", output: outDir },
              { colab: fakeColab, catalog: () => [cfg, catalog] },
            ),
          /checksum/,
        );
      } else {
        const result = executePackages(
          archives,
          { gpu: "T4", cpuSession: "user-cpu", output: outDir },
          { colab: fakeColab, catalog: () => [cfg, catalog] },
        );
        assert.equal(result?.tasks?.length, 2);
        assert.ok(calls.some((a) => a[0] === "upload" && a[a.length - 1].endsWith("/workflows/pony/pony_t2i.py")));
        assert.equal(
          calls.some(
            (a) =>
              a[0] === "upload" &&
              a[a.length - 2].startsWith(path.join(DEFAULT_COLAB_DIR, "workflows")) &&
              a[a.length - 2].endsWith(".json"),
          ),
          false,
        );
      }
      assert.equal(calls.filter((a) => a.includes("--gpu")).length, 1);
      assert.equal(calls.some((a) => a[0] === "stop" && a[a.length - 1].startsWith("task-gpu-")), true);
      assert.equal(calls.some((a) => a[0] === "stop" && a[a.length - 1] === "user-cpu"), false);
    }
  });

  it("rebuilds task_catalog.json identically from workflow bundles and sanitizes InstafySize/prompts", () => {
    const workflowsDir = path.resolve(DEFAULT_COLAB_DIR, "..", "workflows");
    const rebuilt = buildTaskCatalog(WORKFLOWS_DIR, workflowsDir, catalog.nodes);
    assert.deepEqual(rebuilt, catalog);

    const g: Record<string, { class_type: string; inputs: Record<string, unknown> }> = {
      "1": { class_type: "InstafySize", inputs: { width: 864, height: 480 } },
      "2": { class_type: "CLIPTextEncode", inputs: { text: "private prompt", clip: ["1", 0] } },
      "3": { class_type: "CLIPTextEncode", inputs: { text: "private neg", clip: ["1", 1] } },
    };
    const info = {
      CLIPTextEncode: { input: { required: { text: ["STRING"], clip: ["CLIP"] } }, output: ["CONDITIONING"] },
    };
    const changes = sanitizeGraph(g, info, { negative: ["3", "text"] });
    assert.equal("1" in g, false);
    assert.deepEqual(g["1_width"], { class_type: "PrimitiveInt", inputs: { value: 864 } });
    assert.deepEqual(g["1_height"], { class_type: "PrimitiveInt", inputs: { value: 480 } });
    assert.equal(g["3"].inputs.text, "");
    assert.notEqual(g["2"].inputs.text, "private prompt");
    assert.equal(changes.length, 2);
  });

  it("syncColabAssets runs offline by default and online via ComfyClient", async () => {
    const workflowsDir = path.resolve(DEFAULT_COLAB_DIR, "..", "workflows");
    const tempColab = path.join(tmp, "colab");
    fs.cpSync(path.join(DEFAULT_COLAB_DIR, "sources.json"), path.join(tempColab, "sources.json"));
    fs.cpSync(path.join(DEFAULT_COLAB_DIR, "task_catalog.json"), path.join(tempColab, "task_catalog.json"));
    fs.cpSync(WORKFLOWS_DIR, path.join(tempColab, "workflows"), { recursive: true });

    const offline = await syncColabAssets({ colabDir: tempColab, workflowsDir });
    assert.equal(offline.workflows, 17);
    assert.equal(offline.nodes, Object.keys(catalog.nodes).length);

    // Online sync with a single inventory workflow & mocked ComfyClient
    const onlineColab = path.join(tmp, "colab-online");
    const miniCfg = {
      ...cfg,
      workflows: { "pony/pony_t2i.json": cfg.workflows["pony/pony_t2i.json"] },
    };
    fs.mkdirSync(onlineColab, { recursive: true });
    fs.writeFileSync(path.join(onlineColab, "sources.json"), JSON.stringify(miniCfg));
    const ponyGraph = JSON.parse(fs.readFileSync(path.join(WORKFLOWS_DIR, "pony/pony_t2i.json"), "utf8")).graph;
    const fakeClient = {
      async objectInfo() {
        return catalog.nodes as unknown as Record<string, unknown>;
      },
      async readUserData(filePath: string) {
        assert.equal(filePath, "workflows/pony/pony_t2i.json");
        return Buffer.from(JSON.stringify(ponyGraph));
      },
    };
    const online = await syncColabAssets({
      colabDir: onlineColab,
      workflowsDir,
      online: true,
      client: fakeClient,
    });
    assert.equal(online.workflows, 1);
    assert.equal(fs.existsSync(path.join(onlineColab, "workflows", "pony/pony_t2i.json")), true);
    assert.equal(fs.existsSync(path.join(onlineColab, "task_catalog.json")), true);
  });
});
