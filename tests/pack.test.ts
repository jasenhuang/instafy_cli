import assert from "node:assert/strict";
import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import zlib from "node:zlib";
import { DEFAULT_COLAB_DIR } from "../dist/colab.js";
import { loadPackage } from "../dist/colab-package.js";
import { readZip } from "../dist/colab-zip.js";
import { packTaskFile, packWorkflowTask } from "../dist/task-pack.js";
import { findWorkflow } from "../dist/workflows.js";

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

function mp4Box(type: string, body: Buffer): Buffer {
  const header = Buffer.alloc(8);
  header.writeUInt32BE(8 + body.length, 0);
  header.write(type, 4, 4, "ascii");
  return Buffer.concat([header, body]);
}

function makeFakeMp4(width = 640, height = 360, frames = 120, fps = 24): Buffer {
  const ftyp = mp4Box("ftyp", Buffer.from("isom\x00\x00\x02\x00isom", "binary"));
  const timescale = fps * 1000;
  const duration = frames * 1000;

  const tkhd = Buffer.alloc(92);
  tkhd.writeUInt32BE(0, 0);
  tkhd.writeUInt32BE(1 << 16, 40);
  tkhd.writeUInt32BE(1 << 16, 56);
  tkhd.writeUInt32BE(width << 16, 76);
  tkhd.writeUInt32BE(height << 16, 80);

  const mdhd = Buffer.alloc(24);
  mdhd.writeUInt32BE(timescale, 12);
  mdhd.writeUInt32BE(duration, 16);

  const hdlr = Buffer.alloc(16);
  hdlr.write("vide", 8, 4, "ascii");

  const stts = Buffer.alloc(16);
  stts.writeUInt32BE(1, 4);
  stts.writeUInt32BE(frames, 8);
  stts.writeUInt32BE(1000, 12);

  const stbl = mp4Box("stbl", mp4Box("stts", stts));
  const minf = mp4Box("minf", stbl);
  const mdia = mp4Box("mdia", Buffer.concat([mp4Box("mdhd", mdhd), mp4Box("hdlr", hdlr), minf]));
  const trak = mp4Box("trak", Buffer.concat([mp4Box("tkhd", tkhd), mdia]));
  const moov = mp4Box("moov", trak);
  return Buffer.concat([ftyp, moov]);
}

describe("Unified portable task packaging (`instafy pack`)", () => {
  let tmp: string;

  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-pack-test-"));
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it("packs Director rv2v + audio + reused pose with run.py by default and Colab pure-data mode with --no-runner", async () => {
    const wf = {
      name: "minimax_h3_director_rv2v",
      kind: "video" as const,
      source: "minimax_h3_director/minimax_h3_director_rv2v.json",
      bindings: {
        output: ["7", "filename_prefix"] as [string, string],
        steps: ["726", "value"] as [string, string],
        pose: ["18", "file"] as [string, string],
        prompt: ["5", "global_prompt"] as [string, string],
        seed: ["5", "seed"] as [string, string],
      },
      graph: {
        "18": { class_type: "LoadVideo", inputs: { file: "old.mp4" }, _meta: { title: "instafy:pose" } },
        "726": { class_type: "PrimitiveInt", inputs: { value: 8 }, _meta: { title: "instafy:steps" } },
        "5": {
          class_type: "MiniMaxH3Director",
          inputs: {
            task_type: "rv2v — 参考素材改视频",
            global_prompt: "",
            seed: 1,
            frame_rate: 24,
            width: 480,
            height: 864,
            ref_max_size: 864,
            total_frames: 120,
            timeline_data: JSON.stringify({ version: 4, editMode: "global", timelineMode: "video" }),
          },
        },
        "7": { class_type: "SaveVideo", inputs: { filename_prefix: "video/out", video: ["5", 0] } },
      },
    };

    const img = path.join(tmp, "face.png");
    const vid = path.join(tmp, "source.mp4");
    const aud = path.join(tmp, "bgm.mp3");
    fs.writeFileSync(img, PNG);
    fs.writeFileSync(vid, makeFakeMp4(480, 864, 120, 24));
    fs.writeFileSync(aud, Buffer.from("fake-mp3-data"));

    // Default: bundles run.py for direct unzip + run
    const zipWithRunner = path.join(tmp, "rv2v.zip");
    const packed = await packWorkflowTask({
      workflow: wf,
      outputPath: zipWithRunner,
      id: "rv2v-test-1",
      prompt: "replace subject",
      params: { seed: 123, steps: 6 },
      media: { images: [img], videos: [vid], audios: [aud] },
    });

    const loaded = loadPackage(packed.archivePath, undefined, { allowRunner: true });
    assert.equal(loaded.task.id, "rv2v-test-1");
    assert.deepEqual(loaded.task.references, {
      images: ["inputs/images/01.png"],
      videos: ["inputs/videos/01.mp4"],
      audios: ["inputs/audios/01.mp3"],
      pose: "inputs/videos/01.mp4",
    });
    const entryNames = new Set(readZip(packed.archivePath).entries.map((e) => e.name));
    assert.deepEqual(
      entryNames,
      new Set([
        "task.json",
        "graph.json",
        "sources.json",
        "manifest.json",
        "run.py",
        "inputs/images/01.png",
        "inputs/videos/01.mp4",
        "inputs/audios/01.mp3",
      ]),
    );
    // Strict Colab loader rejects packages containing run.py
    assert.throws(() => loadPackage(packed.archivePath), /do not match the task/);

    // Pure-data mode (--no-runner): 100% readable by strict Colab Python task_package.py
    const pureZip = path.join(tmp, "rv2v-pure.zip");
    await packWorkflowTask({
      workflow: wf,
      outputPath: pureZip,
      id: "rv2v-test-2",
      prompt: "replace subject",
      params: { seed: 123, steps: 6 },
      media: { images: [img], videos: [vid], audios: [aud] },
      includeRunner: false,
    });
    loadPackage(pureZip);
    const pyCheck = spawnSync(
      "python3",
      [
        "-B",
        "-c",
        `import sys; sys.path.insert(0, ${JSON.stringify(path.join(DEFAULT_COLAB_DIR, "runtime"))}); ` +
          `import task_package as p; d = p.load_package(${JSON.stringify(pureZip)}); ` +
          `assert d['task']['id'] == 'rv2v-test-2'; assert d['task']['references']['pose'] == 'inputs/videos/01.mp4'`,
      ],
      { encoding: "utf8" },
    );
    assert.equal(pyCheck.status, 0, pyCheck.stderr);
  });

  it("clears unused media slots to empty string in graph.json", async () => {
    const wf = findWorkflow("flux/flux2_klein_i2i");
    assert.ok(wf);
    const img = path.join(tmp, "one.png");
    fs.writeFileSync(img, PNG);

    const zipOut = path.join(tmp, "flux2.zip");
    await packWorkflowTask({
      workflow: wf,
      outputPath: zipOut,
      id: "flux2-one",
      prompt: "cyberpunk",
      params: { seed: 9 },
      media: { images: [img] },
    });

    const loaded = loadPackage(zipOut, undefined, { allowRunner: true });
    assert.equal(loaded.graph?.["76"].inputs.image, "inputs/images/01.png");
    assert.equal(loaded.graph?.["121"].inputs.image, "");
  });

  it("packTaskFile handles both graph task.json and Colab script task.json", async () => {
    const img = path.join(tmp, "ref.png");
    const vid = path.join(tmp, "src.mp4");
    fs.writeFileSync(img, PNG);
    fs.writeFileSync(vid, makeFakeMp4());

    const scriptTaskFile = path.join(tmp, "aio.json");
    fs.writeFileSync(
      scriptTaskFile,
      JSON.stringify({
        schema_version: 1,
        id: "aio-test-1",
        workflow: "minimax_h3/minimax_h3_singularity_aio.json",
        prompt: "Replace subject",
        references: { images: ["ref.png"], videos: ["src.mp4"] },
        params: { seed: 42 },
      }),
    );
    const scriptZip = path.join(tmp, "aio.zip");
    await packTaskFile(scriptTaskFile, scriptZip);
    const loadedScript = loadPackage(scriptZip);
    assert.equal(loadedScript.task.execution, "script");
    assert.equal(loadedScript.graph, undefined);

    const graphTaskFile = path.join(tmp, "qwen.json");
    fs.writeFileSync(
      graphTaskFile,
      JSON.stringify({
        schema_version: 1,
        id: "qwen-test-1",
        workflow: "qwen/qwen_image_2_1_t2i.json",
        prompt: "A red origami crane",
        references: {},
        params: { seed: 7, steps: 20 },
      }),
    );
    const graphZip = path.join(tmp, "qwen.zip");
    await packTaskFile(graphTaskFile, graphZip);
    const loadedGraph = loadPackage(graphZip, undefined, { allowRunner: true });
    assert.equal(loadedGraph.task.id, "qwen-test-1");
    assert.ok(loadedGraph.graph);
    assert.ok(readZip(graphZip).entries.some((e) => e.name === "run.py"));
  });

  it("unzipped task package runs end-to-end directly via `python3 run.py`", async () => {
    const wf = {
      name: "mini_i2i",
      kind: "image" as const,
      source: "mini/mini_i2i.json",
      bindings: {
        prompt: ["2", "text"] as [string, string],
        image1: ["1", "image"] as [string, string],
        output: ["9", "filename_prefix"] as [string, string],
      },
      graph: {
        "1": { class_type: "LoadImage", inputs: { image: "old.png" } },
        "2": { class_type: "CLIPTextEncode", inputs: { text: "old" } },
        "9": { class_type: "SaveImage", inputs: { images: ["1", 0], filename_prefix: "out" } },
      },
    };
    const refImg = path.join(tmp, "ref.png");
    fs.writeFileSync(refImg, PNG);

    const zipPath = path.join(tmp, "mini.zip");
    await packWorkflowTask({
      workflow: wf,
      outputPath: zipPath,
      id: "mini-e2e-1",
      prompt: "origami bird",
      media: { images: [refImg] },
    });

    // Unzip with Python's zipfile module (same as user running `unzip mini.zip -d unpacked`)
    const unpacked = path.join(tmp, "unpacked");
    const unzip = spawnSync("python3", ["-m", "zipfile", "-e", zipPath, unpacked], { encoding: "utf8" });
    assert.equal(unzip.status, 0, unzip.stderr);
    assert.ok(fs.existsSync(path.join(unpacked, "run.py")));

    // Start a mock ComfyUI HTTP server in a child process
    const mockScript = `
const http = require("node:http");
const png = Buffer.from(process.argv[1], "base64");
const history = {};
let n = 0;
const server = http.createServer((req, res) => {
  if (req.method === "GET" && req.url === "/object_info") {
    res.writeHead(200, { "content-type": "application/json" });
    return res.end(JSON.stringify({
      LoadImage: { input: { required: { image: [["a.png"]] } }, output: ["IMAGE", "MASK"] },
      CLIPTextEncode: { input: { required: { text: ["STRING"] } }, output: ["CONDITIONING"] },
      SaveImage: { input: { required: { images: ["IMAGE"], filename_prefix: ["STRING"] } }, output: [] },
    }));
  }
  if (req.method === "POST" && req.url === "/upload/image") {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("latin1");
      const sub = (body.match(/name="subfolder"\\r\\n\\r\\n([^\\r\\n]+)/) || [])[1] || "";
      const fn = (body.match(/filename="([^"]+)"/) || [])[1] || "img.png";
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ name: fn, subfolder: sub, type: "input" }));
    });
    return;
  }
  if (req.method === "POST" && req.url === "/prompt") {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      n += 1;
      const pid = "e2e-" + n;
      history[pid] = {
        status: { status_str: "success", completed: true, messages: [] },
        outputs: { "9": { images: [{ filename: pid + ".png", subfolder: "", type: "output" }] } },
      };
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ prompt_id: pid }));
    });
    return;
  }
  if (req.method === "GET" && req.url && req.url.startsWith("/history/")) {
    const pid = req.url.slice("/history/".length);
    res.writeHead(200, { "content-type": "application/json" });
    return res.end(JSON.stringify(history[pid] ? { [pid]: history[pid] } : {}));
  }
  if (req.method === "GET" && req.url && req.url.startsWith("/view?")) {
    res.writeHead(200, { "content-type": "image/png" });
    return res.end(png);
  }
  res.writeHead(404);
  res.end();
});
server.listen(0, "127.0.0.1", () => process.stdout.write(String(server.address().port) + "\\n"));
`;
    const child: ChildProcess = spawn(process.execPath, ["-e", mockScript, PNG.toString("base64")], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    const port = await new Promise<number>((resolve, reject) => {
      let buf = "";
      child.stdout!.on("data", (chunk) => {
        buf += chunk.toString();
        const line = buf.split("\n")[0]?.trim();
        if (line && /^\d+$/.test(line)) resolve(Number(line));
      });
      child.on("error", reject);
      child.on("exit", (code) => reject(new Error(`mock server exited early: ${code}`)));
    });

    try {
      const runRes = spawnSync("python3", [path.join(unpacked, "run.py"), "--url", `http://127.0.0.1:${port}`], {
        cwd: unpacked,
        encoding: "utf8",
      });
      assert.equal(runRes.status, 0, runRes.stderr);
      const outPath = runRes.stdout.trim();
      assert.ok(outPath.endsWith("e2e-1.png"), `unexpected stdout: ${outPath}`);
      assert.deepEqual(fs.readFileSync(outPath), PNG);
      assert.ok(fs.existsSync(path.join(unpacked, "outputs", "result.json")));
    } finally {
      child.kill();
    }
  });
});
