import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import zlib from "node:zlib";
import { DEFAULT_COLAB_DIR, DEFAULT_SCRIPTS_DIR, executePackages, loadColabCatalog } from "../dist/colab.js";
import { loadPackage, verifyLocal } from "../dist/colab-package.js";
import { readZip } from "../dist/colab-zip.js";
import { packTaskFile } from "../dist/task-pack.js";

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

describe("Unified portable task packaging (`instafy pack`)", () => {
  let tmp: string;

  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-pack-test-"));
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it("packs unified script ZIP accepted by BOTH local run.py and `instafy colab run`", async () => {
    const img = path.join(tmp, "char.png");
    const vid = path.join(tmp, "source.mp4");
    fs.writeFileSync(img, PNG);
    fs.writeFileSync(vid, Buffer.from("fake-mp4-data"));

    const taskFile = path.join(tmp, "ic-task.json");
    fs.writeFileSync(
      taskFile,
      JSON.stringify({
        schema_version: 1,
        id: "ic-unified-1",
        workflow: "minimax_h3/minimax_h3_singularity_ic.json",
        prompt: "Replace person in <Video 1> with <Picture 1>.",
        references: { images: ["char.png"], videos: ["source.mp4"] },
        params: { seed: 42, steps: 8, width: 640, height: 1152, megapixels: 2.07, ic_sampler: "up3" },
      }),
    );

    const outZip = path.join(tmp, "ic.zip");
    const packed = await packTaskFile(taskFile, outZip);
    assert.equal(packed.archivePath, outZip);
    assert.equal(packed.seed, 42);
    assert.equal(packed.task.execution, "script");
    assert.equal(packed.task.script, "scripts/minimax_h3/minimax_h3_singularity_ic.py");

    const entryNames = new Set(readZip(outZip).entries.map((e) => e.name));
    assert.deepEqual(
      entryNames,
      new Set([
        "task.json",
        "sources.json",
        "manifest.json",
        "run.py",
        "workflow.py",
        "inputs/images/01.png",
        "inputs/videos/01.mp4",
      ]),
    );

    // Same ZIP passes strict Colab local verification & dry-run without repacking!
    const [cfg, scripts] = loadColabCatalog(DEFAULT_COLAB_DIR, DEFAULT_SCRIPTS_DIR);
    verifyLocal(outZip, DEFAULT_SCRIPTS_DIR, cfg, scripts);
    executePackages([outZip], { gpu: "A100", dryRun: true }, { colab: () => ({ returncode: 0 }) });

    // Same ZIP passes Python task_package.py verification
    const pyCheck = spawnSync(
      "python3",
      [
        "-B",
        "-c",
        `import sys; sys.path.insert(0, ${JSON.stringify(path.join(DEFAULT_COLAB_DIR, "runtime"))}); ` +
          `import task_package as p; d = p.load_package(${JSON.stringify(outZip)}); ` +
          `assert d['task']['id'] == 'ic-unified-1'; assert d['task']['script'] == 'scripts/minimax_h3/minimax_h3_singularity_ic.py'`,
      ],
      { encoding: "utf8" },
    );
    assert.equal(pyCheck.status, 0, pyCheck.stderr);

    // --no-runner omits run.py and workflow.py
    const pureZip = path.join(tmp, "ic-pure.zip");
    await packTaskFile(taskFile, pureZip, { includeRunner: false });
    const pureEntries = new Set(readZip(pureZip).entries.map((e) => e.name));
    assert.equal(pureEntries.has("run.py"), false);
    assert.equal(pureEntries.has("workflow.py"), false);
    verifyLocal(pureZip, DEFAULT_SCRIPTS_DIR, cfg, scripts);
  });

  it("unzipped `instafy pack` archive runs end-to-end via `python3 run.py --comfy-root ...`", async () => {
    const tempColab = path.join(tmp, "colab");
    const tempScripts = path.join(tmp, "scripts");
    fs.mkdirSync(path.join(tempScripts, "demo"), { recursive: true });
    fs.cpSync(path.join(DEFAULT_COLAB_DIR, "sources.json"), path.join(tempColab, "sources.json"));

    const demoScript = `"""Demo workflow."""
import json
NAME = 'demo/echo_i2i.json'
SPEC = json.loads(r"""
{
  "negative_prompt": false,
  "params": {"seed": {"type": "integer", "min": 0}},
  "references": {"images": {"min": 1, "max": 1}, "videos": {"min": 0, "max": 0}},
  "models": [],
  "plugins": []
}
""")

def run(ctx, params, refs):
    ctx.prepare_comfy()
    staged = ctx.stage_input(refs['images'][0], 'images', 0)
    ctx.call_node('EchoSave', text=params['prompt'], staged=staged, filename_prefix=ctx.prefix)
    ctx.clear_vram()
    return ctx.collect_outputs()
`;
    fs.writeFileSync(path.join(tempScripts, "demo", "echo_i2i.py"), demoScript);

    const refImg = path.join(tmp, "ref.png");
    fs.writeFileSync(refImg, PNG);
    const taskFile = path.join(tmp, "echo.json");
    fs.writeFileSync(
      taskFile,
      JSON.stringify({
        schema_version: 1,
        id: "echo-e2e-1",
        workflow: "demo/echo_i2i.json",
        prompt: "origami bird",
        references: { images: ["ref.png"], videos: [] },
        params: { seed: 7 },
      }),
    );

    const zipPath = path.join(tmp, "echo.zip");
    await packTaskFile(taskFile, zipPath, { scriptsDir: tempScripts, colabDir: tempColab });
    loadPackage(zipPath);

    // Unzip like a user on novel: `unzip echo.zip -d unpacked`
    const unpacked = path.join(tmp, "unpacked");
    const unzip = spawnSync("python3", ["-m", "zipfile", "-e", zipPath, unpacked], { encoding: "utf8" });
    assert.equal(unzip.status, 0, unzip.stderr);
    assert.ok(fs.existsSync(path.join(unpacked, "run.py")));
    assert.ok(fs.existsSync(path.join(unpacked, "workflow.py")));

    // Minimal fake ComfyUI root
    const comfyRoot = path.join(tmp, "ComfyUI");
    fs.mkdirSync(path.join(comfyRoot, "input"), { recursive: true });
    fs.mkdirSync(path.join(comfyRoot, "comfy"), { recursive: true });
    fs.writeFileSync(path.join(comfyRoot, "comfy", "__init__.py"), "");
    fs.writeFileSync(
      path.join(comfyRoot, "comfy", "model_management.py"),
      "def unload_all_models(): pass\ndef soft_empty_cache(): pass\n",
    );
    fs.writeFileSync(
      path.join(comfyRoot, "folder_paths.py"),
      'output_directory = ""\ndef get_output_directory(): return output_directory\n',
    );
    fs.writeFileSync(
      path.join(comfyRoot, "nodes.py"),
      "from pathlib import Path\n" +
        "import folder_paths\n" +
        "class EchoSave:\n" +
        '    FUNCTION = "save"\n' +
        "    def save(self, text, staged, filename_prefix):\n" +
        '        out = Path(folder_paths.get_output_directory()) / f"{filename_prefix}.txt"\n' +
        "        out.parent.mkdir(parents=True, exist_ok=True)\n" +
        '        out.write_text(f"{text}|{staged}")\n' +
        "        return ({},)\n" +
        'NODE_CLASS_MAPPINGS = {"EchoSave": EchoSave}\n',
    );

    const runRes = spawnSync(
      "python3",
      [path.join(unpacked, "run.py"), "--comfy-root", comfyRoot, "--prefix", "e2e_out"],
      { cwd: unpacked, encoding: "utf8" },
    );
    assert.equal(runRes.status, 0, runRes.stderr);
    const outPath = runRes.stdout.trim();
    assert.ok(outPath.endsWith("e2e_out.txt"), `unexpected stdout: ${outPath}`);
    assert.equal(fs.readFileSync(outPath, "utf8"), "origami bird|instafy_script/echo-e2e-1/images/01.png");
  });
});
