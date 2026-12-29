import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import { DEFAULT_COLAB_DIR, DEFAULT_SCRIPTS_DIR, loadColabCatalog } from "../dist/colab.js";
import { packTask } from "../dist/colab-package.js";
import { runSubmitCli, submitViaSsh, SubmitUsageError, type CommandRunner } from "../dist/submit.js";

describe("instafy submit (--colab and --ssh)", () => {
  let tmp = "";
  let zipPath = "";
  let noRunnerZip = "";

  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "instafy-submit-test-"));
    const [cfg, scripts] = loadColabCatalog(DEFAULT_COLAB_DIR, DEFAULT_SCRIPTS_DIR);
    const taskPath = path.join(tmp, "task.json");
    fs.writeFileSync(
      taskPath,
      JSON.stringify({
        schema_version: 1,
        id: "submit-pony-1",
        workflow: "pony/pony_t2i.json",
        prompt: "A red paper crane on a wooden desk",
        negative_prompt: "blurry",
        references: {},
        params: { width: 512, height: 512, steps: 6, cfg: 7, seed: 42 },
      }),
    );
    zipPath = path.join(tmp, "task.zip");
    packTask(taskPath, zipPath, DEFAULT_SCRIPTS_DIR, cfg, scripts, { includeRunner: true });

    noRunnerZip = path.join(tmp, "no-runner.zip");
    packTask(taskPath, noRunnerZip, DEFAULT_SCRIPTS_DIR, cfg, scripts, { includeRunner: false });
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it("validates mutually exclusive --colab / --ssh and option boundaries", async () => {
    await assert.rejects(() => runSubmitCli([zipPath]), SubmitUsageError);
    await assert.rejects(() => runSubmitCli([zipPath, "--colab", "--ssh", "novel"]), SubmitUsageError);
    await assert.rejects(() => runSubmitCli(["--ssh", "novel"]), SubmitUsageError);
    await assert.rejects(() => runSubmitCli([zipPath, "--ssh", "-badhost"]), SubmitUsageError);
    await assert.rejects(() => runSubmitCli([zipPath, "--ssh", "novel", "--gpu", "A100"]), SubmitUsageError);
    await assert.rejects(() => runSubmitCli([zipPath, "--colab", "--comfy-root", "/opt/ComfyUI"]), SubmitUsageError);
  });

  it("rejects --no-runner zip packages in --ssh mode before touching SSH", () => {
    let called = false;
    const exec: CommandRunner = () => {
      called = true;
      return { status: 0, stdout: "" };
    };
    assert.throws(
      () => submitViaSsh([noRunnerZip], { host: "novel", outDir: path.join(tmp, "out") }, { exec, log: () => {} }),
      /缺少 run\.py/,
    );
    assert.equal(called, false);
  });

  it("uploads, unzips, runs run.py, downloads outputs, and cleans up remote dir in --ssh mode", () => {
    const calls: Array<{ cmd: string; args: string[] }> = [];
    const outDir = path.join(tmp, "local-out");
    let capturedWorkDir = "";

    const exec: CommandRunner = (cmd, args) => {
      calls.push({ cmd, args });
      if (cmd === "ssh" && args[1].startsWith("mkdir -p ")) {
        capturedWorkDir = args[1].slice("mkdir -p ".length).replace(/^'|'$/g, "");
        return { status: 0, stdout: "" };
      }
      if (cmd === "ssh" && args[1].includes("run.py")) {
        return { status: 0, stdout: `${capturedWorkDir}/outputs/submit-pony-1_00001_.png\n` };
      }
      if (cmd === "scp" && args[0].includes(":")) {
        fs.writeFileSync(args[1], "fake-png-bytes");
        return { status: 0, stdout: "" };
      }
      return { status: 0, stdout: "" };
    };

    const results = submitViaSsh(
      [zipPath],
      { host: "novel", comfyRoot: "/root/ComfyUI", outDir },
      { exec, log: () => {} },
    );

    assert.equal(results.length, 1);
    assert.equal(results[0].taskId, "submit-pony-1");
    assert.equal(results[0].files.length, 1);
    assert.equal(fs.readFileSync(results[0].files[0], "utf8"), "fake-png-bytes");

    assert.equal(calls.length, 5);
    assert.equal(calls[0].cmd, "ssh");
    assert.match(calls[0].args[1], /^mkdir -p /);
    assert.equal(calls[1].cmd, "scp");
    assert.equal(calls[1].args[0], zipPath);
    assert.equal(calls[2].cmd, "ssh");
    assert.match(calls[2].args[1], /unzip -oq/);
    assert.match(calls[2].args[1], /--comfy-root '\/root\/ComfyUI'/);
    assert.match(calls[2].args[1], /--free-url 'http:\/\/127\.0\.0\.1:8188'/);
    assert.equal(calls[3].cmd, "scp");
    assert.equal(calls[4].cmd, "ssh");
    assert.match(calls[4].args[1], /^rm -rf /);
  });

  it("batches multiple ZIPs into one single SSH Python process via --batch", () => {
    const calls: Array<{ cmd: string; args: string[] }> = [];
    const outDir = path.join(tmp, "batch-out");
    let slotDirs: string[] = [];

    const exec: CommandRunner = (cmd, args) => {
      calls.push({ cmd, args });
      if (cmd === "ssh" && args[1].startsWith("mkdir -p ")) {
        slotDirs = args[1]
          .slice("mkdir -p ".length)
          .split(" ")
          .map((s) => s.replace(/^'|'$/g, ""));
        return { status: 0, stdout: "" };
      }
      if (cmd === "ssh" && args[1].includes("--batch")) {
        return {
          status: 0,
          stdout: `${slotDirs[0]}/outputs/first.png\n${slotDirs[1]}/outputs/second.png\n`,
        };
      }
      if (cmd === "scp" && args[0].includes(":")) {
        fs.writeFileSync(args[1], `img:${path.posix.basename(args[0])}`);
        return { status: 0, stdout: "" };
      }
      return { status: 0, stdout: "" };
    };

    const results = submitViaSsh(
      [zipPath, zipPath],
      { host: "novel", comfyRoot: "/root/ComfyUI", outDir },
      { exec, log: () => {} },
    );

    assert.equal(results.length, 2);
    assert.equal(fs.readFileSync(results[0].files[0], "utf8"), "img:first.png");
    assert.equal(fs.readFileSync(results[1].files[0], "utf8"), "img:second.png");
    const sshRuns = calls.filter((c) => c.cmd === "ssh" && c.args[1].includes("run.py"));
    assert.equal(sshRuns.length, 1, "multiple ZIPs must run in a single Python process");
    assert.match(sshRuns[0].args[1], /--batch/);
  });

  it("supports --dry-run in both --ssh and --colab modes without contacting remotes", async () => {
    let called = false;
    const exec: CommandRunner = () => {
      called = true;
      return { status: 0, stdout: "" };
    };
    await runSubmitCli([zipPath, "--ssh", "novel", "--dry-run"], { exec, log: () => {} });
    assert.equal(called, false);

    let colabCalled = false;
    await runSubmitCli([zipPath, "--colab", "--gpu", "T4", "--dry-run"], {
      colab: () => {
        colabCalled = true;
        return { returncode: 0 };
      },
    });
    assert.equal(colabCalled, false);
  });
});
