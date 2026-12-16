# novel 工作流的 Colab Task 入口

17 条工作流统一采用 **Task 模式**（本地 TS 打包 → CPU 校验 Drive 缓存 → GPU 批处理 → 收回结果），由 `instafy colab` 驱动。Colab 工作流统一放在 `workflows/`：每条工作流按相对路径分组，同一目录下同时保存 graph 模板 `.json` 和显式 script 实现 `.py`；公共运行时代码放在 `runtime/`，静态配置放在 `colab/`。本地 CLI 与构建逻辑位于 `instafy_cli/src/`（纯 TypeScript）；TS 测试在 `instafy_cli/tests/`，Python 运行时测试在 `colab/tests/`。（项目根目录的 `instafy_cli/workflows/` 是本地 `instafy` CLI 从 novel 同步的缓存，与 Colab 的 `colab/workflows/` 分开。）

**已生成模板不等于已在 Colab 全部跑通。** 17 条工作流中，Pony 已在 Colab T4 上完成安装和出图验证，其它工作流尚未进行 GPU 推理验证。没有自动替换找不到的模型，也没有删除原工作流中的附加 LoRA（pi-H3 的明确迁移差异除外）。

## 正式入口：先打包任务，再启动 GPU

新增的任务入口不需要修改 Notebook。流程是：本地冻结提示词、参数、参考素材及资源版本 → CPU 校验素材和 Drive 模型缓存并上传任务包 → 申请 GPU → 同批顺序执行 → 保存结果及日志 → 释放本次创建的会话。

### 任务定义

每个任务使用一份 JSON，包含 `id`、`workflow`、`prompt`、可选 `negative_prompt`、`references.images/videos` 和 `params`。例子见 [Pony 任务 1](examples/pony_01.json)、[Pony 任务 2](examples/pony_02.json)、[pi-H3 R2V 任务](examples/pi_h3_r2v.json)。

- 工作流名称使用 `colab/workflows/` 下的相对路径，包含 `.json` 后缀（同一路径的 `.py` 为对应 script 实现）。
- 任务 ID 使用 1–64 个英文字母、数字、下划线或连字符；同一批不能重复（忽略大小写，以避免不同文件系统上的目录冲突）。
- 素材路径相对于任务 JSON 所在目录，不允许绝对路径或越过该目录。视频示例需要自行放入 `examples/inputs/reference.png` 和 `examples/inputs/motion.mp4`。
- 提示词单独填写，不需要知道节点 ID。`params` 只允许该模板明确支持的字段；不会静默忽略未知参数。
- 可选字段 `execution` 可指定 `graph` 或 `script`；不写时默认走 graph。也可以在打包时用 `--mode graph|script` 指定，两种方式冲突会报错。
- Pony 的 `seed` 同时应用到两轮采样，`steps` 控制一采；原图二采 15 步、denoise=0.5 和 1.5× 放大保持不变。
- MiniMax H3 尺寸须为 32 的倍数；pi-H3 帧数是 124–362 范围内的 17k+5，使用固定两步 DWD 链路，不提供任意采样步数覆盖。

先查看某个工作流支持的参数和素材数量：

```bash
instafy colab describe pony/pony_t2i.json
```

### 双执行模式：graph 与 script 共存

同一份任务包格式和同一条执行流程同时支持两种后端：

- **graph**（默认，旧包完全兼容）：打包 `graph.json`，Colab 启动一次 ComfyUI HTTP 服务并提交 API 图。现存 17 条工作流都可以继续用该模式。
- **script**（17 条工作流均已生成 script 实现）：不生成 `graph.json`，打包时从 `script_catalog.json` 取脚本路径和 SHA-256，写入 `task.json` 的 `execution: "script"`、`script`、`script_sha256`；Colab 直接用子进程执行 `workflows/<分组>/<name>.py` 中的 `run(ctx, params, refs)`（上传后位于 `<namespace>/workflows/<分组>/<name>.py`），不启动 HTTP 服务。任务包内同样只有 `task.json`、`sources.json`、`manifest.json` 和 `inputs/`，不携带 Python 代码。17 条脚本全部是显式 Python 代码：每个节点按依赖顺序写成 `ctx.call_node(...)` 调用，参数/素材绑定时直接使用局部变量和条件分支（未提供的可选参考节点跳过对应输入）；`run()` 末尾通过 `ctx.collect_outputs()` 返回输出文件。`workflows/pony/pony_t2i.py` 为手写参考实现，其余 16 条由 `tools/generate_scripts.py` 从 `workflows/**/*.json` 生成显式调用代码。`script_catalog.json` 的 `script` 字段相对于 `colab/workflows/`，任务包 `task.json` 中的 `script` 写成上传后的运行时相对路径 `workflows/<分组>/<name>.py`。Colab 上传时只上传 `colab/workflows/` 下的 `.py` 并保留分组目录，graph JSON 模板不上传。

```bash
# 默认 graph 打包
instafy colab pack task.json -o graph.zip
# 显式 script 打包（任务 JSON 里写 "execution": "script" 也可以）
instafy colab pack task.json -o script.zip --mode script
# 同一个工作流两种模式可以在一个批次里顺序执行；全 script 批次不会启动 ComfyUI server
instafy colab run graph.zip script.zip --gpu T4
```

CPU preflight、Drive 模型校验、任务 staging、GPU 批处理、失败/超时语义、结果下载与 `result.json`/批次报告结构对两种模式共用；批内混合时公共依赖只准备一次，graph 任务首次出现时才惰性启动 ComfyUI 服务。`script_catalog.json` 已为全部 17 条工作流登记脚本、参数 schema、素材上下限和模型/插件依赖；`tools/generate_scripts.py` 可从 `workflows/` 和 `task_catalog.json` 重新生成脚本与 catalog（Pony 手写脚本除外）。script 模式尚未在真实 Colab GPU 上验证，先用同一任务分别以两种模式打包做 A/B 对比。

### 1. 在本地打包

```bash
instafy colab pack instafy_cli/colab/examples/pony_01.json -o /tmp/pony-001.zip
instafy colab pack instafy_cli/colab/examples/pony_02.json -o /tmp/pony-002.zip
```

ZIP 内包含 `task.json`、冻结后的 `graph.json`、资源版本快照 `sources.json`、SHA-256 清单 `manifest.json` 以及（如有参考素材时）`inputs/` 中的规范化素材。**不包含模型权重、Python 代码、API Key 或浏览器 Cookie。**不会覆盖已存在的包文件；修改任务后请指定新的包文件名。

任务包 ZIP 解压后的目录结构如下（示例见 [examples/pony_01.zip](examples/pony_01.zip) 及展开目录 [examples/pony_01/](examples/pony_01/)）：

```text
<task>.zip
├── task.json               # 规范化后的任务定义（schema_version、id、workflow、prompt、params、规范化后的 references）
├── graph.json              # 填入提示词/参数/素材路径并剪掉未使用可选节点后的 ComfyUI API 图
├── sources.json            # 本任务所需的资源快照（ComfyUI core commit、插件 commit、模型 bytes + sha256）
├── manifest.json           # 包内除自身外所有文件的 bytes 与 sha256 校验清单（schema_version=1）
└── inputs/                 # 仅当任务包含参考素材时存在，按类型与序号重命名
    ├── images/
    │   ├── 01.png
    │   └── 02.jpg
    └── videos/
        └── 01.mp4
```

打包时检查模板、插件固定版本、参数、必需素材和图连接。执行前还会对照当前可信模板重新构建图，拒绝私自修改图或资源快照的包。素材是私有任务数据，不要公开共享包含私人素材的任务包。

### 2. 只读检查一批任务

```bash
instafy colab run /tmp/pony-001.zip /tmp/pony-002.zip --gpu T4 --dry-run
```

此命令只做本地完整性和模板校验，**不连接 Colab、不创建会话、不检查 Drive 缓存**。

### 3. 执行

```bash
instafy colab run /tmp/pony-001.zip /tmp/pony-002.zip --gpu T4
```

不提供 `--cpu-session` 时会先创建临时 CPU 会话，预检完成后停止。若已有可用的 CPU 会话，可追加 `--cpu-session <名称>`；此时只使用、保留该会话，并清理本次独立临时目录，不覆盖其根目录的脚本。

CPU 阶段会确认 Drive 真的挂载，校验图片可解码、视频有视频流，以及本批每个共享模型的大小与 SHA-256。图片使用 Colab 自带的 Pillow，视频使用 ffprobe；缺少解码工具会在 CPU 阶段报错。全部通过才将任务包保存到 `MyDrive/aigc/tasks/<id>/<包哈希>.zip`，然后申请 GPU。缓存不齐会停在 CPU 阶段，**不会到 GPU 上临时从公网下载模型**；请先用 CPU 下载入口或手动补齐有授权的模型。

GPU 阶段只准备本批模型和插件，ComfyUI 只启动一次，任务顺序执行。同一批模型总量须能放入 GPU 运行时的本地磁盘。模型复制、Git 拉取和 Python 依赖安装仍会占用 GPU 运行时分配时长；这不是“GPU 启动后完全没有准备工作”。大型视频模型可根据账号支持情况使用 `--gpu A100 --high-mem`，但显存、RAM、量化内核及视频链路仍需先做单任务验证。

新会话挂载 Drive 可能要求浏览器/手机授权，无法保证免交互。只读检查不会触发授权；正式运行时按 CLI 提示操作。挂载或环境准备失败也会尝试释放本次 GPU，不会停止用户传入的 CPU 会话或其它已有会话。若释放失败，CLI 会明确报出需手动清理的会话。

### 结果与失败处理

- Drive：`MyDrive/aigc/outputs/<id>/<run_id>/` 中保存图像/视频与 `result.json`；结果记录任务包路径及 SHA-256、原任务参数、输出校验信息和耗时。
- 批次状态：`MyDrive/aigc/outputs/batch-<run_id>.json`。
- 完整执行日志和 ComfyUI 日志也保存在该输出目录；本地默认收回到 `colab/outputs/`，可用 `--output` 修改本地目录。
- 每次执行使用独立 run_id，不覆盖之前的结果。本地收回的图像/视频再次校验大小和 SHA-256。
- 普通任务失败会记录原因并继续下一任务；超时意味着采样可能仍在运行，因此终止本批后续任务并标为 skipped，关闭本次 ComfyUI 后释放 GPU。
- `--timeout` 指每个任务的执行超时，默认 3600 秒。

目前任务参数目录覆盖 17 个模板，未锁定插件版本、模型缺失或缓存不齐的工作流会在打包或 CPU 预检阶段被拦截。任务引擎已通过本地 TS + Python 模拟及跨语言完整性测试，**尚未进行真实 Colab 批量验收**；此前只有 Pony 单任务在 T4 上实测出图。

## 用 CPU 运行时预下载到 Drive

入口：[tools/download_models.ipynb](tools/download_models.ipynb)。

1. 导入 Colab，将硬件加速器设为 **None / 无**，不申请 GPU。
2. 上传 `tools/download_models.py` 和 `sources.json`，运行只读预览。
3. 挂载 Google Drive，按弹窗授权。在 Drive 存储页面查看剩余容量，将 Notebook 的 `DRIVE_FREE_GB` 改为实际剩余 GB；不是账号总容量，也不使用挂载目录的 disk_usage 冒充配额。
4. 执行下载单元，只下载有来源且有 SHA-256 的模型到 `MyDrive/aigc/models/`。当前是 68 个、约 316.45 GB，15 个未解析条目跳过。Civitai 资源需在 Colab Secrets 配置 `CIVITAI_TOKEN` 并允许 Notebook 访问；不把 Key 写入配置。
5. 下载支持 `.part` 续传，已有文件校验通过后跳过；不覆盖不匹配文件。单个失败后继续其它模型，最终用非零退出码提醒失败项。
6. 状态保存在 `MyDrive/aigc/models/.download-status.json`，可查看失败原因。Colab 中断后重新挂载同一 Drive 并重跑即可重新检查、续传。

该模式不克隆 ComfyUI、不安装插件或 Python 依赖、不调用 GPU 检查。Drive 写入可能限流，挂载及会话中断仍需实测；本地测试通过不代表 Drive 下载完成。现有 GPU 工作流 Notebook 尚未自动从 Drive 复制模型，需要在推理前另行复制所需缓存到 `/content/novel-comfyui/models/` 并校验。

本地只读预览全部下载清单：

```bash
python3 instafy_cli/colab/tools/download_models.py --plan-downloads
```

## Civitai 来源核验

已对原来 49 个未解析模型计算 novel 文件 SHA-256，全部大小与配置一致；用授权 API 同时核对哈希和精确字节数，新解析了 23 个来源（约 54.08 GB）。随后在 Hugging Face 按精确 SHA-256 和字节数匹配到 Qwen 的两个条目、Sulphur-3 LoRA、两份 LightX2V LoRA、两份 Wan doggystyle LoRA、NSFW Wan UMT5、Black Forest Labs 官方 `FLUX.2-small-decoder` 中的 `full_encoder_small_decoder.safetensors`、Comfy-Org 的 `z_image_int8_convrot.safetensors`，以及 `qwen-image-2.1-UC-Q8_0.gguf`。现在共有 68 个模型带来源、15 个仍未解析；历史 Civitai 查询结果保留，不做同名替换。

新增的 Hugging Face 地址均通过 GET Range 探测，并返回与配置一致的完整文件大小。`full_encoder_small_decoder.safetensors`、`z_image_int8_convrot.safetensors` 和 `qwen-image-2.1-UC-Q8_0.gguf` 已完整下载到 Drive，并在 Drive 端通过字节数与 SHA-256 校验。Civitai 新地址中原有 22 个探测成功；同一 VAE 的 Civitai 下载端需要付费访问，现已改用官方 Hugging Face 固定 commit 地址。所有已核实的下载地址统一保存在 `sources.json`，不包含 API Key 或短期签名地址。

## Qwen 补源与 GGUF 插件

Qwen VAE 在 `Comfy-Org/Qwen-Image-2.1` 找到了与 novel 完全一致的 SHA-256 和 675509688 字节文件；原 Q8_0 GGUF 在 `abenzerps/Qwen-Image-2.1-Turbo-Quantized` 找到相同 SHA-256 和 7687189664 字节文件。下载 URL 固定到 Hugging Face 仓库 commit，并带 hf-mirror 备用地址；两个下载入口均通过 1 KB GET Range 探测（206）。不能仅用相同文件名替换：例如 unsloth 的同名 Q8_0 文件哈希和大小均不同，没有采用。

`ComfyUI-GGUF` 按本次查询时最新 commit `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` 固定。最新源码中普通 `UnetLoaderGGUF` 仍仅要求 `unet_name`，无需修改现有图。4 条 Qwen 的下载源和插件版本配置已齐备，完整缓存下载及 GPU 生成仍需实际验证。

## 工作流索引

以下为 17 条工作流的当前模板与依赖状态（实时参数与素材约束可用 `instafy colab workflows` / `describe` 查看）：

| 分类 | Graph / Script | 依赖配置状态 |
| --- | --- | --- |
| Flux | [flux1_dev_t2i](workflows/flux/flux1_dev_t2i.json) | 齐备，需 Civitai 授权及 GPU 实测 |
| Flux | [flux2_klein_i2i](workflows/flux/flux2_klein_i2i.json) | 来源已匹配，VAE 下载端 403 待复验 |
| Flux | [flux2_klein_t2i](workflows/flux/flux2_klein_t2i.json) | 来源已匹配，VAE 下载端 403 待复验 |
| LTX | [ltx-2b-t2v](workflows/itx/ltx-2b-t2v.json) | 齐备，待 GPU 实测 |
| MiniMax H3 | [minimax_h3_i2v](workflows/minimax_h3/minimax_h3_i2v.json) | 待补模型源 |
| MiniMax H3 | [minimax_h3_r2v](workflows/minimax_h3/minimax_h3_r2v.json) | 齐备，待 GPU 实测 |
| pi-H3 | [pi_h3_i2v](workflows/pi-H3/pi_h3_i2v.json) | 齐备，待 GPU 实测 |
| pi-H3 | [pi_h3_r2v](workflows/pi-H3/pi_h3_r2v.json) | 齐备，待 GPU 实测 |
| Pony | [pony_t2i](workflows/pony/pony_t2i.json) | 已在 T4 实测出图，768×1152 |
| Qwen | [NoctQ_Anime_V1_workflow](workflows/qwen/NoctQ_Anime_V1_workflow.json) | 来源齐备，待缓存及 GPU 实测 |
| Qwen | [NoctQ_V4_workflow](workflows/qwen/NoctQ_V4_workflow.json) | 来源齐备，待缓存及 GPU 实测 |
| Qwen | [qwen_image_2_1_image_edit](workflows/qwen/qwen_image_2_1_image_edit.json) | 来源及插件齐备，待缓存及 GPU 实测 |
| Qwen | [qwen_image_2_1_t2i](workflows/qwen/qwen_image_2_1_t2i.json) | 来源及插件齐备，待缓存及 GPU 实测 |
| Wan | [wan2_2_14B_i2v](workflows/wan/wan2_2_14B_i2v.json) | 待补模型源 |
| Wan | [wan2_2_14B_t2v](workflows/wan/wan2_2_14B_t2v.json) | 待补模型源 |
| Wan | [wan_animate2_v2v](workflows/wan/wan_animate2_v2v.json) | 齐备，待 GPU 实测 |
| Z-image | [zimage_turbo_t2i](workflows/zimage/zimage_turbo_t2i.json) | 齐备，需 Civitai 授权及 GPU 实测 |

“已知权重”不包含依赖、临时文件和输出，缺失模型也未计入，不能视为完整容量预算。

## Pony 首次 GPU 实测

已用 Colab Tesla T4（15 GB 显存）和 ComfyUI v0.46.0 跑通 `pony/pony_t2i.json`。使用中性折纸鸟提示词，保留原图参数：初始 512×768、Euler/normal、28 步一采、1.5× latent 放大、15 步二采（denoise=0.5）、CFG 7、seed 42。

- 输出：768×1152 PNG，891148 字节；[本地图片](outputs/pony-test/pony-test.png)、[运行参数与校验信息](outputs/pony-test/result.json)、[ComfyUI 日志](outputs/pony-test/comfyui.log)。
- ComfyUI 任务执行耗时 52.47 秒；包含服务启动、轮询和关闭的运行阶段为 74.32 秒。
- 本次 GPU 会话的 Drive 授权未完成，改为通过已核实的 Civitai 来源下载并校验两个模型，耗时 162.91 秒。此结果不验证 Drive→本地复制流程，也不代表其它模型或更大尺寸的显存表现。
- 图片及参数信息已保存到 Drive `MyDrive/aigc/outputs/pony-test/`，再次读取的图片 SHA-256 与本地一致。试跑完成后已释放本次 T4 会话，未停止其它 CPU 会话。

## 转换规则与差异

- 按画布的 `widgets_values_named` 映射参数，避免自定义类型及动态控件导致位置错配。子图展开、静音和旁路复用本项目 Instafy 的转换器。
- InstafySize 没有已确认 Git 源，用两个内置 PrimitiveInt 替代，保留宽高与连线。
- 两条 pi-H3 入口采用已评审的两步 DWD 链路，864×480、124 帧，不启用附加 LoRA；采样结果直接接 DWD Decode。原始图的“latent 超分后接 DWD”不可用，因此不照搬。Steppe 独立链路可通过公共脚本选择 `pi_h3_i2v_steppe` 或 `pi_h3_r2v_steppe` 配置。
- 空素材仅删除加载节点和直接引用；若必填输入因此缺失，提交前报错，不静默删除下游采样或输出。
- 全部默认提示词、种子和素材名已清理，不复制旧素材。实际安装/运行时还会核对注册节点、图引用、必填项、动态选项和基础参数类型。

## 本地文件与复验

- `workflows/`：17 条 Colab 工作流的统一目录，按 `flux/`、`qwen/` 等分组；每条工作流同目录下同时保存 API 图模板 `<name>.json`（含依赖清单，供 `instafy colab pack / run` 使用）和显式脚本实现 `<name>.py`。运行时只上传 `.py` 到 Colab `<namespace>/workflows/`，保持相对目录结构，不上传 JSON 模板。
- `runtime/colab_comfyui.py`：纯 ComfyUI 运行时工具库（供 `task_runtime.py` 调用，不含公网下载或 `sources.json` 读取）。
- `runtime/task_package.py`：Colab 端精简解包与 manifest/SHA-256 校验（上传到 Colab 执行）。
- `runtime/task_runtime.py`：CPU 缓存预检、任务上传及 GPU 顺序执行，按任务 `execution` 分派 graph/script 后端（graph 惰性复用公共 ComfyUI 服务，上传到 Colab 执行）。
- `tools/download_models.py` / `tools/download_models.ipynb`：独立的 CPU 预下载模型到 Drive 脚本与 Notebook（与 Task 运行时完全解耦）。
- `sources.json`：公共模型下载源及插件版本配置（供本地打包与 `download_models.py` 使用，Task 模式不上传）。
- `task_catalog.json`：17 个模板的统一参数映射、素材要求和脱敏节点 schema；运行时不依赖 novel 或 Instafy。
- `script_catalog.json`：script 模式工作流注册表（脚本路径、SHA-256、参数 schema、模型/插件依赖）；已登记全部 17 条工作流。
- `runtime/workflow_runner.py`：script 模式子进程入口，校验脚本 hash、加载并调用运行时目录下 `workflows/<分组>/<name>.py` 的 `run()`，提供 `ctx.call_node`、`ctx.stage_input`、`ctx.save_image`、`ctx.collect_outputs` 等辅助能力。
- `workflows/**/*.py`：Colab 端直接调用固定版本 ComfyUI/插件的显式脚本实现（17 条工作流；`pony/pony_t2i.py` 为手写，其余由生成器生成显式节点调用代码）。
- `tools/generate_scripts.py`：从 `workflows/**/*.json` 与 `task_catalog.json` 生成 16 条显式 script 工作流和 `script_catalog.json`（不覆盖手写脚本）。
- 本地任务与构建 CLI 全部位于 `instafy_cli/src/`（`colab.ts`、`colab-package.ts`、`colab-zip.ts`、`colab-build.ts`），通过 `instafy colab <workflows|describe|pack|run|sync>` 调用。
- 本地 TS 测试位于 `instafy_cli/tests/colab.test.ts`；Colab Python 运行时测试位于 `colab/tests/`（`test_colab_runtime.py` + `test_task_runtime.py`）。

本地只读预览与测试示例：

```bash
python3 instafy_cli/colab/tools/download_models.py --plan-downloads
cd instafy_cli && npm test
python3 -B -m unittest discover -s instafy_cli/colab/tests -p 'test_*.py' -v
```

同步或更新 Colab 工作流：

```bash
# 默认离线：校验现有 colab/workflows/ 并按 instafy_cli/workflows/ 绑定重建 task_catalog.json
instafy colab sync

# 在线：连 ComfyUI 拉取原始画布和 /object_info，内存中脱敏重建 colab/workflows/ 与 task_catalog.json
instafy colab sync --online [--url http://<comfyui地址>]
```

本地测试覆盖一对一关系、Notebook 语法、17 条只读预览、图引用/循环、命名控件回归、素材复制/空槽、安装阻塞和模拟的进程关闭，不代表真实 GPU 验收。
