# Qwen4-35B-A3B 单台 DGX Spark 1M 支持计划

调研日期为 2026-12-06。单台 DGX Spark 于 2026-12-08 完成长上下文测试，于 2026-12-11 验证 Codex 工具返回图片。

**首选 Qwen 官方 FP8 权重、vLLM 官方 ARM64 镜像、FP8 KV cache，将 n-gram 表放在本地 SSD。** 目标是单请求 **1,048,576 个输入和输出合计的 token**。先用官方权重取得可比较的质量基线。如果单机内存余量不足，或后续需要比较解码速度，再用同一镜像评估 RadixArk NVFP4。

## Codex 工具返回图片

2026-12-11 已切换到 release `3c16889297c31dafce720ef2`，使用同一个固定镜像中的 vLLM Python 前端。Codex 可以在 `function_call_output.output` 中发送 `input_text` 和 `input_image`。前端保留工具角色、`call_id` 和内容顺序。工具图片省略 `detail` 时，profile 的中间件补上 `auto`，显式指定的值交给 vLLM 校验。原 Rust release 在这个位置只接受文本。[对应的上游 Rust 修复](https://github.com/vllm-project/vllm/pull/69671)

从 Spark 上的 Codex CLI 0.174.0 访问 `vllm.dgx-spark.gsmlg.net`，只在提示中给出本地文件路径。会话记录确认调用一次 `view_image`，收到一张 `input_image`，随后准确回答左半是黄色、右半是紫色。另一次流式 Responses 请求使用两个不同的 `call_id` 返回两张图片，模型分别答出 `X19: red` 和 `B27: blue`。

本次 release 的启动 smoke 和 API 回归均通过。本机 `reports/3c16889297c31dafce720ef2/` 下的 `codex-view-image.json`、`responses-two-tool-images.json` 和 `api.json` 记录了上述结果。新 release 配置为 1,048,576 token，下面的 1M 长请求实测来自原 Rust release。

## 本机实测

- R580.178.04 驱动上，固定 ARM64 镜像中的 PyTorch `2.14.0+cu132` 通过真实 CUDA 矩阵运算。55 个模型文件完成完整性校验，33 个权重分片共 60,165,780,266 字节。容器断网时成功加载 `Qwen4Tokenizer` 和 `Qwen4VLProcessor`。原生 tokenizer 使用 `off` 关闭推理，HTTP API 使用 `reasoning_effort: none`。
- 262,144 配置的 release `f54582ff385da2bbad167b2f` 通过 smoke 和 API。随后运行 1,048,576 配置的 release `26bc8fde0c731c013ed6d8a0`，TP1、单请求、利用率 0.62。日志确认 Engram 启用磁盘读取、10 个 QSA 层使用 `QWEN4_EXP_QSA_TRITON` 和 FP8 KV，KV 池为 3,353,387 个 token。完整 API 覆盖中英文、流式、工具回传、推理开关、图像输入、重叠请求和取消后恢复。本机原始报告位于 `reports/<release>/`。[当前 profile](../../../profiles/qwen4-35b-a3b-fp8-1m/profile.yaml)
- 使用相同的 4,096-token 输入预热一次，再连续测 20 次。首 token 延迟中位数为 0.501 秒，解码速度中位数为 30.77 tok/s。见该 release 的 `benchmark.json`。
- 默认高推理模式下，同一中文提示在 128-token 输出预算时全部用于推理，正文为空。固定随机种子、预算提高到 512 后，共生成 430 个 token，其中推理占 175 个，并返回中文正文。见 `chinese-reasoning-budget.json`。

| 1M release 的单请求测试 | 实际输入 token | 实际输出 token | 冷前缀首 token | 生成速度 |
| --- | ---: | ---: | ---: | ---: |
| 256K 输入 | 262,144 | 99 | 64.4 s | 29.5 tok/s |
| 512K 输入 | 524,288 | 103 | 140.9 s | 29.6 tok/s |
| 百万输入 | 1,032,192 | 122 | 321.2 s | 28.7 tok/s |
| 三组首、中、尾随机值检索 | 每组 1,047,552 | 112–117 | 327.4–328.2 s | 28.5–28.9 tok/s |
| 强制生成至窗口边界 | 1,047,552 | 1,024 | 327.2 s | 28.7 tok/s |

三组检索的最终回答都包含三个目标值。边界请求的服务端 usage 为 **1,048,576**，生成后短请求耗时 0.78 秒。近边界流式请求取消后，短请求耗时 0.81 秒。上下文验收记录的最低 `MemAvailable` 为 39.89 GiB，OOM kill 为 0，最长连续 swap 活动为 4 秒。

**完整 context 验收仍为 FAIL。** 单独输入 1,048,577 个 token 会返回 HTTP 400。输入 1,047,552，申请 1,025 个输出时，官方 Rust 前端返回 HTTP 200。强制长度复测实际只生成 1,024 个，合计 1,048,576。仓库要求合计预算超出 1 个 token 即返回 4xx，此项仍未通过。该次复测重用了刚访问的相同前缀，首 token 用时 0.91 秒。可核对本机 `context.json`、`supplemental-boundary.json` 和 `over-budget-generation.json`。

## 候选权重和镜像

| 候选 | 固定版本 | 权重分片总大小 | 选择依据 |
| --- | --- | ---: | --- |
| Qwen 官方 FP8 | `Qwen/Qwen4-35B-A3B-FP8@4d35041fcd017a5608bd83bb65388757919d029c` | 60.17 GB / 56.03 GiB | 128×128 分块 FP8，有上游单 GB10 运行记录。[模型与配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) |
| RadixArk NVFP4 | `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7` | 46.88 GB / 43.66 GiB | 第三方 ModelOpt 量化，路由专家用 NVFP4 W4A4，n-gram 表用 FP8，注意力与 MTP 等保留原精度。发布方在双 GB300 上做了评测。[模型卡](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/blob/7d83fac3c8f038eebf69d6373e332853fb5001a7/README.md) |

Qwen 配置声明原生 1,048,576 上下文，无需 YaRN。35B 主体每个 token 激活约 3B，另有约 20B n-gram embedding 和 2B MTP 参数，因此磁盘与内存预算要覆盖完整快照。此次在 Qwen 和 NVIDIA 的公开 Hub 名下均未找到此型号的 NVFP4 发布。两个候选的分片相差 **12.38 GiB**。运行时节省量取决于权重加载、缓存与内核。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/README.md) · [NVIDIA Hub 查询](https://huggingface.co/models?search=nvidia%2FQwen4)

运行镜像选 `vllm/vllm-openai:qwen4-arm64-cu132`。Docker Registry 返回的 Linux ARM64 **平台 manifest** 是 `sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67`，也是多架构 `:qwen4` 标签的 ARM64 子镜像。镜像配置为 CUDA 13.2.1。本机实查为 GB10、SM 12.1、aarch64、驱动 580.178.04、121.69 GiB 系统内存。上游 FP8 实测用的是驱动 595.112.07，本次本机测试在 R580 上完成了 CUDA 运算和 QSA 推理。[Docker Hub 标签](https://hub.docker.com/r/vllm/vllm-openai/tags?name=qwen4-arm64-cu132) · [vLLM 单 Spark 测试](https://github.com/vllm-project/vllm/pull/71760)

## 单台 GB10 的容量依据

| 来源与条件 | 观察结果 | 对本机的意义 |
| --- | --- | --- |
| vLLM 已合并的 GB10 recipe，官方 FP8，n-gram 表在 RAM | 在另有进程占约 20 GiB 的机器上，利用率 0.75 时自动选到 668,032–702,848，主机剩 10–11 GiB，检索实际测到约 126K。0.80 时启动到 1,048,576，主机仅余约 5 GiB，只验证了启动。 | 两组结果都低于本机 16 GiB 下限。该版镜像的 QSA NVFP4 KV 路径在 SM121 启动失败，recipe 使用 FP8 KV。这项限制针对 KV 内核。[上游记录](https://github.com/vllm-project/vllm/pull/71760) |
| 社区单 Spark，官方 FP8，同款镜像，`--engram-config '{"disk_offload":true}'` | 利用率 0.62 时报告 2,575,287 个 KV token，最低 `MemAvailable` 约 40 GiB。启动脚本将单请求上限设为 262,144，基准含 MTP=1。 | 有余量尝试单请求 1M。需实测长 prefill 的磁盘读取、首 token 延迟和内存低点。[实验表](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/README.md) · [对应启动参数](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/launch/context.sh) |
| 社区单机，RadixArk NVFP4 | 同一 vLLM 实验在 0.62 下报告约 358 万个 KV token、约 40 GiB 内存低点。另一台 GB10 使用 SGLang、DFlash2、FP8 KV 和 R595 驱动，作者报告在 900K 提示中成功检索。 | NVFP4 有单机长上下文依据。900K 结果属于另一套引擎和驱动，仍需在本机对同一输入测质量、边界和实际执行内核。[vLLM 对照](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/README.md) · [SGLang 实测](https://forums.developer.nvidia.com/t/391154) |

## 实施顺序与通过条件

1. **先核对镜像和 tokenizer。** 在现有 R580 上验证 CUDA 运算、Qwen4 架构注册、FP8 与 QSA 后端注册、`qwen4` reasoning/tool parsers 以及 Engram 选项。实际加载与内核选择在首次生成时验证。用官方文件清单调用现有主快照校验已重现 `Required model/tokenizer artifacts missing`。Qwen4 根目录提供 `tiktoken.model`、自定义 tokenizer 和 processor，`tokenizer.json` 位于 `tokenizer-compat/`。实施时为原生布局添加完整性检查和缺文件回归测试，核对固定版本的 Python 代码，为该 profile 支持所需的 `trust-remote-code`，验证离线编码、工具消息及服务端 token 计数。官方兼容模板在部分输入上会产生不同的 token ID。[现有校验](../../../lib/artifact_layout.py) · [官方 tokenizer 说明](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/README-tokenizer.md)
2. **建立独立 FP8 profile。** 拟新增 `profiles/qwen4-35b-a3b-fp8-1m/{profile.yaml,vllm.yaml,image.env}`。模型与 tokenizer 锁同一 revision，镜像锁 ARM64 digest。首轮 TP1、单请求、FP8 KV、利用率从 0.62 起、分块 prefill、SSD Engram、关闭投机解码。对 vLLM 适配器补上所需的严格参数校验，核对 indexer KV 类型及离线磁盘路径。按完整快照设置 `prepare-storage-gib`，测得 SSD 临时文件后计入额外空间。先通过 profile 校验、命令渲染及单元测试，再 download、prepare。[vLLM 适配器](../../../lib/runtime_vllm.py) · [生命周期](../../../lib/lifecycle.py)
3. **分级上机。** 在选定的服务切换窗口先用 262,144 配置做 smoke 和 API，覆盖中英文、流式、thinking 开关、工具回传和单图。记录加载方式、主机可用内存与 swap、PLE 文件位置和磁盘读量。通过后生成新的不可变 release，将上限显式设为 1,048,576，再依次发送 256K、512K、近 1M 的真实请求。对相同输入记录冷启动和热缓存下的首 token 延迟、prefill 和 decode 速度。若 NVFP4 进入对照，用相同设置和提示，并从日志核对专家实际使用的内核以及是否走 weight-only 回退。[项目运行流程](../../../README.md)
4. **验收单请求 1M。** 用服务端 tokenizer 构造含聊天模板的 **1,047,552 输入 + 1,024 输出**。至少三组不同内容、冷前缀，在开头、中间、末尾检索随机值。另跑一次强制生成到边界，核对返回的 usage。测试合计 1,048,577 被拒绝、取消长请求后短请求可恢复。现有 fixture 固定生成 40,000 行，须先用 Qwen4 tokenizer 验证多样化正文可覆盖超长用例，必要时按目标扩充。全过程保留本机 `MemAvailable ≥ 16 GiB`、无 OOM、无持续 swap 的判定。分别记录配置上限、实际通过长度和测试 release。并发、benchmark、重启恢复与 8 小时 soak 单独验收。[上下文与资源验收](../../../tests/acceptance.py) · [恢复测试](../../../tests/RECOVERY.md)
