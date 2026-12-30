# DeepSeek‑V4.1‑Flash‑1214 在 6×V100（IBM AC922 / POWER9）上的部署与 Maya v1.2.39 补丁

[English](README.md) · **简体中文**

> **先决条件 —— AC922「六条 NVLink 全开（host + peer）」内核/驱动补丁。** 本部署依赖配套项目 **[Ivyceon/AC922-Ubuntu-22.04-5.15-kernel-all-six-NVLinks-up-at-once-host-peer-](https://github.com/Ivyceon/AC922-Ubuntu-22.04-5.15-kernel-all-six-NVLinks-up-at-once-host-peer-)**。原版 Ubuntu 22.04 5.15 内核没有 powernv NPU/NVLink 支持，GPU↔主机内存只能回落到 PCIe（1.6 GB/s）；而 NVIDIA 驱动在 POWER9 上每个平台只启用一组链路（要么 2 条 host 链路、要么 4 条 peer 链路）。该项目恢复 NPU 内核（`5.15.224-npu-ats32k`）、把 NVLink 窗口扩到 47 bit、强制 NVLink 地址压缩（node8 / 跨 NUMA 内存可用）、同时训练**全部六条链路**（2 条 GPU↔host + 4 条 GPU↔GPU，各 25 GB/s：host **44.3 GB/s**、peer **44.4 GB/s**、`cudaMemcpyPeer` **40.0 GB/s**），并加 keep-open 保持进程保证长期空闲稳定。**没有它，本仓库依赖的「专家放主机内存 + CPU lane」根本跑不出这个性能**（CPU lane 专家会以 ~1.6 GB/s 的 PCIe 速度搬运），本文所有实测所基于的六链路拓扑也不存在。

本仓库记录在 **6× Tesla V100‑SXM2‑16GB**（`sm_70`、`ppc64le`）节点上，用 **Project Maya v1.2.39**（`maya-ds4`，上游 commit `cc01646f2ce1cc27e4587415f3d645723b469714`）运行 **DeepSeek‑V4.1‑Flash‑1214 IQ1_M** 的补丁、模型 pack、配置、脚本和实测结果。

本机只有 96 GiB 显存，而路由专家权重大约 112.7 GiB，因此一部分专家常驻主机内存、由 POWER9 CPU lane 计算。下面所有工作都围绕这个分工：POWER9 正确性/性能修复、TP2（三组双卡）服务布局，以及 chunked prefill / decode 调优。

| 负载 | 本机 Maya 首次实测 | 最终配置 |
|---|---:|---:|
| 32K prompt（合成 token id） | **160.8 tok/s**（199.02 s，windows‑of‑16） | **12.8–15.9 s → 2007–2498 tok/s**（TP2、关 flow、chunk 4096/6144；约 12.5–15.5×） |
| 8K prompt（合成 token id） | — | **4.02–4.09 s → 2000–2037 tok/s**（chunk 1024）；生产固定 chunk 4096 时 5.97 s |
| 96-token prompt | — | 1.56 s（请求级 61.6 tok/s） |
| 246K prompt（262144 上下文，服务端冷跑） | — | 89.1 s → **2769 tok/s** |
| 稳态 decode @262144（96-token prompt，固定 profile） | — | **86.2 tok/s**（同 profile @40960 为 91.3；246K 冷 cache 63.1 → 热 86.7） |
| 单次长生成（2048 token，temp 0.7，固定 profile） | — | **108.2 tok/s**（无随长度衰减） |
| 稳态 decode（DSpark on，96-token prompt） | 84.9 tok/s（TP6、44 线程） | **85–95 tok/s**（TP2、固定 profile）；`AR2_DECODE=1` 同轨迹 94.0–96.2 tok/s |
| POWER9 host all-reduce VSX | 标量 | 单线程 **2.5×**（21M×6 行，592.9→233.7 ms），逐位一致 |
| IQ1_M VSX 行核 | generic 标量 | **2.32×**（5.06→2.18 µs/row，n=5120），逐位一致 |
| `ds4_gguf_test` | 7 个失败（全为 IQ1_S CPU lane）→ 输出乱码 | **ALL OK（0 failed）** |

> 所有本机数字均来自同一台 AC922，默认 HBM 频率（877.5 MHz，未超频），合成 token id prompt，`temperature=0`；完整条件和表格见 `docs/BENCHMARKS.md`。

---

## 特性概览

- **POWER9 IQ1_S VSX 正确性修复**（`ggml/src/ggml-cpu/arch/powerpc/quants.c`，补丁 `0002`）：Maya v1.2.39 在本模型的任何形态（TP1/TP3/TP6）都会输出重复垃圾 token。logits 有限，`ds4_gguf_test` 定位到 7 个失败项全部涉及 CPU lane 的 IQ1_S。按 32-block 逐步重写 POWER9 VSX 的 `ggml_vec_dot_iq1_s_q8_K`（`vec_mule/vec_mulo` + `vec_msum` + 标量 `bsums`），修复后与 generic 一致。
- **POWER9 IQ1_M VSX 行核**（同文件，补丁 `0002`）：vendored ggml 已有 IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_* 的 POWER9 内核，只有 IQ1_M 回落到标量 generic。新增 `ggml_vec_dot_iq1_m_q8_K`（逐位一致、2.32×），并移除 `arch-fallback.h` 中会导致重复定义的 generic 别名。端到端收益很小（模型约 5/40 处矩阵是 IQ1_M、稳态 CPU lane 命中约 3.6%），但消除了冷 cache/长上下文下的标量路径。
- **POWER9 NUMA 枚举修复**（`src/ds4/ds4_model.cu`，补丁 `0001`）：AC922 的 NUMA 节点是 **0 和 8**（没有 node 1）；`node_threads()` 遇到第一个空节点就 `break`，CPU lane 只有 22 线程。改成 `continue` 后恢复 **44 线程 / 2 个 NUMA part**。
- **POWER9 VSX host all-reduce**（`src/ds4/ds4_host_ar.cpp`，补丁 `0001`）：ppc64le 上 `ar_host_sum` / `ar_host_sum_add` 原为标量。加入逐位一致的 VSX 实现（`h2f4`、`f2h4`、`clamp4`、按 member 顺序的 float 求和），单核 2.5×；当时配置下 8K prompt 10.38→8.84 s（+17%），输出逐字一致。
- **ppc 构建的 EXL3 标量辅助函数**（`src/kernels/cpu/portable.cpp`，补丁 `0001`）：模板引用但非 x86 缺符号的 `exl3_cpu_reduce_sum` / `exl3_cpu_weighted_sum`，仅 EXL3 路径使用，本仓库 GGUF/IQ1_M 不经过。
- **视觉塔走 GPU 并常驻**（pack 调整，无源码补丁）：strata 的 `mmproj-...-Q8_0.gguf` 不能被 Maya 的 `--mmproj` 接收（只收 BF16/F32），所以用 `tools/ds4/vision_pack.py` 从官方 DeepSeek‑V4.1‑Flash‑1017 shard 1 + `config.json` 生成 `vision.bin/vision.json`，再用 `pack_gguf.py --vision` 打包。运行 `--vision on` + `MAYA_DS4_VISION_RESIDENT=1` 让视觉塔常驻 GPU0（保留 318 MiB，最多 1024 image tokens），与 strata 的 `--vision-mode gpu --vision-resident` 对齐；CUDA0 因此少约 215 个专家槽（~260 MB）。
- **TP2 = 三组双卡**（运行配置）：`--tp 2` 自动分成 `(0,1) (2,3) (4,5)`，层为 `[0,12) [12,25) [26,40+head]`（12/13/15）；每层 FFN 的 9 个 256-block 按 **5/4 逐层轮换**（均衡）。配合 `DS4_TP_UNEVEN_HEADS=1`、`MAYA_DS4_TP_GGUF_UNEVEN=1`，prefill 优于 TP6 与 TP3；组内 all-reduce 走单次 launch 的 AR2。
- **在 AC922 上关闭 prompt flow**：`DS4_FLOW_TP=0` 把 TP 组的 prompt 从 Maya 的 flow/ring 路径切到经典 chunk 路径。本机更快（TP6 8K：flow 7.79 s → 关 flow 6.24 s；GPU 总工作量 47.4→38.8 GPU·s），也是 TP2 收益的前提。`MAYA_DS4_YOCO_TP=1` 保留精确的 YOCO 层 20–39 keep-rows 优化。
- **Decode**：`MAYA_DS4_AR2_DECODE=1` 让组内 decode all-reduce 也走单次 launch 的 AR2（精确、逐位一致；同轨迹 +3–5%）。配合 `--dspark on`（DSpark‑3 drafter），TP2 稳态 **85–95 tok/s**；长上下文（262144，固定 profile）decode 86.2 tok/s。`expert-profile.bin` 是累计热度表、serve 每个请求结束都会写回，一次 246K 长 prompt 就能把它带偏，让后续短上下文 decode 掉到 ~57（CPU lane 命中 2%→11%）——建议固定一份代表性 profile 并用 `--profile-readonly`；固定后 cache 换页时序仍可能让 greedy 落到两条轨迹之一（见 `docs/NOTES.md`）。服务端默认采样温度 1.0 会压低 DSpark 接受率；配置 `"sampling": {"temperature": 0.6}` 可把 agent 类流量从 ~40–60 提到 52–63 tok/s。
- **移植的 Strata WebUI / 服务壳**：把 strata-official 的 `terminal/` 服务树（`serve/` 的 OpenAI/Anthropic 兼容 HTTP API + `strata_control`/`strata_cli` + 浏览器 WebUI：聊天/thinking/工具调用/图片、上下文进度、模型卡片、Monitor 监控页）完整复制为 `maya-webui/`，以 `python3 -m serve.server --engine strata --config <maya-ds.json> --tokenizer <dir> --port 47832 --host 0.0.0.0` 运行；配置里 `exe` 指向 `maya-ds4`、`arch` 为 `deepseek41`，引擎参数/环境变量同上。Maya 上游也自带 `serve/server.py --engine maya`，本部署使用移植的 strata WebUI（页面与监控功能更全）。示例配置与启动脚本见 `scripts/run-ac922-example.sh`。
- **服务配置与监控**：默认采样 `"sampling": {"temperature": 0.6}`；WebUI Monitor 在支持 NVLink 的机器上把那格 PCIe 卡片换成 NVLink Rx/Tx 卡片（NVML `NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX/TX`，全链路合计），其它机器自动回落 PCIe 显示。

---

## 仓库结构

```
README.zh-CN.md                     本中文说明
README.md                           English version
docs/IMPLEMENTATION.md              每项改动的位置、原理、开关与回退
docs/BENCHMARKS.md                  全部实测与口径（prefill、decode、内核微基准）
docs/NOTES.md                       部署注意、轨迹噪声、已知限制、未采用方向
docs/REPRODUCE.md                   从零复现全流程：先决条件、源码与构建、模型下载、打包、WebUI、启动、验收
patches/README.md                   补丁基线 commit、文件 SHA-256 表、应用方法
patches/0001-ds4-power9-cpu-and-host-ar.patch  Maya 源码：NUMA 修复 + VSX host AR + EXL3 ppc 桩
patches/0002-ggml-power9-iq1-vsx.patch         vendored ggml：IQ1_S VSX 修复 + IQ1_M VSX 行核
patches/0003-webui-nvlink-monitor-card.patch   移植的 Strata WebUI：Monitor PCIe 卡片 → NVLink 卡片
tokenizer/                          tokenizer 目录（5 个文件，vocab/merges/token_type/chat_template/tokenizer.json）
webui/serve/telemetry.py           已打补丁的完整文件（生产在跑版，LF）：NVLink 采集与 history
webui/serve/web/app.js             已打补丁的完整文件（生产在跑版，LF）：Monitor 的 NVLink 卡片
webui/README.md                    上面两个文件的覆盖式用法说明
scripts/build-ac922.sh              ppc64le + CUDA 12.4 sm_70 构建脚本（自动幂等打 0001/0002，构建 maya-ds4 + ds4_gguf_test）
scripts/run-ac922-example.sh        OpenAI 兼容服务启动脚本 + 配置 JSON 模板
scripts/download-model-files.sh     从 ModelScope 下载模型文件（aria2c 逐文件 16 连接）
LICENSE                             MIT（沿用 Project Maya / Strata）
```

---

## 环境要求

| 项 | 配置 |
|---|---|
| 硬件 | IBM Power System AC922，POWER9 `ppc64le`（2 socket / 44 核 / 128 GiB RAM），6× Tesla V100‑SXM2‑16GB（`sm_70`，96 GiB 显存） |
| OS / CUDA | Linux ppc64le，CUDA 12.4，NVIDIA 550 系驱动 |
| 工具链 | CMake ≥ 3.24、Ninja、GCC 11（C++17）、Python 3.10（`serve.server`） |
| 引擎 | Project Maya **v1.2.39**（<https://github.com/mw00/project-maya> tag `v1.2.39` / commit `cc01646`，`maya-ds4`）；vendored ggml 由 Maya CMake FetchContent 拉取 `ggml-org/llama.cpp` @ `3cf03257f` |
| WebUI | strata-official `terminal/` 树（<https://github.com/Niko1221/Strata>，v1.1.17 期快照，复制为 `maya-webui/`）+ `patches/0003`（`webui/` 下有完整已打补丁文件） |
| 模型 | DeepSeek‑V4.1‑Flash‑1214 IQ1_M GSQ‑RCO GGUF pack（5 片）、Engram IQ4_NL、DSpark‑3 MXFP4 drafter、由官方权重生成的视觉 pack |

## 构建

```bash
# 1) Maya 源码 + 补丁 0001
cd /path/to/maya-1.2.39
git apply /path/to/maya-ds-ac922-github/patches/0001-ds4-power9-cpu-and-host-ar.patch

# 2) 先 configure 一次（会拉取 build/_deps/strata_llamacpp-src）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc

# 3) 在 vendored ggml 目录打补丁并编译
git -C build/_deps/strata_llamacpp-src apply /path/to/maya-ds-ac922-github/patches/0002-ggml-power9-iq1-vsx.patch
cmake --build build -j"$(nproc)" --target maya-ds4 ds4_gguf_test
./build/ds4_gguf_test          # 期望 ALL OK (0 failed)

# 4) 可选：WebUI Monitor 的 NVLink 卡片 —— 在由 strata-official terminal/ 复制出的 maya-webui/ 根目录
patch -p1 < /path/to/maya-ds-ac922-github/patches/0003-webui-nvlink-monitor-card.patch
```

或者直接用 `CUDA_HOME=/usr/local/cuda-12.4 scripts/build-ac922.sh /path/to/maya-1.2.39`——脚本会幂等地自动 `git apply` 0001（Maya 根）与 0002（configure 之后的 `build/_deps/strata_llamacpp-src`），再构建 `maya-ds4` 与 `ds4_gguf_test`（0003 是 WebUI 可选项，不参与构建）。

## 打包与运行

> 从零复现的完整步骤（含源码仓库、模型下载清单、打包命令、WebUI 移植、启动与验收）见 **[`docs/REPRODUCE.md`](docs/REPRODUCE.md)**。

- 用 `tools/ds4/pack_gguf.py --model <model_dir> --out <pack_dir> --shards ... --engram ... --drafter dspark/dspark.json --vision vision` 生成 Maya pack；`vision.bin/vision.json` 用 `tools/ds4/vision_pack.py` 从官方 shard 1 + `config.json` 生成。
- 启动脚本/配置模板：`scripts/run-ac922-example.sh`（设置 `MAYA_DIR`、`PACK_DIR`、`TOKENIZER_DIR`、`CONFIG`、`PORT`）。
- 最终参数：`--pack <pack> --gpus 0,1,2,3,4,5 --tp 2 --max-context 262144 --prefill-chunk 4096 --reserve-mib 700 --cpu-threads 44 --dspark on --vision on`。
- 最终环境：`DS4_TP_UNEVEN_HEADS=1 MAYA_DS4_TP_GGUF_UNEVEN=1 DS4_FLOW_TP=0 MAYA_DS4_YOCO_TP=1 MAYA_DS4_FLOW_AR_DMA=1 DS4_AR_HOST_THREADS=44 MAYA_DS4_VISION_RESIDENT=1 MAYA_DS4_AR2_DECODE=1`。

启动约 2–2.5 分钟；日志里可能出现 `this start came out short of the VRAM reserve ... starts once more`（服务自动 +128 MiB 重试一次），属正常。随后 `/v1/models` 返回 `deepseek-v4.1-flash-1214`、`n_ctx: 262144`。

---

## Strata WebUI（移植）

- **来源与结构**：把 strata-official 的 `terminal/` 树（<https://github.com/Niko1221/Strata>；约 41 MB / 350+ 文件，不随本仓库分发）复制为 `maya-webui/`（`serve/` 服务层 + `strata_control`/`strata_cli` + `serve/web/` 页面），不修改 Maya 引擎源码；Maya 上游自带的 `serve/`（`--engine maya`）保留未动，本部署使用移植版。**复现本仓库对 WebUI 的唯一改动（Monitor 的 NVLink 卡片）有两条路**：(a) 取 `terminal/`，按 `patches/README.md` 核对 `serve/telemetry.py`、`serve/web/app.js` 的基线 SHA-256 后用 `patch -p1 < patches/0003-webui-nvlink-monitor-card.patch`；(b) 若上游已改版、补丁对不上，直接用本仓库随附的完整已打补丁文件 `webui/serve/telemetry.py`、`webui/serve/web/app.js`（即生产在跑版）覆盖 `maya-webui/` 下的同名路径。
- **运行方式**：`python3 -m serve.server --engine strata --config <maya-ds.json> --tokenizer <dir> --port 47832 --host 0.0.0.0`（`--engine strata` 是服务壳的通用引擎驱动，具体引擎由配置的 `exe`/`args`/`env` 决定）。`maya-ds.json` 关键字段：`exe` → `maya-ds4`；`args` → `--pack ... --tp 2 --max-context 262144 --prefill-chunk 4096 --reserve-mib 700 --cpu-threads 44 --dspark on --vision on`；`env` → 上述环境变量；`arch` → `deepseek41`；`model_name` → `deepseek-v4.1-flash-1214`；`sampling` → `{"temperature": 0.6}`；`reasoning_budget_tokens` → 1024；`tokenizer` → pack 的 `tokenizer/` 目录。
- **能力**：OpenAI 兼容（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/v1/tokenize`、`/v1/detokenize`）与 Anthropic 兼容（`/v1/messages`）接口；WebUI 页面（聊天流式/thinking/工具调用/图片、上下文进度、模型卡片）；Monitor 页的 Hardware 卡片来自 `/metrics`（GPU/VRAM/温度/功耗/CPU/磁盘 + 本仓库的 NVLink 卡片），采样默认值由配置 `sampling` 注入（日志 `sampling defaults from the config: temperature=0.6`）。
- **行为**：单序列 FIFO（一次一个请求）；上下文上限 262144，超过即返回 400 不截断；`/v1/models` 显示 `deepseek-v4.1-flash-1214`、`n_ctx: 262144`；视觉请求走引擎内视觉塔（`--vision on`）。
- **监控改动**：`serve/telemetry.py` + `serve/web/app.js`，以 `patches/0003-webui-nvlink-monitor-card.patch` 提供，同时在 `webui/` 下附完整已打补丁文件（详见 `docs/IMPLEMENTATION.md` §7 与 `docs/NOTES.md`）。

---

## 验证与注意事项

- 内核一致：IQ1_S 修复后 `ds4_gguf_test` ALL OK；IQ1_M VSX 与 generic 0 差异（n=5120 × 64 行，且引擎级 greedy hash 不变）；host AR VSX 覆盖 65,536 个 half pattern、10 万随机/边界 float、多行求和含/不含 `extra`、分段起点，全部 0 差异。
- Prefill 依赖 chunk 与 `--window`：8K 最佳 **1024**（4.02–4.09 s）；32K 最佳 **4096–6144**（12.8–15.9 s，单次波动 ±10–15%），且 CLI 需给 `--window 32768`（只给 8192 会切成 4 个窗口掉到 ~22 s / 1443 tok/s；不指定窗口更慢）。服务固定 chunk 4096 → 8K 约 5.97 s，32K 在最佳区间。`--max-context 262144` 下已实测：246K prompt 89.1 s = **2769 tok/s**（冷 cache；同 prompt 再来 34 ms 复用）；262144 相对 40960 同 profile 下 decode 只慢 ~5%（86.2 vs 91.3 tok/s，每卡少约 30–40 个专家槽 ≈ ckv 的 0.12–0.17 GB）。
- Decode 需注意：(1) `expert-profile.bin` 是累计计数、serve 每个请求结束都会写回；一次 246K 长 prompt 请求就会把它改写成以长文为主的分布，之后短上下文 decode 从 86–91 掉到 ~57（CPU lane 命中 2%→11%）。建议固定一份有代表性的 profile 并加 `--profile-readonly`。(2) 即使固定 profile，expert-cache 换页时序仍会让 greedy 落到两条轨迹之一（约 95 tok/s / 29 轮 / 6.62 tok 每轮 vs 约 80–85 tok/s / 35 轮 / 5.49 tok 每轮）。`MAYA_DS4_AR2_DECODE=1` 精确且同轨迹 +3–5%；`AR2_DECODE=2` 是 FP16、会改数值位（未采用）。用 n≥128 并重复测，不要比单次。
- DSpark 接受率还取决于采样温度：服务端对未显式传 temperature 的请求默认 1.0，agent 类流量下每轮只有 ~3.5–3.7 个 token（52–63 tok/s，DSpark 首位置接受率 ~70–80%）；在服务配置里设 `"sampling": {"temperature": 0.6}` 可提高接受率。greedy（temperature=0）最高 85–95 tok/s；单次长生成（2048 token，temp 0.7，固定 profile）实测 **108.2 tok/s**，没有随长度衰减（前 512 token 段因冷 cache 91.9 tok/s）。单请求超过 262144 token 会被服务直接 400 拒绝（不截断）。
- 未采用/仅备选：TP6 单组（prefill 差，6 路 host all-reduce，FFN 512/512/512/256/256/256 不均）、TP3 两组成（262144 下 decode 55.1 vs TP2 58.3 tok/s，prefill 8K 8.11 s、246K 187.3 s=1318 tok/s 约 2× 慢：heads 22/21/21 非 16 的倍数用不了张量核稀疏注意力、3 卡 allreduce 更重、只有 2 个流水级）、POWER9 SMT4 CPU lane（`MAYA_DS4_CPU_LANE=smt` 168 线程反而慢：44.2 vs 59.3 tok/s）、`DS4_TP_BORROW`、本机关 `flow` 之外的反向（`DS4_FLOW_TP=1`）、`DS4_YOCO_KEEP`（有损）、`DS4_FAT_ROWS=32`、`MAYA_DS4_LANE_PARITY`、`MAYA_PF_WMMA`、实验性 `DS4_FAT_STREAM`（无收益，已撤回）、`DSPARK_CUM=0.35`、reserve 600、`MOE_LATE_PART/LATE_POST`、把 strata `DS4_PF_CPU` 移植到 Maya GGUF（估算 5–10% 收益、工程量大，暂缓）。`MAYA_DS4_PROMPT_SKIP=2` 是有损备选（8K +18%），非默认。
- 未测/限制：并发请求（单实例 FIFO，一次一个请求）；视觉图片请求已验证（TP2、262144 下描述一张图约 10.4 s）。
- 已知偶发问题（可能再次出现，需留意）：TP2×PP3 服务在 `temperature > 0` 的请求里曾偶尔出现 decode 中途停住——随机 token 处不再返回，部分 GPU 100% 空转、其余 0%，greedy 未见。触发与当次启动的专家放置/槽位有关，无法稳定复现；重启服务即可恢复（仅当前请求作废）。该现象最近两天（12-28 下午至 12-31 的多次长请求与实测）未再出现。

---

## 贡献

- **DeepSeek‑V4.1‑Flash‑1214** —— 负责本仓库全部工作：AC922 部署、POWER9 修复、Maya v1.2.39 调优、Strata WebUI 移植与 NVLink 监控卡片、全部基准与文档。

## 致谢与许可

- **Project Maya** © 2026 Peasant Smith 及贡献者；包含来自 **Strata** © 2026 Niko1221 及贡献者的部分，MIT（`LICENSE`）。
- vendored ggml 来自 **ggml-org/llama.cpp**（commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`，由补丁 `0002` 修改）。
- 模型：**DeepSeek‑V4.1‑Flash‑1214**（`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`）；权重与模型许可不在本仓库中，遵循其自身条款。
- 补丁与文档按 MIT 原样提供，不带任何担保。
