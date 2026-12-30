# 实测记录（AC922 / 6×V100‑16GB / DeepSeek‑V4.1‑Flash‑1214 IQ1_M / Maya 1.2.39）

全部为同一台 IBM AC922 的实测；提示词为合成 token id 或固定英文 prompt，不含私有语料。除非特别说明：

- 默认 **HBM 877.5 MHz**（未超频）；6 卡全开；`--dspark on`；`--vision on` + `MAYA_DS4_VISION_RESIDENT=1`；
- TP2 实验：`--tp 2`、`DS4_FLOW_TP=0`、`MAYA_DS4_YOCO_TP=1`、`MAYA_DS4_AR2_DECODE=1`，`--max-context 40960`（注意：生产配置为 262144，见 §6），`--reserve-mib 700 --cpu-threads 44`；
- 8K/32K prompt 为 seed 42 随机 token id（避开特殊 token）；96-token prompt 为固定英文段落 token 化；greedy `temperature=0`；
- 时间/吞吐取自 Maya CLI 的 `prompt:` / `decode:` 行；decode 对照加 `--profile-readonly` 固定 `expert-profile.bin`。

## 亮点速览

| 项目 | 实测 |
|---|---:|
| 32K prompt（原始 Maya TP6，windows-of-16） | **160.8 tok/s**（199.02 s） |
| 32K prompt（TP6 + chunk + flow + YOCO_TP 调优） | 29.2 s / **1096 tok/s** |
| 32K prompt（TP6 + 关 flow） | 24.2 s / **1323 tok/s** |
| **32K prompt（TP2 + 关 flow，chunk 4096/6144）** | **12.8–15.9 s / 2007–2498 tok/s**（相对初始约 **12.5–15.5×**） |
| 8K prompt（TP6 flow 调优） | 7.79 s / 1051 tok/s |
| 8K prompt（TP6 关 flow） | 6.24 s / **1314 tok/s** |
| **8K prompt（TP2 关 flow，chunk 1024）** | **4.02–4.09 s / 2000–2037 tok/s**（生产 chunk 4096 时约 5.97 s；见 §2.2） |
| 96-token prompt（TP2 关 flow） | 1.56 s（请求级 61.6 tok/s） |
| 32K prompt（`--window 32768`，chunk 4096，固定 profile） | 14.22 s / **2250 tok/s** |
| 246K prompt（262144 上下文，服务端） | 89.14 s / **2769 tok/s** |
| 稳态 decode @262144（96-token prompt，固定 profile） | **86.2 tok/s**（同 profile @40960 91.3） |
| 长生成 2048 token（temp 0.7，固定 profile） | **108.2 tok/s** |
| 稳态 decode（TP2，DSpark，n=128） | 76.45 tok/s（未固定 profile 的单次） |
| 稳态 decode（TP2，固定 profile，n=192） | base **82.9–91.1**；`AR2_DECODE=1` **94.0–96.2 tok/s**（轨迹相关；总体 **85–95 tok/s**） |
| host all-reduce VSX（单线程 21M×6 rows） | 592.9 → **233.7 ms（2.5×）**，逐位一致 |
| IQ1_M VSX 行核（n=5120） | 5.06 → **2.18 µs/row（2.32×）**，逐位一致 |
| `ds4_gguf_test` | 修复前 7 FAIL（全含 IQ1_S CPU lane）→ 修复/加核后 **ALL OK（0 failed）** |

---

## 1. 测试环境

| 项 | 值 |
|---|---|
| 机器 | IBM Power System AC922：POWER9 `ppc64le`，2 socket / 44 物理核 / 176 线程 / 128 GiB RAM |
| GPU | 6× Tesla V100‑SXM2‑16GB（`sm_70`，96 GiB VRAM 合计）；两块 NVLink 三卡岛，每卡 6 条 NVLink 全开（host 44.3 GB/s、peer 44.4 GB/s、`cudaMemcpyPeer` 40.0 GB/s；需先决条件仓库的内核/驱动补丁，见 IMPLEMENTATION §0） |
| 软件 | CUDA 12.4、GCC 11、CMake 3.28.6、Ninja、Maya v1.2.39（commit `cc01646`）、vendored ggml `3cf03257f` |
| 模型 | DeepSeek‑V4.1‑Flash‑1214 IQ1_M（`GSQ-RCO-IQ1_M` 5 片，112.7 GiB）；Engram IQ4_NL 103 GiB；DSpark‑3 MXFP4 7.92 GiB；视觉塔 0.97 GiB（Maya vision pack） |
| 显存/内存 | 启动后每卡约 3,300 个专家 slice 在 VRAM，CPU lane 约 6,091 个 slice（~49–50 GB，44 线程，2 NUMA part）；启动 ~2–2.5 分钟（自动 +128 MiB reserve 重试一次） |

模型几何：40 层 × 384 专家，`dim=5120`、`ff=2304`、`vocab=129280`。TP2 时每层 FFN 的 9 个 256-block 按 5/4 逐层轮换分给组内两张卡；三组层数 12/13/15。

---

## 2. Prefill

### 2.1 形态对比（32K / 8K）

| 形态 | 8K（时间 / 吞吐） | 32K（时间 / 吞吐） | 说明 |
|---|---:|---:|---|
| TP6，默认 windows-of-16 | — | 199.02 s / 160.8 tok/s | `--window` 默认 16（未走 chunked prompt） |
| TP6 + `DS4_FLOW_TP=1` + `MAYA_DS4_YOCO_TP=1` + chunk 8192 | 7.79 s / 1051 tok/s | 29.2 s / 1096 tok/s | 先调 chunk/flow/YOCO 的结果 |
| TP6 + `DS4_FLOW_TP=0`（chunk 4096） | 6.24 s / 1314 tok/s | 24.2 s / 1323 tok/s | 关 flow 后 GPU 总时间 47.4→38.8 GPU·s |
| TP3 两组成（3 块均分）+ 关 flow（chunk 4096） | 5.03 s / 1628 tok/s | — | 组内 3 卡 allreduce 更重 |
| **TP2 三组双卡 + 关 flow** | **4.02–4.09 s / 2000–2037 tok/s**（chunk 1024） | **12.8–15.9 s / 2007–2498 tok/s**（chunk 4096/6144） | 当前最优；chunk 扫描见 §2.2 |

> 注：TP2 的 8K 最佳值来自 chunk 1024；服务端固定 `--prefill-chunk 4096` 时 8K 为 5.97 s（约 1370 tok/s），32K 仍为最优区间。

### 2.2 TP2 + 关 flow 的 chunk 扫描

**8K prompt**（`--window 8192`）：

| chunk | 时间 | 吞吐 | 备注 |
|---:|---:|---:|---|
| **1024** | **4.02 / 4.09 / 4.04 s** | **2000–2037 tok/s** | 三次一致 |
| 2048 | 6.62 s | ~1237 tok/s | 每 chunk 重读专家 |
| 4096 | 5.97 s | ~1372 tok/s | 服务默认，32K 最优 |
| 8192 | 4.69–4.76 s | ~1720–1747 tok/s | |

**32K prompt**（`--window 32768`）：

| chunk | 时间 | 吞吐 |
|---:|---:|---:|
| 2048 | 18.58 s | ~1722 tok/s |
| 3072 | 14.86 s | ~2153 tok/s |
| **4096** | **15.50 / 13.47 s** | **2065–2376 tok/s** |
| **6144** | **14.00 / 12.81 / 15.94 s** | **2007–2498 tok/s** |
| 8192 | 16.16 s | ~1980 tok/s |
| 16384（仅 TP6 试过） | 32.3 s | 差，VRAM 专家被挤占 |

单次波动约 ±10–15%，但 chunk 档位排序稳定。结论：**服务端固定 4096** 是 8K/32K 的折中；若确定只服务 ≤8K 可改 1024。

### 2.3 Profile 拆解（DS4_PROF=1）

- TP6 flow、8K（墙钟 7.99 s，含 ~2.5% prof 开销）：GPU 总时间 attention 15.3 s（output projections/allreduce 9.46 s、sparse attn 1.95、Engram+mixing+proj 1.70、compressor+indexer 1.23、q 0.93）、routing+shared 2.53 s、experts 29.6 s；host 侧 CPU lane 0 ms（prompt 期间 44 核闲置）。
- TP6 关 flow、8K：GPU 总时间 38.8 s（experts 22.6、attention 13.7，其中 output proj 8.56）。
- **TP2 关 flow、8K chunk 1024（墙钟 3.99 s）**：GPU 合计 14.4 GPU·s（除以 6 约 2.4 s，GPU 利用率约 60%）；attention 4.84（output proj 1.50、sparse attn 1.81、indexer 0.54、q 0.52、engram 0.46）、routing+shared 0.95、experts 7.19、**between layers 1.43**（跨组交接/流水气泡）。剩余瓶颈主要是气泡而非计算量。

### 2.4 上下文 / 服务端实测（262144）

- 262144 上下文下（服务端 `/v1/completions`，TP2、chunk 4096，1.29 MB 合成文本 = 246,837 tokens）：冷跑 prefill **89.14 s = 2769.1 tok/s**；重复同一 prompt 时 246,836 token 复用、补 1 个，34 ms。
- 32K prompt 在 `--window 8192` 下会切成 4 个窗口（Engram waits 7.3 s），耗时 ~22 s（~1443 tok/s）；同一配置改 `--window 32768`（chunk 4096，固定 profile）为 **14.22 s = 2250 tok/s**（Engram waits 1.6 s）。CLI 基准需显式给与 prompt 等大的 `--window`；`--serve` 走 chunk 路径。
- 同 profile（固定快照）下 ctx 40960 → 262144：每卡专家槽 3120/3122/3455/3455/3458/3458 → 3092/3094/3414/3414/3426/3426（少约 30–40 槽 ≈ 0.12–0.17 GB，即 ckv 的 0.10–0.18 GB/卡）；96-token decode 91.34 → **86.21 tok/s**（只差 ~5%）。

---

## 3. Decode

### 3.1 稳态速度与轨迹

`--dspark on`、96-token prompt、greedy。Maya 每次启动会写回 `expert-profile.bin`，动态 expert-cache 换页时序会让 greedy 在近似并列处落到两条轨迹之一，因此单次数字有 ±8–10% 噪声：

- 轨迹 `80dccedd`：29 轮、6.62 tok/轮；
- 轨迹 `164d23de`：35 轮、5.49 tok/轮。

固定 `--profile-readonly`、n=192：

| 配置 | 结果（tok/s） | 备注 |
|---|---:|---|
| base（reserve 700） | 91.11（29r/2096 ms）、82.92（35r）、84.04（30r）；合计 2096–2303 ms | 两条轨迹都会出现 |
| **`MAYA_DS4_AR2_DECODE=1`** | **96.24 / 94.33 / 93.98**（1985–2032 ms） | 同轨迹 +3–5%，逐位一致（hash 80dccedd） |
| `MAYA_DS4_AR2_DECODE=2`（FP16） | 81.76（单次） | 改数值位，不采用 |
| `RESERVE=600` | 78.29、79.93 | 无益，保持 700 |
| `SETTLE_MS=300` | 76.19 | 差 |
| `DSPARK_CUM=0.35` | 70.01 | 接受率下降，差 |
| `DRAFT_COST=1` | 77.22 | 中性 |
| `AR2_DECODE=1 + MOE_LATE_PART=1 + LATE_POST=1` | 71–87 | 噪声大且改变轨迹，弃 |

其它单次数据：TP2 未固定 profile 的 n=128 稳态 76.45 tok/s（CPU lane 命中 3.6%）；n=64 冷 cache TP2 50.45 vs TP6 43.77（同条件）；TP6 调优阶段 DSpark on 44 线程 n=128 为 **84.9 tok/s**。综合口径：**TP2 + DSpark 稳态 85–95 tok/s**（视轨迹/接受率）。

96-token prompt 本身 1.56 s（含 prefill，请求级 61.6 tok/s）。

### 3.2 视觉塔常驻对 decode 的影响

`--vision on` + `MAYA_DS4_VISION_RESIDENT=1` 在 GPU0 常驻 318 MiB，使 CUDA0 少约 215 专家槽（CUDA0 只剩约 529 MiB free）。TP2 下整体仍能维持上述 decode 速度；早先“开启 vision 后从 85 掉到 46 tok/s”的观测被归因于首轮冷 cache/profile 未热，未再单独作为稳定基准。运行配置中保持视觉常驻（与 strata 对齐）。

### 3.3 长上下文 decode 与长生成

- 246K prompt、262144 上下文、greedy 320 token：冷 cache **63.14 tok/s**（320 tok / 5068 ms，expert cache 93.0% hit，CPU lane 0%）；同 prompt 热跑（prompt 复用，cache 98.5% hit）**86.73 tok/s**（3690 ms）。
- 单次长生成（96-token prompt，ctx 40960，chunk 1024，固定 profile + `--profile-readonly`）：

| 场景 | 速度 | 细节 |
|---|---:|---|
| temp 0.7，512 token | 91.9 tok/s | 91 轮 5.63 tok/轮，verify 52.6 ms/轮；前段冷 cache（迁移 599 次、CPU lane 1.5%） |
| temp 0.7，2048 token | **108.2 tok/s** | 409 轮 5.01 tok/轮，verify 44.5 ms/轮、draft 7.83 ms/轮；CPU lane 0.3%；无随长度衰减 |
| greedy，2048 token | 123.4 tok/s | 输出退化成 75-token 周期复读，非代表性 |

### 3.4 两个会改变 decode 速度的"状态"因素

**expert-profile.bin 被长请求改写**：该文件是累计专家热度表，serve 每个请求结束后写回。一个 246K token 请求的计数（约 25 万 × 6 专家 × 40 层）压过几百 token 的短请求，改写后短上下文 decode 明显变慢：

| profile | ctx | decode (tok/s) | CPU lane | head wait | 专家槽（每卡） |
|---|---|---:|---:|---:|---|
| 固定快照 | 40960 | **91.3** | 2.0% | 7.61 ms | 3120/3122/3455/3455/3458/3458 |
| 固定快照 | 262144 | **86.2** | 2.0% | 7.86 ms | 3092/3094/3414/3414/3426/3426 |
| 被 246K 请求改写后 | 262144 | 57.2–58.3 | 8.9–11.2% | 12.8 ms | 2669–2866/3316–3520/3271–3409 |
| 被 246K 请求改写后 | 40960 | 56.2 | 8.9% | 11.45 ms | 2864/3516/3444 |

→ 长上下文本身只让 decode 慢 ~5%；"掉一半"来自 profile 被长文改写。建议固定一份代表性 profile 并加 `--profile-readonly`。

**采样温度**：服务端对未指定 temperature 的请求默认 1.0 / top_p 1.0。agent 类实测（27–31K prompt，thinking）：
- temp 1.0：27,393 prompt → 616 tokens，**52.5 tok/s**（439/579 草稿 kept，DSpark 218/321）；30,687 prompt → 672 tokens，**62.7 tok/s**（490/586 kept，DSpark 486/570）；每轮推进 3.48–3.69 tok（greedy 为 6.62），每轮 59–66 ms。
- 配置 `"sampling": {"temperature": 0.6}` 后（请求不传 temperature）：实测 45.6–46.3 / 52–63 tok/s 档；草稿接受率随内容/温度浮动。
- greedy（0）最高：85–95 tok/s。

---

## 4. 内核微基准与正确性

| 项目 | 方法 | 结果 |
|---|---|---|
| `ds4_gguf_test`（Maya 自带内核对照） | 修复前 / 修复后 | 修复前 7 FAIL（全部涉及 IQ1_S CPU lane，其余 GPU/FP4/FP8/EXL3 全过）→ 修复后 **ALL OK（0 failed）** |
| IQ1_S VSX 修复 | TP6 端到端 | 修复前输出重复垃圾 token（104113/36769）；修复后正常文本 |
| IQ1_M VSX 行核 | n=5120 × 64 行，随机合法 block，与 generic 逐位对拍 | **diff_rows=0**；5.06 → 2.18 µs/row（2.32×） |
| host AR VSX | 65536 half patterns + 10 万随机/边界 float + nm=3..6 求和 + extra + 非零分段 | 与标量 **0 差异**；单线程 21M elem × 6 rows：592.9 → 233.7 ms（2.5×） |
| host AR 端到端 | 8K prompt、TP6 flow、chunk 4096（当时配置） | 10.38 → 8.84 s（+17%），输出 token 一致 |
| TP2/TP6 输出一致性 | 96-token greedy | 前 23 token 一致，随后 1 次近并列翻转（不同切分下的正常数值差）；TP6 关 flow 与 flow 8K 输出完全一致 |

---

## 5. 试过但无效/更慢的方向（不默认启用）

- **TP6 单组**：prefill 需要 6 路 host allreduce 且 FFN 256-block 不均分（512/512/512/256/256/256），不如 TP2 三组双卡；decode 亦未优于 TP2（n=64：TP6 43.77 vs TP2 50.45）。
- **TP3 两组成（262144）**：decode 55.1–57.3 tok/s（同配置 TP2 58.3，约 −5%）；8K prefill 8.11 s（1010 tok/s）vs TP2 4.02–4.09 s；246K prefill 187.3 s（1318 tok/s）vs TP2 89.1 s（2769 tok/s）。原因：heads 64 分 3 份 22/21/21 不是 16 的倍数，prompt 张量核稀疏注意力（WMMA/MMA slab）不可用；3-member all-gather+reduce-scatter allreduce 更重；只有 2 个流水级（PP2）；group0 槽位 4404/4379/4379 不齐。
- **POWER9 SMT4 CPU lane**（`MAYA_DS4_CPU_LANE=smt`，`--cpu-threads 168`，`DS4_LANE_SPIN_US=2000`）：reserve 700 时 59.29 → 44.20 tok/s（CPU lane 8.84 → 13.13 ms/tok）；reserve 2600 时 48.13 → 38.83 tok/s。4 个 SMT 线程共享每核 VSX/LSU/L1-L2，CPU lane 是向量+访存密集，不采用（保持 44 线程、每物理核 1 线程）。
- `DS4_TP_BORROW=1`：8K 19.8 s vs 不开 16 s（flow 下读盘重读）；弃。
- `DS4_YOCO_KEEP=128/512`：8K 1449 tok/s（keep128）但有损，32K 无收益；保留默认（不跳过专家）。
- `DS4_FAT_ROWS=32`：8K 8.34 s（比默认 7.79 慢）；`MAYA_DS4_LANE_PARITY=1` 更慢且有损位；`MAYA_PF_WMMA=1` 无效果（只覆盖 Maya 自家 640-col 小模型）。
- `DS4_FAT_STREAM=1`：自写实验补丁允许流式专家走 FP16 busy-expert GEMM，8K 8.0 s 无益，补丁已撤回（不在本发布内）。
- flow 相关：`MAYA_DS4_FLOW_DOWN_PART=1`（8.5 s）、`+FLOW_DOWN_SHARE=1`（8.1 s）、`DS4_AR_HOST=6` 在 flow 下无变化。
- TP2 下：`DS4_SPLIT=9,9,22 / 8,8,24 / 10,10,20` 均比自动 12/13/15 慢（4.57/4.65/4.39 vs 4.04 s）且破坏 decode 均衡；`DS4_YOCO_CONE=1`（4.03 s）、`DS4_RING_MB=700`（4.08 s）无差。
- CPU prompt offload 移植（把 strata `DS4_PF_CPU` + VSX 多 token 核接到 Maya 的 `CpuPrefill`）：TP2 墙钟已 4 s，估算上限约 5–10% 收益，需改 GGUF/flow 分支、风险大 → 暂缓。
- `MAYA_DS4_PROMPT_SKIP=2`：8K 3.40 s（+18%）但**有损**（层 20–39 只算最后 128 行），仅作备选。
- decode 的 `DSPARK_CUM`、`SETTLE_MS`、`MOE_LATE_PART`/`LATE_POST`、`AR2_DECODE=2`、reserve 600/800：见 §3.1，均未显示稳健收益或改变输出位。

---

## 6. 生产固化（可选参考）

本机把最终配置固化为服务实例（移植的 Strata WebUI 服务壳 `maya-webui/`：`python3 -m serve.server --engine strata --config … --tokenizer … --port 47832`，OpenAI/Anthropic 兼容 API + 浏览器 WebUI，端口 47832）：

- `--tp 2`、`--max-context 262144`、`--prefill-chunk 4096`、`--reserve-mib 700`、`--cpu-threads 44`、`--dspark on`、`--vision on`；
- env：`DS4_TP_UNEVEN_HEADS=1`、`MAYA_DS4_TP_GGUF_UNEVEN=1`、`DS4_FLOW_TP=0`、`MAYA_DS4_YOCO_TP=1`、`MAYA_DS4_FLOW_AR_DMA=1`、`DS4_AR_HOST_THREADS=44`、`MAYA_DS4_VISION_RESIDENT=1`、`MAYA_DS4_AR2_DECODE=1`；
- 实测启动：`/v1/models` 返回 `deepseek-v4.1-flash-1214`、`n_ctx=262144`；首次加载约 2–2.5 分钟（server 检测到 VRAM 略低于 reserve 时会自动 +128 MiB 后重试一次并 ready）。
- 配置里 `"sampling": {"temperature": 0.6}`（未传 temperature 的请求按 0.6 采样；服务启动日志打印 `sampling defaults from the config: temperature=0.6`）。
- 服务启动后完成过实际请求：3,924-token prompt 读入约 4 s、生成 65 token 7 s；3,122-token 请求 4.5 s；视觉请求（描述图片）约 10.4 s；246K 长 prompt 89.1 s = 2769 tok/s；246K 请求后同 prompt 热跑 decode 86.7 tok/s。
- WebUI Monitor：`serve/telemetry.py` 与 `serve/web/app.js` 在支持 NVLink 的机器上把那格 PCIe 卡片换成 NVLink 卡片（NVML `nvmlDeviceGetFieldValues` 的 `NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX/TX`，scopeId=UINT_MAX 全链路合计，两次差分 → MiB/s；聚合 Rx 主值、Tx 副行、sparkline Rx），其它机器回落原 PCIe 卡片。AC922 的 PCIe 仅控制面（Gen3 x2 of x16、~0 MB/s），数据面是每卡 6×25 GB/s 的 NVLink。
- 已知偶发：TP2×PP3 服务在 `temperature > 0` 的请求中曾偶尔 decode 中途停住（随机 token 处无响应，部分 GPU 100% 空转、其余 0%；greedy 未见），重启服务即恢复；与启动时的专家放置/槽位有关、无法稳定复现，12-28 下午至 12-31 未再出现。
