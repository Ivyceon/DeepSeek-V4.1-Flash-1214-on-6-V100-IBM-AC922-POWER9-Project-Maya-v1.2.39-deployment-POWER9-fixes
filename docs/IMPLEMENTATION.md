# 实现说明（Maya-AC922-DeepSeek）

基线为 **Project Maya v1.2.39**（commit `cc01646f2ce1cc27e4587415f3d645723b469714`），以及它通过 CMake FetchContent 拉取的 vendored ggml（`build/_deps/strata_llamacpp-src`，commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`）。下面按文件说明改了什么、为什么、开关与回退方式。补丁见 `patches/`，构建/运行见 `scripts/`。

---

## 0. 先决条件：AC922 六条 NVLink 全开（host + peer）

独立的配套项目 **<https://github.com/Ivyceon/AC922-Ubuntu-22.04-5.15-kernel-all-six-NVLinks-up-at-once-host-peer->** 是本仓库的前置条件：原版 Ubuntu 22.04 5.15 内核缺 powernv NPU/NVLink 支持（GPU↔host 退回 PCIe 1.6 GB/s），NVIDIA 驱动在 POWER9 上又只启用一组链路（2 host 或 4 peer 二选一）。该项目提供恢复 NPU 支持的内核补丁与 32 KB 栈内核 `5.15.224-npu-ats32k`、47-bit NVLink 窗口与地址压缩的驱动补丁（node8 / 跨 NUMA 可寻址）、六链路训练脚本以及 keep-open 保持进程；完成后每卡 6 条 NVLink 全开（host 44.3 GB/s、peer 44.4 GB/s、`cudaMemcpyPeer` 40.0 GB/s）。本仓库所有依赖「专家放主机内存 + CPU lane」的配置与数据都以此为前提，部署前请先按该仓库完成内核/驱动与开机链路训练。

---

## 1. `src/ds4/ds4_model.cu`：POWER9 NUMA 节点枚举修复（`0001`）

**问题**：`node_threads()` 从 node 0 开始扫描 `/sys/devices/system/node/nodeN/cpulist`，遇到空节点就 `break`。IBM AC922 的两个 CPU socket 在 **node 0 和 node 8**（没有 node 1），函数只看到 node 0，导致 CPU lane 只有 **22 线程、1 个 NUMA part**。

**改法**：

```cpp
if (cl.empty()) continue;   // AC922: nodes are 0 and 8 (no node1); skip empty gaps instead of stopping
```

**效果**：CPU lane 恢复到 **44 线程、2 个 NUMA part**（每个物理核 1 线程，未开启 SMT4/176 线程）。启动日志仍会打印一条 `mbind to NUMA node 1 failed` 警告（内部用序号映射而非节点号）；功能与吞吐正常，无碍。

---

## 2. `src/kernels/cpu/portable.cpp`：EXL3 标量辅助函数（`0001`）

`ds4_model.cu` 的 EXL3 CPU lane 模板在编译期引用了 `exl3_cpu_reduce_sum` 与 `exl3_cpu_weighted_sum`；在非 x86 构建中 portable 后端原先没有这两个符号，ppc64le 构建链接失败。补上标量实现（仅 EXL3 pack 使用，本仓库的 GGUF/IQ1_M 路径不经过）：

- `exl3_cpu_reduce_sum(base, stride, count, out)`：对 `count` 行 128 宽向量按顺序求和；
- `exl3_cpu_weighted_sum(ys, ws, count, len, out)`：按权重累加 `count` 行。

---

## 3. `src/ds4/ds4_host_ar.cpp`：POWER9 VSX 位精确 host all-reduce（`0001`）

**背景**：TP 组在 prompt chunk 阶段通过 `HostReducer` 在主机内存做 FP16 reduce-scatter / all-gather。Maya 上游为 x86 写了 AVX-512 / AVX2 加速，ppc64le 落到末尾的标量循环（`h2f`、`f2h`、clamp 逐元素）。

**改法**：新增 `#if defined(__powerpc64__) && defined(__VSX__)` 的 `ppc_ar` 命名空间，并在 `ar_host_sum` / `ar_host_sum_add` 开头调用；语义与标量循环**逐位一致**：

- `h2f4`：4 lane FP16→FP32 整数位运算，覆盖 normal / subnormal / inf / NaN 全 16-bit pattern；
- `f2h4`：4 lane FP32→FP16 round-to-nearest-even，含 subnormal、溢出与 tie-to-even；
- `clamp4`：NaN → `-65504`，饱和到 `[-65504, 65504]`；
- 求和严格按 member 顺序 `float` 累加（`v = h2f(rows[0]) + h2f(rows[1]) + ...`，再加 `extra`），最后才转 FP16。

没有使用 POWER9 `xvcvsphp/xvcvhpsp` 硬件指令（在该构建/layout 下行为不稳定），全部软件位运算，保证可移植与逐位一致。

**验证**：

- 独立对拍（65536 个 half pattern、10 万随机/边界 float、`nm=3..6` 行求和、带/不带 `extra`、非零起点分段）：**0 差异**；
- 微基准（单线程，21M 元素 × 6 行）：**592.9 ms → 233.7 ms（约 2.5×）**；
- 端到端（8K prompt，TP6 flow、chunk 4096 当时的配置）：10.38 s → 8.84 s（约 +17%），生成 token 与逐位输出不变。

---

## 4. `ggml/.../arch/powerpc/quants.c` + `arch-fallback.h`（`0002`）

### 4.1 修复 `ggml_vec_dot_iq1_s_q8_K` 的 VSX 实现

**症状**：Maya 在本机任何形态（TP1/TP3/TP6）输出重复垃圾 token（如 104113 / 36769）；logits 全部有限，排除溢出/NaN。`ds4_gguf_test` 定位到 **7 个失败项全部涉及 CPU lane 的 IQ1_S 权重**（IQ1_S/IQ1_M gate/up、IQ1_M/IQ1_S down、IQ1_S/IQ1_S、以及 IQ1_S 与 IQ2_XXS/QS 组合）。

**根因**：vendored ggml 里 `arch/powerpc/quants.c` 的 `ggml_vec_dot_iq1_s_q8_K` POWER9 VSX 分支在 ppc64le 上算错。

**改法**：按 32-block 逐步重写为正确的 VSX 实现：`vec_mule/vec_mulo` 做有/无符号乘加、`vec_msum` 按 `ls1/ls2` 加权、`bsums` 标量求和；对照 generic 标量路径验证。

**验证**：修复后 `ds4_gguf_test` **ALL OK（0 failed）**；TP6 恢复正常文本输出；单步耗时回到与标量接近或更快。

### 4.2 新增 `ggml_vec_dot_iq1_m_q8_K` 的 POWER9 VSX 实现

**背景**：Maya vendored ggml 的 ppc 后端已覆盖 IQ1_S、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_* 等，**只有 IQ1_M 没有 ppc 实现**，会回落到 generic 标量。这份 IQ1_M 模型约 5/40 处矩阵是 IQ1_M，稳态 CPU lane 命中约 3.6%，所以端到端收益很小，但冷 cache/高命中场景会受益。

**改法**：复用 strata 项目 `vsx_mt` 的 T=1 路径思路，在 `quants.c` 的 ppc 段加入 `ggml_vec_dot_iq1_m_q8_K`（grid 查表、移位、符号位全向量化）；同时删除 `ggml-cpu/arch-fallback.h` 的 powerpc 段中

```c
#define ggml_vec_dot_iq1_m_q8_K_generic ggml_vec_dot_iq1_m_q8_K
```

否则会与新增实现重复定义/抢占分发。

**验证**：

- 微基准（n=5120 × 64 行，随机合法 IQ1_M block）：与 generic **逐位一致（0 差异）**，单线程 **5.06 → 2.18 µs/row（2.32×）**；
- `ds4_gguf_test`：**ALL OK**；
- 端到端 greedy 输出 hash 不变（位一致）；速度无可测变化（符合 3.6% 命中预期）。

---

## 5. 模型 pack 与视觉塔（无源码补丁）

### 5.1 pack

使用 Maya 自带工具把原 GGUF 分片、Engram、drafter 和视觉塔索引成 `maya-ds4` pack（只写元数据/引用原文件，不复制数百 GB 权重）：

```bash
python3 tools/ds4/pack_gguf.py \
  --model /path/to/dsv41-1214 --out /path/to/dsv41-1214/maya-ds4 \
  --shards <main-00001-of-00005.gguf> ... <main-00005-of-00005.gguf> \
  --engram <Engram-IQ4_NL.gguf> \
  --drafter dspark/dspark.json \
  --vision vision
```

Drafter 由 `tools/ds4/drafter_from_gguf.py` 生成；视觉塔由 `tools/ds4/vision_pack.py` 从官方 DeepSeek-V4.1-Flash-1017 权重（shard 1）+ `config.json` 生成 `vision.bin / vision.json`（0.97 GB，266 tensors，32 blocks）。Maya 原先的 `--mmproj` 只收 BF16/F32，strata 用的 Q8_0 mmproj 不能直接复用，必须重新打包。

### 5.2 视觉塔常驻 GPU

运行参数 `--vision on`，环境变量 `MAYA_DS4_VISION_RESIDENT=1`。服务日志确认：

```
images: the model's vision tower runs in the engine (GPU 0: 318 MiB kept), up to 1024 tokens a picture
```

代价是 CUDA0 少约 215 个专家槽（~260 MB）；与 strata 的 `--vision-mode gpu --vision-resident` 对齐。8K prompt 在加视觉塔前后基本持平（7.79 s，输出一致）。

---

## 6. 运行配置：为什么是 TP2 + 关 flow（无源码补丁）

以下全部是 Maya v1.2.39 已有的开关/环境变量，只是找到了本机最优组合。

### 6.1 `--tp 2`：三组、每组双卡

Maya 的 `--tp 2` 在 6 卡上自动形成 **3 个 TP 组**：`(0,1) (2,3) (4,5)`，层分为 `[0,12) [12,25) [26,40+head]`（自动 12/13/15），组内用 `AR2` 单次 launch 的 all-reduce；每层 FFN 的 9 个 256-block 按 **5/4 块逐层轮换**（完全均衡），不需要 6 路 host all-reduce。

对比测试过的其它形态（8K prompt，其余同配置，默认 HBM 877.5 MHz）：

| 形态 | 8K prefill 墙钟/吞吐 | 备注 |
|---|---:|---|
| TP6 + flow（chunk 8192） | 7.79 s / 1051 tok/s | 6 路 host allreduce 很贵；FFN 256-block 分为 512/512/512/256/256/256 不均 |
| TP6 + 关 flow（chunk 4096） | 6.24 s / 1314 tok/s | 去掉 flow 后更快，但仍不及 TP2 |
| TP3（两组成 3 块均分）+ 关 flow | 5.03 s / 1628 tok/s | 三卡组内 allreduce 更重 |
| **TP2 + 关 flow（chunk 1024）** | **4.02–4.09 s / 2000–2037 tok/s** | 当前最优；chunk 4096 时 5.97 s |

相关环境变量：

```bash
DS4_TP_UNEVEN_HEADS=1        # 允许 head 64 与 o_groups 8 不被 3/6 整除（TP2/TP6 所需）
MAYA_DS4_TP_GGUF_UNEVEN=1   # 允许 GGUF 专家 FFN 的 256-block 不均分（TP2 的 5/4、TP6 的 2/2/2/1/1/1）
```

### 6.2 关键开关：`DS4_FLOW_TP=0`

Maya 默认对 TP 组 prompt 走 “flow” 预取/环缓冲路径。实测在 AC922 上 **关掉 flow（走经典 chunk 路径）更快**：

- TP6：8K 7.79→6.24 s（1051→1314 tok/s），32K 29.2→24.2 s（1096→1323 tok/s）；
- 32K 的 GPU 总工作量 47.4 → 38.8 GPU·s（experts 29.6→22.6，attention 15.3→13.7）。

配套保留的环境变量（flow 关闭时多数不参与，但保持与测试一致）：

```bash
MAYA_DS4_YOCO_TP=1       # TP 组的 YOCO 层 20-39 只算保留行（keep=(40-20)*(win-1)+win），语义精确
MAYA_DS4_FLOW_AR_DMA=1
DS4_AR_HOST_THREADS=44
```

### 6.3 chunk 与上下文

- CLI 默认 `--window` 是 16（windows-of-16，所以原始 TP6 32K 只有 160.8 tok/s）。服务/server 模式没有固定 `--window` 限制，chunk 由 `--prefill-chunk` 决定。CLI 基准须给 `--window 32768`（32K prompt 若只给 8192 会切成 4 窗口：~22 s / 1443 tok/s vs 14.2 s / 2250 tok/s）。
- TP2 下 chunk 扫描（8K / 32K）：8K 最佳 **1024**（4.02/4.09/4.04 s）；4096→5.97 s，8192→4.69–4.76 s，2048→6.62 s。32K 最佳 **4096–6144**（4096：15.50/13.47 s；6144：14.00/12.81/15.94 s，单次波动 ±10–15%），8192→16.16 s，2048→18.58 s。
- 生产 server 用固定 `--prefill-chunk 4096`（在短 prompt 8K 会比 1024 慢约 2 s，但 32K 仍最好；server 的 chunk 在加载时固定，不能按请求变化）。
- `--max-context 262144`（256K）；同 profile 下比 40K 少约 30–40 个专家槽/卡（~0.12–0.17 GB，即 ckv 的 0.10–0.18 GB/卡），decode 91.3→86.2 tok/s（−5%）；服务端 246K prompt 冷跑 prefill 89.1 s = 2769 tok/s；启动仍需约 2–2.5 分钟。单请求超过 262144 token 服务端直接 400 拒绝（不截断）。
- `--reserve-mib 700`：server 首次启动如果实际空闲显存略低于保留值，会自动多留 128 MiB 重试一次并正常就绪。实测 600 无收益、500 曾伴随崩溃不再尝试；保持 700。
- `--cpu-threads 44`、`--dspark on`、`--vision on`、`--gpus 0,1,2,3,4,5`。

### 6.4 decode：`MAYA_DS4_AR2_DECODE=1`

TP2 组内 decode 的 all-reduce 也走单次 launch 的 AR2（`MAYA_DS4_AR2_DECODE=1`，精确求和、不走 FP16）。在固定 `--profile-readonly`、n=192 的 96-token prompt 对照中：

| 配置 | 轨迹 80dccedd（29 轮 / 6.62 tok/轮） | 另一轨迹 164d23de（35 轮 / 5.49 tok/轮） |
|---|---:|---:|
| base | 91.11 tok/s（2096 ms） | 82.92–84.04 tok/s（2303–2241 ms） |
| `MAYA_DS4_AR2_DECODE=1` | **96.24 / 94.33 / 93.98 tok/s**（1985–2032 ms） | —（3 次均落此轨迹） |

同一轨迹下约 **+3–5%**，且输出逐位一致。说明：`--dspark on` 的 greedy 路径会随 expert-profile 写回/换页时序落到两条轨迹之一（~95 或 ~80–85 tok/s），单次 decode 数字必须连同轨迹/接受率一起看；`MAYA_DS4_AR2_DECODE=2`（FP16 allreduce）会改数值位，不采用。

另外两个会显著改变 decode 速度的状态因素：

- `expert-profile.bin` 是累计热度表，serve 每个请求结束都会写回；一次 246K token 的长 prompt 会把它带偏，后续短上下文 decode 从 86–91 掉到 ~57（CPU lane 2%→11%）。建议固定一份代表性 profile 并加 `--profile-readonly`。
- 服务端默认采样温度 1.0：agent 类请求每轮仅推进 3.5–3.7 tok（52–63 tok/s，首位置草稿接受率 70–80%）；配置 `"sampling": {"temperature": 0.6}` 可提高接受率；greedy 85–95 tok/s；单次长生成 2048 token（temp 0.7，固定 profile）108.2 tok/s。

### 6.5 生产服务配置

服务层使用**移植的 Strata WebUI 服务壳**（`maya-webui/`，从 strata-official `terminal/` 复制）：`python3 -m serve.server --engine strata --config <json> --tokenizer <dir> --port 47832 --host 0.0.0.0`。`--engine strata` 是服务壳的通用引擎驱动，实际引擎来自配置的 `exe`（`maya-ds4`）/`args`/`env`；`arch` 为 `deepseek41`。Maya 上游自带的 `serve/server.py --engine maya` 未在本部署使用。示例配置见 `scripts/run-ac922-example.sh` 生成的 JSON，核心字段：

```json
{
  "exe": "/path/to/maya-1.2.39/build/maya-ds4",
  "args": ["--pack", "/path/to/maya-ds4", "--gpus", "0,1,2,3,4,5", "--tp", "2",
           "--max-context", "262144", "--prefill-chunk", "4096", "--reserve-mib", "700",
           "--cpu-threads", "44", "--dspark", "on", "--vision", "on"],
  "sampling": {"temperature": 0.6},
  "tokenizer": "/path/to/tokenizer",
  "host": "0.0.0.0",
  "env": {
    "DS4_TP_UNEVEN_HEADS": "1", "MAYA_DS4_TP_GGUF_UNEVEN": "1",
    "DS4_FLOW_TP": "0", "MAYA_DS4_YOCO_TP": "1", "MAYA_DS4_FLOW_AR_DMA": "1",
    "DS4_AR_HOST_THREADS": "44", "MAYA_DS4_VISION_RESIDENT": "1", "MAYA_DS4_AR2_DECODE": "1"
  }
}
```

---

## 7. 服务层与监控（无 Maya 引擎补丁）

- **移植的 Strata WebUI 服务壳**：strata-official `terminal/` 整树复制为 `maya-webui/`；`serve/` 提供 OpenAI 兼容（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/v1/tokenize`、`/v1/detokenize`）与 Anthropic 兼容（`/v1/messages`）接口；`serve/web/` 是浏览器 WebUI（聊天流式/thinking/工具调用/图片、上下文进度、模型卡片、Monitor 监控页）；`strata_control`/`strata_cli` 一并保留。`--engine strata` 是服务壳的通用引擎驱动，实际引擎及参数来自配置的 `exe`/`args`/`env`（见 §6.5）。
- **默认采样温度**：服务配置 `"sampling": {"temperature": 0.6}`（未显式传 temperature 的请求按 0.6 采样；启动日志打印 `sampling defaults from the config: temperature=0.6`）。不设时服务默认 1.0。
- **WebUI Monitor 的 NVLink 卡片**（补丁 `patches/0003-webui-nvlink-monitor-card.patch`，195 行，改 `serve/telemetry.py` + `serve/web/app.js` 两个文件；`serve.server` 本身未改；补丁套不上时可直接用仓库 `webui/` 下的完整已打补丁文件覆盖）：AC922 的 PCIe 是控制面（Gen3 x2 of x16、~0 MB/s），数据面走 NVLink（每卡 6×25 GB/s）。`serve/telemetry.py` 用 NVML `nvmlDeviceGetFieldValues` 读 `NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX/TX`（字段 138/139，`scopeId=0xFFFFFFFF` 整卡全部链路合计，累计 KiB → 两次差分 MiB/s），多卡求和为 `gpu_nvlink_rx_mb`/`gpu_nvlink_tx_mb` 并记入 history；`serve/web/app.js` 在 `hw.gpu_nvlink` 为真时把原 PCIe 卡片的标题与内容换成 NVLink（主值 Rx、副行 Tx + 卡数、sparkline Rx），无 NVLink 计数的机器自动回落原 PCIe 卡片。

---

## 8. 开关与回退一览

| 现象/需求 | 开关 | 说明 |
|---|---|---|
| CPU lane 只有 22 线程 | `0001` 的 `ds4_model.cu` 修复 | 回退则删除该行改动 |
| host AR 想回标量 | 删除 `ppc_ar` 调用/块 | 结果逐位一致，仅速度变化 |
| TP2 不均分 | `DS4_TP_UNEVEN_HEADS=1` / `MAYA_DS4_TP_GGUF_UNEVEN=1` | 关闭后 `--tp 2` 会拒绝/回退宽度；可退回 `--tp 1` 层切 |
| prompt 想回 flow 路径 | `DS4_FLOW_TP=1` | 本机更慢（TP6 8K +25% 墙钟） |
| 想关 YOCO TP 跳过 | `MAYA_DS4_YOCO_TP=0` | 更慢；默认已开，语义精确 |
| decode AR 回退 | `MAYA_DS4_AR2_DECODE=0` | 回退到基线 AR |
| 想换上下文 | `--max-context` | 262144 比 40960 同 profile 下每卡少约 30–40 个专家槽（≈0.12–0.17 GB），decode −5% |
| 视觉塔不常驻 | 去掉 `MAYA_DS4_VISION_RESIDENT=1` | 与 strata 对齐的推荐配置为常驻 |
| chunk 按短 prompt 优化 | `--prefill-chunk 1024` | 8K 更快（4.0 s），但 32K 变慢，不推荐服务默认 |
| 有损提速（仅备选） | `MAYA_DS4_PROMPT_SKIP=2` | 8K 3.40 s（+18%），会轻微改变答案，非默认 |
| 服务默认采样温度 | config `"sampling": {"temperature": 0.6}` | 不设时服务默认 1.0（agent 流量约 40–60 tok/s） |
| 长请求后短上下文 decode 变慢 | 固定 profile + `--profile-readonly` | profile 是累计热度表，长请求会改写它 |
| Monitor 想回原 PCIe 卡片 | 不应用 `0003`（或还原 `serve/telemetry.py`、`serve/web/app.js`） | 无 NVLink 数据时本来就会自动回落 PCIe |
