# 部署与注意事项

## 硬件/显存预算

- 6× V100‑SXM2‑16GB 共 96 GiB 显存；DeepSeek‑V4.1‑Flash‑1214 IQ1_M 的专家权重约 112.7 GiB，加上 Engram（IQ4_NL，约 103 GiB，默认走 SSD 页缓存）、DSpark（7.92 GiB）、视觉塔（0.97 GiB，常驻 GPU0 约 318 MiB），**全专家入卡不可能**。
- 最终 TP2 布局（参考值）：每卡约 3,300 个专家 slice 在 VRAM；CPU lane 约 6,091 个 slice / 约 50 GB 复制进 RAM（2 个 NUMA part、44 线程）；`--max-context 262144` 相比 40K 每卡约少 30–40 个专家槽（同一 profile 下实测；≈ 0.12–0.17 GB，即 ckv 的 0.10–0.18 GB/卡），decode −5%（91.3→86.2 tok/s）。启动约 2–2.5 分钟。
- 主机 128 GiB RAM 足够容纳 CPU lane 专家与引擎工作内存；不要用 `--mmap-experts off` 硬拷全量。前提是 CPU lane 的 ~50 GB 专家能以主机直取速度被 GPU 访问——这依赖先决条件仓库（AC922 六条 NVLink 全开：host 44.3 GB/s，原版 5.15 内核只有 PCIe 1.6 GB/s，见 IMPLEMENTATION §0）。

## 关键运行配置（最终固化）

```text
--pack <model>/maya-ds4
--gpus 0,1,2,3,4,5 --tp 2
--max-context 262144 --prefill-chunk 4096 --reserve-mib 700
--cpu-threads 44 --dspark on --vision on
```

环境变量：

```bash
DS4_TP_UNEVEN_HEADS=1
MAYA_DS4_TP_GGUF_UNEVEN=1
DS4_FLOW_TP=0
MAYA_DS4_YOCO_TP=1
MAYA_DS4_FLOW_AR_DMA=1
DS4_AR_HOST_THREADS=44
MAYA_DS4_VISION_RESIDENT=1
MAYA_DS4_AR2_DECODE=1
```

服务配置 JSON 里另设 `"sampling": {"temperature": 0.6}`（未传 temperature 的请求按 0.6 采样；不设时服务默认 1.0）。

- 服务入口（移植的 Strata WebUI 服务壳，目录 `maya-webui/`）：`python3 -m serve.server --engine strata --config <json> --tokenizer <dir> --port 47832 --host 0.0.0.0`。`--engine strata` 是服务壳的通用引擎驱动，实际引擎由配置的 `exe`/`args`/`env` 决定（`exe=maya-ds4`、`arch=deepseek41`）；Maya 上游自带的 `serve/server.py --engine maya` 未在本部署使用。
- `--max-context 262144` 已实测：`/v1/models` 返回 `n_ctx=262144`；服务端 246K prompt 冷跑 prefill 89.1 s = 2769 tok/s；同 profile 下 262144 相对 40960 的 decode 只慢 ~5%（86.2 vs 91.3 tok/s）。CLI 基准需给 `--window 32768`（32K prompt 只给 8192 会切成 4 窗口：~22 s / 1443 tok/s vs 14.2 s / 2250 tok/s）。单请求超过 262144 token 服务端直接 400 拒绝（不截断）。
- `--prefill-chunk` 在加载时固定：服务默认 4096 是 8K/32K 的折中；8K 专用可改 1024（4.0 s），但 32K 会退化。单次波动 ±10–15%，不要用单次数据判定参数。
- `--serve` 启动时如果引擎检测到 VRAM 略低于 `--reserve-mib`，服务会自动多留 128 MiB 再启动一次；看到 `this start came out short of the VRAM reserve ... starts once more` 属正常，不是错误。

## 补丁基线

- Maya 基线必须为 **v1.2.39**（commit `cc01646f2ce1cc27e4587415f3d645723b469714`）；`0001` 可直接 `git apply`。
- `0002` 必须应用到 **构建目录下 FetchContent 拉取的** `build/_deps/strata_llamacpp-src/`（commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`）。先 cmake configure 生成该目录，再打补丁、再 `cmake --build`。若上游更新了 vendored ggml，用 `git apply --3way` 或手工对齐。
- 补丁与基线文件的 SHA‑256 见 `patches/README.md`。

## 模型 pack 与视觉塔

- Maya `pack_gguf.py` 只引用原始分片/Engram（不复制），`--drafter dspark/dspark.json` 加载 DSpark；该 pack 需通过 `tools/ds4/pack_gguf.py --vision vision` 重建以包含视觉塔。
- Maya 的 `--mmproj` 只接受 BF16/F32，strata 使用的 `mmproj-...-Q8_0.gguf` 不能复用；用 `tools/ds4/vision_pack.py` 从官方 DeepSeek‑V4.1‑Flash‑1017 的 shard 1 + `config.json` 生成 `vision.bin/vision.json`（0.97 GiB，266 tensors，32 blocks）。
- 视觉塔常驻 GPU0（`--vision on`、`MAYA_DS4_VISION_RESIDENT=1`，318 MiB），CUDA0 因此少约 215 个专家槽（~260 MB）；8K prompt 速度基本不变（7.79 s），生成结果一致。

## 正确性与数值口径

- 所有新增/修复的 kernel 都做逐位对拍：
  - `ggml_vec_dot_iq1_s_q8_K`（VSX 修复）：`ds4_gguf_test` ALL OK；修复前输出重复垃圾 token。
  - `ggml_vec_dot_iq1_m_q8_K`（VSX 新增）：与 generic 0 差异；2.32×（5.06→2.18 µs/row）。
  - host all-reduce VSX：65536 half patterns + 10 万 float + 多行/extra/分段全 0 差异；2.5×（592.9→233.7 ms/单线程 21M×6）。
- TP2 与 TP6 的 96-token greedy 输出前 23 token 一致，之后有一次近并列翻转（切分不同导致的正常数值差）；TP6 开/关 flow 的 8K 输出逐字一致。
- `MAYA_DS4_AR2_DECODE=1` 与 `MAYA_DS4_AR2_DECODE=2` 不同：`=1` 为精确求和（逐位一致），`=2` 为 FP16 allreduce（改数值位，未采用）。
- `MAYA_DS4_PROMPT_SKIP=2`、`DS4_YOCO_KEEP=128/512`、`MAYA_DS4_LANE_PARITY=1` 均是**有损**选项，未纳入默认配置。

## Decode 测量注意（重要）

- **`expert-profile.bin` 是累计热度表，会被长请求带偏**：serve 每个请求结束都会写回；一次 246K token 的长 prompt 请求计数（约 25 万 × 6 专家 × 40 层）压过几百 token 的短请求，改写后短上下文 decode 从 86–91 掉到 ~57（CPU lane 命中 2%→11%，head wait 7.6→12.8 ms）。建议固定一份有代表性的 profile 并加 `--profile-readonly`（代价是不再自适应学习）。
- 固定 profile 后上下文代价很小：ctx 40960→262144 只少 30–40 槽/卡，decode 91.3→86.2 tok/s（−5%）。
- 即使固定 profile，expert-cache 换页时序仍可能让 greedy 在近并列处落到两条轨迹之一：
  - 轨迹 `80dccedd`：29 轮、6.62 tok/轮 → ~95 tok/s；
  - 轨迹 `164d23de`：35 轮、5.49 tok/轮 → ~80–85 tok/s。
- 采样温度：服务端默认 1.0；agent 类请求每轮只能推进 ~3.5–3.7 tok（52–63 tok/s，首位置草稿接受率 70–80%）；配置 `"sampling": {"temperature": 0.6}` 可提高接受率；greedy 85–95 tok/s。单次长生成（2048 token，temp 0.7，固定 profile）108.2 tok/s，不随长度衰减。
- 比较 decode 时应使用 n≥128、多次重复、并同时报告轮数/接受率/耗时，或固定同一轨迹（同输出 hash）再比较。`MAYA_DS4_AR2_DECODE=1` 同轨迹收益约 +3–5%（91.11→96.24 / 94.33 / 93.98 tok/s）。总体可引用为 **85–95 tok/s**（TP2 + DSpark，短上下文、固定 profile、greedy）或 **86 tok/s @262144**，不要只用单次最高值。

## 已知限制与未采用方向

- 已知偶发问题（可能再次出现）：TP2×PP3 服务在 `temperature > 0` 的请求中曾偶尔 decode 中途停住（随机 token 处无响应，部分 GPU 100% 空转、其余 0%；greedy 未见）。与当次启动的专家放置/槽位有关，无法稳定复现；重启服务即恢复（仅当前请求作废）。12-28 下午至 12-31 的多次长请求与实测中未再出现。
- 单实例占满 6 卡与 ~75 GB 系统内存；Maya 默认一次服务一个请求（未调 `--parallel`）。
- 长上下文（262144）decode 已验证（固定 profile 86.2 tok/s；246K 冷 cache 63.1 → 热 86.7）；视觉图片请求已验证（~10.4 s/张）；并发请求未测（单实例 FIFO）；单请求超 262144 token 服务端 400 拒绝。
- 未采用：TP6 单组（prefill 差、decode 未占优）、TP3 两组成（262144 下 decode 55.1 vs TP2 58.3 tok/s，prefill 8K 8.11 s、246K 187.3 s=1318 tok/s 约 2× 慢；heads 22/21/21 非 16 倍数→张量核稀疏注意力不可用，3 卡 allreduce 更重，仅 2 流水级）、POWER9 SMT4 CPU lane（`MAYA_DS4_CPU_LANE=smt` 168 线程更慢：44.2 vs 59.3 tok/s）、`DS4_TP_BORROW`、`DS4_FLOW_TP=1`、`DS4_YOCO_KEEP`（有损）、`DS4_FAT_ROWS=32`、`MAYA_DS4_LANE_PARITY`、`MAYA_PF_WMMA`、自写 `DS4_FAT_STREAM`（无益，已撤回）、`DSPARK_CUM=0.35`、`RESERVE=600`、`MOE_LATE_PART/LATE_POST`、把 strata `DS4_PF_CPU` + VSX 多 token 核移植到 Maya GGUF（估算收益 5–10%、工程量大，暂缓）。
- 本仓库只发布补丁、脚本与文档；模型权重与 DeepSeek 官方权重不在仓库中，许可遵循模型上游（`LICENSE` 为 Maya/Strata 的 MIT，模型另有其许可）。
- 文档与代码不包含私有语料、内网地址或凭据；所有基准提示均为合成 token id/固定英文段落。

## 移植的 Strata WebUI 与监控

- **移植**：把 strata-official 的 `terminal/` 树复制为 `maya-webui/`（`serve/` 服务层 + `strata_control`/`strata_cli` + `serve/web/` 页面），以 `python3 -m serve.server --engine strata --config <maya-ds.json> --tokenizer <tokenizer> --port 47832 --host 0.0.0.0` 运行（配置：`exe=maya-ds4`、`arch=deepseek41`、`args`/`env` 见上、`sampling.temperature=0.6`、`reasoning_budget_tokens=1024`、`tokenizer` 指向 pack 的 `tokenizer/`）。WebUI 提供聊天（流式/thinking/工具调用/图片）、上下文进度、模型卡片、Monitor 监控；单序列 FIFO，超 262144 token 直接 400，`/v1/models` 显示 262144。Maya 上游自带的 `serve/`（`--engine maya`）保留未动。
- **监控卡片**（`patches/0003-webui-nvlink-monitor-card.patch`，改 `serve/telemetry.py` + `serve/web/app.js`；完整已打补丁文件在 `webui/`）：AC922 的 PCIe 链路只是控制面（Gen3 x2 of x16，吞吐 ~0 MB/s），权重/激活/prompt 都走 NVLink（每卡 6×25 GB/s）。`serve/telemetry.py` 用 NVML `nvmlDeviceGetFieldValues` 读 `NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX/TX`（字段 138/139，`scopeId=0xFFFFFFFF` 为整卡全部链路合计，累计 KiB），两次差分 → MiB/s；多卡求和，输出 `gpu_nvlink` / `gpu_nvlink_rx_mb` / `gpu_nvlink_tx_mb`，history 加 `gpu_nvlink_rx_mb`。`serve/web/app.js` 有 NVLink 数据时把原 PCIe 卡片标题换成 "NVLink"（主值 = 聚合 Rx，≥1024 MB/s 自动 GB/s；副行 `Tx <rate> · N cards`；sparkline Rx），无 NVLink 计数的机器完全走原 PCIe 逻辑（DOM id 与布局不变）。
