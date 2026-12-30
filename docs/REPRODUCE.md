# 复现 Maya-Ds（从零到可服务）

目标：在一台 **IBM AC922（2× POWER9，128 GiB RAM，6× Tesla V100‑SXM2‑16GB）** 上，按本仓库复现出 `maya-ds` 服务：Project Maya v1.2.39 + 本仓库 `0001/0002` 补丁，`--tp 2`（三组双卡 PP）、`--max-context 262144`、`--dspark on`、`--vision on`，由移植的 Strata WebUI 壳（`serve.server --engine strata`）提供 OpenAI/Anthropic 兼容接口与 Monitor 页。

> 本仓库**包含**：引擎补丁（`patches/0001`、`0002`）、WebUI 补丁与两个完整文件（`patches/0003`、`webui/`）、tokenizer 目录（`tokenizer/`）、构建/下载/启动脚本、全部文档与实测。
> 本仓库**不包含**（需从上游取）：AC922 六 NVLink 内核/驱动（见 §1 的先决条件仓库）、Project Maya 源码、模型权重（约 241 GB）、strata-official 的 `terminal/` 整树（约 41 MB）。

---

## 1. 先决条件：AC922 六条 NVLink 全开 + 驱动/内核

按 **<https://github.com/Ivyceon/AC922-Ubuntu-22.04-5.15-kernel-all-six-NVLinks-up-at-once-host-peer->** 完成：

- 内核 `5.15.224-npu-ats32k`（NPU/NVLink 支持 + 32 KB 栈）；NVIDIA 驱动 550.54.14 + 该仓库的 0003–0006 补丁；
- 六条 NVLink 训练脚本（`ac922-nvlink-all`）与 keep-open 保持进程（`ac922-gpu-keepopen`）常驻；**不要** 用 `nvidia-smi -pm 1`。

验收：

```bash
nvidia-smi nvlink -s -i 0            # Link 0–5 全部 25 GB/s（2 条 host + 4 条 peer）
# h2d_bench4（该仓库自带）：kernel read of host ≈ 44 GB/s，kernel read of peer ≈ 44 GB/s，cudaMemcpyPeer ≈ 40 GB/s
```

软件：Ubuntu 22.04 ppc64le、CUDA 12.4（`/usr/local/cuda-12.4`）、GCC 11、CMake ≥ 3.24、Ninja、Python 3.10。
磁盘：模型文件约 **241 GB**（见 §3）+ 引擎构建；内存 128 GiB（CPU lane 专家约 50 GB 常驻主机内存）。

没有 §1 的话，模型仍可能加载，但主机侧专家与 GPU 间吞吐只有 PCIe 1.6 GB/s，本文所有速度均无法复现。

---

## 2. 引擎源码、补丁与构建

```bash
git clone https://github.com/mw00/project-maya maya-1.2.39
cd maya-1.2.39
git checkout cc01646f2ce1cc27e4587415f3d645723b469714     # tag v1.2.39

CUDA_HOME=/usr/local/cuda-12.4 /path/to/maya-ds-ac922-github/scripts/build-ac922.sh "$PWD"
./build/ds4_gguf_test        # 期望 ALL OK (0 failed)
```

`build-ac922.sh` 做的事（幂等，可重复运行；也可以按 `patches/README.md` 手工执行）：

1. 在 Maya 根目录 `git apply` `patches/0001-ds4-power9-cpu-and-host-ar.patch`（若未打过）；
2. `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc`——首次 configure 时 Maya 的 `FetchContent` 自动拉取 vendored ggml（`ggml-org/llama.cpp` @ `3cf03257f219afbe7334045ff7c6a06ac68c627d`，即 `build/_deps/strata_llamacpp-src`，无需手动指定）；
3. 在该 vendored ggml 目录 `git apply` `patches/0002-ggml-power9-iq1-vsx.patch`（若未打过）；
4. 构建 `maya-ds4` 与 `ds4_gguf_test`。

构建完成后得到 `maya-1.2.39/build/maya-ds4`（`maya-ds4 --version` 应为 1.2.39）。

---

## 3. 模型文件（ModelScope，约 241 GB）

主模型 **`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`**（ModelScope）：

| 文件 | 字节 |
|---|---:|
| `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf` | 5,779,749 |
| `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.gguf` | 39,906,244,064 |
| `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf` | 39,052,700,384 |
| `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf` | 39,715,165,312 |
| `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00005.gguf` | 2,359,809,152 |
| `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` | 110,595,290,720 |
| `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` | 8,506,280,032 |
| `chat_template.jinja` / `configuration.json` | 17,392 / 76 |

（同仓库的 `mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` 是 strata 用的，Maya 的 `--mmproj` 只收 BF16/F32，本流程不用它，可选下载。）

视觉塔 **`deepseek-ai/DeepSeek-V4.1-Flash-1017`**（ModelScope；官方 checkpoint）：

| 文件 → 放到 | 字节 | SHA-256 |
|---|---:|---|
| `model-00001-of-00048.safetensors` → `vision/` | 970,533,624 | `13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec` |
| `config.json` → `vision/` | 3,311 | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` |

（`vision_pack.py` 还会从该 checkpoint 的 `model-00002-of-00048.safetensors` 里读 3 行共 30 KB 的图片标记行：默认从 HuggingFace 按 pinned 版本做 HTTP range 请求，可加 `--marks-url <URL 或本地文件>` 指定镜像/本地文件。）

一键下载（逐文件 16 连接、可续传、已存在跳过）：

```bash
scripts/download-model-files.sh /path/to/models/dsv41-1214
```

Tokenizer：直接用本仓库的 `tokenizer/`（5 个文件，见 `tokenizer/README.md` 里的 SHA-256 表）作为 `--tokenizer` 与配置里的 `tokenizer` 路径；`chat_template.jinja` 也可用上面 1214 仓库里的同名文件替换后核对哈希。

---

## 4. 打包（drafter / vision / pack）

Maya 的打包工具在 `maya-1.2.39/tools/ds4/`，只写元数据/引用原文件，不复制权重。在模型目录下执行（`<maya>` 为 Maya 源码目录，`<model>` 为模型目录）：

```bash
cd /path/to/models/dsv41-1214

# 4.1 DSpark drafter：由 GGUF 生成 drafter 描述，并在同目录生成 dspark/dspark.bin 软链
python3 <maya>/tools/ds4/drafter_from_gguf.py \
  --gguf dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf --out dspark/dspark.json

# 4.2 视觉塔：由 shard 1 + config.json 生成 vision/vision.bin + vision.json（约 0.97 GB，266 tensors，32 blocks）
python3 <maya>/tools/ds4/vision_pack.py --dir vision

# 4.3 打 Maya pack（输出 maya-ds4/：ds4.txt、tensors.txt 等）
python3 <maya>/tools/ds4/pack_gguf.py \
  --model "$PWD" --out "$PWD/maya-ds4" \
  --shards DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf \
           DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.gguf \
           DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf \
           DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf \
           DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00005.gguf \
  --engram DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --drafter dspark/dspark.json --vision vision
```

模型几何（可用来核对 pack）：40 层 × 384 专家 / top‑6 / dim 5120 / ff 2304 / vocab 129280；DSpark block 5、noise token 128799、markov 256、experts 128×3、层 37/38/39。

---

## 5. WebUI 服务壳（移植的 Strata WebUI）

```bash
# 取 strata-official 的 terminal/ 树（<https://github.com/Niko1221/Strata>，本仓库基于 v1.1.17 期快照）
git clone https://github.com/Niko1221/Strata strata
cp -a strata/terminal maya-webui          # 整树复制，Maya 引擎源码不受影响

# 加上本仓库唯一的 WebUI 改动（Monitor: PCIe 卡片 → NVLink 卡片）
cd maya-webui && patch -p1 < /path/to/maya-ds-ac922-github/patches/0003-webui-nvlink-monitor-card.patch
# 若上游已改版、补丁对不上：直接把 maya-ds-ac922-github/webui/serve/telemetry.py 与
# maya-ds-ac922-github/webui/serve/web/app.js 覆盖到 maya-webui/ 的同名路径即可
```

---

## 6. 启动

```bash
export MAYA_DIR=/path/to/maya-1.2.39
export WEBUI_DIR=/path/to/maya-webui
export PACK_DIR=/path/to/models/dsv41-1214/maya-ds4
export TOKENIZER_DIR=/path/to/maya-ds-ac922-github/tokenizer
export CONFIG=/path/to/maya-ds.json          # 不存在时脚本会按模板生成
export PORT=47832
/path/to/maya-ds-ac922-github/scripts/run-ac922-example.sh
```

生成的 `maya-ds.json` 即生产配置：`--tp 2 --max-context 262144 --prefill-chunk 4096 --reserve-mib 700 --cpu-threads 44 --dspark on --vision on`，`"sampling": {"temperature": 0.6}`，env `DS4_TP_UNEVEN_HEADS=1 MAYA_DS4_TP_GGUF_UNEVEN=1 DS4_FLOW_TP=0 MAYA_DS4_YOCO_TP=1 MAYA_DS4_FLOW_AR_DMA=1 DS4_AR_HOST_THREADS=44 MAYA_DS4_VISION_RESIDENT=1 MAYA_DS4_AR2_DECODE=1`。

- 首次加载约 2–2.5 分钟；日志出现 `this start came out short of the VRAM reserve ... starts once more`（自动 +128 MiB 重试一次）属正常。
- 就绪：`curl http://127.0.0.1:47832/v1/models` 返回 `deepseek-v4.1-flash-1214`、`n_ctx: 262144`。
- 不想走 WebUI 时也可直接跑 CLI：`maya-ds4 --pack <pack> --gpus 0,1,2,3,4,5 --tp 2 --max-context 262144 --prefill-chunk 4096 --reserve-mib 700 --cpu-threads 44 --dspark on --vision on --prompt ... --n 192 --temperature 0`（CLI 测 prefill 时显式加 `--window 32768`，理由见 README 的验证段）。
- 本仓库**不含** systemd unit、8090 控制面板与任何卡死看门狗/自旋超时改动；如要常驻自行写 unit 或进程管理器。

---

## 7. 验收标准（复现是否成功）

| 检查 | 期望 |
|---|---|
| `ds4_gguf_test` | `ALL OK (0 failed)` |
| 启动日志 | `44 threads`、2 个 NUMA part（不是 22）；`tensor parallel 2`；`caches 0.10–0.18 GB`/卡；`images: ... GPU 0: 318 MiB kept` |
| `/v1/models` | `deepseek-v4.1-flash-1214`，`n_ctx: 262144` |
| 32K prompt（CLI `--window 32768 --prefill-chunk 4096` 或服务固定 chunk 4096） | 12.8–15.9 s（2007–2498 tok/s）；只给 8192 窗口会掉到 ~22 s（1443 tok/s） |
| 246K prompt（服务冷跑） | ~89 s（2769 tok/s）；同 prompt 重发命中复用（~34 ms 后 decode） |
| 稳态 decode（96-token prompt，DSpark on，固定一份 profile + `--profile-readonly`） | 85–95 tok/s（@262144 86.2，@40960 91.3；`MAYA_DS4_AR2_DECODE=1` 同轨迹 +3–5%） |
| 单次长生成（2048 token，temp 0.7） | ~108 tok/s，无随长度衰减 |
| WebUI Monitor | 有 NVLink 数据的机器显示 NVLink 卡片（Rx/Tx），否则回落 PCIe |

**状态因素**（测速前必读，详见 `docs/NOTES.md`）：

- `expert-profile.bin` 是累计专家热度表，serve 每个请求结束都会写回；一次 246K 长 prompt 会把它带偏，之后短上下文 decode 从 86–91 掉到 ~57 tok/s（CPU lane 命中 2%→11%）。要稳定复现数字：跑出自己的代表 profile 后固定它并加 `--profile-readonly`（或临时用 `--profile-readonly` 固定已有 profile）。
- 即使固定 profile，expert-cache 换页时序也可能让 greedy 落到两条轨迹之一（~95 vs ~80–85 tok/s）；比较时用 n≥128 多次取中位数。
- 服务默认采样温度 1.0（不设 `sampling` 时）会明显压低 DSpark 草稿接受率；本配置用 0.6。

---

## 8. 本仓库 vs 外部依赖速查

| 需要的东西 | 在哪 |
|---|---|
| 引擎补丁 0001 / 0002 | `patches/`（本仓库） |
| WebUI 补丁 0003 + 两个完整文件 | `patches/`、`webui/`（本仓库） |
| tokenizer（5 文件） | `tokenizer/`（本仓库） |
| 构建 / 下载 / 启动脚本 | `scripts/`（本仓库） |
| Project Maya v1.2.39 | <https://github.com/mw00/project-maya> tag `v1.2.39`（commit `cc01646…`） |
| vendored ggml | Maya CMake FetchContent 自动拉取（`ggml-org/llama.cpp` @ `3cf03257…`） |
| 模型 5 分片 / Engram / DSpark / chat_template / configuration | ModelScope `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` |
| 视觉塔 shard 1 + config.json | ModelScope `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| 打包工具（pack_gguf / vision_pack / drafter_from_gguf） | Maya 源码 `tools/ds4/` |
| strata-official `terminal/` 树 | <https://github.com/Niko1221/Strata> |
| AC922 六 NVLink 内核/驱动 | <https://github.com/Ivyceon/AC922-Ubuntu-22.04-5.15-kernel-all-six-NVLinks-up-at-once-host-peer-> |
| 模型权重本身、systemd/ctl/看门狗 | 不在本仓库 |
