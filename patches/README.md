# 补丁与变更索引

本目录提供三组 unified diff，可配合 `patch -p1`（或 `git apply`）合入。三组补丁的基线不同：

- `0001-ds4-power9-cpu-and-host-ar.patch`：相对于 **Project Maya v1.2.39** 源码根目录（commit `cc01646f2ce1cc27e4587415f3d645723b469714`）。
- `0002-ggml-power9-iq1-vsx.patch`：相对于 Maya 构建时由 CMake FetchContent 拉取的 **vendored llama.cpp/ggml** 源码根目录（即 `build/_deps/strata_llamacpp-src/`，commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`，取自 `ggml-org/llama.cpp`）。
- `0003-webui-nvlink-monitor-card.patch`：相对于 **strata-official 的 `terminal/` 树**（<https://github.com/Niko1221/Strata>，整树复制为 `maya-webui/` 的根目录，即 `serve/telemetry.py`、`serve/web/app.js` 所在处）；只改 WebUI 的 Monitor 监控卡片（PCIe → NVLink），不含 Maya 引擎改动，也不含 `serve.server` 本身的任何改动。上游这两份文件是 CRLF 换行，补丁保留 CRLF（实测 `patch -p1` 可干净应用）。**若上游版本已变、补丁对不上，可改用仓库里 `webui/` 下的完整已打补丁文件**（见下）。

## 快照基线（Snapshot）

| 项 | 值 | 来源 |
|---|---|---|
| Project Maya | **v1.2.39** | tag / `maya-ds4 --version`；commit `cc01646f2ce1cc27e4587415f3d645723b469714`（2026-12-24 `Release v1.2.39`） |
| vendored ggml (`strata_llamacpp`) | commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` | `build/_deps/strata_llamacpp-src`（`ggml-org/llama.cpp`，2026-09-20） |
| 引擎二进制 | `maya-ds4 1.2.39` | `build/maya-ds4` |

### 0001 基线文件与打补丁后的 SHA-256

| 文件 | 基线字节 | 基线 SHA-256 | 打补丁后字节 | 打补丁后 SHA-256 |
|---|---:|---|---:|---|
| `src/ds4/ds4_host_ar.cpp` | 17,938 | `9386cf23bbf364a61d8b67ebd4651e1ed9fbbcac511d5f281de0972e6d305a66` | 24,007 | `1ea2088244c9cadc523bbae7586f32c01d44ef8bec35bf8b187a46588f552a79` |
| `src/ds4/ds4_model.cu` | 2,151,654 | `eab678dc67e599ce3577d769ad249ebdd72a299dc78ddeb989302319e3f40472` | 2,151,735 | `eb76f7dff219063ba1ef710fbd345f144d407330cfcead5a43c02fc45365a9bf` |
| `src/kernels/cpu/portable.cpp` | 7,640 | `9ed3786076acb63239603db88df3e650e5e334e9d9e43a82a39e1674d86e7657` | 8,257 | `53b62a494dd7111de61ab240dde06067cf256b42d2ff51ca7e721ed3765d2312` |

### 0002 基线文件与打补丁后的 SHA-256

| 文件（相对 `strata_llamacpp-src`） | 基线字节 | 基线 SHA-256 | 打补丁后字节 | 打补丁后 SHA-256 |
|---|---:|---|---:|---|
| `ggml/src/ggml-cpu/arch/powerpc/quants.c` | 97,985 | `5a7d65d4cae3cb46adac6cb151349e1a18d571f15306bc46bc9a65eddc8f1c2d` | 101,477 | `831765d87ad5b5963dee058873822a68b87694cf2be5a3ba448e25599141f4c8` |
| `ggml/src/ggml-cpu/arch-fallback.h` | 21,394 | `3cb8b95338a7a059e559389637e11e158ee417895e8c409cab27909863792c9f` | 21,330 | `f6f5b0112e4bbf41d039679dc889ae815f3cb1b34ceea7b47394518c4488958f` |

### 0003 基线文件与打补丁后的 SHA-256

基线为 strata-official `terminal/` 树中的原文件（CRLF）；「打补丁后」保持 CRLF。若复制出的 `maya-webui/` 用 LF 保存，内容等价、仅字节数/哈希不同。

| 文件（相对 `terminal/`） | 基线字节 | 基线 SHA-256 | 打补丁后字节 | 打补丁后 SHA-256 |
|---|---:|---|---:|---|
| `serve/telemetry.py` | 119,635 | `1bc595ae399968b098dc7d7b4ac3ac9508829a52fd10b904e9cd790998431b78` | 123,072 | `454b71ce9e0dab3807a8e9e97b3d0aef8e776daed9dc6b8c65e6002a38f87c32` |
| `serve/web/app.js` | 119,592 | `c56e792875eb3054f776bb81415cf803264177f370645c8afdf98cfd2d427262` | 120,826 | `d2866c7ce76e22282a67d3ec8cab964bcf9b4641f9f6a8cc1de64c85cade6b9c` |

补丁文件自身的 SHA-256：

```text
815f47bfe6dff4815c1ab8112e85608d88ba09f96da8f7134f704900be189719  0001-ds4-power9-cpu-and-host-ar.patch
bb358924994671bad81a5e0546f8e64924de09842954baa06b77b07c6a958527  0002-ggml-power9-iq1-vsx.patch
84aae9961f5ecfcc12f78a1308ee62ef85b767ebf9884eb53cdf003eaa5047cc  0003-webui-nvlink-monitor-card.patch
```

## 补丁文件

| 补丁 | 涉及文件 | 内容 |
|---|---|---|
| `0001-ds4-power9-cpu-and-host-ar.patch`（199 行） | `src/ds4/ds4_host_ar.cpp`、`src/ds4/ds4_model.cu`、`src/kernels/cpu/portable.cpp` | ① `node_threads()` 空 NUMA node 改为 `continue`（AC922 节点 0 和 8），CPU lane 22→44 线程；② `ds4_host_ar.cpp` 新增 POWER9 VSX 位精确版本 `ar_host_sum` / `ar_host_sum_add`（h2f/f2h/clamp 全向量化，逐位一致）；③ `portable.cpp` 补 `exl3_cpu_reduce_sum` / `exl3_cpu_weighted_sum` 标量实现（仅 EXL3 路径链接需要） |
| `0002-ggml-power9-iq1-vsx.patch`（264 行） | `ggml/src/ggml-cpu/arch/powerpc/quants.c`、`ggml/src/ggml-cpu/arch-fallback.h` | ① 修复 `ggml_vec_dot_iq1_s_q8_K` 的 POWER9 VSX 实现算错（原版导致 CPU lane 含 IQ1_S 时输出乱码）；② 新增 `ggml_vec_dot_iq1_m_q8_K` 的 POWER9 VSX 行核（原先回落 generic 标量）；③ 移除 `arch-fallback.h` powerpc 段的 `ggml_vec_dot_iq1_m_q8_K_generic` 别名，避免与 ② 重复定义 |
| `0003-webui-nvlink-monitor-card.patch`（195 行） | `serve/telemetry.py`、`serve/web/app.js`（strata-official `terminal/` 树，即 `maya-webui/`） | WebUI Monitor 的 NVLink 卡片：`_Nvml` 通过 `nvmlDeviceGetFieldValues` 读 `NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX/TX`（字段 138/139，`scopeId=0xFFFFFFFF` 整卡全部链路合计、累计 KiB），两次差分 → MiB/s，多卡求和输出 `gpu_nvlink` / `gpu_nvlink_rx_mb` / `gpu_nvlink_tx_mb` 并记入 history；前端在 `hw.gpu_nvlink` 为真时把原 PCIe 卡片标题与内容换成 NVLink（主值聚合 Rx、副行 `Tx <rate> · N cards`、sparkline Rx），无 NVLink 数据（或查询失败的机器/驱动）自动回落原 PCIe 卡片（DOM id 与布局不变） |

## 应用方法

```bash
# 1) Maya 源码（在 maya-1.2.39 根目录）
git apply /path/to/patches/0001-ds4-power9-cpu-and-host-ar.patch

# 2) 先配置一次，让 CMake 下载 vendored ggml 到 build/_deps/strata_llamacpp-src
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc

# 3) 在 vendored ggml 内应用补丁并重编
git -C build/_deps/strata_llamacpp-src apply /path/to/patches/0002-ggml-power9-iq1-vsx.patch
cmake --build build -j"$(nproc)" --target maya-ds4 ds4_gguf_test

# 4) WebUI Monitor 的 NVLink 卡片（可选）—— 在由 strata-official terminal/ 复制出的 maya-webui/ 根目录
#    上游两个文件为 CRLF 换行，补丁保持 CRLF，用 patch -p1 应用（应用后重起 serve.server 即可，无需重编引擎）
patch -p1 < /path/to/patches/0003-webui-nvlink-monitor-card.patch
```

`0003` 只影响 WebUI 的 Monitor 页（`/metrics` 多出 `gpu_nvlink*` 字段与 history，卡片由 PCIe 换成 NVLink）；不影响引擎二进制、API 语义和其它页面，卸载时还原上面两个文件即可。

注：`scripts/build-ac922.sh` 会幂等地自动应用 0001 与 0002（先校验是否已打过/能否干净应用，否则报错退出），手工按上面 1–4 步做也可以。

### 0003 的完整已打补丁文件（无法套用补丁时直接覆盖）

`webui/` 下附带与生产环境一致的两个完整文件（LF 换行），覆盖到 `maya-webui/` 同名路径即可，效果与打补丁相同：

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `webui/serve/telemetry.py` | 120,737 | `cba3744de4fcff4acbc635ce465ba7326ec2fa87e771155996d74ac44e4897ae` |
| `webui/serve/web/app.js` | 118,840 | `7a868f0ab9f73842813548a3f9f916e41c4eed38a62b4dfa41ca478dfbddabd7` |

