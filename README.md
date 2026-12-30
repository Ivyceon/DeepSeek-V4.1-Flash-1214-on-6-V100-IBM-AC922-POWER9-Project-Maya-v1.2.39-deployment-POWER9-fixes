# DeepSeek‑V4.1‑Flash‑1214 on 6×V100 (IBM AC922 / POWER9) — Project Maya v1.2.39 deployment & POWER9 fixes

**English** · [简体中文](README.zh-CN.md)

> **Prerequisite — AC922 "all six NVLinks up" kernel/driver patches.** This deployment assumes the companion project **[Ivyceon/AC922-Ubuntu-22.04-5.15-kernel-all-six-NVLinks-up-at-once-host-peer-](https://github.com/Ivyceon/AC922-Ubuntu-22.04-5.15-kernel-all-six-NVLinks-up-at-once-host-peer-)**. A stock Ubuntu 22.04 5.15 kernel has no powernv NPU/NVLink support, so GPU↔host memory falls back to PCIe (1.6 GB/s); and on POWER9 the NVIDIA driver enables only one link group per platform (either the 2 host links or the 4 peer links). That project restores the NPU kernel (`5.15.224-npu-ats32k`), widens the NVLink window to 47 bit, forces NVLink address compression so node8 / cross-NUMA memory is usable, trains **all six links at once** (2 GPU↔host + 4 GPU↔GPU at 25 GB/s each: host **44.3 GB/s**, peer **44.4 GB/s**, `cudaMemcpyPeer` **40.0 GB/s**), and adds a keep-open holder for long-idle stability. **Without it the host-resident expert split this repository relies on does not perform** (CPU-lane experts would stream over PCIe at ~1.6 GB/s instead of ~44 GB/s), and the six-link topology behind every measurement here does not exist.

This repository documents the patches, model-pack notes, configuration, scripts and measurements for running **DeepSeek‑V4.1‑Flash‑1214 IQ1_M** on a **6× Tesla V100‑SXM2‑16GB** node (`sm_70`, `ppc64le`) with **Project Maya v1.2.39** (`maya-ds4`; upstream commit `cc01646f2ce1cc27e4587415f3d645723b469714`).

The node has 96 GiB of VRAM while the routed experts weigh about 112.7 GiB, so part of the experts stay in host RAM and are computed on the POWER9 CPU lane. Everything here targets that split: POWER9 correctness/throughput fixes, a TP2 (three groups of two GPUs) serving layout, and chunked-prefill / decode tuning.

| Workload | First Maya run on this node | Final config |
|---|---:|---:|
| 32K prompt (synthetic ids) | **160.8 tok/s** (199.02 s, windows‑of‑16) | **12.8–15.9 s → 2007–2498 tok/s** (TP2, flow off, chunk 4096/6144; ~12.5–15.5×) |
| 8K prompt (synthetic ids) | — | **4.02–4.09 s → 2000–2037 tok/s** (chunk 1024); 5.97 s at fixed production chunk 4096 |
| 96‑token prompt | — | 1.56 s (61.6 tok/s request-level) |
| 246K prompt (262144 context, service cold run) | — | 89.1 s → **2769 tok/s** |
| Steady decode @262144 (96-token prompt, profile pinned) | — | **86.2 tok/s** (91.3 @40960 with the same profile; 246K cold cache 63.1 → warm 86.7) |
| Long single generation (2048 tokens, temp 0.7, profile pinned) | — | **108.2 tok/s** (no decay with length) |
| Steady decode (DSpark on, 96‑token prompt) | 84.9 tok/s (TP6, 44 threads) | **85–95 tok/s** (TP2, profile pinned); `AR2_DECODE=1` 94.0–96.2 tok/s on the same greedy trajectory |
| POWER9 host all‑reduce VSX | scalar | **2.5×** single-thread (21M elements × 6 rows, 592.9→233.7 ms), bit-exact |
| IQ1_M VSX row kernel | scalar generic | **2.32×** (5.06→2.18 µs/row, n=5120), bit-exact |
| `ds4_gguf_test` | 7 failures (all IQ1_S CPU lane) → gibberish output | **ALL OK (0 failed)** |

> All local numbers are from the same AC922 at the default HBM clock (877.5 MHz, no overclock), synthetic token-id prompts and `temperature=0`; full conditions and tables are in `docs/BENCHMARKS.md`.

---

## Highlights

- **POWER9 IQ1_S VSX correctness fix** (`ggml/src/ggml-cpu/arch/powerpc/quants.c`, patch `0002`): Maya v1.2.39 produced repeated garbage tokens on this model in every layout (TP1/TP3/TP6). Logits were finite; `ds4_gguf_test` isolated 7 failures, all in CPU-lane paths containing IQ1_S. The POWER9 VSX `ggml_vec_dot_iq1_s_q8_K` was rewritten by 32-block math (`vec_mule/vec_mulo` + `vec_msum` + scalar `bsums`) and now matches the generic path.
- **POWER9 IQ1_M VSX row kernel** (same file, patch `0002`): vendored ggml had POWER9 kernels for IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_* but only a scalar fallback for IQ1_M. Added `ggml_vec_dot_iq1_m_q8_K` (bit-exact, 2.32×), and removed the generic alias in `arch-fallback.h` that would otherwise collide. End-to-end effect is small (only ~5/40 matrices are IQ1_M and steady CPU-lane hit rate is ~3.6%) but it removes the scalar path for cold-cache / long-context cases.
- **POWER9 NUMA enumeration fix** (`src/ds4/ds4_model.cu`, patch `0001`): AC922 has Linux NUMA nodes **0 and 8** (no node 1); `node_threads()` stopped at the first empty node, giving only 22 CPU-lane threads. `continue` instead of `break` restores **44 threads / 2 NUMA parts**.
- **POWER9 VSX host all-reduce** (`src/ds4/ds4_host_ar.cpp`, patch `0001`): `ar_host_sum` / `ar_host_sum_add` were scalar on ppc64le. Added a bit-exact VSX implementation (`h2f4`, `f2h4`, `clamp4`, member-order float sums), 2.5× faster on one core; 8K prompt 10.38→8.84 s (+17%) in that configuration, identical output.
- **EXL3 scalar helpers for ppc builds** (`src/kernels/cpu/portable.cpp`, patch `0001`): `exl3_cpu_reduce_sum` / `exl3_cpu_weighted_sum` stubs used by the template code, required to link on non-x86 (unused by this GGUF/IQ1_M path).
- **Vision tower on GPU, resident** (pack change, no code patch): the strata `mmproj-...-Q8_0.gguf` is not accepted by Maya's `--mmproj` (BF16/F32 only), so `vision.bin/vision.json` is built with `tools/ds4/vision_pack.py` from the official DeepSeek‑V4.1‑Flash‑1017 shard 1 + `config.json` and packed via `pack_gguf.py --vision`. With `--vision on` and `MAYA_DS4_VISION_RESIDENT=1`, the tower stays on GPU0 (318 MiB kept, up to 1024 image tokens), same convention as the strata `--vision-mode gpu --vision-resident` setup; CUDA0 loses ~215 expert slots (~260 MB).
- **TP2 = three groups of two GPUs** (runtime configuration): `--tp 2` automatically forms `(0,1) (2,3) (4,5)` with layers `[0,12) [12,25) [26,40+head]` (12/13/15); each layer's FFN 9×256 blocks split **5/4 alternating** between the pair (balanced). With `DS4_TP_UNEVEN_HEADS=1` and `MAYA_DS4_TP_GGUF_UNEVEN=1` this beats TP6 and TP3 on prefill; the pair's all-reduce uses the single-launch AR2 path.
- **Turn prompt flow off on AC922**: `DS4_FLOW_TP=0` switches TP prompt processing from Maya's flow/ring path to the classic chunk path. On this machine it is faster (TP6 8K: 7.79 s flow → 6.24 s off-flow; GPU work 47.4→38.8 GPU·s) and it enables the TP2 gains. `MAYA_DS4_YOCO_TP=1` keeps the exact YOCO layer‑20–39 keep-rows optimisation.
- **Decode**: `MAYA_DS4_AR2_DECODE=1` runs the group's decode all-reduce in the single-launch AR2 kernel (exact, bit-identical; +3–5% on the same greedy trajectory). Combined with `--dspark on` (DSpark-3 drafter) TP2 reaches **85–95 tok/s** steady; decode at 262144 context with a pinned profile is 86.2 tok/s. `expert-profile.bin` is a cumulative heat table written back after every serve request, so a single 246K-token prompt can skew it and drop later short-context decode to ~57 tok/s (CPU lane hit 2%→11%) — pin a representative profile and pass `--profile-readonly`. Even with a pinned profile, cache timing can still leave greedy on one of two trajectories (see `docs/NOTES.md`). The server defaults temperature to 1.0 when a request gives none, which lowers DSpark acceptance; setting `"sampling": {"temperature": 0.6}` in the config lifts agent-style traffic from ~40–60 to 52–63 tok/s.
- **Ported Strata WebUI / service shell**: strata-official's `terminal/` tree (`serve/` OpenAI/Anthropic-compatible HTTP API + `strata_control`/`strata_cli` + browser WebUI with chat/thinking/tool calls/images, context meter, model card, Monitor tab) is copied as `maya-webui/` and runs as `python3 -m serve.server --engine strata --config <maya-ds.json> --tokenizer <dir> --port 47832 --host 0.0.0.0`; the config's `exe` points at `maya-ds4`, `arch` is `deepseek41`, and args/env are as above. Maya upstream also ships its own `serve/server.py --engine maya`; this deployment uses the ported strata WebUI (richer pages and monitoring). Example config and launcher: `scripts/run-ac922-example.sh`.
- **Service config & monitoring**: default sampling `"sampling": {"temperature": 0.6}`; on machines reporting NVLink the WebUI Monitor replaces the PCIe card with an NVLink Rx/Tx card (NVML `NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX/TX`, summed over all links); other machines fall back to the PCIe card.

---

## Repository layout

```
README.md                           this file
README.zh-CN.md                     Chinese version
docs/IMPLEMENTATION.md              file-by-file changes, rationale, switches, rollback
docs/BENCHMARKS.md                  all measurements and definitions (prefill, decode, kernel microbench)
docs/NOTES.md                       deployment notes, caveats, trajectory noise, rejected directions
docs/REPRODUCE.md                   end-to-end reproduction: prerequisites, source/build, model files, pack, WebUI, run, acceptance
patches/README.md                   patch base commits, file SHA-256 table, apply instructions
patches/0001-ds4-power9-cpu-and-host-ar.patch  Maya src: NUMA fix + VSX host AR + EXL3 ppc stubs
patches/0002-ggml-power9-iq1-vsx.patch         vendored ggml: IQ1_S VSX fix + IQ1_M VSX kernel
patches/0003-webui-nvlink-monitor-card.patch   ported Strata WebUI: Monitor PCIe card -> NVLink card
tokenizer/                          tokenizer directory (5 files: vocab/merges/token_type/chat_template/tokenizer.json)
webui/serve/telemetry.py            already-patched file (as deployed, LF): NVLink counters/history
webui/serve/web/app.js              already-patched file (as deployed, LF): Monitor NVLink card
webui/README.md                     drop-in instructions for the two files above
scripts/build-ac922.sh              ppc64le + CUDA 12.4 sm_70 build script (applies 0001/0002 idempotently, builds maya-ds4 + ds4_gguf_test)
scripts/run-ac922-example.sh        OpenAI-compatible server launcher + config JSON template
scripts/download-model-files.sh     fetch the model files from ModelScope (aria2c, 16 connections per file)
LICENSE                             MIT (inherited from Project Maya / Strata)
```

---

## Requirements

| Item | Configuration used |
|---|---|
| Hardware | IBM Power System AC922, POWER9 `ppc64le` (2 sockets / 44 cores / 128 GiB RAM), 6× Tesla V100‑SXM2‑16GB (`sm_70`, 96 GiB VRAM) |
| OS / CUDA | Linux ppc64le, CUDA 12.4, NVIDIA 550-series driver |
| Toolchain | CMake ≥ 3.24, Ninja, GCC 11 (C++17), Python 3.10 (`serve.server`) |
| Engine | Project Maya **v1.2.39** (<https://github.com/mw00/project-maya>, tag `v1.2.39` / commit `cc01646`, `maya-ds4`); vendored ggml fetched by Maya's CMake FetchContent from `ggml-org/llama.cpp` @ `3cf03257f` |
| WebUI | strata-official `terminal/` tree (<https://github.com/Niko1221/Strata>, v1.1.17-era snapshot, copied as `maya-webui/`) + `patches/0003` (complete patched files in `webui/`) |
| Model | DeepSeek‑V4.1‑Flash‑1214 IQ1_M GSQ‑RCO GGUF pack (5 shards), Engram IQ4_NL, DSpark‑3 MXFP4 drafter, vision pack built from official weights |

## Build

```bash
# 1) Maya source and patch 0001
cd /path/to/maya-1.2.39
git apply /path/to/maya-ds-ac922-github/patches/0001-ds4-power9-cpu-and-host-ar.patch

# 2) configure once (populates build/_deps/strata_llamacpp-src)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc

# 3) apply the vendored-ggml patch and build
git -C build/_deps/strata_llamacpp-src apply /path/to/maya-ds-ac922-github/patches/0002-ggml-power9-iq1-vsx.patch
cmake --build build -j"$(nproc)" --target maya-ds4 ds4_gguf_test
./build/ds4_gguf_test          # expect ALL OK (0 failed)

# 4) optional: WebUI Monitor NVLink card - in the root of your copy of strata-official terminal/ (maya-webui/)
patch -p1 < /path/to/maya-ds-ac922-github/patches/0003-webui-nvlink-monitor-card.patch
```

Or just run `CUDA_HOME=/usr/local/cuda-12.4 scripts/build-ac922.sh /path/to/maya-1.2.39`: the script idempotently `git apply`s 0001 (Maya root) and 0002 (inside `build/_deps/strata_llamacpp-src` after configure), then builds `maya-ds4` and `ds4_gguf_test` (0003 is the optional WebUI patch, not part of the build).

## Pack & run

> Full end-to-end reproduction (source repo, model file list, pack commands, WebUI port, launch, acceptance) is in **[`docs/REPRODUCE.md`](docs/REPRODUCE.md)**.

- Build the Maya pack with `tools/ds4/pack_gguf.py --model <model_dir> --out <pack_dir> --shards ... --engram ... --drafter dspark/dspark.json --vision vision`; build `vision.bin/vision.json` with `tools/ds4/vision_pack.py` from official shard 1 + `config.json`.
- Launcher / config template: `scripts/run-ac922-example.sh` (sets `MAYA_DIR`, `PACK_DIR`, `TOKENIZER_DIR`, `CONFIG`, `PORT`).
- Final args: `--pack <pack> --gpus 0,1,2,3,4,5 --tp 2 --max-context 262144 --prefill-chunk 4096 --reserve-mib 700 --cpu-threads 44 --dspark on --vision on`.
- Final env: `DS4_TP_UNEVEN_HEADS=1 MAYA_DS4_TP_GGUF_UNEVEN=1 DS4_FLOW_TP=0 MAYA_DS4_YOCO_TP=1 MAYA_DS4_FLOW_AR_DMA=1 DS4_AR_HOST_THREADS=44 MAYA_DS4_VISION_RESIDENT=1 MAYA_DS4_AR2_DECODE=1`.

Startup takes ~2–2.5 min; the server may log `this start came out short of the VRAM reserve ... starts once more` and automatically retry with +128 MiB reserve — this is expected. `/v1/models` then reports `deepseek-v4.1-flash-1214` with `n_ctx: 262144`.

---

## Strata WebUI (ported)

- **Source & layout**: strata-official's `terminal/` tree (<https://github.com/Niko1221/Strata>; ≈41 MB, 350+ files, not vendored in this repo) is copied as `maya-webui/` (`serve/` service layer + `strata_control`/`strata_cli` + `serve/web/` pages); no Maya engine source is changed. Maya's own `serve/` (`--engine maya`) stays untouched upstream; this deployment uses the ported one. **Reproducing the one WebUI change made here (the Monitor NVLink card) takes either**: (a) get `terminal/`, check the baseline SHA-256 of `serve/telemetry.py` and `serve/web/app.js` against `patches/README.md`, then `patch -p1 < patches/0003-webui-nvlink-monitor-card.patch`; or (b) if upstream has moved and the patch no longer applies, overwrite those two paths in `maya-webui/` with the already-patched complete files shipped here — `webui/serve/telemetry.py` and `webui/serve/web/app.js` (the versions running in production).
- **Run**: `python3 -m serve.server --engine strata --config <maya-ds.json> --tokenizer <dir> --port 47832 --host 0.0.0.0` (`--engine strata` is the shell's generic engine driver; the actual engine comes from the config's `exe`/`args`/`env`). Config fields: `exe` → `maya-ds4`; `args` → `--pack ... --tp 2 --max-context 262144 --prefill-chunk 4096 --reserve-mib 700 --cpu-threads 44 --dspark on --vision on`; `env` → the variables above; `arch` → `deepseek41`; `model_name` → `deepseek-v4.1-flash-1214`; `sampling` → `{"temperature": 0.6}`; `reasoning_budget_tokens` → 1024; `tokenizer` → the pack's `tokenizer/`.
- **Capabilities**: OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/tokenize`, `/v1/detokenize`) and Anthropic-compatible (`/v1/messages`) APIs; WebUI pages (streaming chat, thinking, tool calls, images, context meter, model card); Monitor tab hardware cards from `/metrics` (GPU/VRAM/temp/power/CPU/disk + the NVLink card from this repo), with sampling defaults injected from config (`sampling defaults from the config: temperature=0.6`).
- **Behaviour**: single-sequence FIFO (one request at a time); context limit 262144 with HTTP 400 (no truncation) when exceeded; `/v1/models` reports `deepseek-v4.1-flash-1214`, `n_ctx: 262144`; vision requests use the in-engine vision tower (`--vision on`).
- **Monitor change**: `serve/telemetry.py` + `serve/web/app.js`, shipped as `patches/0003-webui-nvlink-monitor-card.patch` and as complete patched copies under `webui/` (details in `docs/IMPLEMENTATION.md` §7 and `docs/NOTES.md`).

---

## Validation & caveats

- Kernel parity: IQ1_S fix → `ds4_gguf_test` ALL OK; IQ1_M VSX → 0 diff vs generic (64 rows × n=5120, plus engine-level bit-identical greedy hash); host AR VSX → 0 diff over all 65,536 half patterns, 100k random/boundary floats, multi-row sums with/without `extra`, segment offsets.
- Prefill depends on chunk size and `--window`: 8K best at chunk **1024** (4.02–4.09 s); 32K best at **4096–6144** (12.8–15.9 s, ±10–15% run-to-run), and the CLI needs `--window 32768` (8192 splits 32K into four windows and falls to ~22 s / 1443 tok/s; the default is worse still). The service fixes chunk 4096 → 8K ≈ 5.97 s, 32K in the best range. At `--max-context 262144`: a 246K prompt takes 89.1 s = **2769 tok/s** (cold cache; re-running the same prompt reuses 246,836 tokens in 34 ms); ctx 262144 vs 40960 with the same profile costs only ~5% decode (86.2 vs 91.3 tok/s, ~30–40 fewer expert slots per GPU ≈ 0.12–0.17 GB, the ckv itself).
- Decode requires care: (1) `expert-profile.bin` is cumulative and written after every serve request; one 246K prompt rewrites it toward long-context traffic and later short-context decode drops from 86–91 to ~57 tok/s (CPU lane hit 2%→11%). Pin a representative profile and pass `--profile-readonly`. (2) Even then, cache-replacement timing can leave greedy on one of two trajectories (~95 tok/s / 29 rounds / 6.62 tok per round vs ~80–85 tok/s / 35 rounds / 5.49 tok per round). `MAYA_DS4_AR2_DECODE=1` is exact and +3–5% on the same trajectory; `AR2_DECODE=2` is FP16 and changes bits (not used). Use n≥128 and repeats; don't compare single runs.
- DSpark acceptance also depends on sampling temperature: the server defaults to temperature 1.0 when a request omits it; agent-style traffic advances only ~3.5–3.7 tokens per round (52–63 tok/s, first-position acceptance ~70–80%). Setting `"sampling": {"temperature": 0.6}` in the service config raises acceptance. Greedy (temperature 0) tops out at 85–95 tok/s; a long single generation (2048 tokens, temp 0.7, pinned profile) measured **108.2 tok/s** with no decay with length (the first 512-token segment was 91.9 tok/s from a cold cache). A request over 262144 tokens is rejected with HTTP 400 (no truncation).
- Rejected / non-default: TP6 single group (prefill worse, 6-way host all-reduce, uneven 512/512/512/256/256/256 FFN), TP3 two groups (at 262144: decode 55.1 vs TP2 58.3 tok/s; prefill 8K 8.11 s and 246K 187.3 s=1318 tok/s, ~2× slower: heads 22/21/21 are not a multiple of 16 so the tensor-core sparse-attention path is unavailable, 3-member all-reduce is heavier, only two pipeline stages), POWER9 SMT4 CPU lane (`MAYA_DS4_CPU_LANE=smt`, 168 threads, slower: 44.2 vs 59.3 tok/s), `DS4_TP_BORROW`, `DS4_FLOW_TP=1` on this node, `DS4_YOCO_KEEP` (lossy), `DS4_FAT_ROWS=32`, `MAYA_DS4_LANE_PARITY`, `MAYA_PF_WMMA`, experimental `DS4_FAT_STREAM` (no gain, reverted), `DSPARK_CUM=0.35`, reserve 600, `MOE_LATE_PART/LATE_POST`, and porting strata's `DS4_PF_CPU` CPU offload (estimated 5–10% gain for a large change; deferred). `MAYA_DS4_PROMPT_SKIP=2` is a lossy optional (+18% on 8K), never default.
- Not benchmarked / limitations: concurrent requests (single instance FIFO, one request at a time); vision-image requests were verified (~10.4 s to describe one image at TP2, 262144).
- Known intermittent issue (may recur; watch for it): with the TP2×PP3 service and `temperature > 0` requests, decode occasionally stalled mid-request — no further tokens at a random position, a subset of GPUs spinning at 100% while the rest sat idle; not seen with greedy. It depended on the expert placement/slots of that start and could not be reproduced deterministically; restarting the service recovers (only the in-flight request is lost). It has not been observed recently (long requests and tests from 12-28 afternoon through 12-31).

---

## Contributor

- **DeepSeek‑V4.1‑Flash‑1214** — all work in this repository: AC922 deployment, POWER9 fixes, Maya v1.2.39 tuning, the ported Strata WebUI and NVLink monitor card, all benchmarks and documentation.

## Acknowledgements & license

- **Project Maya** © 2026 Peasant Smith and contributors; includes parts from **Strata** © 2026 Niko1221 and contributors — MIT (`LICENSE`).
- Vendored ggml from **ggml-org/llama.cpp** at commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` (patched by `0002`).
- Model: **DeepSeek‑V4.1‑Flash‑1214** (`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`); weights and model licenses are not included here and remain subject to their own terms.
- Patches and documentation are provided as-is under MIT, without warranty.
