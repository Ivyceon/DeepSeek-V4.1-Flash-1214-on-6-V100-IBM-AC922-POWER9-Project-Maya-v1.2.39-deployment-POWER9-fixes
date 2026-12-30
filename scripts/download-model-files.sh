#!/usr/bin/env bash
# Fetch the model files that Maya-Ds (DeepSeek-V4.1-Flash-1214 IQ1_M, this repo's GitHub edition)
# needs from ModelScope: the 5 main shards, the Engram table, the DSpark drafter GGUF, the
# tokenizer chat template / configuration, and the two vision-tower files (shard 1 + config.json
# from DeepSeek's own checkpoint).  One file at a time, 16 connections each, resumable.
#
# Usage: scripts/download-model-files.sh /path/to/models/dsv41-1214
# Needs: aria2c, curl.  Disk: ~231 GB for the files fetched here.
# Afterwards run tools/ds4/drafter_from_gguf.py, vision_pack.py and pack_gguf.py (docs/REPRODUCE.md).
set -euo pipefail

OUT="${1:?usage: download-model-files.sh <model_dir>}"
mkdir -p "$OUT/dspark" "$OUT/vision"

GGUF_BASE='https://modelscope.cn/api/v1/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/repo?Revision=master&FilePath='
VISION_BASE='https://modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/repo?Revision=master&FilePath='

fetch() {  # url out_path
  local url="$1" out="$2"
  if [ -s "$out" ]; then echo "skip (exists): $out"; return; fi
  aria2c -x16 -s16 -k1M --file-allocation=none -c --auto-file-renaming=false --allow-overwrite=true \
    --max-tries=8 --retry-wait=5 --console-log-level=warn --summary-interval=0 \
    -d "$(dirname "$out")" -o "$(basename "$out")" "$url"
}

for f in \
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf \
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.gguf \
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf \
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf \
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00005.gguf \
  DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf \
  chat_template.jinja \
  configuration.json ; do
  fetch "${GGUF_BASE}${f}" "$OUT/$f"
done

# mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf also sits in that repository; Maya does not use it
# (Maya's --mmproj takes BF16/F32 only; the vision tower is rebuilt from DeepSeek's checkpoint below).

fetch "${VISION_BASE}model-00001-of-00048.safetensors" "$OUT/vision/model-00001-of-00048.safetensors"
fetch "${VISION_BASE}config.json" "$OUT/vision/config.json"

echo "done. Verify vision shard 1 SHA-256: 13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec"
echo "Next: drafter_from_gguf.py, vision_pack.py, pack_gguf.py - see docs/REPRODUCE.md"
