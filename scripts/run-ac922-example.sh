#!/usr/bin/env bash
# Example launcher for Maya-Ds on AC922 (6x V100-16GB) behind the ported Strata WebUI:
#   the strata-official terminal/ tree copied as maya-webui/ (serve/ + strata_control/ + web pages),
#   started with `--engine strata` (generic engine driver) and a config whose exe is maya-ds4.
# Edit MAYA_DIR / WEBUI_DIR / PACK_DIR / TOKENIZER_DIR / CONFIG, then run or adapt into a systemd unit.
set -euo pipefail

MAYA_DIR="${MAYA_DIR:-/path/to/maya-1.2.39}"
WEBUI_DIR="${WEBUI_DIR:-/path/to/maya-webui}"
PACK_DIR="${PACK_DIR:-/path/to/models/dsv41-1214/maya-ds4}"
TOKENIZER_DIR="${TOKENIZER_DIR:-/path/to/tokenizer}"
CONFIG="${CONFIG:-/path/to/maya-ds.json}"
PORT="${PORT:-47832}"
MAX_CONTEXT="${MAX_CONTEXT:-262144}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"

if [ ! -f "$CONFIG" ]; then
  cat > "$CONFIG" <<EOF
{
  "exe": "$MAYA_DIR/build/maya-ds4",
  "args": [
    "--pack", "$PACK_DIR",
    "--gpus", "0,1,2,3,4,5",
    "--tp", "2",
    "--max-context", "$MAX_CONTEXT",
    "--prefill-chunk", "$PREFILL_CHUNK",
    "--reserve-mib", "700",
    "--cpu-threads", "44",
    "--dspark", "on",
    "--vision", "on"
  ],
  "model_name": "deepseek-v4.1-flash-1214",
  "arch": "deepseek41",
  "sampling": {"temperature": 0.6},
  "reasoning_budget_tokens": 1024,
  "tokenizer": "$TOKENIZER_DIR",
  "host": "0.0.0.0",
  "env": {
    "DS4_TP_UNEVEN_HEADS": "1",
    "MAYA_DS4_TP_GGUF_UNEVEN": "1",
    "DS4_FLOW_TP": "0",
    "MAYA_DS4_YOCO_TP": "1",
    "MAYA_DS4_FLOW_AR_DMA": "1",
    "DS4_AR_HOST_THREADS": "44",
    "MAYA_DS4_VISION_RESIDENT": "1",
    "MAYA_DS4_AR2_DECODE": "1"
  }
}
EOF
fi

cd "$WEBUI_DIR"
exec /usr/bin/python3 -m serve.server --engine strata \
  --config "$CONFIG" --tokenizer "$TOKENIZER_DIR" \
  --port "$PORT" --host 0.0.0.0
