#!/usr/bin/env bash
# Build maya-ds4 for IBM AC922 / POWER9 + Tesla V100 (sm_70), CUDA 12.4.
# Applies patches/0001 (Maya source) and patches/0002 (vendored ggml, after CMake's first configure)
# idempotently, then builds maya-ds4 and ds4_gguf_test.
# Usage: CUDA_HOME=/usr/local/cuda-12.4 scripts/build-ac922.sh /path/to/maya-1.2.39
set -euo pipefail

ROOT="${1:-.}"
ROOT="$(cd "$ROOT" && pwd)"
BUILD="${BUILD_DIR:-$ROOT/build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
JOBS="${JOBS:-$(nproc)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${PATCH_DIR:-$SCRIPT_DIR/../patches}"
GGML_DIR="$BUILD/_deps/strata_llamacpp-src"

export PATH="$CUDA_HOME/bin:$PATH"
if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
  echo "nvcc not found at $CUDA_HOME/bin/nvcc (set CUDA_HOME)" >&2
  exit 1
fi

apply_if_needed() {  # dir patch
  local dir="$1" patch="$2"
  [ -f "$patch" ] || { echo "patch not found: $patch" >&2; exit 1; }
  if (cd "$dir" && git apply --reverse --check "$patch" >/dev/null 2>&1); then
    echo "patch already applied: $(basename "$patch")"
  elif (cd "$dir" && git apply --check "$patch" >/dev/null 2>&1); then
    (cd "$dir" && git apply "$patch")
    echo "applied: $(basename "$patch")"
  else
    echo "ERROR: $(basename "$patch") neither applies cleanly nor is already applied in $dir" >&2
    echo "       (tree modified? see patches/README.md)" >&2
    exit 1
  fi
}

# 1) Maya source patch (POWER9 NUMA fix + VSX host all-reduce + EXL3 ppc stubs)
#    Baseline file hashes: patches/README.md (Project Maya v1.2.39, commit cc01646...)
apply_if_needed "$ROOT" "$PATCH_DIR/0001-ds4-power9-cpu-and-host-ar.patch"

# 2) configure once - CMake FetchContent populates build/_deps/strata_llamacpp-src
#    (ggml-org/llama.cpp @ 3cf03257f219afbe7334045ff7c6a06ac68c627d, pinned by Maya)
cmake -S "$ROOT" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"

# 3) vendored-ggml patch (IQ1_S VSX fix + IQ1_M VSX kernel) and build
[ -d "$GGML_DIR" ] || { echo "vendored ggml not found at $GGML_DIR after configure" >&2; exit 1; }
apply_if_needed "$GGML_DIR" "$PATCH_DIR/0002-ggml-power9-iq1-vsx.patch"

cmake --build "$BUILD" -j "$JOBS" --target maya-ds4 ds4_gguf_test

echo
echo "Built: $BUILD/maya-ds4"
echo "Next: ./build/ds4_gguf_test   (expect ALL OK, 0 failed)"
echo "      pack + run: docs/REPRODUCE.md"
