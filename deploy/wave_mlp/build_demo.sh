#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TFLM_DIR="${ROOT}/deploy/tflite-micro"
OUT="${ROOT}/deploy/wave_mlp/demo_tflm"

if [[ ! -f "${TFLM_DIR}/gen/linux_x86_64_default_gcc/lib/libtensorflow-microlite.a" ]]; then
  make -j4 -f "${TFLM_DIR}/tensorflow/lite/micro/tools/make/Makefile" \
    -C "${TFLM_DIR}" \
    TARGET=linux \
    TARGET_ARCH=x86_64 \
    microlite
fi

g++ -std=c++17 -O2 \
  -DTF_LITE_STATIC_MEMORY \
  -fno-exceptions -fno-rtti -fno-threadsafe-statics \
  "${ROOT}/deploy/wave_mlp/main_tflm_demo.cc" \
  "${ROOT}/deploy/wave_mlp/wave_mlp_infer_tflm.cc" \
  "${ROOT}/deploy/wave_mlp/model/model_data.cc" \
  -I"${ROOT}/deploy/wave_mlp" \
  -I"${TFLM_DIR}" \
  -I"${TFLM_DIR}/tensorflow/lite/micro/tools/make/downloads" \
  -I"${TFLM_DIR}/tensorflow/lite/micro/tools/make/downloads/gemmlowp" \
  -I"${TFLM_DIR}/tensorflow/lite/micro/tools/make/downloads/flatbuffers/include" \
  -I"${TFLM_DIR}/tensorflow/lite/micro/tools/make/downloads/kissfft" \
  -I"${TFLM_DIR}/tensorflow/lite/micro/tools/make/downloads/ruy" \
  -L"${TFLM_DIR}/gen/linux_x86_64_default_gcc/lib" \
  -ltensorflow-microlite \
  -lm -ldl -lpthread \
  -o "${OUT}"

echo "[ok] ${OUT}"
