#!/usr/bin/env bash
# Build all 5 native REDLINE gfx942 (AMD Instinct MI300X) shared libraries and run the ELF/ISA gate.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${REDLINE_BUILD_DIR:-${ROOT_DIR}/build/gfx942}"
if [[ -z "${HIPCC:-}" ]]; then
  if [[ -x "/opt/rocm/bin/hipcc" ]]; then
    HIPCC="/opt/rocm/bin/hipcc"
  elif [[ -x "/opt/rocm/core-10.2/bin/hipcc" ]]; then
    HIPCC="/opt/rocm/core-10.2/bin/hipcc"
  else
    HIPCC="$(command -v hipcc)"
  fi
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${BUILD_DIR}"

FLAGS=(
  -O3 -shared -fPIC
  --offload-arch=gfx942
  -Wall -Wextra -Werror -Wno-unused-parameter
  -std=c++17
  -I"${SCRIPT_DIR}"
)

echo "[REDLINE] Building native gfx942 kernels into ${BUILD_DIR} (0 warnings enforced via -Werror)..."
for pair in \
  "prefill.hip:prefill.so" \
  "flash_decode.hip:flash_decode.so" \
  "qwen4_decode.hip:qwen4_decode.so" \
  "dflash2_draft.hip:dflash2_draft.so" \
  "speculative_tree.hip:speculative_tree.so"
do
  src="${pair%%:*}"
  out="${pair##*:}"
  echo "  -> hipcc ${src} => ${out}"
  "${HIPCC}" "${FLAGS[@]}" "${SCRIPT_DIR}/${src}" -o "${BUILD_DIR}/${out}"
done

echo "[REDLINE] Running ELF/ISA gate (0 spill, 0 private_seg, <=128 VGPR & 0 ds_bpermute in decode)..."
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""   "${PYTHON_BIN}" "${ROOT_DIR}/redline/tools/elf_audit.py" "${BUILD_DIR}"
