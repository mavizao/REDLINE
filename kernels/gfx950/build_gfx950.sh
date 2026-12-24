#!/usr/bin/env bash
# Build all 6 native REDLINE gfx950 (AMD Instinct MI350X / CDNA4) shared libraries and run the ELF/ISA gate.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${REDLINE_BUILD_DIR:-${ROOT_DIR}/build/gfx950}"
if [[ -z "${HIPCC:-}" ]]; then
  if [[ -x "/opt/rocm/bin/hipcc" ]]; then
    HIPCC="/opt/rocm/bin/hipcc"
  elif [[ -x "/opt/rocm/core-10.2/bin/hipcc" ]]; then
    HIPCC="/opt/rocm/core-10.2/bin/hipcc"
  elif HIPCC="$(command -v hipcc 2>/dev/null)"; then
    :
  else
    echo "[REDLINE] ERROR: hipcc not found in /opt/rocm/bin, /opt/rocm/core-10.2/bin, or PATH (set HIPCC=...)." >&2
    exit 1
  fi
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${BUILD_DIR}"

FLAGS=(
  -O3 -shared -fPIC
  --offload-arch=gfx950
  -Wall -Wextra -Werror -Wno-unused-parameter
  -std=c++17
  -mllvm -amdgpu-kernarg-preload-count=16  # first kernel arguments arrive in SGPRs, no load at kernel start
  -I"${SCRIPT_DIR}"
)

echo "[REDLINE] Building native gfx950 (CDNA4) kernels into ${BUILD_DIR} (0 warnings enforced via -Wall -Wextra -Werror -Wno-unused-parameter)..."
for pair in \
  "prefill.hip:prefill.so" \
  "flash_decode.hip:flash_decode.so" \
  "qwen4_decode.hip:qwen4_decode.so" \
  "dflash2_draft.hip:dflash2_draft.so" \
  "speculative_tree.hip:speculative_tree.so" \
  "mistral5_kernels.hip:mistral5.so"
do
  src="${pair%%:*}"
  out="${pair##*:}"
  echo "  -> hipcc ${src} => ${out}"
  "${HIPCC}" "${FLAGS[@]}" "${SCRIPT_DIR}/${src}" -o "${BUILD_DIR}/${out}"
done

echo "[REDLINE] Running ELF/ISA gate gfx950 (0 spill, 0 private_seg, <=128 VGPR & 0 ds_bpermute in decode)..."
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "${PYTHON_BIN}" "${ROOT_DIR}/redline/tools/elf_audit.py" --arch gfx950 "${BUILD_DIR}"
