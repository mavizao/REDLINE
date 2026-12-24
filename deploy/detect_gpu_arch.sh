#!/usr/bin/env bash
# Print the architecture of the installed AMD Instinct GPU: gfx942 (MI300X) or gfx950 (MI350X).
#
# Each card runs only the kernels of its own folder, so no GPU, any other GPU, or a mix of both is an error.
set -euo pipefail

PATH="${PATH}:/opt/rocm/bin:/opt/rocm/core-10.2/bin"
if ! command -v rocm_agent_enumerator >/dev/null; then
  echo "[REDLINE][ERROR] rocm_agent_enumerator not found. Install ROCm 10.2 first." >&2
  exit 1
fi

# gfx000 is how older ROCm versions list the CPU.
FOUND="$(rocm_agent_enumerator | sort -u | { grep -v '^gfx000$' || true; } | paste -sd ' ')"
case "${FOUND}" in
  gfx942|gfx950)
    echo "${FOUND}"
    ;;
  *)
    echo "[REDLINE][ERROR] Unsupported GPU: ${FOUND:-none found}. REDLINE runs on AMD Instinct MI300X (gfx942) or MI350X (gfx950)." >&2
    exit 1
    ;;
esac
