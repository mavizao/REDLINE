#!/usr/bin/env bash
# Download model checkpoints and optional DFlash2 draft checkpoints for REDLINE.
#
# Usage:
#   ./deploy/download_models.sh --model flash|qwen4|mistral5|all --dir /srv/redline/models [--with-dflash2]
#
# Mistral 5 runs only on MI350X (gfx950). `all` downloads the models the installed GPU runs.
#
# Override Hugging Face repository IDs via environment variables if using a custom mirror:
#   HF_REPO_FLASH, HF_REPO_QWEN4, HF_REPO_MISTRAL5, HF_REPO_DFLASH2_FLASH, HF_REPO_DFLASH2_QWEN4
set -euo pipefail

MODEL="flash"
MODELS_DIR="${REDLINE_MODELS_DIR:-/srv/redline/models}"
WITH_DFLASH2=0

HF_REPO_FLASH="${HF_REPO_FLASH:-Qwen/Qwen3.8-Flash-Next-FP8}"
HF_REPO_QWEN4="${HF_REPO_QWEN4:-Qwen/Qwen4-35B-A3B-FP8}"
HF_REPO_MISTRAL5="${HF_REPO_MISTRAL5:-mistralai/NemoChonk-Flash-422B-A24B-Preview}"
HF_REPO_DFLASH2_FLASH="${HF_REPO_DFLASH2_FLASH:-incoai/Qwen3.8-Flash-Next-DFlash2}"
HF_REPO_DFLASH2_QWEN4="${HF_REPO_DFLASH2_QWEN4:-RadixArk/Qwen4-35B-A3B-Dflash2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)        MODEL="$2"; shift 2 ;;
    --dir)          MODELS_DIR="$2"; shift 2 ;;
    --with-dflash2) WITH_DFLASH2=1; shift ;;
    -h|--help)
      sed -n '2,11p' "$0"
      exit 0
      ;;
    *)
      echo "[REDLINE][ERROR] Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${MODEL}" == "mistral5" || "${MODEL}" == "all" ]]; then
  GPU_ARCH="$("${SCRIPT_DIR}/detect_gpu_arch.sh")"
  if [[ "${MODEL}" == "mistral5" && "${GPU_ARCH}" != "gfx950" ]]; then
    echo "[REDLINE][ERROR] Mistral 5 runs only on MI350X (gfx950); this server has ${GPU_ARCH}." >&2
    exit 1
  fi
fi

HF_CLI=""
for cand in \
  "${REDLINE_VENV:+${REDLINE_VENV}/bin/hf}" \
  "${REDLINE_VENV:+${REDLINE_VENV}/bin/huggingface-cli}" \
  "${REPO_ROOT}/.venv/bin/hf" \
  "${REPO_ROOT}/.venv/bin/huggingface-cli" \
  "/opt/redline/.venv/bin/hf" \
  "/opt/redline/.venv/bin/huggingface-cli" \
  "$(command -v hf 2>/dev/null || true)" \
  "$(command -v huggingface-cli 2>/dev/null || true)"
do
  if [[ -n "${cand}" && -x "${cand}" ]]; then
    HF_CLI="${cand}"
    break
  fi
done
if [[ -z "${HF_CLI}" ]]; then
  echo "[REDLINE][ERROR] Neither 'hf' nor 'huggingface-cli' found. Run ./deploy/install.sh or: pip install huggingface_hub" >&2
  exit 1
fi

download_repo() {
  local repo="$1"
  local dest="$2"
  mkdir -p "${dest}"
  echo "[REDLINE] Downloading ${repo} -> ${dest}"
  "${HF_CLI}" download "${repo}" --local-dir "${dest}"
}

case "${MODEL}" in
  flash)
    download_repo "${HF_REPO_FLASH}" "${MODELS_DIR}/qwen3.8-flash-next-fp8"
    if [[ "${WITH_DFLASH2}" -eq 1 ]]; then
      download_repo "${HF_REPO_DFLASH2_FLASH}" "${MODELS_DIR}/dflash2/qwen38-flash-next-incoai"
    fi
    ;;
  qwen4)
    download_repo "${HF_REPO_QWEN4}" "${MODELS_DIR}/qwen4-35b-a3b-fp8"
    if [[ "${WITH_DFLASH2}" -eq 1 ]]; then
      download_repo "${HF_REPO_DFLASH2_QWEN4}" "${MODELS_DIR}/dflash2/qwen4-35b-a3b-radixark"
    fi
    ;;
  mistral5)
    download_repo "${HF_REPO_MISTRAL5}" "${MODELS_DIR}/mistral5-flash-mxfp4"
    ;;
  all)
    download_repo "${HF_REPO_FLASH}" "${MODELS_DIR}/qwen3.8-flash-next-fp8"
    download_repo "${HF_REPO_QWEN4}" "${MODELS_DIR}/qwen4-35b-a3b-fp8"
    if [[ "${GPU_ARCH}" == "gfx950" ]]; then
      download_repo "${HF_REPO_MISTRAL5}" "${MODELS_DIR}/mistral5-flash-mxfp4"
    fi
    if [[ "${WITH_DFLASH2}" -eq 1 ]]; then
      download_repo "${HF_REPO_DFLASH2_FLASH}" "${MODELS_DIR}/dflash2/qwen38-flash-next-incoai"
      download_repo "${HF_REPO_DFLASH2_QWEN4}" "${MODELS_DIR}/dflash2/qwen4-35b-a3b-radixark"
    fi
    ;;
  *)
    echo "[REDLINE][ERROR] Invalid --model '${MODEL}'. Expected: flash, qwen4, mistral5, or all." >&2
    exit 2
    ;;
esac

echo "[REDLINE] Download finished in ${MODELS_DIR}."
