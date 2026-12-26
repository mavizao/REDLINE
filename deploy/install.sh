#!/usr/bin/env bash
# REDLINE zero-to-serving installer for bare Linux servers with an AMD Instinct MI300X (gfx942) or MI350X (gfx950).
#
# Usage:
#   ./deploy/install.sh [--venv /opt/redline/.venv] [--models-dir /srv/redline/models]
#                       [--build-dir /opt/redline/build/<arch>] [--skip-pip] [--install-systemd]
#
# Idempotent: safe to re-run, and needed after a git pull, with REDLINE stopped: a new version may need new Python
# packages. The HTTP server, llm-http-server, comes from PyPI.
# Detects the GPU, compiles only the kernels of that card and enforces the strict ELF/ISA gate on them.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GPU_ARCH="$("${SCRIPT_DIR}/detect_gpu_arch.sh")"
VENV_EXPLICIT=0
VENV_DIR="${REDLINE_VENV:-${REPO_ROOT}/.venv}"
MODELS_DIR="${REDLINE_MODELS_DIR:-/srv/redline/models}"
BUILD_DIR="${REDLINE_BUILD_DIR:-${REPO_ROOT}/build/${GPU_ARCH}}"
PYTORCH_ROCM_INDEX="${PYTORCH_ROCM_INDEX:-https://download.pytorch.org/whl/nightly/rocm10.2}"
SKIP_PIP=0
INSTALL_SYSTEMD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)            VENV_DIR="$2"; VENV_EXPLICIT=1; shift 2 ;;
    --models-dir)      MODELS_DIR="$2"; shift 2 ;;
    --build-dir)       BUILD_DIR="$2"; shift 2 ;;
    --pytorch-index)   PYTORCH_ROCM_INDEX="$2"; shift 2 ;;
    --skip-pip)        SKIP_PIP=1; shift ;;
    --install-systemd) INSTALL_SYSTEMD=1; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "[REDLINE][ERROR] Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Helper: detect an existing ROCm PyTorch site-packages (e.g. /opt/venv on AMD DevCloud images)
HOST_ROCM_VENV=""
HOST_ROCM_SITE=""
if [[ "${VENV_EXPLICIT}" -eq 0 && -z "${REDLINE_VENV:-}" ]]; then
  for cand_venv in "${VIRTUAL_ENV:-}" "/opt/venv"; do
    if [[ -n "${cand_venv}" && -x "${cand_venv}/bin/python" ]]; then
      if "${cand_venv}/bin/python" -c "import torch; assert getattr(torch.version, 'hip', None)" >/dev/null 2>&1; then
        HOST_ROCM_VENV="${cand_venv}"
        HOST_ROCM_SITE="$("${cand_venv}/bin/python" -c "import sysconfig; print(sysconfig.get_path('purelib'))")"
        break
      fi
    fi
  done
fi

echo "[REDLINE] Root:       ${REPO_ROOT}"
echo "[REDLINE] GPU:        ${GPU_ARCH}"
echo "[REDLINE] Venv:       ${VENV_DIR}"
echo "[REDLINE] Build dir:  ${BUILD_DIR}"
echo "[REDLINE] Models dir: ${MODELS_DIR}"

# 1. Verify ROCm toolchain
HIPCC_BIN="${HIPCC:-}"
if [[ -z "${HIPCC_BIN}" ]]; then
  for cand in /opt/rocm/bin/hipcc /opt/rocm/core-10.2/bin/hipcc "$(command -v hipcc 2>/dev/null || true)"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      HIPCC_BIN="${cand}"
      break
    fi
  done
fi
if [[ -z "${HIPCC_BIN}" ]]; then
  echo "[REDLINE][ERROR] hipcc not found. Install ROCm 10.2 before running install.sh." >&2
  exit 1
fi
echo "[REDLINE] Using hipcc: ${HIPCC_BIN}"

# 2. Create or reuse Python virtual environment (preferring pre-installed ROCm PyTorch when present)
if [[ ! -x "${VENV_DIR}/bin/python" || ! -x "${VENV_DIR}/bin/pip" ]]; then
  if [[ -d "${VENV_DIR}" ]]; then
    echo "[REDLINE] Removing incomplete virtual environment at ${VENV_DIR}..."
    rm -rf "${VENV_DIR}"
  fi
  echo "[REDLINE] Creating Python virtual environment at ${VENV_DIR}..."
  if ! python3 -m venv "${VENV_DIR}" 2>/dev/null; then
    if [[ -n "${HOST_ROCM_VENV}" ]]; then
      echo "[REDLINE] python3 -m venv unavailable; reusing detected ROCm venv at ${HOST_ROCM_VENV}."
      rm -rf "${VENV_DIR}"
      VENV_DIR="${HOST_ROCM_VENV}"
    elif [[ "${EUID}" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
      PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
      echo "[REDLINE] Installing python${PY_VER}-venv (and jq) via apt-get..."
      rm -rf "${VENV_DIR}"
      DEBIAN_FRONTEND=noninteractive apt-get update -qq
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "python${PY_VER}-venv" jq
      python3 -m venv "${VENV_DIR}"
    else
      rm -rf "${VENV_DIR}"
      echo "[REDLINE][ERROR] Failed to create venv (install python3-venv or run with sudo, or pass --venv <existing_venv>)." >&2
      exit 1
    fi
  fi
fi
PYTHON_BIN="${VENV_DIR}/bin/python"
PIP_BIN="${VENV_DIR}/bin/pip"

# Bridge pre-installed ROCm PyTorch site-packages into the new venv via .pth when Python minor matches
if [[ -n "${HOST_ROCM_SITE}" && "${VENV_DIR}" != "${HOST_ROCM_VENV}" ]]; then
  VENV_PYVER="$("${PYTHON_BIN}" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")"
  HOST_PYVER="$("${HOST_ROCM_VENV}/bin/python" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")"
  if [[ "${VENV_PYVER}" == "${HOST_PYVER}" ]]; then
    VENV_SITE="$("${PYTHON_BIN}" -c "import sysconfig; print(sysconfig.get_path('purelib'))")"
    echo "${HOST_ROCM_SITE}" > "${VENV_SITE}/redline_host_rocm.pth"
    echo "[REDLINE] Linked pre-installed ROCm PyTorch from ${HOST_ROCM_VENV} (${HOST_ROCM_SITE})."
  fi
fi

if [[ "${SKIP_PIP}" -eq 0 ]]; then
  echo "[REDLINE] Checking Python dependencies..."
  if ! "${PYTHON_BIN}" -c "import torch; assert getattr(torch.version, 'hip', None)" >/dev/null 2>&1; then
    echo "[REDLINE] Installing PyTorch for ROCm from ${PYTORCH_ROCM_INDEX}..."
    "${PIP_BIN}" install --upgrade pip wheel setuptools "packaging>=24.2"
    if [[ "${PYTORCH_ROCM_INDEX}" == *"/nightly/"* ]]; then
      "${PIP_BIN}" install --pre --index-url "${PYTORCH_ROCM_INDEX}" torch
    else
      "${PIP_BIN}" install --index-url "${PYTORCH_ROCM_INDEX}" torch
    fi
  else
    TORCH_VER="$("${PYTHON_BIN}" -c "import torch; print(torch.__version__)")"
    echo "[REDLINE] Detected ROCm PyTorch: ${TORCH_VER}"
  fi
  "${PIP_BIN}" install -r "${REPO_ROOT}/requirements.txt"
  "${PIP_BIN}" install --no-deps --no-build-isolation -e "${REPO_ROOT}"
fi

# Video on the Qwen models needs ffmpeg and ffprobe. NEEDRESTART_SUSPEND keeps apt from restarting a running REDLINE.
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if [[ "${EUID}" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
    echo "[REDLINE] Installing ffmpeg via apt-get..."
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    NEEDRESTART_SUSPEND=1 DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends ffmpeg
  else
    echo "[REDLINE][WARNING] ffmpeg not found: requests with video will be refused. Install it with: sudo apt-get install --no-install-recommends ffmpeg" >&2
  fi
fi

# 3. Compile the native libraries of the detected GPU + enforce ELF/ISA gate
echo "[REDLINE] Compiling native ${GPU_ARCH} HIP kernels and running ELF/ISA gate..."
HIPCC="${HIPCC_BIN}" REDLINE_BUILD_DIR="${BUILD_DIR}" PYTHON_BIN="${PYTHON_BIN}" \
  bash "${REPO_ROOT}/kernels/${GPU_ARCH}/build_${GPU_ARCH}.sh"

# 4. Run CPU contract & server tests (hermetic, no GPU required)
echo "[REDLINE] Running CPU server tests..."
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m pytest -q \
  "${REPO_ROOT}/tests/test_server_anthropic.py" \
  "${REPO_ROOT}/tests/test_server_openai.py" \
  "${REPO_ROOT}/tests/test_cli_zero_to_serving.py"

# 5. Optional production systemd + /etc/redline installation
if [[ "${INSTALL_SYSTEMD}" -eq 1 ]]; then
  if [[ "${EUID}" -ne 0 ]]; then
    echo "[REDLINE][ERROR] --install-systemd requires root privileges (run with sudo)." >&2
    exit 1
  fi
  echo "[REDLINE] Installing /etc/redline templates and systemd units..."
  mkdir -p /etc/redline /var/lib/redline "${MODELS_DIR}" "${REPO_ROOT}/dados"

  if [[ ! -f /etc/redline/config.json ]]; then
    sed "s|/srv/redline/models|${MODELS_DIR}|g" "${REPO_ROOT}/deploy/config.example.json" > /etc/redline/config.json
  fi
  if [[ ! -f /etc/redline/worker.env ]]; then
    sed -e "s|/srv/redline/models|${MODELS_DIR}|g" \
        -e "s|/opt/redline/build/@GPU_ARCH@|${BUILD_DIR}|g" \
        "${REPO_ROOT}/deploy/worker.env.example" > /etc/redline/worker.env
  fi

  GPU_QUEUES="$(PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -c "from redline.engine.placas.${GPU_ARCH} import LIMITES; print(LIMITES.filas_hardware)")"
  GPU_ROCR_ENV="$(PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -c "from redline.engine.placas.${GPU_ARCH} import LIMITES; print('Environment=' + ' '.join(f'{k}={v}' for k, v in LIMITES.ambiente_rocr) if LIMITES.ambiente_rocr else '')")"
  for unit in redline-clock-gfx.service redline-worker.service redline-server.service; do
    sed -e "s|/opt/redline/.venv|${VENV_DIR}|g" \
        -e "s|/opt/redline/build/@GPU_ARCH@|${BUILD_DIR}|g" \
        -e "s|@GPU_ARCH@|${GPU_ARCH}|g" \
        -e "s|@GPU_QUEUES@|${GPU_QUEUES}|g" \
        -e "s|@GPU_ROCR_ENV@|${GPU_ROCR_ENV}|g" \
        -e "s|/opt/redline|${REPO_ROOT}|g" \
        -e "s|/srv/redline/models|${MODELS_DIR}|g" \
        "${REPO_ROOT}/deploy/systemd/${unit}" > "/etc/systemd/system/${unit}"
  done

  # The worker locks its RAM. This keeps the kernel from moving the locked pages, which would stop the GPU queues meanwhile.
  echo "vm.compact_unevictable_allowed = 0" > /etc/sysctl.d/60-redline.conf
  sysctl -q -p /etc/sysctl.d/60-redline.conf ||
    echo "[REDLINE][WARNING] could not set vm.compact_unevictable_allowed=0: generation can stall when the kernel moves memory." >&2

  # Keep unattended-upgrades / apt needrestart from restarting REDLINE mid-inference or wiping the warm Tier-2 RAM cache.
  if [[ -d /etc/needrestart/conf.d ]]; then
    echo '$nrconf{override_rc}{qr(^redline-.*\.service$)} = 0;' > /etc/needrestart/conf.d/60-redline.conf
  fi

  systemctl daemon-reload
  systemctl enable redline-clock-gfx.service redline-worker.service redline-server.service
  systemctl start redline-clock-gfx.service || true
  echo "[REDLINE] Systemd units installed. Download models, check /etc/redline/worker.env, then run:"
  echo "  systemctl start redline-worker.service redline-server.service"
fi

echo ""
echo "[REDLINE] Installation complete!"
echo "  Quick one-shot launch (no systemd required):"
echo "    ${PYTHON_BIN} -m redline serve --model ${MODELS_DIR}/qwen3.8-flash-next-fp8 --core ${BUILD_DIR} --port 8080"
