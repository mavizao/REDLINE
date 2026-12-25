"""Unified REDLINE CLI (`python -m redline serve | build | audit`).

Provides a single-command zero-to-serving launcher (`python -m redline serve`) that boots the
native MI300X worker daemon and the OpenAI/Anthropic HTTP API server together, waits for the
UNIX socket to become ready, and on SIGINT/SIGTERM stops the HTTP server first and the worker after it,
so the responses in progress can finish. The HTTP options come from the `llm-http-server` package.

@package redline.__main__
@llmdoc Ponto de entrada unificado de linha de comando do REDLINE (`serve`, `build`, `audit`),
        mantendo total compatibilidade com os submódulos `redline.engine.worker_daemon` e `redline.server`.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from redline.engine.gpu_arch import (
    PlacaNaoDetectada,
    aplicar_tuning_clock_gpu,
    detectar_alvo_gpu,
    pasta_core_padrao_gpu,
    placa_ativa,
)
from redline.server import aviso_pacote_ausente


REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_STOP_TIMEOUT_S = 45.0
"""Time for the HTTP server to stop: it waits up to 30 s for the responses in progress."""
WORKER_STOP_TIMEOUT_S = 15.0


def detect_model_family(model_dir: Path) -> tuple[str, int]:
    """Detect model ID and default max context from `<model_dir>/config.json`.

    @param model_dir Directory containing the FP8 checkpoint and `config.json`.
    @return Tuple `(model_id, default_max_context)`.
    @llmdoc Identifica `Qwen4-35B-A3B` (`qwen4_moe` ou `hidden_size == 2048`) vs `Qwen3.8-Flash-Next`.
    """
    params_path = Path(model_dir) / "params.json"
    if params_path.is_file():
        try:
            params = json.loads(params_path.read_text(encoding="utf-8"))
            if params.get("hybrid_layer_pattern") and int(params.get("dim") or 0) == 5632:
                return "Mistral5-Flash-422B", 262144
        except (OSError, ValueError):
            pass
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            text_cfg = cfg.get("text_config") or cfg
            if str(cfg.get("model_type") or "") == "qwen4_moe" or str(text_cfg.get("model_type") or "") == "qwen4_moe":
                return "Qwen4-35B-A3B", 262144
            if text_cfg.get("hidden_size") == 2048:
                return "Qwen4-35B-A3B", 262144
        except (OSError, ValueError):
            pass
    return "Qwen3.8-Flash-Next", 262144


def build_serve_config(
    *,
    model_id: str,
    model_dir: Path,
    socket_path: Path,
    max_context: int,
    slots: int,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Build the runtime JSON config consumed by `redline.server --engine mi300`.

    @param model_id Canonical model identifier (`Qwen3.8-Flash-Next` or `Qwen4-35B-A3B`).
    @param model_dir Path to the FP8 model checkpoint directory.
    @param socket_path Path to the UNIX domain socket exposed by `worker_daemon`.
    @param max_context Maximum context length per slot (tokens).
    @param slots Number of concurrent continuous-batching slots.
    @param timeout_s Per-request IPC timeout in seconds.
    @return Dictionary ready to serialize to JSON.
    @llmdoc Contrato de configuração entre `redline serve`, `worker_daemon` e `redline.server`.
    """
    tok_file = "tekken.json" if (model_dir / "tekken.json").is_file() else "tokenizer.json"
    return {
        "modelo": model_id,
        "endpoint": f"unix://{socket_path}",
        "caminho_modelo": str(model_dir),
        "caminho_tokenizador": str(model_dir / tok_file),
        "contexto_maximo": int(max_context),
        "vagas": int(slots),
        "prazo_s": float(timeout_s),
        "raciocinio_padrao": True,
    }


def build_worker_env(
    base_env: dict[str, str],
    *,
    core_dir: Path,
    dflash2_path: Path | None,
    disable_dflash2: bool,
    model_id: str | None = None,
) -> dict[str, str]:
    """Assemble production-tuned lossless environment variables for the worker process.

    @param base_env Starting environment mapping (typically `os.environ`).
    @param core_dir Directory containing compiled gfx942 `.so` libraries.
    @param dflash2_path Optional path to DFlash2 draft checkpoint.
    @param disable_dflash2 When True, forces `FLASH_DFLASH2=0` and `MK_QWEN4_DFLASH2=0`.
    @param model_id Optional canonical model ID (`Qwen4-35B-A3B` or `Qwen3.8-Flash-Next`) to route `dflash2_path`.
    @return New environment dictionary without mutating `base_env`.
    @llmdoc Configura HIP Graph Occ=4, filas HSA/GPU e histerese adaptativa DFlash2 lossless δ=0 nos dois modelos.
    """
    env = dict(base_env)
    env.setdefault("HSA_ENABLE_SDMA", "0")
    env.setdefault("GPU_MAX_HW_QUEUES", str(placa_ativa().LIMITES.filas_hardware))
    env.update(placa_ativa().LIMITES.ambiente_rocr)
    if "HIP_VISIBLE_DEVICES" not in env and "ROCR_VISIBLE_DEVICES" not in env:
        env["HIP_VISIBLE_DEVICES"] = "0"
        env["ROCR_VISIBLE_DEVICES"] = "0"
    env.setdefault("PYTHONUNBUFFERED", "1")
    env["REDLINE_BUILD_DIR"] = str(core_dir)

    existing_pp = env.get("PYTHONPATH", "")
    root_str = str(REPO_ROOT)
    if root_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str

    if disable_dflash2:
        env["FLASH_DFLASH2"] = "0"
        env["MK_QWEN4_DFLASH2"] = "0"
    else:
        if dflash2_path is not None:
            if model_id == "Qwen4-35B-A3B":
                env["MK_QWEN4_DFLASH2"] = "1"
                env["MK_QWEN4_DFLASH2_PATH"] = str(dflash2_path)
                env.setdefault("FLASH_DFLASH2", "auto")
            elif model_id == "Qwen3.8-Flash-Next":
                env["FLASH_DFLASH2"] = "1"
                env["FLASH_DFLASH2_PATH"] = str(dflash2_path)
                env.setdefault("MK_QWEN4_DFLASH2", "auto")
            else:
                env["FLASH_DFLASH2"] = "1"
                env["FLASH_DFLASH2_PATH"] = str(dflash2_path)
                env["MK_QWEN4_DFLASH2"] = "1"
                env["MK_QWEN4_DFLASH2_PATH"] = str(dflash2_path)
        else:
            env.setdefault("FLASH_DFLASH2", "auto")
            env.setdefault("MK_QWEN4_DFLASH2", "auto")
        env.setdefault("FLASH_DFLASH2_MAX_B", "2")
        env.setdefault("FLASH_DFLASH2_AL_MIN", "2.7")
        env.setdefault("FLASH_DFLASH2_SONDA_1PASSO", "1")
        env.setdefault("MK_QWEN4_DFLASH2_MAX_B", "2")
        env.setdefault("MK_QWEN4_DFLASH2_AL_MIN", "2.8")
        env.setdefault("MK_QWEN4_DFLASH2_SONDA_1PASSO", "1")
        env.setdefault("DFLASH2_RAZAO_MTP3", "1.15")
        env.setdefault("DFLASH2_AL_PISO_RELATIVO", "2.25")
        env.setdefault("DFLASH2_HISTERESE_PASSOS_MIN", "8")
        env.setdefault("DFLASH2_REHABILITAR_COOLDOWN_BASE", "24")
        env.setdefault("DFLASH2_REHABILITAR_SONDA_PASSOS", "6")
        env.setdefault("DFLASH2_MIN_NOVOS_REATIVAR", "64")
    return env


def _wait_unix_socket(socket_path: Path, worker_proc: subprocess.Popen[Any], timeout_s: float) -> bool:
    """Wait until `socket_path` accepts connections or `worker_proc` exits prematurely.

    @param socket_path UNIX domain socket path.
    @param worker_proc Active worker subprocess handle.
    @param timeout_s Maximum seconds to wait.
    @return True when socket is ready, False on timeout or worker crash.
    @llmdoc Evita race de startup entre o worker GPU (~37-72 s de boot) e o servidor HTTP.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if worker_proc.poll() is not None:
            return False
        if socket_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(1.0)
                    s.connect(str(socket_path))
                return True
            except OSError:
                pass
        time.sleep(0.5)
    return False


def build_server_cmd(args: argparse.Namespace, config_path: Path) -> list[str]:
    """Build the command line of the HTTP server from the options of `redline serve`.

    @param args Parsed `serve` options, with the ones added by `add_options`.
    @param config_path JSON configuration of the engine.
    @return Command for `subprocess.Popen`.
    @llmdoc Repassa todas as opções do pacote; uma opção não informada fica de fora e vale o padrão do servidor.
    """
    from llm_http_server.app import options_from

    options = options_from(args)
    cmd = [
        sys.executable, "-m", "redline.server",
        "--engine", "mi300",
        f"--config={config_path}",
        f"--host={options.address}",
        f"--port={options.port}",
        f"--metrics-db={options.database}",
    ]
    for flag, value in (
        ("--allowed-hosts", options.hosts),
        ("--allowed-origins", options.origins),
        ("--token-file", options.token_file),
    ):
        if value is not None:
            cmd.append(f"{flag}={value}")
    for flag, enabled in (
        ("--allow-external", options.allow_external),
        ("--allow-no-token", options.allow_no_token),
        ("--quiet", options.quiet),
    ):
        if enabled:
            cmd.append(flag)
    return cmd


def _stop(proc: subprocess.Popen[Any] | None, timeout_s: float) -> None:
    """Terminate a child process and wait for it, killing it after `timeout_s`.

    @param proc Child process, or None when it was never started.
    @param timeout_s Time for an orderly stop, in seconds.
    @return None
    @llmdoc Não faz nada com um processo que já terminou.
    """
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level REDLINE argument parser (`serve`, `build`, `audit`).

    @return Configured `argparse.ArgumentParser`.
    @llmdoc Expõe subcomandos padronizados em inglês para operação humana e por agentes autônomos. As opções HTTP do
            `serve` só entram com o pacote do servidor instalado; `build` e `audit` não dependem dele.
    """
    parser = argparse.ArgumentParser(
        prog="python -m redline",
        description="REDLINE — Native Lossless Inference Engine for AMD Instinct MI300X/MI350X (gfx942/gfx950)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser(
        "serve",
        help="Launch native GPU worker daemon and OpenAI/Anthropic HTTP API server together",
        allow_abbrev=False,
    )
    engine = p_serve.add_argument_group("Engine")
    engine.add_argument("--model", type=Path, required=True, help="Path to model checkpoint directory")
    engine.add_argument("--core", "--build-dir", dest="core", type=Path, default=None, help="Directory containing compiled native GPU .so libraries (default: auto-detected build/<arch>)")
    engine.add_argument("--slots", type=int, default=8, help="Concurrent continuous-batching slots (default: 8)")
    engine.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Max context tokens per slot (default: catalog profile for the detected GPU and --slots)",
    )
    engine.add_argument("--socket", type=Path, default=None, help="Custom UNIX IPC socket path")
    engine.add_argument("--dflash2-path", type=Path, default=None, help="Path to DFlash2 draft checkpoint (forces DFlash2=1 on the active model)")
    engine.add_argument("--no-dflash2", action="store_true", help="Disable DFlash2 speculative decoding even if env is set")
    engine.add_argument("--boot-timeout", type=float, default=240.0, help="Worker boot timeout in seconds (default: 240)")
    if aviso_pacote_ausente() is None:
        from llm_http_server.app import add_options

        from redline.server.__main__ import BANCO_PADRAO

        add_options(p_serve, BANCO_PADRAO)

    p_build = sub.add_parser("build", help="Compile all 5 native gfx942/gfx950 HIP libraries and run the ELF/ISA gate")
    p_build.add_argument("--arch", choices=("gfx942", "gfx950"), default=None, help="Target AMDGPU architecture (default: auto-detect)")
    p_build.add_argument("--build-dir", type=Path, default=None, help="Output directory for compiled .so files")

    p_audit = sub.add_parser("audit", help="Run the CDNA3/CDNA4 ELF/ISA contract gate on compiled .so libraries")
    p_audit.add_argument("--arch", choices=("auto", "gfx942", "gfx950"), default="auto", help="Target AMDGPU architecture (default: auto)")
    p_audit.add_argument("--build-dir", type=Path, default=None, help="Directory containing compiled .so files (default: auto-detected build/<arch>)")
    p_audit.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON audit report")

    return parser


def _run_serve(args: argparse.Namespace) -> int:
    model_dir = args.model.resolve()
    core_dir = (args.core if args.core is not None else pasta_core_padrao_gpu(REPO_ROOT)).resolve()
    if not model_dir.is_dir():
        print(f"[REDLINE][ERROR] Model directory not found: {model_dir}", file=sys.stderr)
        return 2
    model_id, default_ctx = detect_model_family(model_dir)
    if model_id == "Mistral5-Flash-422B":
        required_sos: tuple[str, ...] = ("mistral5.so",)
    else:
        decode_so = "qwen4_decode.so" if model_id == "Qwen4-35B-A3B" else "flash_decode.so"
        required_sos = ("prefill.so", decode_so)
    alvo = detectar_alvo_gpu()
    missing_sos = [lib for lib in required_sos if not (core_dir / lib).is_file()]
    if missing_sos:
        print(
            f"[REDLINE][ERROR] Compiled {alvo} libraries missing in {core_dir}: {', '.join(missing_sos)}. "
            f"Run: python -m redline build --arch {alvo} --build-dir {core_dir}",
            file=sys.stderr,
        )
        return 2

    aplicar_tuning_clock_gpu(alvo=alvo)

    if args.max_context is not None:
        max_context = int(args.max_context)
    else:
        from redline.server.core.model_catalog import contexto_padrao_catalogo

        max_context = contexto_padrao_catalogo(model_id, alvo, int(args.slots), padrao_fallback=default_ctx)

    run_dir = Path(tempfile.mkdtemp(prefix="redline-serve-"))
    socket_path = args.socket.resolve() if args.socket else (run_dir / "worker-mi300.sock")
    config_path = run_dir / "config.json"
    cfg = build_serve_config(
        model_id=model_id,
        model_dir=model_dir,
        socket_path=socket_path,
        max_context=max_context,
        slots=args.slots,
    )
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    env = build_worker_env(
        os.environ,
        core_dir=core_dir,
        dflash2_path=args.dflash2_path.resolve() if args.dflash2_path else None,
        disable_dflash2=bool(args.no_dflash2),
        model_id=model_id,
    )

    worker_cmd = [
        sys.executable, "-u", "-m", "redline.engine.worker_daemon",
        "--model", str(model_dir),
        "--core", str(core_dir),
        "--max-context", str(max_context),
        "--slots", str(args.slots),
        "--socket", str(socket_path),
    ]
    server_cmd = build_server_cmd(args, config_path)

    print(f"[REDLINE] Starting worker for {model_id} ({args.slots}x{max_context}) on unix://{socket_path}...", flush=True)
    # Own sessions: a Ctrl+C in the terminal reaches only this process, which stops the two in order.
    worker_proc = subprocess.Popen(worker_cmd, env=env, start_new_session=True)
    server_proc: subprocess.Popen[Any] | None = None
    stopping = False

    def _shutdown(signum: int, _frame: Any) -> None:
        nonlocal stopping
        if stopping:  # a second signal does not wait for the responses in progress
            if server_proc is not None and server_proc.poll() is None:
                server_proc.kill()
            return
        stopping = True
        print(f"[REDLINE] Signal {signum} received; shutting down HTTP server and worker...", flush=True)
        # The worker stays up until the server is done: the running responses still need it.
        first = server_proc if server_proc is not None else worker_proc
        if first.poll() is None:
            first.terminate()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        if not _wait_unix_socket(socket_path, worker_proc, float(args.boot_timeout)):
            if stopping:
                return 0
            print("[REDLINE][ERROR] Worker failed to open UNIX socket before timeout.", file=sys.stderr)
            return 1

        print(f"[REDLINE] Worker ready. Starting HTTP API on http://{args.host}:{args.port} ...", flush=True)
        server_proc = subprocess.Popen(server_cmd, env=env, start_new_session=True)
        while True:
            w_rc = worker_proc.poll()
            s_rc = server_proc.poll()
            if w_rc is not None or s_rc is not None:
                return 0 if stopping else (s_rc if s_rc is not None and s_rc != 0 else (w_rc or 0))
            time.sleep(0.5)
    finally:
        _stop(server_proc, SERVER_STOP_TIMEOUT_S)
        _stop(worker_proc, WORKER_STOP_TIMEOUT_S)
        try:
            if config_path.exists():
                config_path.unlink()
            if socket_path.exists() and socket_path.parent == run_dir:
                socket_path.unlink()
            run_dir.rmdir()
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    """Entry point for `python -m redline` and the `redline` console script.

    @param argv Optional argument list (defaults to `sys.argv[1:]`).
    @return Exit code (`0` on success).
    @llmdoc Despacha `serve`, `build` e `audit` sem acoplamento a caminhos locais legados.
    """
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"] and (warning := aviso_pacote_ausente()) is not None:
        print(warning, file=sys.stderr)
        return 2
    args = build_parser().parse_args(argv)
    try:
        return _executar(args)
    except PlacaNaoDetectada as exc:
        print(f"[REDLINE][ERROR] {exc}", file=sys.stderr)
        return 2


def _executar(args: argparse.Namespace) -> int:
    """Run the selected subcommand.

    @param args Parsed command line.
    @return Exit code (`0` on success).
    @throws PlacaNaoDetectada If the subcommand needs the GPU architecture and none was found or given.
    """
    if args.command == "build":
        alvo = args.arch or detectar_alvo_gpu()
        build_dir = args.build_dir.resolve() if args.build_dir is not None else (REPO_ROOT / "build" / alvo).resolve()
        env = dict(os.environ)
        env["REDLINE_BUILD_DIR"] = str(build_dir)
        env["PYTHON_BIN"] = sys.executable
        script_build = REPO_ROOT / "kernels" / alvo / f"build_{alvo}.sh"
        return subprocess.call(["bash", str(script_build)], env=env)
    if args.command == "audit":
        env_build_dir = os.environ.get("REDLINE_BUILD_DIR", "").strip()
        if args.build_dir is not None:
            audit_dir = args.build_dir.resolve()
        elif env_build_dir:
            audit_dir = Path(env_build_dir).resolve()
        elif args.arch in ("gfx942", "gfx950"):
            audit_dir = (REPO_ROOT / "build" / str(args.arch)).resolve()
        else:
            audit_dir = pasta_core_padrao_gpu(REPO_ROOT).resolve()
        cmd = [
            sys.executable,
            str(REPO_ROOT / "redline" / "tools" / "elf_audit.py"),
            "--arch",
            str(args.arch),
            str(audit_dir),
        ]
        if args.json_out:
            cmd.extend(["--json-out", str(args.json_out.resolve())])
        return subprocess.call(cmd)
    if args.command == "serve":
        return _run_serve(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
