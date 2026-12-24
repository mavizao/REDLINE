"""Pure-CPU unit tests for the REDLINE zero-to-serving CLI, deployment templates, and server options.

@package tests.test_cli_zero_to_serving
@llmdoc Valida `redline.__main__`, as opções de `redline.server.__main__` e o comando que um passa ao outro,
        e integridade estrutural de `pyproject.toml`, `requirements.txt` e `deploy/` sem exigir GPU ou PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from redline.__main__ import (
    REPO_ROOT,
    build_parser,
    build_serve_config,
    build_server_cmd,
    build_worker_env,
    detect_model_family,
)
from redline.server.__main__ import ler_argumentos


def test_detect_model_family_flash_and_qwen4(tmp_path: Path) -> None:
    flash_dir = tmp_path / "flash"
    flash_dir.mkdir()
    (flash_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_next", "hidden_size": 2560}))
    assert detect_model_family(flash_dir) == ("Qwen3.8-Flash-Next", 262144)

    qwen4_dir = tmp_path / "qwen4"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(json.dumps({"text_config": {"model_type": "qwen4_moe", "hidden_size": 2048}}))
    assert detect_model_family(qwen4_dir) == ("Qwen4-35B-A3B", 262144)


def test_build_serve_config_and_worker_env(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    core_dir = tmp_path / "build"
    dflash_dir = tmp_path / "dflash2"
    sock = tmp_path / "worker.sock"

    cfg = build_serve_config(
        model_id="Qwen3.8-Flash-Next",
        model_dir=model_dir,
        socket_path=sock,
        max_context=262144,
        slots=8,
    )
    assert cfg["modelo"] == "Qwen3.8-Flash-Next"
    assert cfg["endpoint"] == f"unix://{sock}"
    assert cfg["caminho_tokenizador"] == str(model_dir / "tokenizer.json")
    assert cfg["vagas"] == 8

    env_on = build_worker_env(
        {},
        core_dir=core_dir,
        dflash2_path=dflash_dir,
        disable_dflash2=False,
    )
    assert env_on["FLASH_DFLASH2"] == "1"
    assert env_on["FLASH_DFLASH2_PATH"] == str(dflash_dir)
    assert env_on["FLASH_DFLASH2_AL_MIN"] == "2.7"
    assert env_on["DFLASH2_RAZAO_MTP3"] == "1.15"
    assert env_on["DFLASH2_AL_PISO_RELATIVO"] == "2.25"
    assert env_on["REDLINE_BUILD_DIR"] == str(core_dir)

    env_off = build_worker_env(
        {"FLASH_DFLASH2": "auto", "MK_QWEN4_DFLASH2": "auto"},
        core_dir=core_dir,
        dflash2_path=dflash_dir,
        disable_dflash2=True,
    )
    assert env_off["FLASH_DFLASH2"] == "0"
    assert env_off["MK_QWEN4_DFLASH2"] == "0"

    env_q4 = build_worker_env(
        {},
        core_dir=core_dir,
        dflash2_path=dflash_dir,
        disable_dflash2=False,
        model_id="Qwen4-35B-A3B",
    )
    assert env_q4["MK_QWEN4_DFLASH2"] == "1"
    assert env_q4["MK_QWEN4_DFLASH2_PATH"] == str(dflash_dir)
    assert env_q4["MK_QWEN4_DFLASH2_AL_MIN"] == "2.8"
    assert env_q4["MK_QWEN4_DFLASH2_SONDA_1PASSO"] == "1"

    env_auto = build_worker_env({}, core_dir=core_dir, dflash2_path=None, disable_dflash2=False)
    assert env_auto["FLASH_DFLASH2"] == "auto"
    assert env_auto["MK_QWEN4_DFLASH2"] == "auto"
    assert env_auto["FLASH_DFLASH2_AL_MIN"] == "2.7"
    assert env_auto["MK_QWEN4_DFLASH2_AL_MIN"] == "2.8"
    assert env_auto["FLASH_DFLASH2_SONDA_1PASSO"] == "1"
    assert env_auto["MK_QWEN4_DFLASH2_SONDA_1PASSO"] == "1"
    assert env_auto["DFLASH2_RAZAO_MTP3"] == "1.15"


def test_unified_cli_parser_english_options(capsys) -> None:
    parser = build_parser()
    ns_en = parser.parse_args([
        "serve", "--model", "/tmp/m", "--core", "/tmp/c",
        "--slots", "4", "--max-context", "131072",
        "--host", "0.0.0.0", "--port", "9090", "--allow-external", "--allow-no-token",
    ])
    assert ns_en.command == "serve"
    assert ns_en.slots == 4
    assert ns_en.max_context == 131072
    assert ns_en.host == "0.0.0.0"
    assert ns_en.port == 9090
    assert ns_en.allow_external is True
    assert ns_en.allow_no_token is True

    # What `redline serve` hands to the server is what the server reads.
    ns_server = ler_argumentos(build_server_cmd(ns_en, Path("/tmp/config.json"))[3:])
    assert (ns_server.engine, ns_server.config) == ("mi300", "/tmp/config.json")
    assert (ns_server.host, ns_server.port, ns_server.allow_external, ns_server.allow_no_token) == ("0.0.0.0", 9090, True, True)

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--model", "/tmp/m", "--porta", "9090"])
    assert "--porta" in capsys.readouterr().err

    ns_build = parser.parse_args(["build", "--build-dir", "/tmp/b"])
    assert ns_build.command == "build"

    ns_audit = parser.parse_args(["audit", "--build-dir", "/tmp/b"])
    assert ns_audit.command == "audit"


def test_run_serve_requires_model_decode_so_before_boot(tmp_path: Path, capsys) -> None:
    """Verify `_run_serve` fails loud before launching worker when `flash_decode.so` or `qwen4_decode.so` is missing."""
    from redline.__main__ import _run_serve

    core_dir = tmp_path / "build"
    core_dir.mkdir()
    (core_dir / "prefill.so").write_bytes(b"")

    flash_dir = tmp_path / "flash"
    flash_dir.mkdir()
    (flash_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_next", "hidden_size": 2560}))

    parser = build_parser()
    ns_flash = parser.parse_args(["serve", "--model", str(flash_dir), "--core", str(core_dir)])
    assert _run_serve(ns_flash) == 2
    assert "flash_decode.so" in capsys.readouterr().err

    qwen4_dir = tmp_path / "qwen4"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(json.dumps({"text_config": {"model_type": "qwen4_moe", "hidden_size": 2048}}))
    ns_q4 = parser.parse_args(["serve", "--model", str(qwen4_dir), "--core", str(core_dir)])
    assert _run_serve(ns_q4) == 2
    assert "qwen4_decode.so" in capsys.readouterr().err


def test_server_cli_accepts_english_and_refuses_portuguese_flags(capsys) -> None:
    ns_en = ler_argumentos([
        "--engine", "mi300", "--config", "/etc/redline/config.json",
        "--host", "127.0.0.1", "--port", "8081", "--quiet",
    ])
    assert ns_en.engine == "mi300"
    assert ns_en.config == "/etc/redline/config.json"
    assert ns_en.host == "127.0.0.1"
    assert ns_en.port == 8081
    assert ns_en.quiet is True

    for argumentos in (["--motor", "mi300"], ["--porta", "8080"], ["--mi300-config", "/etc/megakernel/mi300-config.json"]):
        with pytest.raises(SystemExit):
            ler_argumentos(argumentos)
        assert argumentos[0] in capsys.readouterr().err


def test_deploy_artifacts_and_templates_exist_and_valid() -> None:
    required = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "requirements.txt",
        REPO_ROOT / "DEPLOY.md",
        REPO_ROOT / "deploy" / "detect_gpu_arch.sh",
        REPO_ROOT / "deploy" / "install.sh",
        REPO_ROOT / "deploy" / "download_models.sh",
        REPO_ROOT / "deploy" / "config.example.json",
        REPO_ROOT / "deploy" / "worker.env.example",
        REPO_ROOT / "deploy" / "systemd" / "redline-clock-gfx.service",
        REPO_ROOT / "deploy" / "systemd" / "redline-worker.service",
        REPO_ROOT / "deploy" / "systemd" / "redline-server.service",
    ]
    for path in required:
        assert path.is_file(), f"Missing deploy artifact: {path}"

    cfg = json.loads((REPO_ROOT / "deploy" / "config.example.json").read_text(encoding="utf-8"))
    for key in ("modelo", "endpoint", "caminho_modelo", "caminho_tokenizador", "contexto_maximo", "vagas"):
        assert key in cfg

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "run_mi300x_suite.py" not in readme
    assert "DEPLOY.md" in readme
    assert "python -m redline serve" in readme

    dl = (REPO_ROOT / "deploy" / "download_models.sh").read_text(encoding="utf-8")
    assert "Qwen/Qwen3.8-Flash-Next-FP8" in dl
    assert "Qwen/Qwen4-35B-A3B-FP8" in dl
    assert "incoai/Qwen3.8-Flash-Next-DFlash2" in dl
    assert "RadixArk/Qwen4-35B-A3B-Dflash2" in dl
    assert "mistralai/NemoChonk-Flash-422B-A24B-Preview" in dl

    # The installer writes the detected architecture: a template with a fixed one would run on the wrong card.
    for path in (REPO_ROOT / "deploy" / "worker.env.example", *(REPO_ROOT / "deploy" / "systemd").iterdir()):
        text = path.read_text(encoding="utf-8")
        assert "gfx942" not in text and "gfx950" not in text, path


def test_http_server_boot_and_endpoints_smoke(tmp_path: Path) -> None:
    """Boot a real ephemeral server (simulated engine, REDLINE catalogue) and verify the core endpoints return HTTP 200."""
    import threading
    import urllib.request

    from llm_http_server.core.security import Policy
    from llm_http_server.core.server import create_server
    from llm_http_server.metrics.registry import Registry
    from llm_http_server.mock import SimulatedEngine

    from redline.server.__main__ import MARCA
    from redline.server.core.model_catalog import ControladorTrocaModelo

    registro = Registry(str(tmp_path / "metrics.sqlite"))
    servidor = create_server(
        "127.0.0.1", 0, engine=SimulatedEngine(), registry=registro, brand=MARCA, policy=Policy.create("127.0.0.1"),
        switch=ControladorTrocaModelo(caminho_estado=tmp_path / "model-switch-state.json"), quiet=True,
    )
    porta = servidor.server_address[1]
    t = threading.Thread(target=servidor.serve_forever, daemon=True)
    t.start()
    try:
        for ep in (
            "/", "/chat", "/v1/models", "/api/models", "/api/model/switch", "/api/state", "/health",
            "/static/dashboard/style.css", "/static/dashboard/dashboard.js",
            "/static/common/modal.js", "/static/chat/chat.js",
        ):
            with urllib.request.urlopen(f"http://127.0.0.1:{porta}{ep}", timeout=5) as resp:
                assert resp.status == 200, f"GET {ep} returned {resp.status}"
                body = resp.read()
                assert len(body) > 0
        with urllib.request.urlopen(f"http://127.0.0.1:{porta}/api/state", timeout=5) as resp:
            estado = json.loads(resp.read().decode("utf-8"))
            assert "active_profile" in estado
            assert "model_switch" in estado
    finally:
        servidor.shutdown()
        servidor.server_close()
        registro.close()
        t.join(timeout=5)


def test_model_catalog_switcher_command_matches_model_switcher_cli(tmp_path: Path, monkeypatch) -> None:
    """Verify ControladorTrocaModelo builds valid model_switcher.py CLI args and never sticks in false 409."""
    from llm_http_server.contract import ModelSwitchError

    from redline.server.core.model_catalog import ControladorTrocaModelo
    from redline.tools import model_switcher

    monkeypatch.setenv("REDLINE_MODELS_DIR", "/srv/models")
    monkeypatch.setenv("REDLINE_BUILD_DIR", "/srv/build/redline-custom")
    monkeypatch.setenv("REDLINE_SOCKET_PATH", "/run/megakernel/worker-mi300.sock")
    monkeypatch.setenv("REDLINE_CONFIG_PATH", "/etc/megakernel/mi300-config.json")
    monkeypatch.setenv("REDLINE_WORKER_ENV_PATH", "/etc/megakernel/mi300-worker.env")
    monkeypatch.setenv("REDLINE_WORKER_UNIT", "megakernel-worker-mi300.service")
    monkeypatch.setenv("REDLINE_HTTP_UNIT", "megakernel-http8080.service")

    estado_arq = tmp_path / "model-switch-state.json"
    roteiro = REPO_ROOT / "redline" / "tools" / "model_switcher.py"
    ctrl = ControladorTrocaModelo(caminho_estado=estado_arq, caminho_roteiro=roteiro)

    for modelo, perfil, exp_vagas, exp_ctx, exp_slug in (
        ("Qwen4-35B-A3B", "8x262144", 8, 262144, "qwen4-35b-a3b-fp8"),
        ("Qwen4-35B-A3B", "4x1048576", 4, 1048576, "qwen4-35b-a3b-fp8"),
        ("Qwen3.8-Flash-Next", "8x262144", 8, 262144, "qwen3.8-flash-next-fp8"),
    ):
        argv, rotulo, info = ctrl.montar_comando_troca(modelo, perfil)
        parsed = model_switcher.ler_argumentos(argv[2:])
        assert parsed.modelo == modelo
        assert parsed.vagas == exp_vagas
        assert parsed.contexto == exp_ctx
        assert parsed.rotulo == rotulo
        assert parsed.pasta_modelo == f"/srv/models/{exp_slug}"
        assert parsed.pasta_core == "/srv/build/redline-custom"
        assert parsed.socket == "/run/megakernel/worker-mi300.sock"
        assert parsed.estado_arquivo == str(estado_arq)
        assert parsed.config_arquivo == "/etc/megakernel/mi300-config.json"
        assert parsed.env_arquivo == "/etc/megakernel/mi300-worker.env"
        assert parsed.unidade_worker == "megakernel-worker-mi300.service"
        assert parsed.unidade_http == "megakernel-http8080.service"
        assert info["in_progress"] is True

    # Also test shorthand --perfil + automatic --rotulo directly in model_switcher.py
    parsed_short = model_switcher.ler_argumentos(["--modelo", "Qwen4-35B-A3B", "--perfil", "8x262144"])
    assert parsed_short.vagas == 8
    assert parsed_short.contexto == 262144
    assert parsed_short.rotulo.startswith("switch-qwen4-35b-a3b-8x262144-")

    # A failed launch must reset disk state and NEVER trap subsequent requests in HTTP 409
    import subprocess as sp

    def _fail_run(*_a, **_kw):
        return sp.CompletedProcess(args=[], returncode=1, stdout="", stderr="simulated failure")

    monkeypatch.setattr("redline.server.core.model_catalog.subprocess.run", _fail_run)

    with pytest.raises(ModelSwitchError) as exc1:
        ctrl.iniciar_troca("Qwen4-35B-A3B", "8x262144")
    assert exc1.value.status == 500
    assert ctrl._troca_em_andamento_real() is False

    # Second attempt must NOT get stuck with false 409
    with pytest.raises(ModelSwitchError) as exc2:
        ctrl.iniciar_troca("Qwen4-35B-A3B", "8x262144")
    assert exc2.value.status == 500

    # When a real switch is active in disk state, HTTP 409 IS enforced
    estado_arq.write_text(json.dumps({
        "in_progress": True,
        "phase": "aguardando_worker",
        "model": "Qwen4-35B-A3B",
        "updated_at": "2099-01-01T00:00:00+00:00",
    }))
    with pytest.raises(ModelSwitchError) as exc3:
        ctrl.iniciar_troca("Qwen4-35B-A3B", "8x262144")
    assert exc3.value.status == 409
