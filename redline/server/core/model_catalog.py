"""MI300X model catalog and live model-switch controller for REDLINE.

Responsibilities:
- Expose the lossless MI300X model catalog (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`) and their
  validated `slots x context` production profiles for `/v1/models`, `/api/modelos`, `/api/estado`,
  `/api/modelo/troca`, and `POST /api/modelo/trocar`.
- Provide context-limit hints (`dica_contexto`) when a request exceeds the active slot context.
- Trigger out-of-band model switches via `redline/tools/model_switcher.py` under `systemd-run --collect`
  so the switcher survives the HTTP service restart cleanly.

@package redline.server.core.model_catalog
@llmdoc Controlador multi-modelo MI300X (gfx942, 100% lossless FP8/BF16) consumido pelo servidor HTTP,
        dashboard e tradutores OpenAI/Anthropic.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


CAMINHO_ESTADO_TROCA_MI300 = os.environ.get("REDLINE_SWITCH_STATE_PATH", "/var/lib/redline/model-switch-state.json")
CAMINHO_ROTEIRO_TROCA_MI300 = os.environ.get("REDLINE_SWITCH_SCRIPT", "/opt/redline/redline/tools/model_switcher.py")
EXPIRACAO_TROCA_S = 600.0
MODELO_LEGADO = "legacy-retired"

MODELOS_CATALOGO: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen3.8-Flash-Next",
        "nome": "Qwen3.8-Flash-Next",
        "pasta_slug": "qwen3.8-flash-next-fp8",
        "familia": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "producao": "MI300X-FLASH-NEXT-FP8",
        "berco": "MI300X-GFX942",
        "descricao": "48 layers · hidden 2560 · 512 experts top-10 · MI300X gfx942 · FP8 E4M3FNUZ (BF16 head/embed) · 192 GB HBM3",
        "camadas": 48,
        "oculto": 2560,
        "especialistas": 512,
        "top_k": 10,
        "contexto_max": 262144,
        "vagas_padrao": 8,
        "perfis": (
            {"id": "8x262144", "vagas": 8, "contexto": 262144, "rotulo": "8 slots × 262,144 tokens", "producao": "MI300X-FLASH-NEXT-FP8-8X262K", "padrao": True},
            {"id": "4x262144", "vagas": 4, "contexto": 262144, "rotulo": "4 slots × 262,144 tokens", "producao": "MI300X-FLASH-NEXT-FP8-4X262K", "padrao": False},
            {"id": "1x262144", "vagas": 1, "contexto": 262144, "rotulo": "1 slot × 262,144 tokens", "producao": "MI300X-FLASH-NEXT-FP8-1X262K", "padrao": False},
        ),
    },
    {
        "id": "Qwen4-35B-A3B",
        "nome": "Qwen4-35B-A3B",
        "pasta_slug": "qwen4-35b-a3b-fp8",
        "familia": "qwen4-35b-a3b",
        "owned_by": "qwen",
        "producao": "MI300X-QWEN4-35B-A3B-FP8",
        "berco": "MI300X-GFX942",
        "descricao": "40 layers · hidden 2048 · 256 experts top-8 · MI300X gfx942 · FP8 E4M3FNUZ (BF16 head/embed) · 192 GB HBM3 · native 1M",
        "camadas": 40,
        "oculto": 2048,
        "especialistas": 256,
        "top_k": 8,
        "contexto_max": 262144,
        "vagas_padrao": 8,
        "perfis": (
            {"id": "8x262144", "vagas": 8, "contexto": 262144, "rotulo": "8 slots × 262,144 tokens", "producao": "MI300X-QWEN4-35B-A3B-FP8-8X262K", "padrao": True},
            {"id": "4x1048576", "vagas": 4, "contexto": 1048576, "rotulo": "4 slots × 1,048,576 tokens", "producao": "MI300X-QWEN4-35B-A3B-FP8-4X1M", "padrao": False},
            {"id": "1x1048576", "vagas": 1, "contexto": 1048576, "rotulo": "1 slot × 1,048,576 tokens", "producao": "MI300X-QWEN4-35B-A3B-FP8-1X1M", "padrao": False},
        ),
    },
)

_MODELOS_POR_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in MODELOS_CATALOGO}


def _agora_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _formatar_rotulo_perfil(vagas: int, contexto: int) -> str:
    """Format a human-readable `slots x context` label."""
    unidade = "slot" if vagas == 1 else "slots"
    return f"{vagas} {unidade} × {contexto:,} tokens"


def recusa_modelo_legado(modelo: Any) -> str | None:
    """Reject retired legacy model ids with a clear English error message.

    @param modelo Requested model identifier.
    @return Error string if retired, else None.
    @llmdoc Mantém recusa explícita de IDs legados aposentados.
    """
    if not isinstance(modelo, str) or modelo.strip().lower() != MODELO_LEGADO:
        return None
    validos = ", ".join(item["id"] for item in MODELOS_CATALOGO)
    return f"model: '{modelo}' is a retired model id; use one of the model ids listed by GET /v1/models: {validos}"


def motor_saudavel(estado_motor: Any) -> bool:
    """Return False when engine state is 'erro', True otherwise.

    @param estado_motor Dictionary returned by `motor.estado()`.
    @return True when healthy.
    @throws TypeError If `estado_motor` is not a dict.
    @llmdoc Predicado único de saúde compartilhado por `/health` e reconciliação de troca.
    """
    if not isinstance(estado_motor, dict):
        raise TypeError(f"engine health needs estado() dict, got {type(estado_motor).__name__!r}")
    return estado_motor.get("estado") != "erro"


def modo_gdn_mxfp4_do_estado(estado: Any) -> int:
    """REDLINE on MI300X is 100% lossless FP8/BF16 (always 0; no lossy 4-bit GDN mode).

    @param estado Engine state dictionary.
    @return Always `0`.
    @throws ValueError If an invalid non-zero lossy mode is reported.
    @llmdoc Garante contrato lossless na MI300X.
    """
    if isinstance(estado, dict) and estado.get("gdn_mxfp4_modo") not in (None, 0):
        raise ValueError(f"REDLINE MI300X is lossless-only; unsupported gdn_mxfp4_modo={estado.get('gdn_mxfp4_modo')!r}")
    return 0


def id_modelo_ativo(motor_ou_estado: Any) -> str:
    """Return the active model id from an engine/queue instance or estado() dict.

    @param motor_ou_estado Engine instance or `estado()` dictionary.
    @return Canonical model ID string.
    @llmdoc Nunca expõe nomes genéricos ou aposentados como ID de modelo.
    """
    estado = motor_ou_estado
    if not isinstance(estado, dict):
        obter = getattr(motor_ou_estado, "metadados_modelo", None) or getattr(motor_ou_estado, "estado", None)
        if obter is not None:
            estado = obter()
    if isinstance(estado, dict):
        ma = estado.get("modelo_ativo")
        if isinstance(ma, dict) and ma.get("id") and str(ma["id"]).lower() not in ("redline", MODELO_LEGADO):
            return str(ma["id"])
        if estado.get("modelo") and str(estado["modelo"]).lower() not in ("redline", MODELO_LEGADO):
            return str(estado["modelo"])
    return "Qwen3.8-Flash-Next"


class ErroTrocaModelo(RuntimeError):
    """Raised when a model switch request is invalid or rejected.

    @llmdoc Exposta em `POST /api/modelo/trocar` com atributos `.status` e `.mensagem`.
    """

    def __init__(self, mensagem: str, codigo_http: int = 409) -> None:
        super().__init__(mensagem)
        self.mensagem = mensagem
        self.status = int(codigo_http)
        self.codigo_http = int(codigo_http)


class ControladorTrocaModelo:
    """Tracks and orchestrates safe MI300X model switches (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`).

    @llmdoc Implementa integralmente o contrato esperado por `ServidorREDLINE` (`dica_contexto`,
            `perfil_ativo`, `estado_publico`, `estado_troca_vivo`, `catalogo_api`, `solicitar_troca`
            e `listar_modelos_openai`).
    """

    def __init__(
        self,
        *,
        motor: Any = None,
        caminho_estado: str | Path | None = None,
        caminho_roteiro: str | Path | None = None,
    ) -> None:
        self._motor = motor
        self._caminho_estado = Path(caminho_estado or os.environ.get("REDLINE_SWITCH_STATE_PATH", CAMINHO_ESTADO_TROCA_MI300))
        self._caminho_roteiro = Path(caminho_roteiro or os.environ.get("REDLINE_SWITCH_SCRIPT", CAMINHO_ROTEIRO_TROCA_MI300))
        self._trava = threading.Lock()
        self._ultima_unit_troca: str | None = None
        self._ultimo_proc: subprocess.Popen[Any] | None = None

    def _ler_arquivo_troca(self) -> dict[str, Any] | None:
        if not self._caminho_estado.is_file():
            return None
        try:
            dados = json.loads(self._caminho_estado.read_text(encoding="utf-8"))
            return dados if isinstance(dados, dict) else None
        except (OSError, ValueError):
            return None

    def _gravar_estado_troca(self, dados: dict[str, Any]) -> None:
        self._caminho_estado.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._caminho_estado.with_name(f".{self._caminho_estado.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self._caminho_estado)

    @staticmethod
    def _estado_disco_expirado(dados: dict[str, Any]) -> bool:
        ts_raw = dados.get("atualizado_em")
        if not isinstance(ts_raw, str) or not ts_raw.strip():
            return False
        try:
            ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            idade = (datetime.now(timezone.utc) - ts).total_seconds()
            return idade > EXPIRACAO_TROCA_S
        except ValueError:
            return False

    @staticmethod
    def _unit_systemd_ativa(unit_name: str | None) -> bool | None:
        if not unit_name or not Path("/usr/bin/systemctl").is_file():
            return None
        try:
            res = subprocess.run(
                ["/usr/bin/systemctl", "is-active", unit_name],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            estado = (res.stdout or "").strip()
            return estado in ("active", "activating")
        except (OSError, subprocess.SubprocessError):
            return None

    def _troca_em_andamento_real(self) -> bool:
        """Verifica em disco e no processo/unit systemd se uma troca está de fato rodando.

        @return True somente quando há troca real em curso (nunca trava em booleano zumbi de memória).
        @llmdoc Corrige falso HTTP 409 após falha rápida da unit transitória `systemd-run`.
        """
        unit_ativa = self._unit_systemd_ativa(self._ultima_unit_troca)
        if unit_ativa is True:
            return True
        if self._ultimo_proc is not None and self._ultimo_proc.poll() is None:
            return True

        dados = self._ler_arquivo_troca()
        if dados is None or not bool(dados.get("em_andamento")):
            return False
        if self._estado_disco_expirado(dados):
            return False
        # Se lançamos uma unit systemd e ela já terminou sem limpar o arquivo, não travar em 409.
        if unit_ativa is False:
            return False
        return True

    def montar_comando_troca(
        self,
        modelo: str,
        perfil: str = "8x262144",
        *,
        rotulo: str | None = None,
    ) -> tuple[list[str], str, dict[str, Any]]:
        """Monta o comando completo e autocontido de `model_switcher.py` com todos os argumentos explícitos.

        @param modelo ID canônico do modelo (`Qwen3.8-Flash-Next` ou `Qwen4-35B-A3B`).
        @param perfil Perfil `<vagas>x<contexto>` (ex.: `8x262144`).
        @param rotulo Rótulo único opcional (gerado automaticamente se omitido).
        @return Tupla `(argv_switcher, rotulo, metadados_troca)`.
        @throws ErroTrocaModelo Se modelo ou perfil forem inválidos.
        @llmdoc Passa explicitamente `--vagas`, `--contexto`, `--rotulo` e todos os caminhos/units `REDLINE_*`
                para que `systemd-run --collect` funcione no ambiente limpo do PID 1 sem herdar env do HTTP.
        """
        meta = _MODELOS_POR_ID.get(modelo)
        if meta is None:
            validos = ", ".join(_MODELOS_POR_ID.keys())
            raise ErroTrocaModelo(f"Unsupported model '{modelo}'. Available: {validos}.", 400)
        perfis_por_id = {p["id"]: p for p in meta["perfis"]}
        pf = perfis_por_id.get(perfil)
        if pf is None:
            raise ErroTrocaModelo(
                f"Unsupported profile '{perfil}' for {modelo}. Available: {', '.join(perfis_por_id)}.",
                400,
            )

        rotulo_final = (rotulo or "").strip() or (
            f"switch-{meta['familia']}-{pf['id']}-{int(time.time())}"
        )
        models_dir = Path(os.environ.get("REDLINE_MODELS_DIR", "/srv/redline/models"))
        pasta_modelo = models_dir / meta["pasta_slug"]
        pasta_core = os.environ.get("REDLINE_BUILD_DIR", "/opt/redline/build/gfx942")
        caminho_socket = os.environ.get("REDLINE_SOCKET_PATH", "/run/redline/worker-mi300.sock")
        caminho_config = os.environ.get("REDLINE_CONFIG_PATH", "/etc/redline/config.json")
        caminho_env = os.environ.get("REDLINE_WORKER_ENV_PATH", "/etc/redline/worker.env")
        unidade_worker = os.environ.get("REDLINE_WORKER_UNIT", "redline-worker.service")
        unidade_http = os.environ.get("REDLINE_HTTP_UNIT", "redline-server.service")

        argv_switcher = [
            sys.executable,
            str(self._caminho_roteiro),
            "--modelo", modelo,
            "--vagas", str(pf["vagas"]),
            "--contexto", str(pf["contexto"]),
            "--producao", str(pf["producao"]),
            "--rotulo", rotulo_final,
            "--pasta-modelo", str(pasta_modelo),
            "--pasta-core", str(pasta_core),
            "--socket", str(caminho_socket),
            "--estado-arquivo", str(self._caminho_estado),
            "--config-arquivo", str(caminho_config),
            "--env-arquivo", str(caminho_env),
            "--unidade-worker", str(unidade_worker),
            "--unidade-http", str(unidade_http),
        ]
        info = {
            "em_andamento": True,
            "fase": "preparando_config",
            "modelo": modelo,
            "producao": pf["producao"],
            "perfil": pf["id"],
            "perfil_rotulo": pf["rotulo"],
            "rotulo": rotulo_final,
            "erro": None,
            "atualizado_em": _agora_iso(),
        }
        return argv_switcher, rotulo_final, info

    def perfil_ativo(self, estado_motor: dict | None, somente_cache: bool = False) -> dict[str, Any]:
        """Derive the active `slots x context` profile dictionary from `estado_motor`.

        @param estado_motor Engine state dict (may be None).
        @param somente_cache Compatibility flag (ignored; pure in-memory inspection).
        @return Dictionary with `id`, `vagas`, `contexto`, `rotulo`, `producao`, `catalogado`, `casado_por_dll`.
        @llmdoc Usado por `/api/estado`, `/api/modelos` e `/api/modelo/troca`.
        """
        _ = somente_cache
        estado = estado_motor if isinstance(estado_motor, dict) else {}
        modelo_id = id_modelo_ativo(estado)
        ma = estado.get("modelo_ativo") if isinstance(estado.get("modelo_ativo"), dict) else {}
        cache = ma.get("cache_radix") if isinstance(ma.get("cache_radix"), dict) else {}

        vagas_raw = ma.get("vagas") or cache.get("vagas") or estado.get("vagas") or 8
        ctx_raw = ma.get("contexto_max") or ma.get("contexto_maximo") or cache.get("contexto_max") or 262144
        try:
            vagas = int(vagas_raw)
        except (TypeError, ValueError):
            vagas = 8
        try:
            contexto = int(ctx_raw)
        except (TypeError, ValueError):
            contexto = 262144

        perfil_id = f"{vagas}x{contexto}"
        meta_modelo = _MODELOS_POR_ID.get(modelo_id)
        if meta_modelo is not None:
            for item in meta_modelo["perfis"]:
                if item["id"] == perfil_id:
                    return {
                        "id": item["id"],
                        "vagas": item["vagas"],
                        "contexto": item["contexto"],
                        "rotulo": item["rotulo"],
                        "producao": item["producao"],
                        "catalogado": True,
                        "casado_por_dll": False,
                    }

        prod_prefix = meta_modelo["producao"] if meta_modelo is not None else "MI300X-REDLINE"
        return {
            "id": perfil_id,
            "vagas": vagas,
            "contexto": contexto,
            "rotulo": _formatar_rotulo_perfil(vagas, contexto),
            "producao": f"{prod_prefix}-{vagas}X{contexto // 1024}K",
            "catalogado": False,
            "casado_por_dll": False,
        }

    def dica_contexto(self, estado_motor: dict | None, tokens_necessarios: int) -> str:
        """Return an actionable hint when a request exceeds the active context window.

        @param estado_motor Engine state dictionary.
        @param tokens_necessarios Total prompt + output tokens requested.
        @return English hint string suggesting a larger supported profile, or empty string.
        @llmdoc Ligado em `ServidorREDLINE.__init__` via `motor.definir_dica_contexto`.
        """
        if not isinstance(tokens_necessarios, int) or tokens_necessarios <= 0:
            return ""
        perfil = self.perfil_ativo(estado_motor)
        if tokens_necessarios <= perfil["contexto"]:
            return ""
        if tokens_necessarios <= 1048576:
            return (
                "Switch to Qwen4-35B-A3B profile 4x1048576 or 1x1048576 "
                "(up to 1,048,576 native context tokens on MI300X)."
            )
        return "Maximum supported native context on MI300X is 1,048,576 tokens (Qwen4-35B-A3B)."

    def estado_atual(self) -> dict[str, Any]:
        """Return raw persisted switch state or idle default."""
        with self._trava:
            dados = self._ler_arquivo_troca()
            if dados is not None:
                return dados
            return {
                "em_andamento": False,
                "fase": "concluido",
                "erro": None,
                "atualizado_em": _agora_iso(),
            }

    def estado_troca_vivo(self, estado_motor: dict, perfil_ativo_atual: str | None) -> dict[str, Any]:
        """Reconcile persisted switch state against the live engine state.

        @param estado_motor Live dictionary from `motor.estado()`.
        @param perfil_ativo_atual Active profile id (e.g. `"8x262144"`).
        @return Reconciled switch status dictionary.
        @llmdoc Usado por `/api/estado`, `/api/modelos` e `/api/modelo/troca`.
        """
        modelo_vivo = id_modelo_ativo(estado_motor)
        perfil = self.perfil_ativo(estado_motor)
        perfil_id = perfil_ativo_atual or perfil["id"]
        saudavel = motor_saudavel(estado_motor) if isinstance(estado_motor, dict) else True

        dados = self._ler_arquivo_troca()
        if dados is not None:
            em_and = bool(dados.get("em_andamento"))
            fase = str(dados.get("fase") or "concluido")
            alvo_modelo = dados.get("modelo") or modelo_vivo
            alvo_perfil = dados.get("perfil") or perfil_id
            if em_and and alvo_modelo == modelo_vivo and alvo_perfil == perfil_id:
                if saudavel:
                    em_and = False
                    fase = "concluido"
                else:
                    fase = "aguardando_saude"
            return {
                "em_andamento": em_and,
                "fase": fase,
                "modelo": alvo_modelo,
                "producao": dados.get("producao") or perfil["producao"],
                "perfil": alvo_perfil,
                "perfil_rotulo": dados.get("perfil_rotulo") or perfil["rotulo"],
                "rotulo": dados.get("rotulo"),
                "erro": dados.get("erro"),
                "atualizado_em": dados.get("atualizado_em") or _agora_iso(),
            }

        return {
            "em_andamento": False,
            "fase": "concluido" if saudavel else "aguardando_saude",
            "modelo": modelo_vivo,
            "producao": perfil["producao"],
            "perfil": perfil_id,
            "perfil_rotulo": perfil["rotulo"],
            "rotulo": None,
            "erro": None,
            "atualizado_em": _agora_iso(),
        }

    def estado_publico(self, estado_motor: dict) -> dict[str, Any]:
        """Enrich `motor.estado()` with `perfil_ativo` and `troca_modelo` for `/api/estado` and SSE.

        @param estado_motor Dictionary from `motor.estado()`.
        @return Copy of `estado_motor` enriched with `perfil_ativo` and `troca_modelo`.
        @llmdoc Contrato de `GET /api/estado` e `GET /api/metricas`.
        """
        base = dict(estado_motor) if isinstance(estado_motor, dict) else {}
        perfil = self.perfil_ativo(base)
        base["perfil_ativo"] = perfil
        base["troca_modelo"] = self.estado_troca_vivo(base, perfil["id"])
        return base

    def catalogo_api(self, estado_motor: dict) -> dict[str, Any]:
        """Build the full `/api/modelos` response for the dashboard and model switcher UI.

        @param estado_motor Dictionary from `motor.estado()`.
        @return Dictionary with `modelo_ativo`, `perfil_ativo`, `modelos`, `troca`, `troca_habilitada`.
        @llmdoc Mantém compatibilidade total com `redline/server/ui/dashboard/dashboard.js` e `modal.js`.
        """
        estado = estado_motor if isinstance(estado_motor, dict) else {}
        modelo_vivo = id_modelo_ativo(estado)
        perfil_vivo = self.perfil_ativo(estado)
        troca = self.estado_troca_vivo(estado, perfil_vivo["id"])
        troca_habilitada = self._caminho_roteiro.is_file()

        modelos_lista: list[dict[str, Any]] = []
        for meta in MODELOS_CATALOGO:
            eh_ativo = meta["id"] == modelo_vivo
            perfis_out = []
            for pf in meta["perfis"]:
                perfis_out.append({
                    "id": pf["id"],
                    "vagas": pf["vagas"],
                    "contexto": pf["contexto"],
                    "rotulo": pf["rotulo"],
                    "producao": pf["producao"],
                    "lado": "mi300x",
                    "trocavel": troca_habilitada,
                    "em_prova": False,
                    "padrao": pf["padrao"],
                    "ativo": eh_ativo and pf["id"] == perfil_vivo["id"],
                })
            item: dict[str, Any] = {
                "id": meta["id"],
                "nome": meta["nome"],
                "familia": meta["familia"],
                "owned_by": meta["owned_by"],
                "producao": meta["producao"],
                "berco": meta["berco"],
                "descricao": meta["descricao"],
                "ativo": eh_ativo,
                "disponivel": True,
                "camadas": meta["camadas"],
                "oculto": meta["oculto"],
                "especialistas": meta["especialistas"],
                "top_k": meta["top_k"],
                "contexto_max": perfil_vivo["contexto"] if eh_ativo else meta["contexto_max"],
                "contexto_maximo": perfil_vivo["contexto"] if eh_ativo else meta["contexto_max"],
                "vagas": perfil_vivo["vagas"] if eh_ativo else meta["vagas_padrao"],
                "gdn_mxfp4": False,
                "gdn_mxfp4_modo": 0,
                "alvo": "gfx942",
                "arquitetura": "CDNA3 MI300X",
                "sistema_operacional": "linux",
                "vram_gb": 192,
                "memoria": "192 GB HBM3",
                "precisao": "FP8 E4M3FNUZ",
                "precisao_cabeca_embed": "BF16",
                "perfis": perfis_out,
                "perfil_ativo": perfil_vivo["id"] if eh_ativo else None,
                "perfis_indisponiveis": [],
            }
            if eh_ativo and isinstance(estado.get("modelo_ativo"), dict):
                item["modelo_ativo"] = estado["modelo_ativo"]
            modelos_lista.append(item)

        return {
            "modelo_ativo": modelo_vivo,
            "perfil_ativo": perfil_vivo,
            "modelos": modelos_lista,
            "troca": troca,
            "troca_habilitada": troca_habilitada,
        }

    def listar_catalogo(self) -> list[dict[str, Any]]:
        """Return compact catalog metadata list."""
        return [
            {
                "id": m["id"],
                "name": m["nome"],
                "target": "gfx942",
                "profiles": [
                    {"id": p["id"], "slots": p["vagas"], "context": p["contexto"], "switchable": True}
                    for p in m["perfis"]
                ],
            }
            for m in MODELOS_CATALOGO
        ]

    def listar_modelos_openai(self, estado: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Return OpenAI `/v1/models` list with the active model first."""
        ativo = id_modelo_ativo(estado or {})
        itens = []
        ids = [m["id"] for m in MODELOS_CATALOGO]
        if ativo not in ids:
            ids.insert(0, ativo)
        else:
            ids.remove(ativo)
            ids.insert(0, ativo)
        for mid in ids:
            itens.append({"id": mid, "object": "model", "created": 1765584000, "owned_by": "qwen", "ativo": mid == ativo})
        return itens

    def solicitar_troca(self, corpo: Any, motor_ou_estado: Any) -> tuple[int, dict[str, Any]]:
        """Validate and launch a live MI300X model/profile switch for `POST /api/modelo/trocar`.

        @param corpo Parsed JSON body (`{"modelo": ..., "perfil"?: ...}`).
        @param motor_ou_estado Active engine instance or state dict.
        @return Tuple `(http_status, response_dict)` (`200` if already active, `202` when started).
        @throws ErroTrocaModelo On invalid payload, active requests, or missing switcher script.
        @llmdoc Dispara `model_switcher.py` via `systemd-run --collect` para sobreviver ao reinício do HTTP.
        """
        if not isinstance(corpo, dict):
            raise ErroTrocaModelo("Request body must be a JSON object with 'modelo'.", 400)
        modelo = str(corpo.get("modelo") or "").strip()
        if not modelo or modelo not in _MODELOS_POR_ID:
            validos = ", ".join(_MODELOS_POR_ID.keys())
            raise ErroTrocaModelo(f"Unsupported model '{modelo}'. Available: {validos}.", 400)

        meta = _MODELOS_POR_ID[modelo]
        perfil_req = str(corpo.get("perfil") or meta["perfis"][0]["id"]).strip()
        perfis_validos = {p["id"]: p for p in meta["perfis"]}
        if perfil_req not in perfis_validos:
            raise ErroTrocaModelo(
                f"Unsupported profile '{perfil_req}' for {modelo}. Available: {', '.join(perfis_validos)}.",
                400,
            )

        estado = motor_ou_estado.estado() if hasattr(motor_ou_estado, "estado") else (motor_ou_estado or {})
        modelo_vivo = id_modelo_ativo(estado)
        perfil_vivo = self.perfil_ativo(estado)
        if modelo == modelo_vivo and perfil_req == perfil_vivo["id"] and motor_saudavel(estado):
            return 200, {
                "ja_ativo": True,
                "modelo": modelo_vivo,
                "perfil": perfil_vivo["id"],
                "troca": self.estado_troca_vivo(estado, perfil_vivo["id"]),
            }

        if int(estado.get("em_curso") or 0) > 0 or int(estado.get("fila") or 0) > 0:
            raise ErroTrocaModelo("Cannot switch models while requests are active or queued.", 409)

        troca_resp = self.iniciar_troca(modelo, perfil_req)
        return 202, {"aceito": True, "modelo": modelo, "perfil": perfil_req, "troca": troca_resp}

    def iniciar_troca(self, modelo: str, perfil: str = "8x262144", callback_fim: Callable[[], None] | None = None) -> dict[str, Any]:
        """Launch `model_switcher.py` out-of-band (via `systemd-run --collect` when available).

        @param modelo Target model ID (`Qwen3.8-Flash-Next` or `Qwen4-35B-A3B`).
        @param perfil Target profile `<slots>x<context>` (default `"8x262144"`).
        @param callback_fim Optional callback invoked after scheduling the switch.
        @return Initial persisted switch state dictionary.
        @throws ErroTrocaModelo On active switch (`409`), missing script (`503`), or launch error (`500`).
        @llmdoc Sem trava zumbi em memória: reconcilia estado real em disco + unit systemd e limpa
                imediatamente em caso de falha de lançamento.
        """
        with self._trava:
            if self._troca_em_andamento_real():
                raise ErroTrocaModelo("A model switch is already in progress.", 409)
            roteiro = self._caminho_roteiro
            if not roteiro.is_file():
                raise ErroTrocaModelo(f"Switcher script not found: {roteiro}", 503)

            argv_switcher, _rotulo, estado_inicial = self.montar_comando_troca(modelo, perfil)
            unit_name = f"redline-model-switch-{int(time.time())}"
            systemd_run = Path("/usr/bin/systemd-run")
            usando_systemd = systemd_run.is_file()
            if usando_systemd:
                cmd = [
                    str(systemd_run),
                    "--collect",
                    "--no-block",
                    f"--unit={unit_name}",
                    "--",
                    *argv_switcher,
                ]
            else:
                cmd = argv_switcher

            try:
                self._gravar_estado_troca(estado_inicial)
            except OSError:
                pass

            try:
                if usando_systemd:
                    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0)
                    if res.returncode != 0:
                        detalhe = (res.stderr or res.stdout or f"exit={res.returncode}").strip()
                        raise RuntimeError(f"systemd-run failed: {detalhe}")
                    self._ultima_unit_troca = unit_name
                    self._ultimo_proc = None
                else:
                    self._ultimo_proc = subprocess.Popen(cmd)
                    self._ultima_unit_troca = None
            except Exception as erro:
                estado_erro = dict(estado_inicial)
                estado_erro["em_andamento"] = False
                estado_erro["fase"] = "erro"
                estado_erro["erro"] = str(erro)
                estado_erro["atualizado_em"] = _agora_iso()
                self._ultima_unit_troca = None
                self._ultimo_proc = None
                try:
                    self._gravar_estado_troca(estado_erro)
                except OSError:
                    pass
                raise ErroTrocaModelo(f"Failed to launch model switcher: {erro}", 500) from erro

        if callback_fim is not None:
            callback_fim()
        return estado_inicial
