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

from ..backend.base import valor_publico_en


CAMINHO_ESTADO_TROCA_MI300 = os.environ.get("REDLINE_SWITCH_STATE_PATH", "/var/lib/redline/model-switch-state.json")
CAMINHO_ROTEIRO_TROCA_MI300 = os.environ.get("REDLINE_SWITCH_SCRIPT", "/opt/redline/redline/tools/model_switcher.py")
EXPIRACAO_TROCA_S = 600.0
MODELO_LEGADO = "legacy-retired"

# Chaves que o arquivo de estado da troca usava antes da API em inglês -> chave atual. O arquivo persiste entre
# versões (uma troca iniciada pela versão anterior pode ser lida pela nova), então a leitura aceita as duas formas.
CHAVES_ESTADO_TROCA_LEGADAS = {
    "em_andamento": "in_progress",
    "fase": "phase",
    "modelo": "model",
    "producao": "production",
    "perfil": "profile",
    "perfil_rotulo": "profile_label",
    "rotulo": "label",
    "erro": "error",
    "atualizado_em": "updated_at",
}

MODELOS_CATALOGO: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen3.8-Flash-Next",
        "nome": "Qwen3.8-Flash-Next",
        "pasta_slug": "qwen3.8-flash-next-fp8",
        "familia": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "producao": "MI300X-FLASH-NEXT-FP8",
        "berco": "MI300X-GFX942",
        "descricao": "48 layers · hidden 2560 · 512 experts top-10 · MI300X/MI350X · FP8 (BF16 head/embed)",
        "camadas": 48,
        "oculto": 2560,
        "especialistas": 512,
        "top_k": 10,
        "contexto_max": 262144,
        "vagas_padrao": 8,
        "alvos_suportados": ("gfx942", "gfx950"),
        "sos_obrigatorios": ("prefill.so", "flash_decode.so"),
        "arquivos_pesos_obrigatorios": ("config.json",),
        "multimodal": True,
        "precisao": None,
        "perfis": (
            {"id": "8x524288", "vagas": 8, "contexto": 524288, "rotulo": "8 slots × 524,288 tokens", "producao": "MI350X-FLASH-NEXT-FP8-8X512K", "padrao": False, "alvos": ("gfx950",)},
            {"id": "8x262144", "vagas": 8, "contexto": 262144, "rotulo": "8 slots × 262,144 tokens", "producao": "MI300X-FLASH-NEXT-FP8-8X262K", "padrao": True, "alvos": ("gfx942", "gfx950")},
            {"id": "4x262144", "vagas": 4, "contexto": 262144, "rotulo": "4 slots × 262,144 tokens", "producao": "MI300X-FLASH-NEXT-FP8-4X262K", "padrao": False, "alvos": ("gfx942", "gfx950")},
            {"id": "1x262144", "vagas": 1, "contexto": 262144, "rotulo": "1 slot × 262,144 tokens", "producao": "MI300X-FLASH-NEXT-FP8-1X262K", "padrao": False, "alvos": ("gfx942", "gfx950")},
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
        "descricao": "40 layers · hidden 2048 · 256 experts top-8 · MI300X/MI350X · FP8 (BF16 head/embed) · native 1M",
        "camadas": 40,
        "oculto": 2048,
        "especialistas": 256,
        "top_k": 8,
        "contexto_max": 262144,
        "vagas_padrao": 8,
        "alvos_suportados": ("gfx942", "gfx950"),
        "sos_obrigatorios": ("prefill.so", "qwen4_decode.so"),
        "arquivos_pesos_obrigatorios": ("config.json",),
        "multimodal": True,
        "precisao": None,
        "perfis": (
            {"id": "8x1048576", "vagas": 8, "contexto": 1048576, "rotulo": "8 slots × 1,048,576 tokens", "producao": "MI350X-QWEN4-35B-A3B-FP8-8X1M", "padrao": False, "alvos": ("gfx950",)},
            {"id": "8x262144", "vagas": 8, "contexto": 262144, "rotulo": "8 slots × 262,144 tokens", "producao": "MI300X-QWEN4-35B-A3B-FP8-8X262K", "padrao": True, "alvos": ("gfx942", "gfx950")},
            {"id": "4x1048576", "vagas": 4, "contexto": 1048576, "rotulo": "4 slots × 1,048,576 tokens", "producao": "MI300X-QWEN4-35B-A3B-FP8-4X1M", "padrao": False, "alvos": ("gfx942", "gfx950")},
            {"id": "1x1048576", "vagas": 1, "contexto": 1048576, "rotulo": "1 slot × 1,048,576 tokens", "producao": "MI300X-QWEN4-35B-A3B-FP8-1X1M", "padrao": False, "alvos": ("gfx942", "gfx950")},
        ),
    },
    {
        "id": "Mistral5-Flash-422B",
        "nome": "Mistral5-Flash-422B",
        "pasta_slug": "mistral5-flash-mxfp4",
        "familia": "mistral5-flash-422b",
        "owned_by": "mistralai",
        "producao": "MI350X-MISTRAL5-FLASH-422B-MXFP4",
        "berco": "MI350X-GFX950",
        "descricao": "52 hybrid blocks (40 GDP + 12 DSA) · hidden 5632 · 512 MXFP4 experts top-10 · MI350X gfx950 · native MXFP4/BF16 · 288 GB HBM3E · native 1M",
        "camadas": 52,
        "oculto": 5632,
        "especialistas": 512,
        "top_k": 10,
        "contexto_max": 1048576,
        "vagas_padrao": 8,
        "alvos_suportados": ("gfx950",),
        "sos_obrigatorios": ("mistral5.so",),
        "arquivos_pesos_obrigatorios": ("params.json", "tekken.json"),
        "multimodal": False,
        "precisao": "MXFP4",
        "alvo_padrao": "gfx950",
        "arquitetura_padrao": "CDNA4 MI350X",
        "vram_gb_padrao": 288,
        "memoria_padrao": "288 GB HBM3E",
        "perfis": (
            {"id": "8x1048576", "vagas": 8, "contexto": 1048576, "rotulo": "8 slots × 1,048,576 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-8X1M", "padrao": True, "alvos": ("gfx950",)},
            {"id": "8x524288", "vagas": 8, "contexto": 524288, "rotulo": "8 slots × 524,288 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-8X512K", "padrao": False, "alvos": ("gfx950",)},
            {"id": "8x262144", "vagas": 8, "contexto": 262144, "rotulo": "8 slots × 262,144 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-8X262K", "padrao": False, "alvos": ("gfx950",)},
            {"id": "8x131072", "vagas": 8, "contexto": 131072, "rotulo": "8 slots × 131,072 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-8X131K", "padrao": False, "alvos": ("gfx950",)},
            {"id": "4x1048576", "vagas": 4, "contexto": 1048576, "rotulo": "4 slots × 1,048,576 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-4X1M", "padrao": False, "alvos": ("gfx950",)},
            {"id": "4x524288", "vagas": 4, "contexto": 524288, "rotulo": "4 slots × 524,288 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-4X512K", "padrao": False, "alvos": ("gfx950",)},
            {"id": "4x262144", "vagas": 4, "contexto": 262144, "rotulo": "4 slots × 262,144 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-4X262K", "padrao": False, "alvos": ("gfx950",)},
            {"id": "1x1048576", "vagas": 1, "contexto": 1048576, "rotulo": "1 slot × 1,048,576 tokens", "producao": "MI350X-MISTRAL5-FLASH-422B-1X1M", "padrao": False, "alvos": ("gfx950",)},
        ),
    },
)

_MODELOS_POR_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in MODELOS_CATALOGO}
_RAIZ_REPO = Path(__file__).resolve().parents[3]


def _perfil_padrao_modelo(meta: dict[str, Any]) -> dict[str, Any]:
    """Retorna o perfil marcado com `padrao=True` (ou `perfis[0]` apenas se nenhum tiver `padrao=True`).

    @param meta Entrada do modelo em `MODELOS_CATALOGO`.
    @return Dicionário do perfil padrão do modelo.
    @llmdoc Evita selecionar perfis exclusivos de MI350X (`8x524288` / `8x1048576`) quando o cliente omite `perfil`.
    """
    perfis = meta["perfis"]
    for pf in perfis:
        if pf.get("padrao"):
            return pf
    return perfis[0]


def _sos_obrigatorios_modelo(modelo: str | None) -> tuple[str, ...]:
    """Retorna a tupla de bibliotecas `.so` obrigatórias para um modelo do catálogo.

    @param modelo ID canônico do modelo ou `None`.
    @return Tupla de nomes de arquivos `.so` (vazia se o modelo não estiver catalogado).
    @llmdoc Fonte única usada pela resolução de `pasta_core` e pelos sinais `available`/`switchable`.
    """
    if not modelo:
        return ()
    meta = _MODELOS_POR_ID.get(modelo)
    if meta is None:
        return ()
    return tuple(meta.get("sos_obrigatorios") or ())


def _pasta_aponta_outra_arq(pasta: Path, alvo_gpu: str) -> bool:
    """Indica se um caminho de build referencia explicitamente outra arquitetura AMDGPU diferente de `alvo_gpu`.

    @param pasta Caminho configurado (ex.: `REDLINE_BUILD_DIR`).
    @param alvo_gpu Arquitetura detectada (`'gfx942'` ou `'gfx950'`).
    @return `True` se o caminho nomeia outra arquitetura suportada sem conter `alvo_gpu`.
    @llmdoc Impede que uma unit systemd legada (`REDLINE_BUILD_DIR=/opt/redline/build/gfx942`) sobrescreva
            cegamente a arquitetura detectada em um host `gfx950`.
    """
    from redline.engine.gpu_arch import ALVOS_GPU_SUPORTADOS

    outras = tuple(a for a in ALVOS_GPU_SUPORTADOS if a != alvo_gpu)
    partes = tuple(p.lower() for p in pasta.parts)
    nome = pasta.name.lower()
    if alvo_gpu in nome or alvo_gpu in partes:
        return False
    return any(a in nome or a in partes for a in outras)


def _tem_binarios_modelo(pasta: Path, modelo: str | None) -> bool:
    """Verifica se `pasta` contém todos os `.so` obrigatórios para `modelo` (ou algum `.so` se `modelo` for None).

    @param pasta Diretório candidato de binários compilados.
    @param modelo ID canônico do modelo ou `None`.
    @return `True` quando os binários requeridos existem como arquivos regulares em `pasta`.
    @llmdoc Usado por `resolver_pasta_core_modelo` e `catalogo_api`.
    """
    if not pasta.is_dir():
        return False
    sos = _sos_obrigatorios_modelo(modelo)
    if sos:
        return all((pasta / so).is_file() for so in sos)
    return any(pasta.glob("*.so"))


def resolver_pasta_core_modelo(modelo: str | None = None, *, alvo_gpu: str | None = None) -> Path:
    """Resolve o diretório de binários `.so` respeitando a arquitetura detectada e evitando `REDLINE_BUILD_DIR` obsoleto.

    @param modelo ID canônico do modelo opcional para conferir existência dos `.so` obrigatórios.
    @param alvo_gpu Arquitetura GPU já detectada (quando `None`, chama `detectar_alvo_gpu()`).
    @return Caminho da pasta de binários mais adequada para a arquitetura detectada.
    @llmdoc Se `REDLINE_BUILD_DIR` apontar para outra arquitetura (ex.: `gfx942` em host `gfx950`), nunca
            sobrescreve cegamente a arquitetura detectada: prioriza o diretório irmão/repositório/padrão de `alvo_gpu`
            que contenha os binários corretos. Se `REDLINE_BUILD_DIR` apontar para um diretório existente da mesma
            arquitetura sem o `.so` do modelo, prefere `<raiz>/build/<alvo>` ou `/opt/redline/build/<alvo>` se este
            possuir os binários.
    """
    from redline.engine.gpu_arch import detectar_alvo_gpu, pasta_core_padrao_gpu

    alvo = alvo_gpu or detectar_alvo_gpu()
    env_dir_raw = os.environ.get("REDLINE_BUILD_DIR", "").strip()

    candidatos_nativos: list[Path] = []
    if env_dir_raw:
        p_env = Path(env_dir_raw)
        if _pasta_aponta_outra_arq(p_env, alvo):
            candidatos_nativos.append(p_env.parent / alvo)
        else:
            candidatos_nativos.append(p_env / alvo)
            candidatos_nativos.append(p_env.parent / alvo)
    candidatos_nativos.extend(
        [
            _RAIZ_REPO / "build" / alvo,
            Path(f"/opt/redline/build/{alvo}"),
            Path(".") / "build" / alvo,
        ]
    )
    # Adiciona também pasta_core_padrao_gpu() se não apontar para outra arquitetura.
    padrao_gpu = pasta_core_padrao_gpu(_RAIZ_REPO)
    if not _pasta_aponta_outra_arq(padrao_gpu, alvo):
        candidatos_nativos.append(padrao_gpu)

    unicos_nativos: list[Path] = []
    vistos: set[str] = set()
    for c in candidatos_nativos:
        chave = str(c)
        if chave not in vistos:
            vistos.add(chave)
            unicos_nativos.append(c)

    if env_dir_raw:
        p_env = Path(env_dir_raw)
        if _pasta_aponta_outra_arq(p_env, alvo):
            for cand in unicos_nativos:
                if _tem_binarios_modelo(cand, modelo):
                    return cand
            for cand in unicos_nativos:
                if cand.is_dir():
                    return cand
            return p_env.parent / alvo if p_env.parent != p_env else Path(f"/opt/redline/build/{alvo}")
        if _tem_binarios_modelo(p_env, modelo):
            return p_env
        if p_env.is_dir():
            for cand in unicos_nativos:
                if cand != p_env and _tem_binarios_modelo(cand, modelo):
                    return cand
        return p_env

    for cand in unicos_nativos:
        if _tem_binarios_modelo(cand, modelo):
            return cand
    for cand in unicos_nativos:
        if cand.is_dir():
            return cand
    return Path(f"/opt/redline/build/{alvo}")


def _metadados_hardware_modelo(meta: dict[str, Any], gpu_info: dict[str, Any]) -> dict[str, Any]:
    """Deriva `target`, `architecture`, `vram_gb`, `memory` e `precision` para um modelo específico do catálogo.

    @param meta Entrada do modelo em `MODELOS_CATALOGO`.
    @param gpu_info Metadados retornados por `info_gpu_alvo()`.
    @return Dicionário com `target`, `architecture`, `vram_gb`, `memory` e `precision` próprios do modelo.
    @llmdoc Nunca copia campos do modelo ativo para os demais modelos: `Mistral5-Flash-422B` sempre reporta
            `gfx950`, `CDNA4 MI350X`, `288 GB HBM3E` e `MXFP4`, enquanto modelos FP8 multi-alvo seguem a GPU ativa.
    """
    alvos = tuple(meta.get("alvos_suportados") or ("gfx942", "gfx950"))
    if len(alvos) == 1:
        alvo_m = alvos[0]
        if alvo_m == "gfx950":
            target = "gfx950"
            architecture = str(meta.get("arquitetura_padrao") or "CDNA4 MI350X")
            vram_gb = int(meta.get("vram_gb_padrao") or 288)
            memory = str(meta.get("memoria_padrao") or f"{vram_gb} GB HBM3E")
            fp8_alvo = "FP8 E4M3FN"
        else:
            target = alvo_m
            architecture = str(meta.get("arquitetura_padrao") or "CDNA3 MI300X")
            vram_gb = int(meta.get("vram_gb_padrao") or 192)
            memory = str(meta.get("memoria_padrao") or f"{vram_gb} GB HBM3")
            fp8_alvo = "FP8 E4M3FNUZ"
    else:
        target = str(gpu_info["alvo"])
        architecture = str(gpu_info["arquitetura"])
        vram_gb = int(gpu_info["vram_gb"])
        memory = f"{vram_gb} GB HBM3E" if target == "gfx950" else f"{vram_gb} GB HBM3"
        fp8_alvo = str(gpu_info["precisao_fp8"])

    precision = str(meta["precisao"]) if meta.get("precisao") else fp8_alvo
    return {
        "target": target,
        "architecture": architecture,
        "vram_gb": vram_gb,
        "memory": memory,
        "precision": precision,
    }


def _agora_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def normalizar_estado_troca(dados: dict[str, Any]) -> dict[str, Any]:
    """Converte o estado da troca gravado com as chaves antigas (em português) para as chaves atuais.

    @param dados Conteúdo do arquivo de estado da troca.
    @return Cópia com as chaves de `CHAVES_ESTADO_TROCA_LEGADAS` trocadas pelas atuais; a chave atual, se já existir,
            vence a antiga.
    @llmdoc Ponto único de compatibilidade com o arquivo escrito por versões anteriores de `model_switcher.py`.
    """
    normal = dict(dados)
    for antiga, nova in CHAVES_ESTADO_TROCA_LEGADAS.items():
        if antiga in normal:
            valor = normal.pop(antiga)
            normal.setdefault(nova, valor)
    return normal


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
    return estado_motor.get("state") != "erro"


def estado_motor_publico(estado: dict[str, Any]) -> dict[str, Any]:
    """Traduz para os valores públicos (inglês) os valores enumerados de um `estado()` do motor.

    @param estado Dicionário de `motor.estado()` (ou já enriquecido por `estado_publico`), com os valores internos.
    @return Cópia com `state`, `sequences[].state`, `prefix_cache.mode` e `real_engine.session` em inglês
            (`valor_publico_en`); os demais campos e o dicionário recebido ficam intactos.
    @llmdoc Só para a saída (`/api/estado`, SSE `/api/metricas`); quem compara o estado (por exemplo `motor_saudavel`)
            lê o dicionário interno antes desta tradução.
    """
    publico = dict(estado)
    if "state" in publico:
        publico["state"] = valor_publico_en("estado_motor", publico["state"])
    if isinstance(publico.get("sequences"), list):
        publico["sequences"] = [
            dict(item, state=valor_publico_en("estado_motor", item["state"]))
            if isinstance(item, dict) and "state" in item else item
            for item in publico["sequences"]
        ]
    if isinstance(publico.get("prefix_cache"), dict) and "mode" in publico["prefix_cache"]:
        publico["prefix_cache"] = dict(publico["prefix_cache"],
                                       mode=valor_publico_en("modo_cache_prefixo", publico["prefix_cache"]["mode"]))
    if isinstance(publico.get("real_engine"), dict) and "session" in publico["real_engine"]:
        publico["real_engine"] = dict(publico["real_engine"],
                                      session=valor_publico_en("sessao_motor_real", publico["real_engine"]["session"]))
    return publico


def modo_gdn_mxfp4_do_estado(estado: Any) -> int:
    """REDLINE on MI300X is 100% lossless FP8/BF16 (always 0; no lossy 4-bit GDN mode).

    @param estado Engine state dictionary.
    @return Always `0`.
    @throws ValueError If an invalid non-zero lossy mode is reported.
    @llmdoc Garante contrato lossless na MI300X.
    """
    if isinstance(estado, dict) and estado.get("gdn_mxfp4_mode") not in (None, 0):
        raise ValueError(f"REDLINE MI300X is lossless-only; unsupported gdn_mxfp4_mode={estado.get('gdn_mxfp4_mode')!r}")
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
        ma = estado.get("active_model")
        if isinstance(ma, dict) and ma.get("id") and str(ma["id"]).lower() not in ("redline", MODELO_LEGADO):
            return str(ma["id"])
        if estado.get("model") and str(estado["model"]).lower() not in ("redline", MODELO_LEGADO):
            return str(estado["model"])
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
            return normalizar_estado_troca(dados) if isinstance(dados, dict) else None
        except (OSError, ValueError):
            return None

    def _gravar_estado_troca(self, dados: dict[str, Any]) -> None:
        self._caminho_estado.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._caminho_estado.with_name(f".{self._caminho_estado.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self._caminho_estado)

    @staticmethod
    def _estado_disco_expirado(dados: dict[str, Any]) -> bool:
        ts_raw = dados.get("updated_at")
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
        if dados is None or not bool(dados.get("in_progress")):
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
        perfil: str | None = None,
        *,
        rotulo: str | None = None,
    ) -> tuple[list[str], str, dict[str, Any]]:
        """Monta o comando completo e autocontido de `model_switcher.py` com todos os argumentos explícitos.

        @param modelo ID canônico do modelo (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` ou `Mistral5-Flash-422B`).
        @param perfil Perfil `<vagas>x<contexto>` (quando omitido, seleciona o perfil com `padrao=True`).
        @param rotulo Rótulo único opcional (gerado automaticamente se omitido).
        @return Tupla `(argv_switcher, rotulo, metadados_troca)`.
        @throws ErroTrocaModelo Se modelo ou perfil forem inválidos.
        @llmdoc Passa explicitamente `--vagas`, `--contexto`, `--rotulo` e todos os caminhos/units `REDLINE_*`
                para que `systemd-run --collect` funcione no ambiente limpo do PID 1 sem herdar env do HTTP,
                resolvendo `pasta_core` pela arquitetura GPU detectada (`resolver_pasta_core_modelo`).
        """
        meta = _MODELOS_POR_ID.get(modelo)
        if meta is None:
            validos = ", ".join(_MODELOS_POR_ID.keys())
            raise ErroTrocaModelo(f"Unsupported model '{modelo}'. Available: {validos}.", 400)
        perfil_alvo = str(perfil or "").strip() or _perfil_padrao_modelo(meta)["id"]
        perfis_por_id = {p["id"]: p for p in meta["perfis"]}
        pf = perfis_por_id.get(perfil_alvo)
        if pf is None:
            raise ErroTrocaModelo(
                f"Unsupported profile '{perfil_alvo}' for {modelo}. Available: {', '.join(perfis_por_id)}.",
                400,
            )

        rotulo_final = (rotulo or "").strip() or (
            f"switch-{meta['familia']}-{pf['id']}-{int(time.time())}"
        )
        from redline.engine.gpu_arch import info_gpu_alvo

        gpu_info = info_gpu_alvo()
        models_dir = Path(os.environ.get("REDLINE_MODELS_DIR", "/srv/redline/models"))
        pasta_modelo = models_dir / meta["pasta_slug"]
        pasta_core = str(resolver_pasta_core_modelo(modelo, alvo_gpu=gpu_info["alvo"]))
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
            "in_progress": True,
            "phase": "preparando_config",
            "model": modelo,
            "production": pf["producao"],
            "profile": pf["id"],
            "profile_label": pf["rotulo"],
            "label": rotulo_final,
            "error": None,
            "updated_at": _agora_iso(),
        }
        return argv_switcher, rotulo_final, info

    def perfil_ativo(self, estado_motor: dict | None, somente_cache: bool = False) -> dict[str, Any]:
        """Derive the active `slots x context` profile dictionary from `estado_motor`.

        @param estado_motor Engine state dict (may be None).
        @param somente_cache Compatibility flag (ignored; pure in-memory inspection).
        @return Dictionary with `id`, `slots`, `context`, `label`, `production`, `cataloged`, `matched_by_dll`.
        @llmdoc Usado por `/api/estado`, `/api/modelos` e `/api/modelo/troca`.
        """
        _ = somente_cache
        estado = estado_motor if isinstance(estado_motor, dict) else {}
        modelo_id = id_modelo_ativo(estado)
        ma = estado.get("active_model") if isinstance(estado.get("active_model"), dict) else {}
        cache = ma.get("radix_cache") if isinstance(ma.get("radix_cache"), dict) else {}

        vagas_raw = ma.get("slots") or cache.get("slots") or estado.get("slots") or 8
        ctx_raw = ma.get("max_context") or ma.get("maximum_context") or cache.get("max_context") or 262144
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
                        "slots": item["vagas"],
                        "context": item["contexto"],
                        "label": item["rotulo"],
                        "production": item["producao"],
                        "cataloged": True,
                        "matched_by_dll": False,
                    }

        prod_prefix = meta_modelo["producao"] if meta_modelo is not None else "MI300X-REDLINE"
        return {
            "id": perfil_id,
            "slots": vagas,
            "context": contexto,
            "label": _formatar_rotulo_perfil(vagas, contexto),
            "production": f"{prod_prefix}-{vagas}X{contexto // 1024}K",
            "cataloged": False,
            "matched_by_dll": False,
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
        if tokens_necessarios <= perfil["context"]:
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
                "in_progress": False,
                "phase": "concluido",
                "error": None,
                "updated_at": _agora_iso(),
            }

    def estado_troca_vivo(self, estado_motor: dict, perfil_ativo_atual: str | None) -> dict[str, Any]:
        """Reconcile persisted switch state against the live engine state.

        @param estado_motor Live dictionary from `motor.estado()`.
        @param perfil_ativo_atual Active profile id (e.g. `"8x262144"`).
        @return Reconciled switch status dictionary, with `phase` already in its public (English) value
                (`valor_publico_en("fase_troca", ...)`).
        @llmdoc Usado por `/api/estado`, `/api/modelos` e `/api/modelo/troca`; é só a vista pública da troca, então a
                fase interna (a do arquivo, em português) é comparada aqui dentro e traduzida no retorno.
        """
        modelo_vivo = id_modelo_ativo(estado_motor)
        perfil = self.perfil_ativo(estado_motor)
        perfil_id = perfil_ativo_atual or perfil["id"]
        saudavel = motor_saudavel(estado_motor) if isinstance(estado_motor, dict) else True

        dados = self._ler_arquivo_troca()
        if dados is not None:
            em_and = bool(dados.get("in_progress"))
            fase = str(dados.get("phase") or "concluido")
            alvo_modelo = dados.get("model") or modelo_vivo
            alvo_perfil = dados.get("profile") or perfil_id
            if em_and and alvo_modelo == modelo_vivo and alvo_perfil == perfil_id:
                if saudavel:
                    em_and = False
                    fase = "concluido"
                else:
                    fase = "aguardando_saude"
            return {
                "in_progress": em_and,
                "phase": valor_publico_en("fase_troca", fase),
                "model": alvo_modelo,
                "production": dados.get("production") or perfil["production"],
                "profile": alvo_perfil,
                "profile_label": dados.get("profile_label") or perfil["label"],
                "label": dados.get("label"),
                "error": dados.get("error"),
                "updated_at": dados.get("updated_at") or _agora_iso(),
            }

        return {
            "in_progress": False,
            "phase": valor_publico_en("fase_troca", "concluido" if saudavel else "aguardando_saude"),
            "model": modelo_vivo,
            "production": perfil["production"],
            "profile": perfil_id,
            "profile_label": perfil["label"],
            "label": None,
            "error": None,
            "updated_at": _agora_iso(),
        }

    def estado_publico(self, estado_motor: dict) -> dict[str, Any]:
        """Enrich `motor.estado()` with `active_profile` and `model_switch` for `/api/estado` and SSE.

        @param estado_motor Dictionary from `motor.estado()`.
        @return Copy of `estado_motor` enriched with `active_profile` and `model_switch`, with the enumerated values
                in English (`estado_motor_publico`).
        @llmdoc Contrato de `GET /api/estado` e `GET /api/metricas`. A troca é reconciliada com o estado interno (a
                saúde compara `state` em português) antes de os valores serem traduzidos.
        """
        base = dict(estado_motor) if isinstance(estado_motor, dict) else {}
        perfil = self.perfil_ativo(base)
        base["active_profile"] = perfil
        base["model_switch"] = self.estado_troca_vivo(base, perfil["id"])
        return estado_motor_publico(base)

    def catalogo_api(self, estado_motor: dict) -> dict[str, Any]:
        """Build the full `/api/modelos` response for the dashboard and model switcher UI.

        @param estado_motor Dictionary from `motor.estado()`.
        @return Dictionary with `active_model`, `active_profile`, `models`, `switch`, `switch_enabled`.
        @llmdoc Mantém compatibilidade total com `redline/server/ui/dashboard/dashboard.js` e `modal.js`,
                preenchendo `target`/`architecture`/`vram_gb`/`precision` por modelo e calculando
                `available`/`switchable` pela GPU detectada e existência dos `.so` obrigatórios.
        """
        from redline.engine.gpu_arch import info_gpu_alvo

        estado = estado_motor if isinstance(estado_motor, dict) else {}
        modelo_vivo = id_modelo_ativo(estado)
        perfil_vivo = self.perfil_ativo(estado)
        troca = self.estado_troca_vivo(estado, perfil_vivo["id"])
        troca_habilitada = self._caminho_roteiro.is_file()
        gpu_info = info_gpu_alvo()
        alvo_gpu = str(gpu_info["alvo"])

        modelos_lista: list[dict[str, Any]] = []
        for meta in MODELOS_CATALOGO:
            eh_ativo = meta["id"] == modelo_vivo
            alvos_modelo = tuple(meta.get("alvos_suportados") or ("gfx942", "gfx950"))
            arq_compativel_modelo = alvo_gpu in alvos_modelo
            pasta_core = resolver_pasta_core_modelo(meta["id"], alvo_gpu=alvo_gpu)
            sos_presentes = _tem_binarios_modelo(pasta_core, meta["id"])
            modelo_disponivel = bool(arq_compativel_modelo and sos_presentes)
            hw = _metadados_hardware_modelo(meta, gpu_info)

            perfis_out = []
            perfis_indisponiveis: list[str] = []
            for pf in meta["perfis"]:
                alvos_pf = tuple(pf.get("alvos") or alvos_modelo)
                arq_compativel_pf = alvo_gpu in alvos_pf
                pf_disponivel = bool(arq_compativel_pf and sos_presentes)
                pf_switchable = bool(troca_habilitada and pf_disponivel)
                if not pf_disponivel:
                    perfis_indisponiveis.append(pf["id"])
                perfis_out.append({
                    "id": pf["id"],
                    "slots": pf["vagas"],
                    "context": pf["contexto"],
                    "label": pf["rotulo"],
                    "production": pf["producao"],
                    "side": "mi350x" if hw["target"] == "gfx950" else "mi300x",
                    "switchable": pf_switchable,
                    "under_test": False,
                    "default": pf["padrao"],
                    "active": eh_ativo and pf["id"] == perfil_vivo["id"],
                })
            item: dict[str, Any] = {
                "id": meta["id"],
                "name": meta["nome"],
                "family": meta["familia"],
                "owned_by": meta["owned_by"],
                "production": meta["producao"],
                "platform": meta["berco"],
                "description": meta["descricao"],
                "active": eh_ativo,
                "available": modelo_disponivel,
                "layers": meta["camadas"],
                "hidden": meta["oculto"],
                "experts": meta["especialistas"],
                "top_k": meta["top_k"],
                "max_context": perfil_vivo["context"] if eh_ativo else meta["contexto_max"],
                "maximum_context": perfil_vivo["context"] if eh_ativo else meta["contexto_max"],
                "slots": perfil_vivo["slots"] if eh_ativo else meta["vagas_padrao"],
                "gdn_mxfp4": False,
                "gdn_mxfp4_mode": 0,
                "target": hw["target"],
                "architecture": hw["architecture"],
                "operating_system": "linux",
                "vram_gb": hw["vram_gb"],
                "memory": hw["memory"],
                "precision": hw["precision"],
                "head_embed_precision": "BF16",
                "profiles": perfis_out,
                "active_profile": perfil_vivo["id"] if eh_ativo else None,
                "unavailable_profiles": perfis_indisponiveis,
            }
            if eh_ativo and isinstance(estado.get("active_model"), dict):
                item["active_model"] = estado["active_model"]
            modelos_lista.append(item)

        return {
            "active_model": modelo_vivo,
            "active_profile": perfil_vivo,
            "models": modelos_lista,
            "switch": troca,
            "switch_enabled": troca_habilitada,
        }

    def listar_catalogo(self) -> list[dict[str, Any]]:
        """Return compact catalog metadata list with per-model target and availability."""
        from redline.engine.gpu_arch import info_gpu_alvo

        gpu_info = info_gpu_alvo()
        alvo_gpu = str(gpu_info["alvo"])
        troca_habilitada = self._caminho_roteiro.is_file()
        saida: list[dict[str, Any]] = []
        for m in MODELOS_CATALOGO:
            alvos_modelo = tuple(m.get("alvos_suportados") or ("gfx942", "gfx950"))
            pasta_core = resolver_pasta_core_modelo(m["id"], alvo_gpu=alvo_gpu)
            sos_presentes = _tem_binarios_modelo(pasta_core, m["id"])
            hw = _metadados_hardware_modelo(m, gpu_info)
            saida.append(
                {
                    "id": m["id"],
                    "name": m["nome"],
                    "target": hw["target"],
                    "precision": hw["precision"],
                    "available": bool(alvo_gpu in alvos_modelo and sos_presentes),
                    "profiles": [
                        {
                            "id": p["id"],
                            "slots": p["vagas"],
                            "context": p["contexto"],
                            "switchable": bool(
                                troca_habilitada
                                and alvo_gpu in tuple(p.get("alvos") or alvos_modelo)
                                and sos_presentes
                            ),
                        }
                        for p in m["perfis"]
                    ],
                }
            )
        return saida

    def listar_modelos_openai(self, estado: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Return OpenAI `/v1/models` list filtered by GPU target, active model first, with per-model `owned_by`.

        @param estado Optional live engine state dictionary.
        @return List of OpenAI model metadata entries compatible with the detected GPU architecture.
        @llmdoc Evita anunciar em `/v1/models` modelos exclusivos de `gfx950` numa MI300X (`gfx942`),
                mantendo sempre o modelo ativo em primeiro e o `owned_by` real de cada modelo (`mistralai`/`qwen`).
        """
        from redline.engine.gpu_arch import detectar_alvo_gpu

        alvo_gpu = detectar_alvo_gpu()
        ativo = id_modelo_ativo(estado or {})
        itens = []
        ids = [
            m["id"]
            for m in MODELOS_CATALOGO
            if alvo_gpu in tuple(m.get("alvos_suportados") or ("gfx942", "gfx950"))
        ]
        if ativo not in ids:
            ids.insert(0, ativo)
        else:
            ids.remove(ativo)
            ids.insert(0, ativo)
        for mid in ids:
            meta = _MODELOS_POR_ID.get(mid)
            owned_by = str(meta["owned_by"]) if meta and meta.get("owned_by") else "redline"
            itens.append(
                {
                    "id": mid,
                    "object": "model",
                    "created": 1765584000,
                    "owned_by": owned_by,
                    "active": mid == ativo,
                }
            )
        return itens

    def solicitar_troca(self, corpo: Any, motor_ou_estado: Any) -> tuple[int, dict[str, Any]]:
        """Validate and launch a live GPU model/profile switch for `POST /api/modelo/trocar`.

        @param corpo Parsed JSON body (`{"modelo": ..., "perfil"?: ...}`).
        @param motor_ou_estado Active engine instance or state dict.
        @return Tuple `(http_status, response_dict)` (`200` if already active, `202` when started).
        @throws ErroTrocaModelo On invalid payload, incompatible GPU target, active requests, or missing switcher script.
        @llmdoc Seleciona o perfil com `padrao=True` quando `perfil` é omitido e dispara `model_switcher.py`
                via `systemd-run --collect` para sobreviver ao reinício do HTTP.
        """
        if not isinstance(corpo, dict):
            raise ErroTrocaModelo("Request body must be a JSON object with 'modelo'.", 400)
        modelo = str(corpo.get("modelo") or "").strip()
        if not modelo or modelo not in _MODELOS_POR_ID:
            validos = ", ".join(_MODELOS_POR_ID.keys())
            raise ErroTrocaModelo(f"Unsupported model '{modelo}'. Available: {validos}.", 400)

        meta = _MODELOS_POR_ID[modelo]
        perfil_req = str(corpo.get("perfil") or "").strip() or _perfil_padrao_modelo(meta)["id"]
        perfis_validos = {p["id"]: p for p in meta["perfis"]}
        if perfil_req not in perfis_validos:
            raise ErroTrocaModelo(
                f"Unsupported profile '{perfil_req}' for {modelo}. Available: {', '.join(perfis_validos)}.",
                400,
            )

        from redline.engine.gpu_arch import detectar_alvo_gpu

        alvo_gpu = detectar_alvo_gpu()
        pf = perfis_validos[perfil_req]
        alvos_modelo = tuple(meta.get("alvos_suportados") or ("gfx942", "gfx950"))
        alvos_pf = tuple(pf.get("alvos") or alvos_modelo)
        if alvo_gpu not in alvos_modelo:
            raise ErroTrocaModelo(
                f"Model '{modelo}' requires GPU target {', '.join(alvos_modelo)}, but detected target is '{alvo_gpu}'.",
                400,
            )
        if alvo_gpu not in alvos_pf:
            raise ErroTrocaModelo(
                f"Profile '{perfil_req}' for '{modelo}' requires GPU target {', '.join(alvos_pf)}, but detected target is '{alvo_gpu}'.",
                400,
            )

        estado = motor_ou_estado.estado() if hasattr(motor_ou_estado, "estado") else (motor_ou_estado or {})
        modelo_vivo = id_modelo_ativo(estado)
        perfil_vivo = self.perfil_ativo(estado)
        if modelo == modelo_vivo and perfil_req == perfil_vivo["id"] and motor_saudavel(estado):
            return 200, {
                "already_active": True,
                "model": modelo_vivo,
                "profile": perfil_vivo["id"],
                "switch": self.estado_troca_vivo(estado, perfil_vivo["id"]),
            }

        if int(estado.get("in_flight") or 0) > 0 or int(estado.get("queue") or 0) > 0:
            raise ErroTrocaModelo("Cannot switch models while requests are active or queued.", 409)

        troca_resp = dict(self.iniciar_troca(modelo, perfil_req))
        troca_resp["phase"] = valor_publico_en("fase_troca", troca_resp.get("phase"))
        return 202, {"accepted": True, "model": modelo, "profile": perfil_req, "switch": troca_resp}

    def iniciar_troca(self, modelo: str, perfil: str | None = None, callback_fim: Callable[[], None] | None = None) -> dict[str, Any]:
        """Launch `model_switcher.py` out-of-band (via `systemd-run --collect` when available).

        @param modelo Target model ID (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` or `Mistral5-Flash-422B`).
        @param perfil Target profile `<slots>x<context>` (when omitted, uses the model's `padrao=True` profile).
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
                estado_erro["in_progress"] = False
                estado_erro["phase"] = "erro"
                estado_erro["error"] = str(erro)
                estado_erro["updated_at"] = _agora_iso()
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
