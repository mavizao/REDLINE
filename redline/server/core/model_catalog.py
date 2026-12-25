"""MI300X model catalog and live model-switch controller for REDLINE.

Responsibilities:
- Expose the lossless model catalog (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`, `Mistral5-Flash-422B`) and their
  validated `slots x context` production profiles for `/v1/models`, `/api/models`, `/api/state` and
  `/api/model/switch`.
- Provide context-limit hints (`context_hint`) when a request exceeds the active slot context.
- Trigger out-of-band model switches via `redline/tools/model_switcher.py` under `systemd-run --collect`
  so the switcher survives the HTTP service restart cleanly, with the queue reserved while it runs.

@package redline.server.core.model_catalog
@llmdoc Controlador multi-modelo MI300X (gfx942, FP8/BF16) no contrato
        `llm_http_server.contract.SwitchController`. O que os métodos do contrato devolvem chega ao cliente como está
        aqui, em inglês; `MODELOS_CATALOGO` e o arquivo de estado da troca têm nomes próprios.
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
from typing import Any

from llm_http_server.contract import ModelSwitchError, ServerControl, State, profile_label


CAMINHO_ESTADO_TROCA_MI300 = os.environ.get("REDLINE_SWITCH_STATE_PATH", "/var/lib/redline/model-switch-state.json")
CAMINHO_ROTEIRO_TROCA_MI300 = os.environ.get("REDLINE_SWITCH_SCRIPT", "/opt/redline/redline/tools/model_switcher.py")
EXPIRACAO_TROCA_S = 600.0
INTERVALO_VIGIA_S = 2.0
"""Time between checks of a running switch, to release the queue when it ends without restarting this process."""

FASES_ARQUIVO_TROCA = {
    "preparando_config": "preparing_config",
    "reiniciando_worker": "restarting_worker",
    "aguardando_worker": "waiting_for_worker",
    "reiniciando_http": "restarting_http",
    "concluido": "done",
    "erro": "error",
}
"""Fase gravada no arquivo de estado da troca -> fase da resposta pública. O arquivo guarda os nomes em português."""

MODELOS_CATALOGO: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen3.8-Flash-Next",
        "nome": "Qwen3.8-Flash-Next",
        "pasta_slug": "qwen3.8-flash-next-fp8",
        "familia": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "producao": "MI300X-FLASH-NEXT-FP8",
        "berco": "MI300X-GFX942",
        "descricao": "48 layers · hidden 2560 · 512 experts top-10 · MI300X/MI350X · FP8 (BF16 head/embed) · native 262k, YaRN up to 1M on MI350X",
        "camadas": 48,
        "oculto": 2560,
        "especialistas": 512,
        "top_k": 10,
        "contexto_nativo": 262144,
        "vagas_padrao": 8,
        "alvos_suportados": ("gfx942", "gfx950"),
        "sos_obrigatorios": ("prefill.so", "flash_decode.so"),
        "arquivos_pesos_obrigatorios": ("config.json",),
        "multimodal": True,
        "precisao": None,
        # 1.048.576 tokens por vaga ocupam 26,81 GiB: quatro vagas enchem o teto de 262.144 páginas da MI350X, o mesmo
        # pool do `8x524288`. Oito não cabem na placa.
        "perfis": (
            {"id": "4x1048576", "vagas": 4, "contexto": 1048576, "rotulo": "4 slots × 1,048,576 tokens", "producao": "MI350X-FLASH-NEXT-FP8-4X1M", "padrao": False, "alvos": ("gfx950",)},
            {"id": "1x1048576", "vagas": 1, "contexto": 1048576, "rotulo": "1 slot × 1,048,576 tokens", "producao": "MI350X-FLASH-NEXT-FP8-1X1M", "padrao": False, "alvos": ("gfx950",)},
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
        "contexto_nativo": 1048576,
        "vagas_padrao": 8,
        "alvos_suportados": ("gfx942", "gfx950"),
        "sos_obrigatorios": ("prefill.so", "qwen4_decode.so"),
        "arquivos_pesos_obrigatorios": ("config.json",),
        "multimodal": True,
        "precisao": None,
        "perfis": (
            {"id": "8x1048576", "vagas": 8, "contexto": 1048576, "rotulo": "8 slots × 1,048,576 tokens", "producao": "MI350X-QWEN4-35B-A3B-FP8-8X1M", "padrao": False, "padrao_alvos": ("gfx950",), "alvos": ("gfx950",)},
            {"id": "8x262144", "vagas": 8, "contexto": 262144, "rotulo": "8 slots × 262,144 tokens", "producao": "MI300X-QWEN4-35B-A3B-FP8-8X262K", "padrao": True, "padrao_alvos": ("gfx942",), "alvos": ("gfx942", "gfx950")},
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
        "descricao": "52 hybrid blocks (40 GDP + 12 DSA) · hidden 5632 · 512 MXFP4 experts top-10 · MI350X gfx950 · native MXFP4/BF16 · 288 GB HBM3E · images and PDF · native 1M",
        "camadas": 52,
        "oculto": 5632,
        "especialistas": 512,
        "top_k": 10,
        "contexto_nativo": 1048576,
        "vagas_padrao": 8,
        "alvos_suportados": ("gfx950",),
        "sos_obrigatorios": ("mistral5.so",),
        "arquivos_pesos_obrigatorios": ("params.json", "tekken.json"),
        "multimodal": True,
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


def _perfil_padrao_modelo(meta: dict[str, Any], alvo: str | None = None) -> dict[str, Any]:
    """Retorna o perfil padrão do modelo para a arquitetura GPU `alvo` (`gfx950` ou `gfx942`).

    @param meta Entrada do modelo em `MODELOS_CATALOGO`.
    @param alvo Arquitetura da GPU (`gfx942` ou `gfx950`); quando `None`, tenta detectar a GPU ativa.
    @return Dicionário do perfil padrão do modelo para `alvo`.
    @llmdoc Prioriza `alvo in pf["padrao_alvos"]` entre os perfis compatíveis com a placa (ex.: `8x1048576` para
            `Qwen4-35B-A3B` em `gfx950` e `8x262144` em `gfx942`), recuando para `padrao=True` nos demais modelos.
    """
    if alvo is None:
        from redline.engine.gpu_arch import PlacaNaoDetectada, detectar_alvo_gpu

        try:
            alvo = detectar_alvo_gpu()
        except PlacaNaoDetectada:
            alvo = None
    perfis = _perfis_da_placa(meta, alvo) if alvo else list(meta["perfis"])
    if not perfis:
        perfis = list(meta["perfis"])
    if alvo:
        for pf in perfis:
            if alvo in tuple(pf.get("padrao_alvos") or ()):
                return pf
    for pf in perfis:
        if pf.get("padrao"):
            return pf
    return perfis[0]


def contexto_padrao_catalogo(modelo: str, alvo: str, vagas: int, padrao_fallback: int = 262144) -> int:
    """Resolve o contexto padrão catalogado para `(modelo, alvo, vagas)`.

    @param modelo ID canônico do modelo (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` ou `Mistral5-Flash-422B`).
    @param alvo Arquitetura da GPU (`gfx942` ou `gfx950`).
    @param vagas Quantidade de vagas pedida (`--slots`).
    @param padrao_fallback Contexto usado apenas quando `modelo` ou `vagas` está fora do catálogo da placa.
    @return Contexto por vaga em tokens.
    @llmdoc Mantém `redline serve` alinhado ao catálogo: com as vagas do perfil padrão da placa usa o próprio
            `_perfil_padrao_modelo`; com outras vagas catalogadas (ex.: `--slots 4` ou `--slots 1`), prefere entre os
            perfis da placa com aquelas vagas o que mantém o contexto do perfil padrão (evitando ligar YaRN estático
            1M sem pedido no `Qwen3.8-Flash-Next`, cujo padrão é `262144`), depois o `contexto_nativo`, e por último o
            primeiro perfil compatível.
    """
    meta = _MODELOS_POR_ID.get(modelo)
    if meta is None:
        return padrao_fallback
    pf_padrao = _perfil_padrao_modelo(meta, alvo)
    ctx_padrao = int(pf_padrao["contexto"])
    if pf_padrao["vagas"] == vagas:
        return ctx_padrao
    candidatos = [pf for pf in _perfis_da_placa(meta, alvo) if pf["vagas"] == vagas]
    if not candidatos:
        return padrao_fallback
    for pf in candidatos:
        if int(pf["contexto"]) == ctx_padrao:
            return ctx_padrao
    ctx_nativo = int(meta.get("contexto_nativo") or 0)
    for pf in candidatos:
        if int(pf["contexto"]) == ctx_nativo:
            return ctx_nativo
    return int(candidatos[0]["contexto"])


def _perfis_da_placa(meta: dict[str, Any], alvo: str) -> list[dict[str, Any]]:
    """Lista os perfis de um modelo que cabem numa placa.

    @param meta Entrada do modelo em `MODELOS_CATALOGO`.
    @param alvo Arquitetura da GPU (`gfx942` ou `gfx950`).
    @return Perfis na ordem do catálogo; vazia quando o modelo não roda na placa.
    @llmdoc Um perfil sem `alvos` vale para todas as placas do modelo.
    """
    return [pf for pf in meta["perfis"] if alvo in (pf.get("alvos") or meta["alvos_suportados"])]


def _tem_binarios_modelo(pasta: Path, meta: dict[str, Any]) -> bool:
    """Diz se `pasta` tem todos os `.so` que um modelo do catálogo exige.

    @param pasta Diretório de binários compilados.
    @param meta Entrada do modelo em `MODELOS_CATALOGO`.
    @return `True` quando os binários existem como arquivos regulares.
    @llmdoc Usado por `catalog` nos sinais `available` e `switchable`.
    """
    return all((pasta / so).is_file() for so in meta["sos_obrigatorios"])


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


def motor_saudavel(estado: State) -> bool:
    """Return False when the engine state is 'error', True otherwise.

    @param estado Engine state.
    @return True when healthy.
    @llmdoc Predicado de saúde usado na reconciliação da troca.
    """
    return estado["state"] != "error"


class ControladorTrocaModelo:
    """Tracks and orchestrates safe MI300X model switches (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`).

    @llmdoc Implementa `llm_http_server.contract.SwitchController`. A troca em si é de `model_switcher.py`, que grava o
            andamento num arquivo e reinicia o serviço HTTP no fim.
    """

    timeout_s = EXPIRACAO_TROCA_S

    def __init__(
        self,
        *,
        caminho_estado: str | Path | None = None,
        caminho_roteiro: str | Path | None = None,
        http_host: str | None = None,
        http_porta: int | None = None,
    ) -> None:
        """Guarda os caminhos da troca e onde este servidor atende.

        @param caminho_estado Arquivo de estado da troca.
        @param caminho_roteiro Roteiro `model_switcher.py`.
        @param http_host Endereço em que este servidor responde a `/health`; None usa o padrão do roteiro.
        @param http_porta Porta deste servidor; None usa a padrão do roteiro.
        @llmdoc O roteiro confere `/health` nesse endereço depois de reiniciar o serviço: no errado, ele desfaria uma
                troca que deu certo.
        """
        self._http_host = http_host
        self._http_porta = http_porta
        self._controle: ServerControl | None = None
        self._caminho_estado = Path(caminho_estado or os.environ.get("REDLINE_SWITCH_STATE_PATH", CAMINHO_ESTADO_TROCA_MI300))
        self._caminho_roteiro = Path(caminho_roteiro or os.environ.get("REDLINE_SWITCH_SCRIPT", CAMINHO_ROTEIRO_TROCA_MI300))
        self._trava = threading.Lock()
        self._ultima_unit_troca: str | None = None

    @property
    def enabled(self) -> bool:
        """True when the switcher script is installed."""
        return self._caminho_roteiro.is_file()

    def bind(self, control: ServerControl) -> None:
        """Receive the server handle, used to reserve and release the queue."""
        self._controle = control

    def refuse_model(self, model: str, state: State) -> str | None:
        """Accept any model name: the live model answers it."""
        return None

    def _ler_arquivo_troca(self) -> dict[str, Any] | None:
        """Lê o arquivo de estado da troca gravado pelo servidor ou pelo `model_switcher.py`.

        @return Estado gravado, ou None se o arquivo não existir, não puder ser lido ou não tiver um objeto JSON.
        @llmdoc Arquivo ilegível vale como "sem troca": o estado do motor vivo continua respondendo.
        """
        if not self._caminho_estado.is_file():
            return None
        try:
            dados = json.loads(self._caminho_estado.read_text(encoding="utf-8"))
            return dados if isinstance(dados, dict) else None
        except (OSError, ValueError):
            return None

    def _gravar_estado_troca(self, dados: dict[str, Any]) -> None:
        """Grava o estado da troca em disco, criando a pasta se faltar.

        @param dados Estado completo da troca.
        @return None
        @throws OSError Pasta ou arquivo sem permissão de escrita.
        @llmdoc Escreve num temporário da mesma pasta e troca com `os.replace`, para quem lê nunca ver meio arquivo.
        """
        self._caminho_estado.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._caminho_estado.with_name(f".{self._caminho_estado.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self._caminho_estado)

    @staticmethod
    def _estado_disco_expirado(dados: dict[str, Any]) -> bool:
        """Diz se o estado gravado é velho demais para ainda ser uma troca em curso.

        @param dados Estado lido do disco.
        @return True quando `updated_at` passou de `EXPIRACAO_TROCA_S`; False sem data ou com data inválida.
        @llmdoc Data sem fuso é lida como UTC.
        """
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
        """Pergunta ao systemd se a unit transitória da troca ainda roda.

        @param unit_name Nome da unit criada por `systemd-run`, ou None.
        @return True se ativa ou iniciando, False se terminou, None sem unit, sem systemd ou sem resposta em 3 s.
        """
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
        @param perfil Perfil `<vagas>x<contexto>` (quando omitido, seleciona o perfil padrão da GPU ativa).
        @param rotulo Rótulo único opcional (gerado automaticamente se omitido).
        @return Tupla `(argv_switcher, rotulo, estado_inicial)`, o último na forma do arquivo de estado da troca.
        @throws ModelSwitchError Se modelo ou perfil forem inválidos.
        @llmdoc Passa explicitamente `--vagas`, `--contexto`, `--rotulo` e todos os caminhos/units `REDLINE_*`
                para que `systemd-run --collect` funcione no ambiente limpo do PID 1 sem herdar env do HTTP,
                com `pasta_core` de `REDLINE_BUILD_DIR` ou da arquitetura detectada (`pasta_core_padrao_gpu`).
        """
        meta = _MODELOS_POR_ID.get(modelo)
        if meta is None:
            validos = ", ".join(_MODELOS_POR_ID.keys())
            raise ModelSwitchError(400, f"Unsupported model '{modelo}'. Available: {validos}.")
        perfil_alvo = str(perfil or "").strip() or _perfil_padrao_modelo(meta)["id"]
        perfis_por_id = {p["id"]: p for p in meta["perfis"]}
        pf = perfis_por_id.get(perfil_alvo)
        if pf is None:
            raise ModelSwitchError(
                400, f"Unsupported profile '{perfil_alvo}' for {modelo}. Available: {', '.join(perfis_por_id)}."
            )

        rotulo_final = (rotulo or "").strip() or (
            f"switch-{meta['familia']}-{pf['id']}-{int(time.time())}"
        )
        from redline.engine.gpu_arch import pasta_core_padrao_gpu

        models_dir = Path(os.environ.get("REDLINE_MODELS_DIR", "/srv/redline/models"))
        pasta_modelo = models_dir / meta["pasta_slug"]
        pasta_core = str(pasta_core_padrao_gpu(_RAIZ_REPO))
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
        if self._http_host is not None:
            argv_switcher += ["--http-host", self._http_host]
        if self._http_porta is not None:
            argv_switcher += ["--http-porta", str(self._http_porta)]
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

    def active_profile(self, state: State) -> dict[str, Any]:
        """Derive the active `slots x context` profile from the engine state.

        @param state Engine state completed by the queue.
        @return Dictionary with `id`, `slots`, `context`, `label`, `production` and `cataloged`.
        @llmdoc Um perfil fora do catálogo (vagas ou contexto escolhidos à mão) também é descrito.
        """
        vagas, contexto = state["slots"], state["max_context"]
        perfil_id = f"{vagas}x{contexto}"
        meta = _MODELOS_POR_ID.get(state["model"])
        for item in meta["perfis"] if meta is not None else ():
            if item["id"] == perfil_id:
                return {
                    "id": perfil_id,
                    "slots": vagas,
                    "context": contexto,
                    "label": item["rotulo"],
                    "production": item["producao"],
                    "cataloged": True,
                }
        prefixo = meta["producao"] if meta is not None else "MI300X-REDLINE"
        return {
            "id": perfil_id,
            "slots": vagas,
            "context": contexto,
            "label": profile_label(vagas, contexto),
            "production": f"{prefixo}-{vagas}X{contexto // 1024}K",
            "cataloged": False,
        }

    def context_hint(self, state: State, tokens: int) -> str:
        """Return an actionable hint when a request exceeds the active context window.

        @param state Engine state.
        @param tokens Total prompt + output tokens requested.
        @return English hint string suggesting a larger supported profile, or empty string.
        @llmdoc Acrescentada pelo servidor à mensagem da recusa por contexto. Sugere primeiro o próprio modelo carregado,
                no menor contexto que resolve e com mais vagas.
        """
        if tokens <= state["max_context"]:
            return ""
        from redline.engine.gpu_arch import detectar_alvo_gpu

        meta = _MODELOS_POR_ID.get(state["model"])
        servem = [] if meta is None else [
            pf for pf in _perfis_da_placa(meta, detectar_alvo_gpu()) if pf["contexto"] >= tokens
        ]
        if servem:
            perfil = min(servem, key=lambda pf: (pf["contexto"], -pf["vagas"]))
            return f"Switch to {meta['id']} profile {perfil['id']} ({perfil['rotulo']})."
        if tokens <= 1048576:
            return (
                "Switch to Qwen4-35B-A3B profile 4x1048576 or 1x1048576 "
                "(up to 1,048,576 native context tokens)."
            )
        return "The largest supported context is 1,048,576 tokens."

    def switch_state(self, state: State) -> dict[str, Any]:
        """Reconcile the persisted switch state against the live engine.

        @param state Engine state.
        @return Switch state in the contract format.
        @llmdoc Uma troca só é dada como concluída quando o destino está no ar e saudável. Uma troca parada há mais de
                `EXPIRACAO_TROCA_S` sai como `expired`, mesmo com o destino carregado, se o motor não está saudável. A
                fase lida do arquivo sai em inglês (`FASES_ARQUIVO_TROCA`). O roteiro não grava o rótulo do perfil:
                sem ele no arquivo, vale o do perfil de destino.
        """
        perfil = self.active_profile(state)
        saudavel = motor_saudavel(state)
        troca = {
            "in_progress": False,
            "phase": "done" if saudavel else "waiting_for_health",
            "model": state["model"],
            "profile": perfil["id"],
            "profile_label": perfil["label"],
            "production": perfil["production"],
            "label": None,
            "error": None,
            "updated_at": _agora_iso(),
        }
        dados = self._ler_arquivo_troca()
        if dados is None:
            return troca
        no_destino = (dados.get("model") or troca["model"], dados.get("profile") or troca["profile"]) == (
            troca["model"], troca["profile"])
        troca.update({chave: valor for chave, valor in dados.items() if chave in troca and valor is not None})
        if not dados.get("profile_label"):
            troca["profile_label"] = self._rotulo_perfil(str(troca["model"]), str(troca["profile"]))
        troca["phase"] = FASES_ARQUIVO_TROCA.get(troca["phase"], troca["phase"])
        troca["in_progress"] = bool(dados.get("in_progress"))
        if troca["in_progress"] and no_destino and saudavel:
            troca.update(in_progress=False, phase="done")
        elif troca["in_progress"] and self._estado_disco_expirado(dados):
            troca.update(in_progress=False, phase="expired", error="the model switch stopped reporting its progress")
        elif troca["in_progress"] and no_destino:
            troca["phase"] = "waiting_for_health"
        return troca

    def _rotulo_perfil(self, modelo: str, perfil: str) -> str:
        """Rótulo de um perfil `<vagas>x<contexto>` de um modelo.

        @param modelo ID do modelo.
        @param perfil ID do perfil.
        @return Rótulo do catálogo, ou o derivado das vagas e do contexto; o próprio ID quando ele não tem essa forma.
        @llmdoc Mesma regra de `active_profile`.
        """
        vagas, _, contexto = perfil.partition("x")
        if not (vagas.isdecimal() and contexto.isdecimal()):
            return perfil
        return self.active_profile({"slots": int(vagas), "max_context": int(contexto), "model": modelo})["label"]

    def catalog(self, state: State) -> list[dict[str, Any]]:
        """Build the models of `GET /api/models` for the dashboard and the model switcher.

        @param state Engine state.
        @return Catalog models, each with its `profiles`.
        @llmdoc Preenche alvo, arquitetura, VRAM e precisão por modelo e calcula `available`/`switchable` pela GPU
                detectada e pela existência dos `.so` obrigatórios. O contexto máximo de um modelo que não está no ar é o
                do maior perfil dele nesta placa; `native_context` é o do checkpoint, sem extensão por YaRN.
        """
        from redline.engine.gpu_arch import info_gpu_alvo, pasta_core_padrao_gpu

        perfil_vivo = self.active_profile(state)
        troca_habilitada = self.enabled
        gpu_info = info_gpu_alvo()
        alvo_gpu = str(gpu_info["alvo"])
        pasta_core = pasta_core_padrao_gpu(_RAIZ_REPO)

        modelos_lista: list[dict[str, Any]] = []
        for meta in MODELOS_CATALOGO:
            eh_ativo = meta["id"] == state["model"]
            alvos_modelo = tuple(meta.get("alvos_suportados") or ("gfx942", "gfx950"))
            sos_presentes = _tem_binarios_modelo(pasta_core, meta)
            hw = _metadados_hardware_modelo(meta, gpu_info)
            contexto = perfil_vivo["context"] if eh_ativo else max(
                (pf["contexto"] for pf in _perfis_da_placa(meta, alvo_gpu)), default=meta["contexto_nativo"]
            )

            id_padrao = _perfil_padrao_modelo(meta, alvo_gpu)["id"]
            perfis = []
            perfis_indisponiveis: list[str] = []
            for pf in meta["perfis"]:
                pf_disponivel = sos_presentes and alvo_gpu in tuple(pf.get("alvos") or alvos_modelo)
                if not pf_disponivel:
                    perfis_indisponiveis.append(pf["id"])
                perfis.append({
                    "id": pf["id"],
                    "slots": pf["vagas"],
                    "context": pf["contexto"],
                    "label": pf["rotulo"],
                    "production": pf["producao"],
                    "side": "mi350x" if hw["target"] == "gfx950" else "mi300x",
                    "switchable": troca_habilitada and pf_disponivel,
                    "on_trial": False,
                    "default": pf["id"] == id_padrao,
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
                "available": sos_presentes and alvo_gpu in alvos_modelo,
                "layers": meta["camadas"],
                "hidden": meta["oculto"],
                "experts": meta["especialistas"],
                "top_k": meta["top_k"],
                "max_context": contexto,
                "maximum_context": contexto,
                "native_context": meta["contexto_nativo"],
                "slots": perfil_vivo["slots"] if eh_ativo else meta["vagas_padrao"],
                "target": hw["target"],
                "architecture": hw["architecture"],
                "operating_system": "linux",
                "vram_gb": hw["vram_gb"],
                "memory": hw["memory"],
                "precision": hw["precision"],
                "head_embed_precision": "BF16",
                "profiles": perfis,
                "active_profile": perfil_vivo["id"] if eh_ativo else None,
                "unavailable_profiles": perfis_indisponiveis,
            }
            if eh_ativo:
                item["active_model"] = state["active_model"]
            modelos_lista.append(item)
        return modelos_lista

    def openai_models(self, state: State) -> list[dict[str, Any]]:
        """Return OpenAI `/v1/models` list filtered by GPU target, active model first, with per-model `owned_by`.

        @param state Engine state.
        @return List of OpenAI model metadata entries compatible with the detected GPU architecture.
        @llmdoc Evita anunciar em `/v1/models` modelos exclusivos de `gfx950` numa MI300X (`gfx942`),
                mantendo sempre o modelo ativo em primeiro e o `owned_by` real de cada modelo (`mistralai`/`qwen`).
        """
        from redline.engine.gpu_arch import detectar_alvo_gpu

        alvo_gpu = detectar_alvo_gpu()
        ativo = state["model"]
        itens = []
        ids = [
            m["id"]
            for m in MODELOS_CATALOGO
            if alvo_gpu in tuple(m.get("alvos_suportados") or ("gfx942", "gfx950"))
        ]
        for mid in [ativo, *(mid for mid in ids if mid != ativo)]:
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

    def request_switch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate and launch a live GPU model/profile switch for `POST /api/model/switch`.

        @param body Parsed JSON body (`{"model": ..., "profile"?: ...}`).
        @return Tuple `(http_status, response_dict)` (`200` if already active, `202` when started).
        @throws ModelSwitchError On invalid payload, incompatible GPU target, active requests, or missing switcher script.
        @llmdoc Seleciona o perfil padrão da GPU ativa (`_perfil_padrao_modelo`) quando `profile` é omitido e dispara `model_switcher.py`
                via `systemd-run --collect` para sobreviver ao reinício do HTTP. A fila fica reservada desde antes do
                lançamento; `_vigiar_troca` a libera se a troca terminar sem reiniciar este processo.
        """
        modelo = str(body.get("model") or "").strip()
        if not modelo or modelo not in _MODELOS_POR_ID:
            validos = ", ".join(_MODELOS_POR_ID.keys())
            raise ModelSwitchError(400, f"Unsupported model '{modelo}'. Available: {validos}.")

        from redline.engine.gpu_arch import detectar_alvo_gpu

        alvo_gpu = detectar_alvo_gpu()
        meta = _MODELOS_POR_ID[modelo]
        perfil_req = str(body.get("profile") or "").strip() or _perfil_padrao_modelo(meta, alvo_gpu)["id"]
        perfis_validos = {p["id"]: p for p in meta["perfis"]}
        if perfil_req not in perfis_validos:
            raise ModelSwitchError(
                400, f"Unsupported profile '{perfil_req}' for {modelo}. Available: {', '.join(perfis_validos)}."
            )

        pf = perfis_validos[perfil_req]
        alvos_modelo = tuple(meta.get("alvos_suportados") or ("gfx942", "gfx950"))
        alvos_pf = tuple(pf.get("alvos") or alvos_modelo)
        if alvo_gpu not in alvos_modelo:
            raise ModelSwitchError(
                400,
                f"Model '{modelo}' requires GPU target {', '.join(alvos_modelo)}, but detected target is '{alvo_gpu}'.",
            )
        if alvo_gpu not in alvos_pf:
            raise ModelSwitchError(
                400,
                f"Profile '{perfil_req}' for '{modelo}' requires GPU target {', '.join(alvos_pf)}, "
                f"but detected target is '{alvo_gpu}'.",
            )

        estado = self._controle.state()
        perfil_vivo = self.active_profile(estado)
        if modelo == estado["model"] and perfil_req == perfil_vivo["id"] and motor_saudavel(estado):
            return 200, {"already_active": True, "model": modelo, "profile": perfil_req,
                         "switch": self.switch_state(estado)}

        if self._troca_em_andamento_real():
            raise ModelSwitchError(409, "A model switch is already in progress.")
        if not self._controle.reserve_switch():
            raise ModelSwitchError(409, "Cannot switch models while requests are active or queued.")
        try:
            troca = self.iniciar_troca(modelo, perfil_req)
            threading.Thread(target=self._vigiar_troca, name="redline-model-switch-watch", daemon=True).start()
        except BaseException:
            self._controle.release_switch()
            raise
        troca = dict(troca, phase=FASES_ARQUIVO_TROCA[troca["phase"]])
        return 202, {"accepted": True, "model": modelo, "profile": perfil_req, "switch": troca}

    def _vigiar_troca(self) -> None:
        """Release the queue when the switch ends and this process is still the server.

        @llmdoc Uma troca bem-sucedida reinicia o serviço HTTP, e este processo acaba antes. Só uma troca que falhou,
                foi interrompida ou expirou chega à liberação.
        """
        try:
            while True:
                time.sleep(INTERVALO_VIGIA_S)
                if not self._troca_em_andamento_real():
                    return
        finally:
            self._controle.release_switch()

    def iniciar_troca(self, modelo: str, perfil: str | None = None) -> dict[str, Any]:
        """Launch `model_switcher.py` out-of-band, via `systemd-run --collect`.

        @param modelo Target model ID (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` or `Mistral5-Flash-422B`).
        @param perfil Target profile `<slots>x<context>` (when omitted, uses `_perfil_padrao_modelo` for the active GPU).
        @return Initial switch state, as written to the state file.
        @throws ModelSwitchError On active switch (`409`), missing script (`503`), or launch error (`500`).
        @llmdoc Sem trava zumbi em memória: reconcilia estado real em disco + unit systemd e limpa
                imediatamente em caso de falha de lançamento.
        """
        with self._trava:
            if self._troca_em_andamento_real():
                raise ModelSwitchError(409, "A model switch is already in progress.")
            roteiro = self._caminho_roteiro
            if not roteiro.is_file():
                raise ModelSwitchError(503, f"Switcher script not found: {roteiro}")

            argv_switcher, _rotulo, estado_inicial = self.montar_comando_troca(modelo, perfil)
            unit_name = f"redline-model-switch-{int(time.time())}"
            cmd = ["/usr/bin/systemd-run", "--collect", "--no-block", f"--unit={unit_name}", "--", *argv_switcher]

            try:
                self._gravar_estado_troca(estado_inicial)
            except OSError:
                pass

            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0)
                if res.returncode != 0:
                    detalhe = (res.stderr or res.stdout or f"exit={res.returncode}").strip()
                    raise RuntimeError(f"systemd-run failed: {detalhe}")
                self._ultima_unit_troca = unit_name
            except Exception as erro:
                estado_erro = dict(
                    estado_inicial, in_progress=False, phase="erro", error=str(erro), updated_at=_agora_iso()
                )
                self._ultima_unit_troca = None
                try:
                    self._gravar_estado_troca(estado_erro)
                except OSError:
                    pass
                raise ModelSwitchError(500, f"Failed to launch model switcher: {erro}") from erro

        return estado_inicial
