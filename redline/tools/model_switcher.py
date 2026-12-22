#!/usr/bin/env python3
"""Orquestrador autônomo de troca de modelo e perfil na MI300X (gfx942 Linux).

Responsabilidades:
- Validar o modelo, perfil (`vagas` × `contexto`), pasta de pesos e socket antes de interromper o worker vivo.
- Persistir fases da troca de forma atômica (`os.replace`) em `/var/lib/redline/troca-modelo-estado.json`
  para sondagem contínua em `/api/model/switch`, `/api/state` e `/chat`.
- Atualizar `/etc/megakernel/mi300-config.json` e `/etc/redline/worker.env` atomicamente,
  reiniciar `megakernel-worker-mi300.service` e aguardar o socket Unix do worker ficar pronto para conexões.
- Em caso de falha na subida do worker novo ou do HTTP 8080, restaurar automaticamente os arquivos anteriores
  (`mi300-config.json` e `mi300-worker.env`), religar o worker anterior quando houver backup válido, registrar
  `fase="erro"` com o motivo e liberar/reiniciar o serviço HTTP para destravar a fila.
- Reiniciar `megakernel-http8080.service` somente após o novo worker responder no socket, sondar `/health`
  até obter HTTP 200 e somente então marcar `fase="concluido"` e `em_andamento=False`.

@package scripts.portabilidade.trocar_modelo_mi300
@llmdoc Executado em unidade transitória `systemd-run --collect` para sobreviver ao reinício do
        `megakernel-http8080.service`. Sem shell `bash -c`, sem `sed -i`, sem SHA/selos como portão.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_MODELS_BASE = Path(os.environ.get("REDLINE_MODELS_DIR", "/srv/redline/models"))
MODELOS_PERMITIDOS_MI300: dict[str, str] = {
    "Qwen3.8-Flash-Next": str(_MODELS_BASE / "qwen3.8-flash-next-fp8"),
    "Qwen4-35B-A3B": str(_MODELS_BASE / "qwen4-35b-a3b-fp8"),
    "Mistral5-Flash-422B": str(_MODELS_BASE / "mistral5-flash-mxfp4"),
}
PERFIS_PERMITIDOS_MI300: dict[str, set[tuple[int, int]]] = {
    "Qwen3.8-Flash-Next": {(8, 524288), (8, 262144), (4, 262144), (1, 262144)},
    "Qwen4-35B-A3B": {(8, 1048576), (8, 262144), (4, 1048576), (1, 1048576)},
    "Mistral5-Flash-422B": {
        (8, 1048576),
        (8, 524288),
        (8, 262144),
        (8, 131072),
        (4, 1048576),
        (4, 524288),
        (4, 262144),
        (1, 1048576),
    },
}
ALVOS_MODELO_MI300: dict[str, tuple[str, ...]] = {
    "Qwen3.8-Flash-Next": ("gfx942", "gfx950"),
    "Qwen4-35B-A3B": ("gfx942", "gfx950"),
    "Mistral5-Flash-422B": ("gfx950",),
}
ALVOS_PERFIL_RESTRITO: dict[tuple[str, int, int], tuple[str, ...]] = {
    ("Qwen3.8-Flash-Next", 8, 524288): ("gfx950",),
    ("Qwen4-35B-A3B", 8, 1048576): ("gfx950",),
}
SOS_OBRIGATORIOS_MODELO: dict[str, tuple[str, ...]] = {
    "Qwen3.8-Flash-Next": ("prefill.so", "flash_decode.so"),
    "Qwen4-35B-A3B": ("prefill.so", "qwen4_decode.so"),
    "Mistral5-Flash-422B": ("mistral5.so",),
}
ARQUIVOS_PESOS_OBRIGATORIOS: dict[str, tuple[str, ...]] = {
    "Qwen3.8-Flash-Next": ("config.json",),
    "Qwen4-35B-A3B": ("config.json",),
    "Mistral5-Flash-422B": ("params.json", "tekken.json"),
}


def _pasta_core_aponta_outra_arq(pasta: Path, alvo_gpu: str) -> bool:
    """Indica se um diretório de build referencia outra arquitetura AMDGPU diferente de `alvo_gpu`.

    @param pasta Caminho de diretório de binários `.so`.
    @param alvo_gpu Arquitetura detectada (`'gfx942'` ou `'gfx950'`).
    @return `True` quando o caminho contém outra arquitetura suportada sem mencionar `alvo_gpu`.
    @llmdoc Impede uso acidental de binários `gfx942` em host `gfx950` (e vice-versa) antes de parar o worker.
    """
    from redline.engine.gpu_arch import ALVOS_GPU_SUPORTADOS

    outras = tuple(a for a in ALVOS_GPU_SUPORTADOS if a != alvo_gpu)
    partes = tuple(p.lower() for p in pasta.parts)
    nome = pasta.name.lower()
    if alvo_gpu in nome or alvo_gpu in partes:
        return False
    return any(a in nome or a in partes for a in outras)


def _pasta_core_padrao_switcher(*, falhar_desconhecida: bool = True) -> str:
    """Resolve o diretório padrão de binários compilados para a arquitetura GPU detectada.

    @param falhar_desconhecida Quando `True` (execução), falha alto em GPU desconhecida; `False` só no import.
    @return Caminho string da pasta `build/<alvo>` adequada à GPU ativa.
    @llmdoc Respeita `REDLINE_BUILD_DIR`, mas evita herdar `.../build/gfx942` quando a GPU ativa é `gfx950`.
    """
    from redline.engine.gpu_arch import detectar_alvo_gpu

    alvo = detectar_alvo_gpu(falhar_desconhecida=falhar_desconhecida)
    env_dir = os.environ.get("REDLINE_BUILD_DIR", "").strip()
    if env_dir:
        p_env = Path(env_dir)
        if _pasta_core_aponta_outra_arq(p_env, alvo):
            return str(p_env.parent / alvo)
        return env_dir
    return f"/opt/redline/build/{alvo}"


CONFIG_MI300_PADRAO = Path(os.environ.get("REDLINE_CONFIG_PATH", "/etc/redline/config.json"))
ENV_WORKER_PADRAO = Path(os.environ.get("REDLINE_WORKER_ENV_PATH", "/etc/redline/worker.env"))
ESTADO_TROCA_PADRAO = Path(os.environ.get("REDLINE_SWITCH_STATE_PATH", "/var/lib/redline/model-switch-state.json"))
CORE_PADRAO = _pasta_core_padrao_switcher(falhar_desconhecida=False)
SOCKET_PADRAO = os.environ.get("REDLINE_SOCKET_PATH", "/run/redline/worker-mi300.sock")
UNIDADE_WORKER_PADRAO = os.environ.get("REDLINE_WORKER_UNIT", "redline-worker.service")
UNIDADE_HTTP_PADRAO = os.environ.get("REDLINE_HTTP_UNIT", "redline-server.service")
PRAZO_WORKER_PADRAO_S = 420.0
HTTP_HOST_PADRAO = "127.0.0.1"
HTTP_PORTA_PADRAO = 8080
PRAZO_HTTP_PADRAO_S = 20.0


def agora_iso() -> str:
    """Retorna carimbo UTC ISO-8601 atual.

    @return String ISO-8601 em UTC.
    @llmdoc Usado em todas as transições gravadas no arquivo de estado da troca.
    """
    return datetime.now(timezone.utc).isoformat()


def gravar_texto_atomico(caminho: Path, conteudo: str, modo: int | None = None) -> None:
    """Grava um arquivo de texto via arquivo temporário + `os.replace`, sem ampliar quem pode lê-lo.

    @param caminho Caminho final do arquivo.
    @param conteudo Conteúdo UTF-8 completo.
    @param modo Permissão octal; None mantém a permissão e o dono do arquivo que existe, ou usa `0o644` num novo.
    @return None
    @throws PermissionError O dono do arquivo não pode ser mantido; o arquivo fica como estava.
    @llmdoc Garante leitura íntegra durante sondagens concorrentes de HTTP e systemd. O temporário nasce fechado, porque
            `worker.env` pode ter credenciais. Sem `modo`, um conteúdo igual ao atual não grava nada, para o rollback de uma
            troca recusada aqui não falhar pelo mesmo motivo.
    """
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(f".{caminho.name}.tmp.{os.getpid()}")
    atual = caminho.stat() if modo is None and caminho.exists() else None
    if atual is not None and caminho.read_bytes() == conteudo.encode("utf-8"):
        return
    temporario.unlink(missing_ok=True)
    with os.fdopen(os.open(temporario, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as saida:
        saida.write(conteudo)
    if atual is not None:
        try:
            os.chown(temporario, atual.st_uid, atual.st_gid)
        except PermissionError as erro:
            temporario.unlink()
            raise PermissionError(f"cannot keep the owner of {caminho}; run the switch as root or as its owner") from erro
        modo = stat.S_IMODE(atual.st_mode)
    os.chmod(temporario, 0o644 if modo is None else modo)
    os.replace(temporario, caminho)


def gravar_estado(
    caminho_estado: Path,
    *,
    em_andamento: bool,
    fase: str,
    modelo: str,
    producao: str,
    perfil: str,
    rotulo: str,
    erro: str | None = None,
) -> None:
    """Persiste o estado atual da troca no JSON monitorado pelo servidor HTTP.

    @param caminho_estado Caminho do JSON de estado (`troca-modelo-estado.json`).
    @param em_andamento True enquanto a troca está em curso.
    @param fase Nome curto da etapa (`preparando_config`, `reiniciando_worker`, etc.).
    @param modelo ID canônico do modelo de destino.
    @param producao Código da produção MI300X correspondente ao destino.
    @param perfil Identificador `<vagas>x<contexto>`.
    @param rotulo Rótulo único desta execução.
    @param erro Mensagem de erro em inglês, ou None.
    @return None
    @llmdoc Compatível com `ControladorTrocaModelo._ler_arquivo_troca()`; grava as chaves em inglês da API
            (`in_progress`, `phase`, `model`, `production`, `profile`, `label`, `error`, `updated_at`).
    """
    dados = {
        "in_progress": bool(em_andamento),
        "phase": fase,
        "model": modelo,
        "production": producao,
        "profile": perfil,
        "label": rotulo,
        "error": erro,
        "updated_at": agora_iso(),
    }
    gravar_texto_atomico(caminho_estado, json.dumps(dados, ensure_ascii=False, indent=2) + "\n", modo=0o644)


def montar_config_mi300(
    config_anterior: dict[str, Any],
    *,
    modelo: str,
    pasta_modelo: Path,
    vagas: int,
    contexto: int,
    pasta_core: str,
    caminho_socket: str,
) -> dict[str, Any]:
    """Monta o dicionário atualizado de `/etc/megakernel/mi300-config.json`.

    @param config_anterior Configuração carregada previamente (preserva `prazo_s` e campos extras).
    @param modelo ID canônico do modelo (`Qwen3.8-Flash-Next` ou `Qwen4-35B-A3B`).
    @param pasta_modelo Pasta validada dos pesos FP8 do modelo.
    @param vagas Número de vagas simultâneas.
    @param contexto Contexto máximo por vaga em tokens.
    @param pasta_core Pasta do core compilado `gfx942-core`.
    @param caminho_socket Caminho do socket Unix do worker.
    @return Novo dicionário pronto para serializar em JSON.
    @llmdoc Preserva `prazo_s` existente (mínimo 300 s) e atualiza tokenizador/pesos para o modelo destino.
    """
    nova = dict(config_anterior)
    nova["modelo"] = modelo
    nova["endpoint"] = f"unix://{caminho_socket}"
    nova["caminho_modelo"] = str(pasta_modelo)
    tokenizador = pasta_modelo / "tokenizer.json"
    tokenizador_tekken = pasta_modelo / "tekken.json"
    tokenizador_compat = pasta_modelo / "tokenizer-compat" / "tokenizer.json"
    if tokenizador.is_file():
        nova["caminho_tokenizador"] = str(tokenizador)
    elif tokenizador_tekken.is_file():
        nova["caminho_tokenizador"] = str(tokenizador_tekken)
    elif tokenizador_compat.is_file():
        nova["caminho_tokenizador"] = str(tokenizador_compat)
    else:
        nova["caminho_tokenizador"] = str(pasta_modelo)
    nova["contexto_maximo"] = int(contexto)
    nova["vagas"] = int(vagas)
    nova["prazo_s"] = float(nova.get("prazo_s") or 300.0)
    if modelo == "Mistral5-Flash-422B":
        nova["precisao"] = "MXFP4"
    elif nova.get("precisao") == "MXFP4":
        nova.pop("precisao", None)
    return nova


def ler_env_worker(caminho: Path | str) -> dict[str, str]:
    """Lê um arquivo `EnvironmentFile` (`CHAVE=VALOR`) existente preservando variáveis definidas pelo operador.

    @param caminho Caminho do arquivo env (ex.: `/etc/redline/worker.env`).
    @return Dicionário ordenado `{chave: valor}` com todas as entradas válidas (ou `{}` se o arquivo não existir).
    @llmdoc Ignora linhas vazias e comentários (`#`/`;`), aceita prefixo opcional `export ` e preserva `=` no valor.
            Usado na troca de modelo/perfil (A19) para não perder flags operacionais customizadas (`MK_QWEN4_DFLASH2`,
            `FLASH_GDN_REPLAY`, `MK_DFLASH2_SO`, limiares `DFLASH2_*`, etc.).
    """
    arq = Path(caminho)
    if not arq.is_file():
        return {}
    resultado: dict[str, str] = {}
    for linha_bruta in arq.read_text(encoding="utf-8").splitlines():
        linha = linha_bruta.strip()
        if not linha or linha.startswith("#") or linha.startswith(";"):
            continue
        chave, sep, valor = linha.partition("=")
        if not sep:
            continue
        chave = chave.strip()
        if chave.startswith("export "):
            chave = chave[7:].strip()
        if not chave:
            continue
        resultado[chave] = valor.strip()
    return resultado


def formatar_env_worker(
    *,
    pasta_modelo: Path,
    pasta_core: str,
    contexto: int,
    vagas: int,
    caminho_socket: str,
    flash_dflash2: bool | None = None,
    flash_dflash2_max_b: int | None = None,
    flash_dflash2_al_min: float | None = None,
    dflash2_razao_mtp3: float | None = None,
    dflash2_al_piso_relativo: float | None = None,
    dflash2_histerese_passos_min: int | None = None,
    dflash2_rehabilitar_cooldown_base: int | None = None,
    dflash2_rehabilitar_sonda_passos: int | None = None,
    dflash2_min_novos_reativar: int | None = None,
    env_anterior: Mapping[str, str] | None = None,
) -> str:
    """Gera o conteúdo do arquivo `EnvironmentFile` do systemd para o worker MI300X preservando extras do operador.

    @param pasta_modelo Pasta validada dos pesos FP8.
    @param pasta_core Pasta do core `gfx942-core`.
    @param contexto Contexto máximo por vaga.
    @param vagas Número de vagas simultâneas.
    @param caminho_socket Caminho do socket Unix do worker.
    @param flash_dflash2 Quando informado, sobrescreve `FLASH_DFLASH2`; se `None`, preserva `env_anterior` ou usa `auto`.
    @param flash_dflash2_max_b Quando informado, sobrescreve `FLASH_DFLASH2_MAX_B`; se `None`, preserva `env_anterior`
           ou usa padrão `2` (`B=1..2` usa DFlash2 com sonda de 1 passo e histerese; `B=3..8` usa MTP3).
    @param flash_dflash2_al_min Quando informado, sobrescreve `FLASH_DFLASH2_AL_MIN`; se `None`, preserva `env_anterior`
           ou usa padrão `2.7` (teto do limiar adaptativo para `T=0.0` e `T>0`).
    @param dflash2_razao_mtp3 Quando informado, sobrescreve `DFLASH2_RAZAO_MTP3`; se `None`, preserva `env_anterior`
           ou usa padrão `1.15` (`0` desativa adaptação relativa ao MTP3).
    @param dflash2_al_piso_relativo Quando informado, sobrescreve `DFLASH2_AL_PISO_RELATIVO`; se `None`, preserva
           `env_anterior` ou usa padrão `2.25`.
    @param dflash2_histerese_passos_min Quando informado, sobrescreve `DFLASH2_HISTERESE_PASSOS_MIN`; se `None`,
           preserva `env_anterior` ou usa padrão `8`.
    @param dflash2_rehabilitar_cooldown_base Quando informado, sobrescreve `DFLASH2_REHABILITAR_COOLDOWN_BASE`;
           se `None`, preserva `env_anterior` ou usa padrão `24` (backoff `24 -> 48 -> 96`).
    @param dflash2_rehabilitar_sonda_passos Quando informado, sobrescreve `DFLASH2_REHABILITAR_SONDA_PASSOS`;
           se `None`, preserva `env_anterior` ou usa padrão `6`.
    @param dflash2_min_novos_reativar Quando informado, sobrescreve `DFLASH2_MIN_NOVOS_REATIVAR`; se `None`,
           preserva `env_anterior` ou usa padrão `64`.
    @param env_anterior Mapa opcional lido de `mi300-worker.env` antes da troca. Chaves extras do operador e valores
           já afinados não sobrescritos explicitamente são preservados intactos (A19).
    @return Texto `CHAVE=VALOR` sem quebras indevidas, pronto para `EnvironmentFile=`.
    @throws ValueError Se alguma chave ou valor contiver quebra de linha, caractere de controle ou `=` na chave.
    @llmdoc Atualiza sempre as 5 chaves de destino (`MK_WORKER_*`), preenche padrões apenas quando ausentes em
            `env_anterior` (ou sobrescritos explicitamente) e preserva todas as chaves customizadas do operador.
    """
    anteriores = dict(env_anterior) if env_anterior is not None else {}
    from redline.engine.gpu_arch import detectar_alvo_gpu

    alvo_gpu = detectar_alvo_gpu()
    if "REDLINE_BUILD_DIR" in anteriores and _pasta_core_aponta_outra_arq(Path(anteriores["REDLINE_BUILD_DIR"]), alvo_gpu):
        anteriores["REDLINE_BUILD_DIR"] = str(pasta_core)
    if "MK_ALVO_GPU" in anteriores and anteriores["MK_ALVO_GPU"].strip().lower() != alvo_gpu:
        anteriores["MK_ALVO_GPU"] = alvo_gpu
    # Migração automática dos padrões pré-adaptativos conhecidos (al_min=3.3, cooldown=48, sonda=4) quando o env
    # anterior ainda não possui `DFLASH2_RAZAO_MTP3`: atualiza individualmente cada chave legada de fábrica para
    # o pacote adaptativo provado em silício (2.7, 24, 6, 1.15, 2.25), preservando qualquer afinação customizada
    # do operador fora desses padrões antigos (A3+A19).
    if "DFLASH2_RAZAO_MTP3" not in anteriores:
        if anteriores.get("FLASH_DFLASH2_AL_MIN") in ("3.3", "3.30"):
            anteriores.pop("FLASH_DFLASH2_AL_MIN", None)
        if anteriores.get("DFLASH2_REHABILITAR_COOLDOWN_BASE") == "48":
            anteriores.pop("DFLASH2_REHABILITAR_COOLDOWN_BASE", None)
        if anteriores.get("DFLASH2_REHABILITAR_SONDA_PASSOS") == "4":
            anteriores.pop("DFLASH2_REHABILITAR_SONDA_PASSOS", None)

    def _resolver_padrao(chave: str, explicito: str | None, padrao: str) -> str:
        if explicito is not None:
            return explicito
        if chave in anteriores:
            return str(anteriores[chave])
        return padrao

    campos_destino: list[tuple[str, str]] = [
        ("MK_WORKER_MODELO", str(pasta_modelo)),
        ("MK_WORKER_CORE", str(pasta_core)),
        ("MK_WORKER_CONTEXTO", str(int(contexto))),
        ("MK_WORKER_VAGAS", str(int(vagas))),
        ("MK_WORKER_SOCKET", str(caminho_socket)),
    ]
    campos_padrao: list[tuple[str, str]] = [
        (
            "FLASH_DFLASH2",
            _resolver_padrao(
                "FLASH_DFLASH2",
                None if flash_dflash2 is None else ("1" if flash_dflash2 else "0"),
                "auto",
            ),
        ),
        (
            "FLASH_DFLASH2_MAX_B",
            _resolver_padrao(
                "FLASH_DFLASH2_MAX_B",
                None if flash_dflash2_max_b is None else str(int(flash_dflash2_max_b)),
                "2",
            ),
        ),
        (
            "FLASH_DFLASH2_AL_MIN",
            _resolver_padrao(
                "FLASH_DFLASH2_AL_MIN",
                None if flash_dflash2_al_min is None else f"{float(flash_dflash2_al_min):g}",
                "2.7",
            ),
        ),
        (
            "FLASH_DFLASH2_SONDA_1PASSO",
            _resolver_padrao("FLASH_DFLASH2_SONDA_1PASSO", None, "1"),
        ),
        (
            "MK_QWEN4_DFLASH2",
            _resolver_padrao("MK_QWEN4_DFLASH2", None, "auto"),
        ),
        (
            "MK_QWEN4_DFLASH2_MAX_B",
            _resolver_padrao("MK_QWEN4_DFLASH2_MAX_B", None, "2"),
        ),
        (
            "MK_QWEN4_DFLASH2_AL_MIN",
            _resolver_padrao("MK_QWEN4_DFLASH2_AL_MIN", None, "2.8"),
        ),
        (
            "MK_QWEN4_DFLASH2_SONDA_1PASSO",
            _resolver_padrao("MK_QWEN4_DFLASH2_SONDA_1PASSO", None, "1"),
        ),
        (
            "DFLASH2_RAZAO_MTP3",
            _resolver_padrao(
                "DFLASH2_RAZAO_MTP3",
                None if dflash2_razao_mtp3 is None else f"{float(dflash2_razao_mtp3):g}",
                "1.15",
            ),
        ),
        (
            "DFLASH2_AL_PISO_RELATIVO",
            _resolver_padrao(
                "DFLASH2_AL_PISO_RELATIVO",
                None if dflash2_al_piso_relativo is None else f"{float(dflash2_al_piso_relativo):g}",
                "2.25",
            ),
        ),
        (
            "DFLASH2_HISTERESE_PASSOS_MIN",
            _resolver_padrao(
                "DFLASH2_HISTERESE_PASSOS_MIN",
                None if dflash2_histerese_passos_min is None else str(int(dflash2_histerese_passos_min)),
                "8",
            ),
        ),
        (
            "DFLASH2_REHABILITAR_COOLDOWN_BASE",
            _resolver_padrao(
                "DFLASH2_REHABILITAR_COOLDOWN_BASE",
                None if dflash2_rehabilitar_cooldown_base is None else str(int(dflash2_rehabilitar_cooldown_base)),
                "24",
            ),
        ),
        (
            "DFLASH2_REHABILITAR_SONDA_PASSOS",
            _resolver_padrao(
                "DFLASH2_REHABILITAR_SONDA_PASSOS",
                None if dflash2_rehabilitar_sonda_passos is None else str(int(dflash2_rehabilitar_sonda_passos)),
                "6",
            ),
        ),
        (
            "DFLASH2_MIN_NOVOS_REATIVAR",
            _resolver_padrao(
                "DFLASH2_MIN_NOVOS_REATIVAR",
                None if dflash2_min_novos_reativar is None else str(int(dflash2_min_novos_reativar)),
                "64",
            ),
        ),
    ]
    chaves_gerenciadas = {c for c, _ in campos_destino} | {c for c, _ in campos_padrao}
    campos_extras: list[tuple[str, str]] = [
        (str(chave), str(valor))
        for chave, valor in anteriores.items()
        if chave not in chaves_gerenciadas
    ]

    linhas: list[str] = []
    for chave, valor in (*campos_destino, *campos_padrao, *campos_extras):
        if not chave or any(c in chave for c in ("\n", "\r", "\x00", "=")):
            raise ValueError(f"invalid environment variable name: {chave!r}")
        if any(c in valor for c in ("\n", "\r", "\x00")):
            raise ValueError(f"invalid control character in {chave}")
        linhas.append(f"{chave}={valor}")
    return "\n".join(linhas) + "\n"


def sondar_worker_socket(caminho_socket: str, prazo_conexao_s: float = 2.0) -> tuple[bool, dict[str, Any] | None]:
    """Verifica se o worker responde `{"acao": "estado"}` no socket Unix.

    @param caminho_socket Caminho do socket Unix do worker.
    @param prazo_conexao_s Tempo limite da conexão e leitura de resposta.
    @return Tupla `(pronto, payload_json)`.
    @llmdoc Garante que o worker não apenas criou o arquivo de socket, mas concluiu o carregamento na GPU
            e está pronto para atender requisições antes de reiniciar o servidor HTTP 8080.
    """
    if not Path(caminho_socket).exists():
        return False, None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.settimeout(prazo_conexao_s)
            cli.connect(caminho_socket)
            cli.sendall(b'{"acao":"estado"}\n')
            buf = bytearray()
            while len(buf) < 65536:
                pedaco = cli.recv(4096)
                if not pedaco:
                    break
                buf.extend(pedaco)
                if b"\n" in pedaco:
                    break
        linha = bytes(buf).splitlines()[0].decode("utf-8", errors="replace") if buf else ""
        dados = json.loads(linha) if linha else None
        if isinstance(dados, dict) and dados.get("tipo") == "estado" and dados.get("ok") is True:
            return True, dados
        return False, dados if isinstance(dados, dict) else None
    except (OSError, ValueError):
        return False, None


def _systemctl(*args: str, prazo_s: float = 120.0) -> subprocess.CompletedProcess[str]:
    """Executa um subcomando `systemctl` sem shell e devolve o resultado.

    @param args Argumentos após `systemctl`.
    @param prazo_s Tempo limite em segundos.
    @return `CompletedProcess` com stdout/stderr capturados em texto.
    @llmdoc Lista de argumentos direta, sem interpolação em shell.
    """
    return subprocess.run(
        ["systemctl", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=prazo_s,
    )


def _servico_ativo(unidade: str) -> bool:
    """Informa se uma unidade systemd está `active`.

    @param unidade Nome da unidade systemd.
    @return True quando `systemctl is-active --quiet` retorna 0.
    @llmdoc Usado durante a espera do worker para detectar queda imediata sem aguardar o timeout inteiro.
    """
    res = _systemctl("is-active", "--quiet", unidade, prazo_s=15.0)
    return res.returncode == 0


def _servico_falhou(unidade: str) -> bool:
    """Informa se uma unidade systemd entrou em estado `failed` ou caiu em `auto-restart`.

    @param unidade Nome da unidade systemd.
    @return True quando `is-failed` retorna 0 ou `SubState` é `auto-restart`/`failed`.
    @llmdoc Acelera o rollback imediato quando o worker aborta na inicialização mesmo com `Restart=on-failure`.
    """
    res = _systemctl("is-failed", "--quiet", unidade, prazo_s=15.0)
    if res.returncode == 0:
        return True
    res_sub = _systemctl("show", "-p", "SubState", "--value", unidade, prazo_s=15.0)
    sub = (res_sub.stdout or "").strip().lower()
    return sub in ("failed", "auto-restart")


def _ultimas_linhas_journal(unidade: str, linhas: int = 12) -> str:
    """Captura as últimas linhas do `journalctl` de uma unidade para diagnóstico de erro.

    @param unidade Nome da unidade systemd.
    @param linhas Quantidade máxima de linhas.
    @return Trecho resumido do log (ou string vazia se indisponível).
    @llmdoc Registrado em `troca-modelo-estado.json` em caso de falha na troca.
    """
    try:
        res = subprocess.run(
            ["journalctl", "-u", unidade, "-n", str(linhas), "--no-pager", "-o", "cat"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
        return (res.stdout or "").strip()[-600:]
    except (OSError, subprocess.SubprocessError):
        return ""


def _estado_em_andamento(caminho_estado: Path) -> bool:
    """Informa se `caminho_estado` já possui uma troca marcada com `in_progress=True`.

    @param caminho_estado Caminho do JSON de status da troca.
    @return True se o arquivo existe, é JSON válido e tem `in_progress` verdadeiro (ou `em_andamento`, a chave do
            arquivo gravado por versões anteriores).
    @llmdoc Permite detectar falhas de validação após o HTTP já ter reservado a fila e gravado `in_progress=True`.
    """
    try:
        if not caminho_estado.is_file():
            return False
        dados = json.loads(caminho_estado.read_text(encoding="utf-8"))
        return isinstance(dados, dict) and bool(dados.get("in_progress", dados.get("em_andamento")))
    except (OSError, ValueError, TypeError):
        return False


def sondar_http(
    *,
    host: str = HTTP_HOST_PADRAO,
    porta: int = HTTP_PORTA_PADRAO,
    prazo_conexao_s: float = 2.0,
) -> tuple[bool, int | None]:
    """Executa uma sondagem `GET /health` no servidor HTTP local e verifica HTTP 200.

    @param host Endereço em que o serviço HTTP atende.
    @param porta Porta TCP do serviço HTTP.
    @param prazo_conexao_s Tempo limite em segundos da conexão e leitura.
    @return Tupla `(status_200, codigo_http_ou_none)`.
    @llmdoc Usa `http.client` da stdlib sem dependências externas e envia `Host` explícito desse endereço, que precisa estar
            em `--allowed-hosts` num servidor externo. `/health` responde sem token.
    """
    con = http.client.HTTPConnection(host, int(porta), timeout=prazo_conexao_s)
    try:
        nome = f"[{host}]" if ":" in host else host
        con.request("GET", "/health", headers={"Host": f"{nome}:{int(porta)}"})
        resp = con.getresponse()
        resp.read()
        return resp.status == 200, int(resp.status)
    except (OSError, http.client.HTTPException):
        return False, None
    finally:
        con.close()


def aguardar_http_saudavel(
    unidade_http: str,
    *,
    host: str = HTTP_HOST_PADRAO,
    porta: int = HTTP_PORTA_PADRAO,
    prazo_s: float = PRAZO_HTTP_PADRAO_S,
    intervalo_s: float = 0.5,
) -> None:
    """Aguarda `GET /health` devolver HTTP 200 após o reinício do serviço HTTP.

    @param unidade_http Nome da unidade systemd do servidor HTTP 8080.
    @param host Endereço em que o serviço HTTP atende.
    @param porta Porta TCP do serviço HTTP.
    @param prazo_s Prazo máximo em segundos para confirmação de saúde.
    @param intervalo_s Intervalo entre sondagens consecutivas.
    @return None quando o serviço responde HTTP 200.
    @throws RuntimeError Se a unidade falhar na subida ou estourar `prazo_s` sem HTTP 200.
    @llmdoc Impede marcar `fase="concluido"` antes de confirmar que o HTTP 8080 subiu de fato saudável.
    """
    limite = time.monotonic() + max(0.0, float(prazo_s))
    ultimo_status: int | None = None
    while True:
        ok, ultimo_status = sondar_http(host=host, porta=porta)
        if ok:
            return
        if _servico_falhou(unidade_http):
            detalhe_log = _ultimas_linhas_journal(unidade_http)
            raise RuntimeError(f"{unidade_http} failed during startup: {detalhe_log}")
        restante = limite - time.monotonic()
        if restante <= 0:
            break
        time.sleep(min(intervalo_s, restante))
    ativo = _servico_ativo(unidade_http)
    detalhe_log = _ultimas_linhas_journal(unidade_http)
    raise RuntimeError(
        f"timed out after {int(prazo_s)}s waiting for http://{host}:{int(porta)}/health "
        f"(service active={ativo}, last status={ultimo_status}): {detalhe_log}"
    )


def liberar_reserva_http(
    unidade_http: str,
    *,
    host: str = HTTP_HOST_PADRAO,
    porta: int = HTTP_PORTA_PADRAO,
    forcar_restart: bool = False,
) -> None:
    """Libera a reserva da `FilaMultiplexada` no HTTP 8080 após falha/rollback de troca.

    @param unidade_http Nome da unidade systemd do servidor HTTP 8080.
    @param host Endereço em que o serviço HTTP atende.
    @param porta Porta TCP do serviço HTTP.
    @param forcar_restart Quando True, reinicia diretamente `unidade_http` (usado no rollback pós-restart HTTP).
    @return None
    @throws RuntimeError Se o fallback `systemctl restart` falhar.
    @llmdoc Deve ser chamada somente após gravar `em_andamento=False` no JSON de estado: o servidor que reservou a fila
            vê o fim da troca nesse arquivo e a libera sozinho em poucos segundos (`ControladorTrocaModelo`), sem
            derrubar conexões. Se ele não estiver saudável, cai para `systemctl restart`.
    """
    if not forcar_restart:
        ok, _status = sondar_http(host=host, porta=porta)
        if ok:
            return
    res = _systemctl("restart", unidade_http, prazo_s=60.0)
    if res.returncode != 0:
        detalhe = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"failed to restart {unidade_http}: {detalhe}")


def executar_troca(opcoes: argparse.Namespace) -> int:
    """Executa a troca completa de modelo/perfil com rollback automático em erro.

    @param opcoes Argumentos validados por `ler_argumentos()`.
    @return 0 em sucesso, 1 em erro (já persistido em `estado_arquivo`).
    @llmdoc Valida destino gravando `fase="erro"` sem derrubar o worker vivo; em falhas após alterar arquivos
            ou serviços, restaura backups válidos (ou remove arquivos novos se não havia backup), reinicia
            worker anterior quando restaurado, grava `fase="erro"` e libera/reinicia o serviço HTTP.
    """
    modelo = str(opcoes.modelo)
    caminho_estado = Path(opcoes.estado_arquivo)
    caminho_config = Path(opcoes.config_arquivo)
    caminho_env = Path(opcoes.env_arquivo)
    perfil_id = f"{opcoes.vagas}x{opcoes.contexto}"
    producao = opcoes.producao or f"MI300X-{modelo.upper()}-{perfil_id.upper()}"
    rotulo = opcoes.rotulo
    http_host = str(getattr(opcoes, "http_host", HTTP_HOST_PADRAO))
    http_porta = int(getattr(opcoes, "http_porta", HTTP_PORTA_PADRAO))
    prazo_http_s = float(getattr(opcoes, "prazo_http_s", PRAZO_HTTP_PADRAO_S))
    estado_anterior_em_andamento = _estado_em_andamento(caminho_estado)

    try:
        from redline.engine.gpu_arch import detectar_alvo_gpu

        if modelo not in MODELOS_PERMITIDOS_MI300:
            raise ValueError(f"unsupported model: {modelo!r}")
        perfil_par = (int(opcoes.vagas), int(opcoes.contexto))
        if perfil_par not in PERFIS_PERMITIDOS_MI300[modelo]:
            raise ValueError(f"unsupported profile {opcoes.vagas}x{opcoes.contexto} for {modelo}")

        alvo_gpu = detectar_alvo_gpu()
        alvos_modelo = ALVOS_MODELO_MI300[modelo]
        if alvo_gpu not in alvos_modelo:
            raise ValueError(
                f"model {modelo!r} requires GPU architecture {', '.join(alvos_modelo)}, "
                f"but detected target is {alvo_gpu!r}"
            )
        alvos_pf = ALVOS_PERFIL_RESTRITO.get((modelo, perfil_par[0], perfil_par[1]), alvos_modelo)
        if alvo_gpu not in alvos_pf:
            raise ValueError(
                f"profile {opcoes.vagas}x{opcoes.contexto} for {modelo!r} requires GPU architecture "
                f"{', '.join(alvos_pf)}, but detected target is {alvo_gpu!r}"
            )

        pasta_core_efetiva = Path(opcoes.pasta_core)
        if _pasta_core_aponta_outra_arq(pasta_core_efetiva, alvo_gpu):
            raise ValueError(
                f"core build directory {pasta_core_efetiva} targets a different GPU architecture "
                f"than detected {alvo_gpu!r}"
            )
        sos_req = SOS_OBRIGATORIOS_MODELO[modelo]
        faltando_so = [so for so in sos_req if not (pasta_core_efetiva / so).is_file()]
        if faltando_so:
            raise FileNotFoundError(
                f"required compiled libraries missing in {pasta_core_efetiva} for {modelo} ({alvo_gpu}): "
                f"{', '.join(faltando_so)}"
            )

        pasta_modelo = Path(opcoes.pasta_modelo or MODELOS_PERMITIDOS_MI300[modelo])
        if not pasta_modelo.is_dir():
            raise FileNotFoundError(f"model weights directory not found: {pasta_modelo}")
        arqs_pesos = ARQUIVOS_PESOS_OBRIGATORIOS[modelo]
        faltando_pesos = [arq for arq in arqs_pesos if not (pasta_modelo / arq).is_file()]
        if faltando_pesos:
            raise FileNotFoundError(
                f"model weights directory missing {', '.join(faltando_pesos)}: {pasta_modelo}"
            )
    except (ValueError, FileNotFoundError) as erro:
        mensagem = str(erro)
        try:
            gravar_estado(
                caminho_estado,
                em_andamento=False,
                fase="erro",
                modelo=modelo,
                producao=producao,
                perfil=perfil_id,
                rotulo=rotulo,
                erro=mensagem,
            )
        except OSError:
            pass
        if estado_anterior_em_andamento:
            try:
                liberar_reserva_http(
                    opcoes.unidade_http,
                    host=http_host,
                    porta=http_porta,
                    forcar_restart=False,
                )
            except Exception as erro_http:
                mensagem = f"{mensagem} (http release also failed: {erro_http})"
                try:
                    gravar_estado(
                        caminho_estado,
                        em_andamento=False,
                        fase="erro",
                        modelo=modelo,
                        producao=producao,
                        perfil=perfil_id,
                        rotulo=rotulo,
                        erro=mensagem,
                    )
                except OSError:
                    pass
        print(f"trocar_modelo_mi300: error: {mensagem}", file=sys.stderr, flush=True)
        return 1

    if opcoes.atraso_inicial > 0:
        time.sleep(float(opcoes.atraso_inicial))

    backup_config = caminho_config.read_text(encoding="utf-8") if caminho_config.is_file() else None
    backup_env = caminho_env.read_text(encoding="utf-8") if caminho_env.is_file() else None
    env_anterior = ler_env_worker(caminho_env)
    config_anterior: dict[str, Any] = {}
    if backup_config:
        try:
            lido = json.loads(backup_config)
            if isinstance(lido, dict):
                config_anterior = lido
        except ValueError:
            config_anterior = {}

    def _restaurar_anterior() -> None:
        if backup_config is not None:
            gravar_texto_atomico(caminho_config, backup_config)
        else:
            caminho_config.unlink(missing_ok=True)
        if backup_env is not None:
            gravar_texto_atomico(caminho_env, backup_env)
        else:
            caminho_env.unlink(missing_ok=True)
        # A20/A17: religa o worker sempre que houver config ou env anterior válido.
        if backup_config is not None or backup_env is not None:
            res_rest = _systemctl("restart", opcoes.unidade_worker, prazo_s=90.0)
            if res_rest.returncode != 0:
                detalhe = (res_rest.stderr or res_rest.stdout or "").strip()
                raise RuntimeError(f"failed to restart {opcoes.unidade_worker} during rollback: {detalhe}")

    arquivos_alterados = False
    http_foi_reiniciado = False

    try:
        gravar_estado(
            caminho_estado,
            em_andamento=True,
            fase="preparando_config",
            modelo=modelo,
            producao=producao,
            perfil=perfil_id,
            rotulo=rotulo,
        )
        nova_config = montar_config_mi300(
            config_anterior,
            modelo=modelo,
            pasta_modelo=pasta_modelo,
            vagas=opcoes.vagas,
            contexto=opcoes.contexto,
            pasta_core=opcoes.pasta_core,
            caminho_socket=opcoes.socket,
        )
        novo_env = formatar_env_worker(
            pasta_modelo=pasta_modelo,
            pasta_core=opcoes.pasta_core,
            contexto=opcoes.contexto,
            vagas=opcoes.vagas,
            caminho_socket=opcoes.socket,
            env_anterior=env_anterior,
        )
        arquivos_alterados = True
        gravar_texto_atomico(caminho_config, json.dumps(nova_config, ensure_ascii=False, indent=2) + "\n")
        gravar_texto_atomico(caminho_env, novo_env)

        gravar_estado(
            caminho_estado,
            em_andamento=True,
            fase="reiniciando_worker",
            modelo=modelo,
            producao=producao,
            perfil=perfil_id,
            rotulo=rotulo,
        )
        # Parar explicitamente primeiro garante remoção limpa do socket antigo antes do novo worker subir.
        _systemctl("stop", opcoes.unidade_worker, prazo_s=60.0)
        try:
            Path(opcoes.socket).unlink()
        except FileNotFoundError:
            pass
        res_start = _systemctl("start", opcoes.unidade_worker, prazo_s=60.0)
        if res_start.returncode != 0:
            detalhe = (res_start.stderr or res_start.stdout or "").strip()
            raise RuntimeError(f"failed to start {opcoes.unidade_worker}: {detalhe}")

        gravar_estado(
            caminho_estado,
            em_andamento=True,
            fase="aguardando_worker",
            modelo=modelo,
            producao=producao,
            perfil=perfil_id,
            rotulo=rotulo,
        )
        limite = time.monotonic() + float(opcoes.prazo_worker_s)
        pronto = False
        ultimo_estado_worker: dict[str, Any] | None = None
        while time.monotonic() < limite:
            ok, dados_worker = sondar_worker_socket(opcoes.socket)
            if ok:
                pronto = True
                ultimo_estado_worker = dados_worker
                break
            if _servico_falhou(opcoes.unidade_worker):
                detalhe_log = _ultimas_linhas_journal(opcoes.unidade_worker)
                raise RuntimeError(f"{opcoes.unidade_worker} failed during startup: {detalhe_log}")
            time.sleep(1.5)
        if not pronto:
            ativo = _servico_ativo(opcoes.unidade_worker)
            detalhe_log = _ultimas_linhas_journal(opcoes.unidade_worker)
            raise RuntimeError(
                f"timed out after {int(opcoes.prazo_worker_s)}s waiting for {opcoes.socket} "
                f"(service active={ativo}): {detalhe_log}"
            )
        _ = ultimo_estado_worker

        gravar_estado(
            caminho_estado,
            em_andamento=True,
            fase="reiniciando_http",
            modelo=modelo,
            producao=producao,
            perfil=perfil_id,
            rotulo=rotulo,
        )
        http_foi_reiniciado = True
        res_http = _systemctl("restart", opcoes.unidade_http, prazo_s=60.0)
        if res_http.returncode != 0:
            detalhe = (res_http.stderr or res_http.stdout or "").strip()
            raise RuntimeError(f"failed to restart {opcoes.unidade_http}: {detalhe}")

        aguardar_http_saudavel(
            opcoes.unidade_http,
            host=http_host,
            porta=http_porta,
            prazo_s=prazo_http_s,
        )

        gravar_estado(
            caminho_estado,
            em_andamento=False,
            fase="concluido",
            modelo=modelo,
            producao=producao,
            perfil=perfil_id,
            rotulo=rotulo,
        )
        return 0
    except Exception as erro:
        mensagem = str(erro)
        if arquivos_alterados:
            try:
                _restaurar_anterior()
            except Exception as erro_rollback:
                mensagem = f"{mensagem} (rollback also failed: {erro_rollback})"
        try:
            gravar_estado(
                caminho_estado,
                em_andamento=False,
                fase="erro",
                modelo=modelo,
                producao=producao,
                perfil=perfil_id,
                rotulo=rotulo,
                erro=mensagem,
            )
        except OSError:
            pass
        try:
            liberar_reserva_http(
                opcoes.unidade_http,
                host=http_host,
                porta=http_porta,
                forcar_restart=http_foi_reiniciado,
            )
        except Exception as erro_http:
            mensagem = f"{mensagem} (http recovery also failed: {erro_http})"
            try:
                gravar_estado(
                    caminho_estado,
                    em_andamento=False,
                    fase="erro",
                    modelo=modelo,
                    producao=producao,
                    perfil=perfil_id,
                    rotulo=rotulo,
                    erro=mensagem,
                )
            except OSError:
                pass
        print(f"trocar_modelo_mi300: error: {mensagem}", file=sys.stderr, flush=True)
        return 1


def ler_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos CLI do orquestrador MI300X.

    @param argv Lista opcional de argumentos (None usa `sys.argv[1:]`).
    @return Namespace validado com `vagas`, `contexto` e `rotulo` sempre preenchidos.
    @llmdoc `allow_abbrev=False` impede colisão silenciosa de flags. Aceita tanto `--vagas` + `--contexto`
            quanto a forma abreviada `--perfil <VAGAS>x<CONTEXTO>` e gera `--rotulo` automático se omitido.
    """
    p = argparse.ArgumentParser(
        prog="trocar_modelo_mi300.py",
        description="Orchestrates a live model/profile switch on the MI300X server (gfx942).",
        allow_abbrev=False,
    )
    p.add_argument("--modelo", required=True, choices=tuple(MODELOS_PERMITIDOS_MI300.keys()))
    p.add_argument("--perfil", default="", help="Short profile <vagas>x<contexto> (e.g. 8x262144)")
    p.add_argument("--vagas", type=int, default=None)
    p.add_argument("--contexto", type=int, default=None)
    p.add_argument("--producao", default="")
    p.add_argument("--pasta-modelo", default="")
    p.add_argument("--pasta-core", default=None)
    p.add_argument("--socket", default=SOCKET_PADRAO)
    p.add_argument("--rotulo", default="")
    p.add_argument("--estado-arquivo", default=str(ESTADO_TROCA_PADRAO))
    p.add_argument("--config-arquivo", default=str(CONFIG_MI300_PADRAO))
    p.add_argument("--env-arquivo", default=str(ENV_WORKER_PADRAO))
    p.add_argument("--unidade-worker", default=UNIDADE_WORKER_PADRAO)
    p.add_argument("--unidade-http", default=UNIDADE_HTTP_PADRAO)
    p.add_argument("--atraso-inicial", type=float, default=1.0)
    p.add_argument("--prazo-worker-s", type=float, default=PRAZO_WORKER_PADRAO_S)
    p.add_argument("--http-host", default=HTTP_HOST_PADRAO)
    p.add_argument("--http-porta", type=int, default=HTTP_PORTA_PADRAO)
    p.add_argument("--prazo-http-s", type=float, default=PRAZO_HTTP_PADRAO_S)
    opcoes = p.parse_args(argv)

    if opcoes.perfil:
        partes = str(opcoes.perfil).strip().lower().split("x", 1)
        if len(partes) != 2 or not partes[0].isdigit() or not partes[1].isdigit():
            p.error(f"invalid --perfil: {opcoes.perfil!r} (expected <vagas>x<contexto>, e.g. 8x262144)")
        pv, pc = int(partes[0]), int(partes[1])
        if opcoes.vagas is not None and opcoes.vagas != pv:
            p.error(f"--vagas ({opcoes.vagas}) conflicts with --perfil ({opcoes.perfil})")
        if opcoes.contexto is not None and opcoes.contexto != pc:
            p.error(f"--contexto ({opcoes.contexto}) conflicts with --perfil ({opcoes.perfil})")
        opcoes.vagas = pv
        opcoes.contexto = pc

    if opcoes.vagas is None or opcoes.contexto is None:
        p.error("provide --vagas and --contexto (or --perfil <vagas>x<contexto>)")

    if not opcoes.pasta_core:
        opcoes.pasta_core = _pasta_core_padrao_switcher()

    if not str(opcoes.rotulo or "").strip():
        slug_modelo = str(opcoes.modelo).lower().replace(".", "").replace(" ", "-")
        opcoes.rotulo = f"switch-{slug_modelo}-{opcoes.vagas}x{opcoes.contexto}-{int(time.time())}"

    return opcoes


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI.

    @param argv Lista opcional de argumentos.
    @return Código de saída (0 = sucesso, 1 = falha).
    @llmdoc Propaga erros de validação antes de mexer no worker vivo.
    """
    opcoes = ler_argumentos(argv)
    return executar_troca(opcoes)


if __name__ == "__main__":
    sys.exit(main())
