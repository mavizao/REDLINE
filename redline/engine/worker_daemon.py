"""Standalone UNIX-socket NDJSON worker daemon for REDLINE on AMD Instinct MI300X.

Responsibilities:
- Auto-detect the model architecture from `<model_dir>/config.json`:
  - `Qwen4-35B-A3B` (`model_type == "qwen4_moe"` or `hidden_size == 2048`): initializes `MotorQwen4MI300`.
  - `Qwen3.8-Flash-Next` (default): initializes `MotorStandaloneMI300` (HIP Graph Occ=4, PLE pinned RAM,
    continuous batching B=1..8, native 262k context and up to 1M with YaRN, DFlash2 T=8 + MTP3 T=4).
- Bind and serve the UNIX domain socket (`/run/redline/worker-mi300.sock`, or `--socket` / `REDLINE_SOCKET_PATH`)
  speaking the exact NDJSON streaming protocol consumed by `redline.server.backend.mi300_worker`.
- Clean shutdown on `SIGINT`/`SIGTERM`, unlinking the socket and releasing engine resources.
- Provide `--prova-fumaca` / `--smoke-test` for standalone GPU verification.

@package redline.engine
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from redline import __version__
from redline.engine.contas_midia import TIMEOUT_DECODIFICACAO_VIDEO_S, TIMEOUT_SUBPROCESSO_MIDIA_S
from redline.engine.flash_next_engine import (
    CONTEXTO_MAXIMO_ABI,
    CONTEXTO_PADRAO_FLASH,
    PASTA_MODELO_PADRAO,
    MotorStandaloneMI300,
)
from redline.engine.gpu_arch import (
    CODIGO_SAIDA_CONTEXTO_GPU_MORTO,
    aplicar_tuning_clock_gpu,
    detectar_alvo_gpu,
    eh_erro_contexto_gpu_fatal,
    ler_intervalo_sonda_gpu_ociosa_s,
    pasta_core_padrao_gpu,
    placa_ativa,
    registrar_monitor_gpu_fatal,
)
from redline.engine.host_resources import travar_ram_do_processo
from redline.engine.paginas_pdf import PRAZO_POR_PAGINA_S
from redline.engine.placas.contadores_gfx950 import reservar_contadores
from redline.engine.qwen4_engine import (
    CONTEXTO_MAXIMO_QWEN4,
    MotorQwen4MI300,
)
from redline.engine.mistral5_engine import (
    CONTEXTO_MAXIMO_MISTRAL5,
    MotorMistral5MI350,
)

SOCKET_PADRAO = Path(os.environ.get("REDLINE_SOCKET_PATH", "/run/redline/worker-mi300.sock"))
CONTEXTO_PADRAO_DAEMON = CONTEXTO_PADRAO_FLASH
INTERVALO_SINAL_PREPARO_S = 10.0
"""Tempo entre dois eventos `preparando`, bem abaixo do menor prazo de leitura do servidor HTTP."""


def _detectar_modelo_mistral5(pasta_modelo: Path) -> bool:
    """Detecta em `<pasta_modelo>/params.json` se o checkpoint pertence à arquitetura Mistral 5 Flash MXFP4.

    @param pasta_modelo Diretório do checkpoint.
    @return True se `params.json` contém `hybrid_layer_pattern` e `dim == 5632` (NemoChonk-Flash-422B).
    @llmdoc Diferencia Mistral 5 Flash MXFP4 dos checkpoints Qwen (`config.json`) sem exigir flag extra.
    """
    arq_params = Path(pasta_modelo) / "params.json"
    if not arq_params.is_file():
        return False
    try:
        params = json.loads(arq_params.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(params.get("hybrid_layer_pattern")) and int(params.get("dim") or 0) == 5632


def _detectar_modelo_qwen4(pasta_modelo: Path) -> bool:
    """Detecta em `<pasta_modelo>/config.json` se o checkpoint pertence à arquitetura `Qwen4` (`qwen4_moe`).

    @param pasta_modelo Diretório do checkpoint FP8.
    @return True se `model_type == "qwen4_moe"` ou `text_config.hidden_size == 2048`; False caso contrário.
    @llmdoc Mantém compatibilidade total com `Qwen3.8-Flash-Next` (`hidden_size == 2560`) sem exigir flag extra.
    """
    arq_cfg = Path(pasta_modelo) / "config.json"
    if not arq_cfg.is_file():
        return False
    try:
        cfg = json.loads(arq_cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    text_cfg = cfg.get("text_config") or cfg
    if str(cfg.get("model_type") or "") == "qwen4_moe" or str(text_cfg.get("model_type") or "") == "qwen4_moe":
        return True
    return text_cfg.get("hidden_size") == 2048


def _log(msg: str) -> None:
    """Imprime linha de log com flush imediato para journald/systemd.

    @param msg Mensagem de log.
    @return None
    @llmdoc Garante visibilidade em tempo real no log do serviço systemd.
    """
    print(msg, flush=True)


def _invocar_geracao_motor(
    motor: Any,
    requisicao: dict[str, Any],
    midias: list[dict[str, Any]] | None,
) -> Any:
    """Despacha geração de streaming para o motor, repassando `midias` quando suportado pela assinatura.

    @param motor Instância residente de `MotorStandaloneMI300`, `MotorQwen4MI300`, `MotorMistral5MI350` ou adaptador compatível.
    @param requisicao Dicionário completo da requisição NDJSON.
    @param midias Lista de mídias extraída de `requisicao.get("midias") or None`.
    @return Iterador de eventos de streaming emitido pelo motor (ou evento de erro fail-loud `pedido_invalido=True`
            quando `midias` é não vazio e o motor não aceita o parâmetro `midias`).
    @throws AttributeError Se `motor` não expuser `gerar_streaming_requisicao` nem `gerar`.
    @llmdoc Em texto puro (`not midias`), invoca `fn(requisicao)` diretamente sem overhead; nunca descarta
            mídias silenciosamente quando o motor carregado não aceita entradas multimodais.
    """
    fn = getattr(motor, "gerar_streaming_requisicao", None) or getattr(motor, "gerar", None)
    if fn is None:
        raise AttributeError(f"Engine {type(motor).__name__} implements neither 'gerar_streaming_requisicao' nor 'gerar'")
    if midias:
        try:
            sig = inspect.signature(fn)
            aceita_midias = "midias" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            aceita_midias = False
        if aceita_midias:
            return fn(requisicao, midias=midias)
        return iter(
            [
                {
                    "tipo": "erro",
                    "mensagem": "Loaded engine does not support multimodal media inputs",
                    "pedido_invalido": True,
                }
            ]
        )
    return fn(requisicao)


def _completar_arquivos(midias: list[Any] | None) -> None:
    """Põe os dados e as opções do arquivo em cada item de `midias` que aponta para outro.

    @param midias Campo `midias` do pedido, alterado no lugar. Um item com `arquivo` usa os dados e as opções do item daquela
           posição.
    @return None
    @throws ValueError Posição sem dados.
    @llmdoc Cada página digitalizada de um PDF com texto é um item, e o arquivo só viaja no primeiro. A posição vale na ordem do
            pedido; depois daqui os itens são independentes, e o motor pode mudar a ordem deles.
    """
    for item in midias or ():
        if not isinstance(item, dict) or "arquivo" not in item:
            continue
        posicao = item["arquivo"]
        origem = midias[posicao] if type(posicao) is int and 0 <= posicao < len(midias) else None
        if not isinstance(origem, dict) or "arquivo" in origem or not origem.get("dados_b64"):
            raise ValueError(f"midias item points to a file that is not in the request: {posicao!r}")
        item["dados_b64"] = origem["dados_b64"]
        item["opcoes"] = origem.get("opcoes")


def _prazo_preparo_midias(midias: list[Any] | None) -> float:
    """Soma o tempo que a conversão das mídias de um pedido pode levar.

    @param midias Campo `midias` do pedido.
    @return Segundos; zero sem PDF nem vídeo.
    @llmdoc São os mesmos prazos que a conversão aplica. Imagem não entra: decodificar uma leva milissegundos. As páginas de um
            PDF com texto são convertidas de uma vez, e só o item que traz o arquivo conta.
    """
    prazo = 0.0
    for item in midias or ():
        tipo = item.get("tipo") if isinstance(item, dict) else None
        if tipo == "video":
            prazo += TIMEOUT_DECODIFICACAO_VIDEO_S
        elif tipo == "pdf" and "arquivo" not in item:
            paginas = (item.get("opcoes") or {}).get("paginas") or 0
            paginas = len(paginas) if isinstance(paginas, list) else paginas
            prazo += TIMEOUT_SUBPROCESSO_MIDIA_S + PRAZO_POR_PAGINA_S * paginas
    return prazo


class _SinalPreparo:
    """Avisa o servidor HTTP de que o worker está vivo enquanto converte mídias.

    @llmdoc Um PDF de centenas de páginas leva mais de um minuto, sem nenhum evento do motor, e o servidor desiste de um worker
            calado. O sinal acaba no primeiro evento do motor ou no prazo da conversão: depois dele, um motor travado volta a
            ser percebido.
    """

    def __init__(self, escritor: Any, prazo_s: float) -> None:
        """Começa a avisar, se houver o que converter.

        @param escritor Saída da conexão.
        @param prazo_s Tempo máximo de aviso; zero não cria nada.
        """
        self._escritor = escritor
        self._fim = threading.Event()
        self._thread: threading.Thread | None = None
        if prazo_s > 0:
            self._thread = threading.Thread(target=self._avisar, args=(time.monotonic() + prazo_s,), daemon=True)
            self._thread.start()

    def _avisar(self, ate: float) -> None:
        """Escreve `preparando` a cada intervalo.

        @param ate Instante de `time.monotonic` em que o aviso desiste.
        @return None
        """
        while time.monotonic() < ate and not self._fim.wait(INTERVALO_SINAL_PREPARO_S):
            try:
                self._escritor.write(b'{"tipo": "preparando"}\n')
                self._escritor.flush()
            except (OSError, ValueError):
                return

    def parar(self) -> None:
        """Encerra o aviso e espera a última escrita, para ela não se misturar com um evento do motor."""
        if self._thread is not None:
            self._fim.set()
            self._thread.join()
            self._thread = None


def versao_do_motor(pasta_core: Path) -> str:
    """Identifica o código que este processo carregou.

    @param pasta_core Pasta das bibliotecas nativas.
    @return Versão do pacote e sete letras do resumo dos arquivos `.py` e `.so`, como `REDLINE 2.0.0 (3f9c1ab)`.
    @llmdoc O resumo muda com qualquer alteração, também sem versão nova nem commit. Chamar na partida, antes que uma
            atualização troque os arquivos em disco.
    """
    raiz = Path(__file__).resolve().parents[1]
    resumo = hashlib.sha256()
    for base, padrao in ((raiz, "**/*.py"), (Path(pasta_core), "*.so")):
        for arquivo in sorted(base.glob(padrao)):
            resumo.update(arquivo.relative_to(base).as_posix().encode("utf-8") + b"\0")
            resumo.update(hashlib.sha256(arquivo.read_bytes()).digest())
    return f"REDLINE {__version__} ({resumo.hexdigest()[:7]})"


def _atender_conexao(
    conn: socket.socket,
    motor: Any,
    versao: str,
    ao_erro_gpu_fatal: Callable[[str], None] | None = None,
) -> None:
    """Processa uma conexão NDJSON do servidor HTTP 8080 e envia eventos de streaming em tempo real.

    @param conn Socket Unix aceito pelo servidor.
    @param motor Instância residente de `MotorStandaloneMI300`, `MotorQwen4MI300` ou `MotorMistral5MI350`.
    @param versao Resultado de `versao_do_motor`, enviado na resposta de `estado`.
    @param ao_erro_gpu_fatal Callback opcional disparado após enviar o erro NDJSON quando a falha indica contexto HIP morto.
    @return None
    @llmdoc Preserva integralmente o campo `pedido_invalido` (e `recusa`) em eventos `{"tipo": "erro", ...}`
            emitidos pelo motor ou por validação de payload, evitando marcar o backend como `erro` em falhas 400.
    """
    try:
        with conn:
            conn.settimeout(300.0)
            leitor = conn.makefile("rb")
            escritor = conn.makefile("wb")
            sinal: _SinalPreparo | None = None
            try:
                linha_bruta = leitor.readline()
                if not linha_bruta:
                    return
                try:
                    requisicao = json.loads(linha_bruta.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    err = {
                        "tipo": "erro",
                        "mensagem": f"Invalid IPC JSON request: {exc}",
                        "pedido_invalido": True,
                    }
                    escritor.write((json.dumps(err, ensure_ascii=False) + "\n").encode("utf-8"))
                    escritor.flush()
                    return
                if not isinstance(requisicao, dict):
                    err = {
                        "tipo": "erro",
                        "mensagem": "IPC request must be a JSON object",
                        "pedido_invalido": True,
                    }
                    escritor.write((json.dumps(err, ensure_ascii=False) + "\n").encode("utf-8"))
                    escritor.flush()
                    return

                if requisicao.get("acao") == "estado":
                    resp = {"tipo": "estado", "ok": True, "versao": versao, "cache_radix": motor._metricas_cache_radix()}
                    escritor.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                    escritor.flush()
                    return

                midias = requisicao.get("midias") or None
                if midias is not None and not isinstance(midias, list):
                    err = {
                        "tipo": "erro",
                        "mensagem": "field 'midias' must be a list of media objects",
                        "pedido_invalido": True,
                    }
                    escritor.write((json.dumps(err, ensure_ascii=False) + "\n").encode("utf-8"))
                    escritor.flush()
                    return

                try:
                    _completar_arquivos(midias)
                except ValueError as exc:
                    err = {"tipo": "erro", "mensagem": str(exc), "pedido_invalido": True}
                    escritor.write((json.dumps(err, ensure_ascii=False) + "\n").encode("utf-8"))
                    escritor.flush()
                    return

                sinal = _SinalPreparo(escritor, _prazo_preparo_midias(midias))
                for evento in _invocar_geracao_motor(motor, requisicao, midias):
                    sinal.parar()
                    if isinstance(evento, dict) and evento.get("tipo") == "erro":
                        evento_out = dict(evento)
                        if evento_out.get("pedido_invalido"):
                            evento_out["pedido_invalido"] = True
                        carga = (json.dumps(evento_out, ensure_ascii=False) + "\n").encode("utf-8")
                        escritor.write(carga)
                        escritor.flush()
                        msg_ev = str(evento_out.get("mensagem") or "")
                        if (
                            not evento_out.get("pedido_invalido")
                            and ao_erro_gpu_fatal is not None
                            and eh_erro_contexto_gpu_fatal(msg_ev)
                        ):
                            ao_erro_gpu_fatal(msg_ev.splitlines()[0] if msg_ev else "GPU context failure")
                        break
                    carga = (json.dumps(evento, ensure_ascii=False) + "\n").encode("utf-8")
                    escritor.write(carga)
                    escritor.flush()
            except BrokenPipeError:
                _log("[worker] Client closed the connection during streaming (BrokenPipe)")
            except Exception as exc:
                if sinal is not None:
                    sinal.parar()
                eh_pedido_invalido = bool(getattr(exc, "pedido_invalido", False))
                evento_fn = getattr(exc, "evento", None)
                if callable(evento_fn):
                    try:
                        err = dict(evento_fn())
                        eh_pedido_invalido = bool(err.get("pedido_invalido", eh_pedido_invalido))
                    except Exception:
                        err = {"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"}
                else:
                    err = {"tipo": "erro", "mensagem": f"{type(exc).__name__}: {exc}"}
                if eh_pedido_invalido:
                    err["pedido_invalido"] = True
                    recusa = getattr(exc, "recusa", None)
                    if recusa and "recusa" not in err:
                        err["recusa"] = recusa
                else:
                    _log(f"[worker] Error while processing request: {exc}\n{traceback.format_exc()}")
                try:
                    escritor.write((json.dumps(err, ensure_ascii=False) + "\n").encode("utf-8"))
                    escritor.flush()
                except OSError:
                    pass
                if not eh_pedido_invalido and ao_erro_gpu_fatal is not None and eh_erro_contexto_gpu_fatal(exc):
                    ao_erro_gpu_fatal(f"{type(exc).__name__}: {exc}".splitlines()[0])
            finally:
                if sinal is not None:
                    sinal.parar()
                try:
                    leitor.close()
                except OSError:
                    pass
                try:
                    escritor.close()
                except OSError:
                    pass
    except OSError:
        pass


def executar_prova_fumaca(motor: Any) -> int:
    """Executa bateria rápida de coerência textual e medição de tok/s direto na GPU.

    @param motor Instância residente de `MotorStandaloneMI300` ou `MotorQwen4MI300`.
    @return Código de saída (`0` em sucesso).
    @llmdoc Valida geração greedy em prompt factual curto e em prompt de conversa via chat template.
    """
    prompts_crus = [
        ("factual", "The capital of France is"),
        ("matematica", "2 + 2 ="),
    ]
    for nome, texto in prompts_crus:
        ids = list(motor.tokenizador.encode(texto, add_special_tokens=False))
        res = motor.gerar_ids_brutos(ids, max_tokens=32, temperatura=0.0)
        _log(
            f"[smoke:{nome}] in={res['tokens_entrada']} out={res['tokens_saida']} "
            f"ttft={res['ttft_ms']:.1f}ms prefill={res['prefill_tok_s']:.1f} tok/s "
            f"decode={res['decode_tok_s']:.2f} tok/s mtp={res['mtp_tokens_por_passo']:.2f} tok/step "
            f"latch_armed={res['latch'].get('armado')} | output={res['texto']!r}"
        )

    ids_chat = motor.formatar_prompt_ids(
        [{"papel": "usuario", "conteudo": "Answer in one short sentence: what is the capital of Brazil?"}],
        variaveis_template={"enable_thinking": False},
    )
    res_chat = motor.gerar_ids_brutos(ids_chat, max_tokens=64, temperatura=0.0)
    _log(
        f"[smoke:chat] in={res_chat['tokens_entrada']} out={res_chat['tokens_saida']} "
        f"ttft={res_chat['ttft_ms']:.1f}ms prefill={res_chat['prefill_tok_s']:.1f} tok/s "
        f"decode={res_chat['decode_tok_s']:.2f} tok/s mtp={res_chat['mtp_tokens_por_passo']:.2f} tok/step "
        f"latch_armed={res_chat['latch'].get('armado')} | output={res_chat['texto']!r}"
    )
    return 0


def _aliviar_coletor() -> None:
    """Recolhe as gerações novas do coletor de lixo do Python e congela o que sobreviveu.

    @return None
    @llmdoc Sem isso, a coleta completa automática percorre o motor e o cache de prefixo inteiros e pausa todas as vagas.
            Objeto congelado continua a ser liberado pela contagem de referências; só um ciclo que morra depois de
            congelado fica na RAM.
    """
    gc.collect(1)
    gc.freeze()


def executar_daemon(motor: Any, caminho_socket: Path, versao: str) -> int:
    """Abre o socket Unix e serve requisições NDJSON continuamente até `SIGINT`/`SIGTERM`.

    @param motor Instância residente de `MotorStandaloneMI300` ou `MotorQwen4MI300`.
    @param caminho_socket Caminho absoluto do arquivo de socket Unix.
    @param versao Resultado de `versao_do_motor`.
    @return Código de saída (`0` em encerramento limpo).
    @llmdoc Cria o diretório pai, remove socket stale e aplica `chmod 660`.
    """
    caminho_socket.parent.mkdir(parents=True, exist_ok=True)
    if caminho_socket.exists():
        caminho_socket.unlink()

    servidor = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    servidor.bind(str(caminho_socket))
    os.chmod(caminho_socket, 0o660)
    servidor.listen(32)
    servidor.settimeout(0.25)

    parar = threading.Event()
    erro_gpu_fatal_msg: list[str] = []
    trava_fatal = threading.Lock()

    def _notificar_erro_gpu_fatal(motivo: str) -> None:
        with trava_fatal:
            if erro_gpu_fatal_msg:
                return
            erro_gpu_fatal_msg.append(motivo)
        _log(
            f"[worker] Fatal unrecoverable GPU/HIP context error detected ({motivo}); "
            f"exiting with status {CODIGO_SAIDA_CONTEXTO_GPU_MORTO} so the supervisor can recreate the ROCm context."
        )
        parar.set()

    def _sinal(signum: int, _frame: Any) -> None:
        _log(f"[worker] Signal {signum} received; shutting down daemon...")
        parar.set()

    signal.signal(signal.SIGTERM, _sinal)
    signal.signal(signal.SIGINT, _sinal)
    registrar_monitor_gpu_fatal(motor, _notificar_erro_gpu_fatal)

    gc.collect()
    gc.freeze()
    _log(f"[worker] {travar_ram_do_processo()}")
    atendentes: list[threading.Thread] = []
    proximo_alivio = 0.0
    _log(f"[worker] REDLINE daemon listening on unix://{caminho_socket}")
    try:
        while not parar.is_set():
            if atendentes and time.monotonic() >= proximo_alivio:
                atendentes = [t for t in atendentes if t.is_alive()]
                _aliviar_coletor()
                proximo_alivio = time.monotonic() + 1.0
            try:
                conn, _ = servidor.accept()
            except socket.timeout:
                continue
            except OSError:
                if parar.is_set():
                    break
                raise
            t_req = threading.Thread(
                target=_atender_conexao,
                args=(conn, motor, versao, _notificar_erro_gpu_fatal),
                daemon=True,
            )
            t_req.start()
            atendentes.append(t_req)
    finally:
        registrar_monitor_gpu_fatal(motor, None)
        try:
            servidor.close()
        except OSError:
            pass
        try:
            if caminho_socket.exists():
                caminho_socket.unlink()
        except OSError:
            pass
        if erro_gpu_fatal_msg:
            prazo_join = time.monotonic() + 1.0
            for t_at in list(atendentes):
                restante = prazo_join - time.monotonic()
                if restante <= 0.0:
                    break
                t_at.join(timeout=restante)
            _log(f"[worker] REDLINE daemon stopped (exit={CODIGO_SAIDA_CONTEXTO_GPU_MORTO}, dead GPU context).")
        else:
            motor.fechar()
            _log("[worker] REDLINE daemon stopped.")
    return CODIGO_SAIDA_CONTEXTO_GPU_MORTO if erro_gpu_fatal_msg else 0


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do worker REDLINE (`python -m redline.engine.worker_daemon`).

    @param argv Argumentos opcionais de linha de comando.
    @return Código de saída do processo.
    @llmdoc Suporta `--modelo`, `--core`, `--contexto-max`, `--vagas`, `--socket` e `--prova-fumaca`/`--smoke-test`.
    """
    parser = argparse.ArgumentParser(
        description="REDLINE worker daemon (Flash-Next / Qwen4 / Mistral5)"
    )
    parser.add_argument("--modelo", "--model", dest="modelo", type=Path, default=PASTA_MODELO_PADRAO, help="Model checkpoint directory")
    parser.add_argument(
        "--core",
        "--build-dir",
        dest="core",
        type=Path,
        default=None,
        help="Compiled native GPU .so library directory (default: auto-detected build/<arch>)",
    )
    parser.add_argument(
        "--contexto-max",
        "--max-context",
        dest="contexto_max",
        type=int,
        default=None,
        help="Max context per slot in tokens (multiple of 16; default 262144; up to 1048576, with YaRN above 262144 on Flash-Next)",
    )
    parser.add_argument(
        "--vagas",
        "--slots",
        dest="vagas",
        type=int,
        default=8,
        help="Concurrent slots in paged HBM3 pool (1..8 Flash-Next & Mistral5, 1..16 Qwen4; default 8)",
    )
    parser.add_argument("--socket", type=Path, default=SOCKET_PADRAO, help="UNIX IPC socket path")
    parser.add_argument("--prova-fumaca", "--smoke-test", dest="prova_fumaca", action="store_true", help="Run GPU smoke test and exit")
    args = parser.parse_args(argv)
    if args.core is None:
        args.core = pasta_core_padrao_gpu()
    try:
        ler_intervalo_sonda_gpu_ociosa_s()
    except ValueError as exc:
        parser.error(str(exc))
    versao = versao_do_motor(args.core)
    _log(f"[worker] {versao}")

    alvo_gpu = detectar_alvo_gpu()
    # O ROCr só lê o ambiente ao carregar: corrigir aqui seria tarde. Sem estas variáveis a placa pode errar contas.
    faltam = [f"{k}={v}" for k, v in placa_ativa().LIMITES.ambiente_rocr if os.environ.get(k) != v]
    if faltam:
        parser.error(
            f"{' '.join(faltam)} is missing from the environment, and without it this GPU can return wrong results. "
            f"Under systemd, update the units with `sudo {Path(__file__).resolve().parents[2]}/deploy/install.sh --install-systemd` "
            "(plus the options of the first installation) and start the service again. Otherwise, use `python -m redline serve`."
        )
    if placa_ativa().LIMITES.reservar_contadores:
        reservar_contadores(_log)
    eh_mistral5 = _detectar_modelo_mistral5(args.modelo)
    eh_qwen4 = (not eh_mistral5) and _detectar_modelo_qwen4(args.modelo)
    max_vagas = 16 if eh_qwen4 else 8
    if args.vagas < 1 or args.vagas > max_vagas:
        parser.error(f"--vagas must be in [1, {max_vagas}] (got {args.vagas})")
    aplicar_tuning_clock_gpu(alvo=alvo_gpu)
    if eh_mistral5:
        ctx_max = int(args.contexto_max) if args.contexto_max is not None else CONTEXTO_PADRAO_DAEMON
        if ctx_max > CONTEXTO_MAXIMO_MISTRAL5:
            parser.error(f"--max-context exceeds Mistral5 limit {CONTEXTO_MAXIMO_MISTRAL5} (got {ctx_max})")
        _log(f"[worker] REDLINE architecture: Mistral5-Flash-422B (contexto_max={ctx_max:,}, vagas={args.vagas})")
        motor: Any = MotorMistral5MI350(
            pasta_modelo=args.modelo,
            pasta_core=args.core,
            contexto_maximo=ctx_max,
            vagas=args.vagas,
        )
    elif eh_qwen4:
        ctx_max = int(args.contexto_max) if args.contexto_max is not None else CONTEXTO_PADRAO_DAEMON
        if ctx_max > CONTEXTO_MAXIMO_QWEN4:
            parser.error(f"--max-context exceeds Qwen4 limit {CONTEXTO_MAXIMO_QWEN4} (got {ctx_max})")
        _log(f"[worker] REDLINE architecture: Qwen4-35B-A3B (contexto_max={ctx_max:,}, vagas={args.vagas})")
        motor = MotorQwen4MI300(
            pasta_modelo=args.modelo,
            pasta_core=args.core,
            contexto_max=ctx_max,
            vagas=args.vagas,
            log=_log,
        )
    else:
        ctx_max = int(args.contexto_max) if args.contexto_max is not None else CONTEXTO_PADRAO_DAEMON
        if ctx_max > CONTEXTO_MAXIMO_ABI:
            parser.error(f"--max-context exceeds Flash-Next limit {CONTEXTO_MAXIMO_ABI} (got {ctx_max})")
        _log(f"[worker] REDLINE architecture: Qwen3.8-Flash-Next (contexto_max={ctx_max:,}, vagas={args.vagas})")
        motor = MotorStandaloneMI300(
            pasta_modelo=args.modelo,
            pasta_core=args.core,
            contexto_max=ctx_max,
            vagas=args.vagas,
            log=_log,
        )
    if args.prova_fumaca:
        try:
            return executar_prova_fumaca(motor)
        finally:
            motor.fechar()
    return executar_daemon(motor, args.socket, versao)


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
