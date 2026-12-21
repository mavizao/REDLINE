#!/usr/bin/env python3
"""Benchmark end-to-end MI300X (`gfx942`): MTP3 (`DFLASH2=0`) vs DFlash2 HIP Graph (`DFLASH2=1`).

Compara lado a lado `MotorQwen4MI300` (`Qwen4-35B-A3B`) e `MotorStandaloneMI300` (`Qwen3.8-Flash-Next`)
em `B = 1, 2, 4, 8` nos regimes:
- `temp = 0.0` (greedy, com prova de paridade exata de tokens `MTP3` vs `DFlash2`);
- `temp = 0.7` (`top_p = 0.95`, verificador lossless `bloco` Sun et al. ou `leviathan`, `δ = 0`);
nas categorias `prosa`, `codigo` e `raciocinio` com `512` tokens/usuário.

Modos de execução:
- `--somente-plano-cpu`: valida a matriz de execução, parâmetros e caminhos sem inicializar GPU.
- `--modo mtp3|dflash2`: executa um único lado diretamente no processo atual.
- `--modo comparar` (padrão): dispara subprocessos isolados (`DFLASH2=0` e `DFLASH2=1`) para
  garantir HBM3 100% limpa entre os lados, calcula speedup e comprova paridade greedy.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

RAIZ_REPO = Path(__file__).resolve().parents[1]
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))


CONFIGS_MODELOS: dict[str, dict[str, str]] = {
    "qwen4": {
        "nome": "Qwen4-35B-A3B",
        "env_flag": "MK_QWEN4_DFLASH2",
        "env_path": "MK_QWEN4_DFLASH2_PATH",
        "env_max_b": "MK_QWEN4_DFLASH2_MAX_B",
        "pasta_modelo": "./models/qwen4-35b-a3b-fp8",
        "dflash2_path": "./models/dflash2/qwen4-35b-a3b-incoai",
        "pasta_core": "./build/gfx942",
        "modo_tap": "mixed_a",
        "camadas_tap": "(20, 24, 28, 32, 36)",
    },
    "flash_next": {
        "nome": "Qwen3.8-Flash-Next",
        "env_flag": "FLASH_DFLASH2",
        "env_path": "FLASH_DFLASH2_PATH",
        "env_max_b": "FLASH_DFLASH2_MAX_B",
        "pasta_modelo": "./models/qwen3.8-flash-next-fp8",
        "dflash2_path": "./models/dflash2/qwen38-flash-next-incoai",
        "pasta_core": "./build/gfx942",
        "modo_tap": "hc_mean",
        "camadas_tap": "(5, 15, 25, 35, 45)",
    },
}


def resolver_so_bench_dflash2(caminho_so: str | None = None) -> str | None:
    """Resolve override explícito de `dflash2_mi300.so` ABI v6 (`--so`); quando `None`, delega ao runtime."""
    if caminho_so is not None:
        limpo = str(caminho_so).strip()
        if limpo:
            return limpo
    return None


PROMPTS_POR_CATEGORIA: dict[str, tuple[str, ...]] = {
    "prosa": (
        "Explique em detalhes a evolução histórica dos sistemas de armazenamento de energia elétrica, das baterias de chumbo-ácido ao estado sólido.",
        "Escreva um ensaio claro e bem estruturado sobre como a arquitetura das bibliotecas públicas evoluiu na era digital.",
        "Descreva os principais mecanismos físicos que governam as correntes oceânicas profundas e sua influência no clima global.",
        "Analise os desafios logísticos e econômicos da transição de frotas ferroviárias para tração elétrica em países continentais.",
        "Explique como funcionam os relógios atômicos ópticos e por que eles são essenciais para navegação por satélite e telecomunicações.",
        "Discorra sobre a história da cartografia moderna, desde levantamentos trigonométricos até sensoriamento remoto por radar.",
        "Apresente uma análise abrangente sobre técnicas de conservação de solos em regiões semiáridas e agricultura regenerativa.",
        "Explique o papel dos cabos submarinos de fibra óptica na infraestrutura da internet global e como eles são reparados em alto-mar.",
    ),
    "codigo": (
        "Implemente em Python um cache LRU thread-safe com TTL por chave, métricas de acerto/falha e testes unitários completos.",
        "Escreva em Python um parser recursivo descendente para expressões aritméticas com variáveis, funções e precedência de operadores.",
        "Implemente em C++20 uma fila lock-free single-producer single-consumer (ring buffer) com semântica acquire/release e exemplo de uso.",
        "Crie em Python um escalonador assíncrono de tarefas com grafo DAG, detecção de ciclos, retry exponencial e limite de concorrência.",
        "Implemente em Rust um índice invertido em memória com tokenização Unicode, busca booleana AND/OR e ranqueamento BM25.",
        "Escreva em Python um compressor/descompressor LZ77 didático com janela deslizante configurável e verificação de integridade CRC32.",
        "Implemente em TypeScript um motor de máquina de estados finitos tipada com guardas, transições assíncronas e histórico de eventos.",
        "Escreva em Python um gerenciador de pool de conexões genérico com health-check periódico, timeout e drenagem limpa no encerramento.",
    ),
    "raciocinio": (
        "Resolva passo a passo: uma fábrica produz 3 tipos de peças A, B e C com restrições lineares de horas-máquina e matéria-prima. Formule e otimize o lucro total.",
        "Prove por indução matemática que para todo inteiro n >= 1, a soma dos cubos dos n primeiros inteiros positivos é igual ao quadrado da soma deles, e aplique o resultado a um problema combinatório.",
        "Analise o seguinte problema de teoria dos jogos: 5 agentes precisam dividir 100 unidades segundo propostas sequenciais por maioria simples. Derive o equilíbrio perfeito em subjogos.",
        "Um grafo ponderado não-direcionado tem 12 vértices e pesos positivos distintos. Prove que a árvore geradora mínima é única e construa um contraexemplo quando há pesos iguais.",
        "Calcule a probabilidade exata de obter ao menos uma sequência de 4 caras consecutivas em 10 lançamentos de uma moeda justa usando recorrência linear passo a passo.",
        "Considere um sistema de filas M/M/2 com taxa de chegada lambda=6/min e atendimento mu=4/min por servidor. Derive a probabilidade de espera, tempo médio na fila e utilização.",
        "Resolva o problema de alocação de intervalos com pesos usando programação dinâmica: defina a recorrência, prova de otimalidade, complexidade e trace um exemplo de 7 intervalos.",
        "Um algoritmo probabilístico falha com probabilidade 1/3 por execução independente. Determine o número mínimo de execuções para erro <= 1e-6 usando desigualdade de Chernoff e cálculo exato.",
    ),
    "misto": (
        "Primeiro escreva uma breve narrativa literária de dois parágrafos descrevendo o amanhecer em uma estação ferroviária antiga no interior do Brasil. Em seguida, mude completamente de assunto e escreva uma implementação completa e bem comentada em Python de uma árvore B+ com inserção, divisão de nós, busca por intervalo e remoção.",
        "Comece explicando em linguagem coloquial e criativa, em dois parágrafos corridos, como o café influenciou a vida cultural das cidades brasileiras no século XIX. Depois, escreva uma implementação completa em Python de um servidor HTTP/1.1 assíncrono com asyncio, roteador de URLs, parser de cabeçalhos e middleware de logging.",
    ),
}


def construir_plano_execucao(
    modelos: list[str],
    lotes: list[int],
    categorias: list[str],
    temperaturas: list[float],
    max_tokens: int,
    verificador: str,
) -> dict[str, Any]:
    """Constrói a matriz declarativa do benchmark E2E (`MTP3` vs `DFlash2`)."""
    casos: list[dict[str, Any]] = []
    for mod in modelos:
        for b in lotes:
            for temp in temperaturas:
                for cat in categorias:
                    casos.append(
                        {
                            "modelo": mod,
                            "lote": int(b),
                            "temperatura": float(temp),
                            "categoria": cat,
                            "max_tokens": int(max_tokens),
                            "verificador": verificador if temp > 0.0 else "greedy",
                        }
                    )
    return {
        "modelos": modelos,
        "lotes": lotes,
        "categorias": categorias,
        "temperaturas": temperaturas,
        "max_tokens": int(max_tokens),
        "verificador": verificador,
        "total_casos_por_lado": len(casos),
        "casos": casos,
    }


def _selecionar_prompts(categoria: str, n: int) -> list[str]:
    base = PROMPTS_POR_CATEGORIA[categoria]
    return [base[i % len(base)] for i in range(n)]


def _carregar_motor(
    modelo: str,
    *,
    pasta_modelo: str,
    pasta_core: str,
    vagas: int,
    contexto_max: int,
) -> Any:
    if modelo == "qwen4":
        from redline.engine.qwen4_engine import MotorQwen4MI300

        return MotorQwen4MI300(
            pasta_modelo=Path(pasta_modelo),
            pasta_core=Path(pasta_core),
            contexto_max=contexto_max,
            vagas=vagas,
        )
    if modelo == "flash_next":
        from redline.engine.flash_next_engine import MotorStandaloneMI300

        return MotorStandaloneMI300(
            pasta_modelo=Path(pasta_modelo),
            pasta_core=Path(pasta_core),
            contexto_max=contexto_max,
            vagas=vagas,
        )
    raise ValueError(f"Modelo desconhecido: {modelo!r}")


def _extrair_ids_reais_ou_falhar(
    payload: dict[str, Any],
    *,
    origem: str,
    max_tokens: int,
    tokens_saida_relatados: int | None = None,
) -> list[int]:
    """Extrai a lista real de token IDs gerados em modo fail-loud (A21).

    @param payload Dicionário retornado por `gerar_ids_brutos` ou evento `fim` de streaming.
    @param origem Nome do caminho chamador para diagnóstico de erro.
    @param max_tokens Limite solicitado de geração.
    @param tokens_saida_relatados Contagem opcional relatada pelo motor (ex.: `tokens_saida`/`gerados`).
    @return Lista de inteiros reais emitidos pelo motor.
    @throws RuntimeError Se nenhuma chave real de IDs estiver presente ou se vier vazia com geração `> 0`.
    @llmdoc Proíbe qualquer fallback sintético (`list(range(n))`) ou conversão silenciosa para `[]`, impedindo
            falsos positivos em `paridade_greedy`.
    """
    bruto_ids: Any = None
    for chave in ("tokens_saida_ids", "tokens_gerados", "ids_gerados"):
        cand = payload.get(chave)
        if cand is not None:
            bruto_ids = cand
            if len(cand) > 0:
                break
    if bruto_ids is None:
        raise RuntimeError(
            f"{origem} não retornou lista real de IDs "
            "('tokens_saida_ids'/'tokens_gerados'/'ids_gerados')"
        )
    ids_gerados = [int(v) for v in bruto_ids]
    relatados = len(ids_gerados) if tokens_saida_relatados is None else int(tokens_saida_relatados)
    if (max_tokens > 0 or relatados > 0) and not ids_gerados:
        raise RuntimeError(
            f"{origem} retornou lista vazia de IDs reais "
            f"(max_tokens={max_tokens}, tokens_saida={relatados})"
        )
    if (
        tokens_saida_relatados is not None
        and int(tokens_saida_relatados) > 0
        and len(ids_gerados) != int(tokens_saida_relatados)
    ):
        raise RuntimeError(
            f"{origem} retornou contagem divergente de IDs reais: "
            f"len(ids)={len(ids_gerados)} != tokens_saida={int(tokens_saida_relatados)}"
        )
    return ids_gerados


def _executar_requisicao_ids(
    motor: Any,
    prompt_texto: str,
    *,
    max_tokens: int,
    temperatura: float,
    top_p: float,
) -> dict[str, Any]:
    """Executa 1 requisição e coleta IDs reais gerados, TTFT e latência total (fail-loud se IDs ausentes)."""
    prompt_ids = motor.formatar_prompt_ids([{"papel": "user", "conteudo": prompt_texto}])
    t0 = time.perf_counter()
    if hasattr(motor, "gerar_ids_brutos"):
        res = motor.gerar_ids_brutos(
            prompt_ids,
            max_tokens=max_tokens,
            temperatura=temperatura,
            top_p=top_p,
            parar_em_eos=False,
        )
        wall_s = time.perf_counter() - t0
        tokens_relatados = int(res["tokens_saida"]) if "tokens_saida" in res and res["tokens_saida"] is not None else None
        ids_gerados = _extrair_ids_reais_ou_falhar(
            res,
            origem="gerar_ids_brutos",
            max_tokens=max_tokens,
            tokens_saida_relatados=tokens_relatados,
        )
        return {
            "ids_gerados": ids_gerados,
            "n_tokens": len(ids_gerados),
            "wall_s": wall_s,
            "ttft_ms": float(res.get("ttft_ms", 0.0)),
        }

    # Fallback via streaming SSE interno (`MotorStandaloneMI300` sem `gerar_ids_brutos`).
    ids_out: list[int] | None = None
    ttft_ms = 0.0
    viu_fim = False
    for ev in motor.gerar_streaming_requisicao(
        prompt_ids=prompt_ids,
        max_tokens=max_tokens,
        temperatura=temperatura,
        top_p=top_p,
        parar_em_eos=False,
        resetar_sempre=True,
    ):
        tipo = ev.get("tipo")
        if tipo == "token" and ttft_ms <= 0.0:
            ttft_ms = (time.perf_counter() - t0) * 1000.0
        elif tipo == "fim":
            viu_fim = True
            n_toks = int(ev.get("tokens_saida", ev.get("gerados", 0)))
            ids_out = _extrair_ids_reais_ou_falhar(
                ev,
                origem="gerar_streaming_requisicao (evento fim)",
                max_tokens=max_tokens,
                tokens_saida_relatados=n_toks,
            )
    wall_s = time.perf_counter() - t0
    if not viu_fim or ids_out is None:
        raise RuntimeError("gerar_streaming_requisicao encerrou sem evento 'fim' com IDs reais")
    return {
        "ids_gerados": ids_out,
        "n_tokens": len(ids_out),
        "wall_s": wall_s,
        "ttft_ms": ttft_ms,
    }


def _snapshot_contadores(motor: Any) -> dict[str, int]:
    """Captura snapshot dos contadores de passos/tokens MTP3, DFlash2 e re-habilitação contínua.

    @param motor Instância do motor MI300X (`MotorStandaloneMI300` ou `MotorQwen4MI300`).
    @return Dicionário com contadores inteiros acumulados do motor.
    @llmdoc Usado pelo benchmark E2E para diferenciar passos DFlash2, rebaixamentos e re-promoções por cenário.
    """
    return {
        "passos_mtp": int(getattr(motor, "_total_passos_mtp", 0)),
        "tokens_mtp": int(getattr(motor, "_total_tokens_aceitos_mtp", 0)),
        "passos_dflash2": int(getattr(motor, "_total_passos_dflash2", 0)),
        "tokens_dflash2": int(getattr(motor, "_total_tokens_aceitos_dflash2", 0)),
        "passos_megagrafo_dflash2": int(getattr(motor, "_total_passos_megagrafo_dflash2", 0)),
        "passos_rebaixado": int(getattr(motor, "_total_passos_dflash2_rebaixado_histerese", 0)),
        "slots_rebaixados": int(getattr(motor, "_total_slots_dflash2_rebaixados_histerese", 0)),
        "repromocoes_dflash2": int(getattr(motor, "_total_repromocoes_dflash2", 0)),
        "repromocoes_dflash2_sucesso": int(getattr(motor, "_total_repromocoes_dflash2_sucesso", 0)),
        "taps_ressinc_dflash2": int(getattr(motor, "_total_taps_ressinc_dflash2", 0)),
    }


def executar_lado(
    modelo: str,
    modo: str,
    *,
    lotes: list[int],
    categorias: list[str],
    temperaturas: list[float],
    max_tokens: int,
    top_p: float,
    verificador: str,
    pasta_modelo: str,
    pasta_core: str,
    dflash2_path: str,
    caminho_so: str | None,
    contexto_max: int,
    dflash2_max_b: int = 2,
) -> dict[str, Any]:
    """Executa todos os cenários para um único lado (`mtp3` ou `dflash2`) no processo atual."""
    cfg = CONFIGS_MODELOS[modelo]
    usar_df = modo == "dflash2"
    os.environ[cfg["env_flag"]] = "1" if usar_df else "0"
    os.environ[cfg["env_path"]] = dflash2_path
    os.environ[cfg["env_max_b"]] = str(int(dflash2_max_b))
    os.environ["MK_DFLASH2_VERIFICADOR"] = verificador
    so_resolvido = resolver_so_bench_dflash2(caminho_so)
    if so_resolvido:
        os.environ["MK_DFLASH2_SO"] = so_resolvido

    max_vagas = max(max(lotes), 1)
    t_load0 = time.perf_counter()
    motor = _carregar_motor(
        modelo,
        pasta_modelo=pasta_modelo,
        pasta_core=pasta_core,
        vagas=max_vagas,
        contexto_max=contexto_max,
    )
    load_s = time.perf_counter() - t_load0

    resultados: list[dict[str, Any]] = []
    try:
        # Warmup curto (16 tokens) para estabilizar caches e HIP Graphs.
        _executar_requisicao_ids(
            motor,
            PROMPTS_POR_CATEGORIA["prosa"][0],
            max_tokens=16,
            temperatura=0.0,
            top_p=1.0,
        )

        for b in lotes:
            for temp in temperaturas:
                for cat in categorias:
                    prompts = _selecionar_prompts(cat, b)
                    antes = _snapshot_contadores(motor)
                    t0 = time.perf_counter()
                    if b == 1:
                        saidas = [
                            _executar_requisicao_ids(
                                motor,
                                prompts[0],
                                max_tokens=max_tokens,
                                temperatura=temp,
                                top_p=top_p if temp > 0.0 else 1.0,
                            )
                        ]
                    else:
                        with ThreadPoolExecutor(max_workers=b) as pool:
                            futs = [
                                pool.submit(
                                    _executar_requisicao_ids,
                                    motor,
                                    p_txt,
                                    max_tokens=max_tokens,
                                    temperatura=temp,
                                    top_p=top_p if temp > 0.0 else 1.0,
                                )
                                for p_txt in prompts
                            ]
                            saidas = [f.result() for f in futs]
                    wall_s = time.perf_counter() - t0
                    depois = _snapshot_contadores(motor)

                    tot_toks = sum(s["n_tokens"] for s in saidas)
                    tok_s_agreg = tot_toks / max(wall_s, 1e-9)
                    tok_s_usuario = tok_s_agreg / max(b, 1)
                    d_passos_df = depois["passos_dflash2"] - antes["passos_dflash2"]
                    d_toks_df = depois["tokens_dflash2"] - antes["tokens_dflash2"]
                    d_passos_mg_df = depois["passos_megagrafo_dflash2"] - antes["passos_megagrafo_dflash2"]
                    d_passos_mtp = depois["passos_mtp"] - antes["passos_mtp"]
                    d_toks_mtp = depois["tokens_mtp"] - antes["tokens_mtp"]
                    d_passos_reb = depois["passos_rebaixado"] - antes["passos_rebaixado"]
                    d_slots_reb = depois["slots_rebaixados"] - antes["slots_rebaixados"]
                    d_reprom = depois["repromocoes_dflash2"] - antes["repromocoes_dflash2"]
                    d_reprom_ok = depois["repromocoes_dflash2_sucesso"] - antes["repromocoes_dflash2_sucesso"]
                    d_taps_res = depois["taps_ressinc_dflash2"] - antes["taps_ressinc_dflash2"]
                    if usar_df and d_passos_df > 0:
                        al_medio = d_toks_df / d_passos_df
                    elif d_passos_mtp > 0:
                        al_medio = d_toks_mtp / d_passos_mtp
                    else:
                        al_medio = 0.0

                    reg: dict[str, Any] = {
                        "modelo": modelo,
                        "modo": modo,
                        "lote": int(b),
                        "temperatura": float(temp),
                        "categoria": cat,
                        "max_tokens": int(max_tokens),
                        "wall_s": round(wall_s, 4),
                        "tokens_totais": int(tot_toks),
                        "tok_s_agregado": round(tok_s_agreg, 2),
                        "tok_s_por_usuario": round(tok_s_usuario, 2),
                        "al_medio": round(al_medio, 3),
                        "passos_dflash2": int(d_passos_df),
                        "passos_megagrafo_dflash2": int(d_passos_mg_df),
                        "passos_mtp": int(d_passos_mtp),
                        "passos_rebaixado": int(d_passos_reb),
                        "slots_rebaixados": int(d_slots_reb),
                        "repromocoes_dflash2": int(d_reprom),
                        "repromocoes_dflash2_sucesso": int(d_reprom_ok),
                        "taps_ressinc_dflash2": int(d_taps_res),
                    }
                    if temp <= 0.0:
                        reg["ids_greedy"] = [s["ids_gerados"] for s in saidas]
                    resultados.append(reg)
                    print(
                        f"[{modelo}][{modo}] B={b} temp={temp:.1f} cat={cat:<10s} "
                        f"tok/s={tok_s_agreg:7.1f} ({tok_s_usuario:5.1f}/u) AL={al_medio:.3f} "
                        f"df={d_passos_df} reb={d_slots_reb} repr={d_reprom}/{d_reprom_ok} "
                        f"taps={d_taps_res} wall={wall_s:.2f}s",
                        flush=True,
                    )
    finally:
        if hasattr(motor, "fechar"):
            motor.fechar()

    return {
        "modelo": modelo,
        "modo": modo,
        "load_s": round(load_s, 2),
        "verificador": verificador,
        "resultados": resultados,
    }


def comparar_lados(dados_mtp3: dict[str, Any], dados_df: dict[str, Any]) -> list[dict[str, Any]]:
    """Emparelha `MTP3` vs `DFlash2` calculando speedup e prova de paridade greedy (fail-loud em chaves divergentes)."""
    res_mtp = dados_mtp3.get("resultados", [])
    res_df = dados_df.get("resultados", [])
    mapa_mtp = {
        (r["modelo"], r["lote"], r["temperatura"], r["categoria"]): r
        for r in res_mtp
    }
    mapa_df = {
        (r["modelo"], r["lote"], r["temperatura"], r["categoria"]): r
        for r in res_df
    }
    if not mapa_mtp or not mapa_df:
        raise RuntimeError(
            f"Conjunto vazio de resultados em comparar_lados: "
            f"mtp3={len(mapa_mtp)}, dflash2={len(mapa_df)}"
        )
    chaves_mtp = set(mapa_mtp.keys())
    chaves_df = set(mapa_df.keys())
    if chaves_mtp != chaves_df:
        sobras_mtp = sorted(chaves_mtp - chaves_df)
        sobras_df = sorted(chaves_df - chaves_mtp)
        raise RuntimeError(
            "Conjunto de chaves divergente entre mtp3 e dflash2 em comparar_lados: "
            f"somente_mtp3={sobras_mtp}, somente_dflash2={sobras_df}"
        )
    comparacoes: list[dict[str, Any]] = []
    for r_df in res_df:
        chave = (r_df["modelo"], r_df["lote"], r_df["temperatura"], r_df["categoria"])
        r_m = mapa_mtp[chave]
        speedup_pct = (
            ((r_df["tok_s_agregado"] / r_m["tok_s_agregado"]) - 1.0) * 100.0
            if r_m["tok_s_agregado"] > 0.0
            else 0.0
        )
        paridade_ok: bool | None = None
        if r_df["temperatura"] <= 0.0:
            ids_m = r_m.get("ids_greedy")
            ids_d = r_df.get("ids_greedy")
            if not isinstance(ids_m, list) or not isinstance(ids_d, list) or not ids_m or not ids_d:
                raise RuntimeError(
                    f"Comparação greedy sem IDs reais para {chave}: "
                    f"mtp3={ids_m!r}, dflash2={ids_d!r}"
                )
            if any(not isinstance(seq, list) or not seq for seq in ids_m) or any(
                not isinstance(seq, list) or not seq for seq in ids_d
            ):
                raise RuntimeError(
                    f"Comparação greedy recebeu sequência vazia de IDs para {chave}: "
                    f"mtp3={ids_m!r}, dflash2={ids_d!r}"
                )
            paridade_ok = len(ids_m) == len(ids_d) and all(a == b for a, b in zip(ids_m, ids_d))
        comparacoes.append(
            {
                "modelo": r_df["modelo"],
                "lote": r_df["lote"],
                "temperatura": r_df["temperatura"],
                "categoria": r_df["categoria"],
                "mtp3_tok_s": r_m["tok_s_agregado"],
                "dflash2_tok_s": r_df["tok_s_agregado"],
                "speedup_pct": round(speedup_pct, 2),
                "mtp3_al": r_m["al_medio"],
                "dflash2_al": r_df["al_medio"],
                "paridade_greedy": paridade_ok,
            }
        )
    return comparacoes


def imprimir_tabela_comparacao(comparacoes: list[dict[str, Any]]) -> None:
    print("\n| Modelo | B | Temp | Categoria | MTP3 tok/s | DFlash2 tok/s | Speedup | AL MTP3 | AL DFlash2 | Paridade |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
    for c in comparacoes:
        par = "N/A" if c["paridade_greedy"] is None else ("OK" if c["paridade_greedy"] else "DIVERGIU")
        print(
            f"| {c['modelo']} | {c['lote']} | {c['temperatura']:.1f} | {c['categoria']} | "
            f"{c['mtp3_tok_s']:.1f} | {c['dflash2_tok_s']:.1f} | {c['speedup_pct']:+.2f}% | "
            f"{c['mtp3_al']:.3f} | {c['dflash2_al']:.3f} | {par} |"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark E2E MI300X: MTP3 vs DFlash2 HIP Graph.")
    p.add_argument("--modelo", choices=("qwen4", "flash_next", "ambos"), default="ambos")
    p.add_argument("--modo", choices=("mtp3", "dflash2", "comparar"), default="comparar")
    p.add_argument("--lotes", default="1,2,4,8", help="Lista de lotes B separados por vírgula.")
    p.add_argument("--categorias", default="prosa,codigo,raciocinio")
    p.add_argument("--temperaturas", default="0.0,0.7")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--verificador", choices=("bloco", "leviathan"), default="bloco")
    p.add_argument("--contexto-max", type=int, default=32768)
    p.add_argument("--pasta-modelo", default=None)
    p.add_argument("--pasta-core", default=None)
    p.add_argument("--dflash2-path", default=None)
    p.add_argument("--dflash2-max-b", type=int, default=2, help="Maior bucket B roteado ao Mega-Grafo DFlash2 (padrão 2).")
    p.add_argument(
        "--so",
        default=None,
        help="Caminho opcional de dflash2_mi300.so (ABI v6; quando omitido, delega a MK_DFLASH2_SO / pasta_core).",
    )
    p.add_argument("--saida-json", default=None)
    p.add_argument("--somente-plano-cpu", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    modelos = ["qwen4", "flash_next"] if args.modelo == "ambos" else [args.modelo]
    lotes = [int(x.strip()) for x in args.lotes.split(",") if x.strip()]
    categorias = [x.strip() for x in args.categorias.split(",") if x.strip()]
    temperaturas = [float(x.strip()) for x in args.temperaturas.split(",") if x.strip()]

    plano = construir_plano_execucao(
        modelos, lotes, categorias, temperaturas, args.max_tokens, args.verificador
    )
    if args.somente_plano_cpu:
        print(json.dumps(plano, indent=2, ensure_ascii=False))
        return 0

    relatorio: dict[str, Any] = {"plano": plano, "modelos": {}, "comparacoes": []}
    if args.modo in ("mtp3", "dflash2"):
        for mod in modelos:
            cfg = CONFIGS_MODELOS[mod]
            dados = executar_lado(
                mod,
                args.modo,
                lotes=lotes,
                categorias=categorias,
                temperaturas=temperaturas,
                max_tokens=args.max_tokens,
                top_p=args.top_p,
                verificador=args.verificador,
                pasta_modelo=args.pasta_modelo or cfg["pasta_modelo"],
                pasta_core=args.pasta_core or cfg["pasta_core"],
                dflash2_path=args.dflash2_path or cfg["dflash2_path"],
                caminho_so=args.so,
                contexto_max=args.contexto_max,
                dflash2_max_b=args.dflash2_max_b,
            )
            relatorio["modelos"][mod] = dados
    else:
        for mod in modelos:
            resultados_mod: dict[str, Any] = {}
            for lado in ("mtp3", "dflash2"):
                arq_tmp = Path(f"/tmp/bench_dflash2_e2e_{mod}_{lado}_{os.getpid()}.json")
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--modelo",
                    mod,
                    "--modo",
                    lado,
                    "--lotes",
                    args.lotes,
                    "--categorias",
                    args.categorias,
                    "--temperaturas",
                    args.temperaturas,
                    "--max-tokens",
                    str(args.max_tokens),
                    "--top-p",
                    str(args.top_p),
                    "--verificador",
                    args.verificador,
                    "--contexto-max",
                    str(args.contexto_max),
                    "--dflash2-max-b",
                    str(args.dflash2_max_b),
                    "--saida-json",
                    str(arq_tmp),
                ]
                if args.pasta_modelo:
                    cmd.extend(["--pasta-modelo", args.pasta_modelo])
                if args.pasta_core:
                    cmd.extend(["--pasta-core", args.pasta_core])
                if args.dflash2_path:
                    cmd.extend(["--dflash2-path", args.dflash2_path])
                if args.so:
                    cmd.extend(["--so", args.so])
                subprocess.run(cmd, check=True)
                resultados_mod[lado] = json.loads(arq_tmp.read_text(encoding="utf-8"))["modelos"][mod]
                arq_tmp.unlink(missing_ok=True)
            comps = comparar_lados(resultados_mod["mtp3"], resultados_mod["dflash2"])
            relatorio["modelos"][mod] = resultados_mod
            relatorio["comparacoes"].extend(comps)
        imprimir_tabela_comparacao(relatorio["comparacoes"])

    if args.saida_json:
        Path(args.saida_json).write_text(
            json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
