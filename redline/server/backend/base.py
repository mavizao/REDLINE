"""Interface comum dos motores de inferência do servidor HTTP do redline.

Responsabilidades:
- Definir a classe abstrata `Motor`, o contrato que o motor simulado e o adaptador do motor real seguem.
- Fixar os nomes válidos de tipo de evento, fase, motivo de fim e estado, para que núcleo e tradutores não
  dependam de strings soltas.
- Documentar o formato do `pedido`, dos eventos devolvidos por `gerar` e do dicionário de `estado()`.
- Conferir o contexto e a saída máxima do pedido (`orcamento_saida`) e representar a recusa antes da troca
  (`PedidoInvalido`).

Contrato (o do `CONTRATO.md` de 19/11/2026, mais a conferência prévia, o raciocínio separado, a chamada de
ferramentas e a saída máxima de `SAIDA_MAXIMA` tokens):

`pedido`::

    {"id": "req_01", "sistema": "texto opcional",
     "mensagens": [{"papel": "system|user|assistant|tool", "conteudo": "texto"}],
     "max_tokens": 1024, "temperatura": 0.0, "parar": ["</fim>"], "modelo": "Qwen3.8-Flash-Next",
     "ferramentas": [{"type": "function", "function": {"name", "description", "parameters"}}],
     "escolha_ferramenta": {"tipo": "auto|obrigatoria|especifica", "nome": "só na específica"},
     "chamada_unica": false,
     "midias": [{"tipo": "imagem|video|pdf", "mime": "image/png", "dados_b64": "...", "nome": "opcional"}]}

- `midias` (opcional, ausente ou lista vazia em pedidos só de texto): anexos visuais inline em base64 na ordem exata
  dos marcadores `<|vision_start|><|image_pad|><|vision_end|>` / `<|vision_start|><|video_pad|><|vision_end|>`
  inseridos em `mensagens[].conteudo`. Aceito apenas quando `motor.suporta_multimodal` é verdadeiro.

- `ferramentas` (opcional) vai ao chat template como `tools`, na forma que ele consome; ausente = sem ferramentas.
- `escolha_ferramenta` (opcional, ausente ou None = `{"tipo": "auto"}`): `obrigatoria` e `especifica` forçam o começo
  da resposta do assistente com `<tool_call>\\n` ou `<tool_call>\\n<function=NOME>\\n` e desligam o raciocínio do
  template nesse pedido; exigem `ferramentas`, e o nome da específica tem de estar nela.
- `chamada_unica` (opcional, booleano, ausente = falso): verdadeiro quando o cliente aceita no máximo uma chamada
  (`disable_parallel_tool_use` da Anthropic, `parallel_tool_calls: false` da OpenAI); só a primeira chamada vira
  evento e as demais são descartadas, com o motivo em `diagnostico_ferramentas`.
- Mensagem do assistente pode trazer `"chamadas": [{"id", "nome", "argumentos": {...}}]` (chamadas feitas no turno);
  mensagem `{"papel": "tool", "conteudo": "resultado em texto", "id_chamada": "..."}` responde a uma chamada pendente
  da última mensagem do assistente com chamadas. Validação em `ferramentas.validar_historico`.

`max_tokens` é opcional: ausente, a saída vai até `MAX_TOKENS_PADRAO`, limitada ao que o prompt deixa livre no
contexto (`orcamento_saida`). Presente, `max_tokens` vai até `SAIDA_MAXIMA` e o prompt mais `max_tokens` tem de
caber no contexto do motor, senão o pedido é recusado com `PedidoInvalido`.

Eventos de `gerar`, nesta ordem:

1. Um `{"tipo": "inicio", "id", "tokens_prompt", "tokens_reaproveitados"}`.
2. Zero ou mais `{"tipo": "fase", "fase": "lendo", "progresso": 0.0..1.0}` durante o prefill.
3. Um `{"tipo": "fase", "fase": "gerando"}` quando o decode começa.
4. Com o prompt terminando em `<think>` aberto, zero ou mais `{"tipo": "raciocinio", "delta": "..."}` com o
   raciocínio do modelo (tudo antes de `</think>`, sem a tag; `raciocinio.separar_raciocinio`). Depois, zero ou mais
   `{"tipo": "texto", "delta": "..."}` e, com `ferramentas`, `{"tipo": "chamada", "id", "nome", "argumentos"}`
   intercalados na ordem em que aparecem na resposta. A concatenação dos deltas de `texto` é a resposta sem o
   raciocínio, sem a sequência de parada que encerrou a geração e sem os trechos que viraram chamada; `id` é
   hexadecimal (os tradutores acrescentam o prefixo da API) e `argumentos` já vem convertido pelo schema da
   ferramenta.
5. Um `{"tipo": "fim", "motivo", "tokens_saida", "metricas"}`, com `motivo` em `MOTIVOS_FIM` e `metricas` com
   as chaves de `CHAVES_METRICAS`. `motivo` é `chamada` quando houve ao menos uma chamada e a geração não parou
   por `max_tokens`. Se algum trecho `<tool_call>` não pôde ser interpretado e voltou como texto, ou foi descartado
   por `chamada_unica`, o `fim` traz `diagnostico_ferramentas` (lista com o motivo de cada caso, sem o valor gerado).

Em qualquer ponto o gerador pode emitir `{"tipo": "erro", "mensagem": "..."}`; o erro é sempre o último
evento (não vem `fim` depois dele). O pedido recusado antes do `inicio`, sem tocar no motor, sai como
`{"tipo": "erro", "mensagem", "pedido_invalido": True, "recusa"}`, com `recusa` em `RECUSAS`; os tradutores
devolvem 400 e a fila registra 400. As mesmas recusas saem antes da fila por `conferir_pedido`, que os tradutores
chamam antes de abrir a resposta, para que o 400 valha também em fluxo. A recusa do próprio motor (`recusa_motor`)
usa o mesmo evento, mas chega depois do `inicio`: o motor só a dá à primeira linha da troca, sem mudar de estado, e a
troca termina limpa. O motor declara em `capacidade` (atributo opcional; ausente, 1) quantas gerações atende ao mesmo
tempo; a fila FIFO de vários clientes fica no núcleo (`nucleo/fila.py`), que admite até `capacidade` gerações. No
lote (motor real com 2 ou 4 vagas ou com o perfil de lote de uma vaga, ou simulado em lote) a recusa `recusa_motor` vale só para a requisição da vaga
recusada.
Se quem consome fechar o gerador antes do fim (cliente desconectou), o motor libera o estado e volta a
`ocioso`.

@package redline.server.backend
@llmdoc Contrato abstrato do motor (gerar, conferir_pedido, estado, contar_tokens), constantes de eventos, fases,
        motivos e estados que o núcleo, os tradutores, o motor simulado e o adaptador do motor real compartilham, e a
        conferência de contexto e de saída máxima com a recusa `PedidoInvalido`, comum aos dois motores.
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from typing import Any, Iterator

TEMPERATURA_PADRAO_THINKING = 1.0
"""Temperatura padrão oficial Qwen para modo Thinking quando omitida pelo cliente."""
TOP_P_PADRAO_THINKING = 0.95
"""Nucleus sampling (`top_p`) padrão oficial Qwen para modo Thinking quando omitido."""
TOP_K_PADRAO_THINKING = 20
"""Filtro `top_k` padrão oficial Qwen para modo Thinking quando omitido (`0` = desabilitado)."""
PRESENCE_PENALTY_PADRAO_THINKING = 0.0
"""Penalidade de presença padrão oficial Qwen para modo Thinking quando omitida."""

TEMPERATURA_PADRAO_NON_THINKING = 0.7
"""Temperatura padrão oficial Qwen para modo Non-thinking quando omitida pelo cliente."""
TOP_P_PADRAO_NON_THINKING = 0.80
"""Nucleus sampling (`top_p`) padrão oficial Qwen para modo Non-thinking quando omitido."""
TOP_K_PADRAO_NON_THINKING = 20
"""Filtro `top_k` padrão oficial Qwen para modo Non-thinking quando omitido (`0` = desabilitado)."""
PRESENCE_PENALTY_PADRAO_NON_THINKING = 1.5
"""Penalidade de presença padrão oficial Qwen para modo Non-thinking quando omitida."""

TEMPERATURA_PADRAO_MISTRAL5 = 1.0
"""Temperatura padrão oficial Mistral 5 Flash (`README.md` do checkpoint)."""
TOP_P_PADRAO_MISTRAL5 = 1.0
"""Nucleus sampling (`top_p`) padrão oficial Mistral 5 Flash (`README.md` do checkpoint)."""
TOP_K_PADRAO_MISTRAL5 = 0
"""Filtro `top_k` padrão oficial Mistral 5 Flash (`0` = desabilitado; usa `min_p = 0.005`)."""
MIN_P_PADRAO_MISTRAL5 = 0.005
"""Filtro `min_p` padrão oficial Mistral 5 Flash (`README.md` do checkpoint)."""
PRESENCE_PENALTY_PADRAO_MISTRAL5 = 0.0
"""Penalidade de presença padrão oficial Mistral 5 Flash (`0.0`, sem penalizar nomes de ferramentas)."""

PRESENCE_PENALTY_MIN = -2.0
"""Limite inferior aceito para `presence_penalty` (contrato OpenAI/Anthropic/vLLM)."""
PRESENCE_PENALTY_MAX = 2.0
"""Limite superior aceito para `presence_penalty` (contrato OpenAI/Anthropic/vLLM)."""


def modelo_eh_mistral(modelo: str | None) -> bool:
    """Identifica se o identificador de modelo pertence à família Mistral 5 / NemoChonk.

    @param modelo Identificador do modelo ativo ou pedido (ex.: `Mistral5-Flash-422B`), ou None.
    @return `True` se o identificador corresponder à família Mistral; `False` para Qwen ou ausente.
    @llmdoc Usado por `padroes_amostragem_modo` para isolar os defaults oficiais do Mistral 5 sem alterar Qwen.
    """
    if not modelo:
        return False
    low = str(modelo).strip().lower()
    return "mistral" in low or "nemochonk" in low


def validar_min_p(valor: Any) -> float:
    """Valida e normaliza `min_p` como número finito em `[0.0, 1.0]`.

    @param valor Valor numérico (não booleano) de `min_p`.
    @return Float finito em `[0.0, 1.0]` (`-0.0` normalizado para `0.0`).
    @throws ValueError Se booleano, não numérico, não finito ou fora de `[0.0, 1.0]`.
    @llmdoc Ponto único de validação de `min_p` compartilhado por tradutores HTTP e backend.
    """
    num = numero_finito_ou_none(valor)
    if num is None or num < 0.0 or num > 1.0:
        raise ValueError(f"min_p must be a finite number in [0, 1], got {valor!r}")
    return 0.0 if num == 0.0 else num


def numero_finito_ou_none(valor: Any) -> float | None:
    """Converte número JSON (não booleano) em `float` finito, devolvendo `None` em caso de tipo inválido, NaN/Inf ou overflow.

    @param valor Valor bruto extraído de JSON (int, float ou inválido).
    @return Float finito ou `None` quando booleano, não numérico, não finito ou inteiro grande que estoura `float`.
    @llmdoc Evita `OverflowError` ao validar inteiros JSON gigantes (ex.: `10**400`) em `temperature`, `top_p` e
            `presence_penalty`, garantindo recusa 400 limpa nos tradutores HTTP.
    """
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    try:
        num = float(valor)
    except (OverflowError, TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def validar_presence_penalty(valor: Any) -> float:
    """Valida e normaliza `presence_penalty` como número finito em `[-2.0, 2.0]`.

    @param valor Valor numérico (não booleano) de `presence_penalty`.
    @return Float finito em `[-2.0, 2.0]` (com `-0.0` normalizado para `0.0`).
    @throws ValueError Se booleano, não numérico, não finito, overflow ou fora de `[-2.0, 2.0]`.
    @llmdoc Único ponto de validação de `presence_penalty` compartilhado por tradutores HTTP e backend.
    """
    num = numero_finito_ou_none(valor)
    if num is None or num < PRESENCE_PENALTY_MIN or num > PRESENCE_PENALTY_MAX:
        raise ValueError(f"presence_penalty must be a finite number in [-2, 2], got {valor!r}")
    return 0.0 if num == 0.0 else num


def resolver_presence_penalty_padrao(raciocinio_ativo: bool, *, modelo: str | None = None) -> float:
    """Resolve o valor padrão de `presence_penalty` para o modo (`Thinking` ou `Non-thinking`) e família de modelo.

    @param raciocinio_ativo `True` para modo Thinking; `False` para modo Non-thinking.
    @param modelo Identificador opcional do modelo ativo; quando Mistral 5, usa default `0.0`.
    @return Valor padrão validado em `[-2.0, 2.0]`.
    @throws ValueError Se a variável de ambiente configurada contiver valor inválido ou fora de `[-2.0, 2.0]`.
    @llmdoc Precedência: para Mistral 5 (`REDLINE_PRESENCE_PENALTY_MISTRAL` -> `REDLINE_PRESENCE_PENALTY` -> `0.0`);
            para Qwen (`REDLINE_PRESENCE_PENALTY_THINKING`/`NON_THINKING` -> `REDLINE_PRESENCE_PENALTY` ->
            `0.0` Thinking / `1.5` Non-thinking).
    """
    eh_mistral = modelo_eh_mistral(modelo)
    chaves_env = (
        ("REDLINE_PRESENCE_PENALTY_MISTRAL", "REDLINE_PRESENCE_PENALTY")
        if eh_mistral
        else (
            "REDLINE_PRESENCE_PENALTY_THINKING" if raciocinio_ativo else "REDLINE_PRESENCE_PENALTY_NON_THINKING",
            "REDLINE_PRESENCE_PENALTY",
        )
    )
    for nome_env in chaves_env:
        bruto = os.environ.get(nome_env)
        if bruto is not None and bruto.strip() != "":
            try:
                num = float(bruto.strip())
            except ValueError as erro:
                raise ValueError(f"invalid {nome_env}: {bruto!r} (expected a number in [-2, 2])") from erro
            try:
                return validar_presence_penalty(num)
            except ValueError as erro:
                raise ValueError(f"invalid {nome_env}: {erro}") from erro
    if eh_mistral:
        return PRESENCE_PENALTY_PADRAO_MISTRAL5
    return PRESENCE_PENALTY_PADRAO_THINKING if raciocinio_ativo else PRESENCE_PENALTY_PADRAO_NON_THINKING


def padroes_amostragem_modo(raciocinio_ativo: bool, *, modelo: str | None = None) -> dict[str, float | int]:
    """Devolve o perfil padrão oficial de amostragem para o modo e família de modelo (`Qwen` ou `Mistral 5`).

    @param raciocinio_ativo `True` para Thinking; `False` para Non-thinking.
    @param modelo Identificador opcional do modelo ativo; quando Mistral 5, aplica o perfil oficial do README
                  Mistral 5 Flash (`T=1.0, top_p=1.0, top_k=0, min_p=0.005, presence_penalty=0.0`).
    @return Dicionário `{"temperatura", "top_p", "top_k", "min_p", "presence_penalty"}`.
    @throws ValueError Se o override de `presence_penalty` em variável de ambiente for inválido.
    @llmdoc Mantém 100% intactos os perfis oficiais dos checkpoints Qwen (`Thinking: T=1.0, top_p=0.95, top_k=20,
            min_p=0.0, presence_penalty=0.0`; `Non-thinking: T=0.7, top_p=0.80, top_k=20, min_p=0.0,
            presence_penalty=1.5`) e aplica isoladamente o perfil oficial do Mistral 5 quando ativo.
    """
    if modelo_eh_mistral(modelo):
        return {
            "temperatura": TEMPERATURA_PADRAO_MISTRAL5,
            "top_p": TOP_P_PADRAO_MISTRAL5,
            "top_k": TOP_K_PADRAO_MISTRAL5,
            "min_p": MIN_P_PADRAO_MISTRAL5,
            "presence_penalty": resolver_presence_penalty_padrao(raciocinio_ativo, modelo=modelo),
        }
    if raciocinio_ativo:
        return {
            "temperatura": TEMPERATURA_PADRAO_THINKING,
            "top_p": TOP_P_PADRAO_THINKING,
            "top_k": TOP_K_PADRAO_THINKING,
            "presence_penalty": resolver_presence_penalty_padrao(True),
        }
    return {
        "temperatura": TEMPERATURA_PADRAO_NON_THINKING,
        "top_p": TOP_P_PADRAO_NON_THINKING,
        "top_k": TOP_K_PADRAO_NON_THINKING,
        "presence_penalty": resolver_presence_penalty_padrao(False),
    }

TIPOS_EVENTO = ("inicio", "fase", "raciocinio", "texto", "chamada", "fim", "erro")
FASES = ("lendo", "gerando")
MOTIVOS_FIM = ("fim_turno", "max_tokens", "parada", "chamada")
ESTADOS = ("ocioso", "lendo", "gerando", "fila", "erro")

# Valor público (inglês) de cada valor enumerado que sai nas respostas das rotas próprias (`/api/*`, SSE
# `/api/metricas`, `/health`), por campo. Os valores internos continuam em português: são os do contrato do motor
# (`ESTADOS`, `MOTIVOS_FIM`), os gravados no SQLite (`motivo` da linha de requisição) e os do arquivo de estado da
# troca (`fase`, escrita pelo `model_switcher.py`), e o código compara com eles. A tradução é feita só no ponto em
# que o dado vira resposta (`valor_publico_en`); valor fora do mapa passa igual.
VALORES_PUBLICOS_EN: dict[str, dict[str, str]] = {
    # `state` do motor e de cada item de `sequences` (`/api/estado`, SSE) e `engine` do `/health`.
    "estado_motor": {
        "ocioso": "idle",
        "lendo": "reading",
        "gerando": "generating",
        "fila": "queued",
        "erro": "error",
        "entrando": "admitting",
        "concluindo": "finishing",
    },
    # `phase` da troca de modelo (`model_switch` de `/api/estado`, `switch` de `/api/modelos` e de
    # `POST /api/modelo/trocar`, corpo de `/api/modelo/troca`).
    "fase_troca": {
        "preparando_config": "preparing_config",
        "reiniciando_worker": "restarting_worker",
        "aguardando_worker": "waiting_for_worker",
        "reiniciando_http": "restarting_http",
        "aguardando_saude": "waiting_for_health",
        "concluido": "done",
        "erro": "error",
        "expirado": "expired",
        "preparando": "preparing",
        "pausando_atual": "pausing_current",
        "instalando_destino": "installing_target",
        "subindo_destino": "starting_target",
    },
    # `reason` da linha de `/api/requisicoes` (`MOTIVOS_FIM`, mais `erro` e `cancelada` da fila).
    "motivo_requisicao": {
        "fim_turno": "end_turn",
        "max_tokens": "max_tokens",
        "parada": "stop_sequence",
        "chamada": "tool_call",
        "erro": "error",
        "cancelada": "cancelled",
    },
    # `prefix_cache.mode` do estado do motor.
    "modo_cache_prefixo": {"vaga": "slot", "sessao": "session"},
    # `real_engine.session` do estado do motor.
    "sessao_motor_real": {"preparando": "preparing"},
    # `category` e `extractor` de `POST /api/anexos/extrair`.
    "categoria_anexo": {"codigo": "code", "texto": "text"},
    "extrator_anexo": {"texto": "text", "interno": "internal"},
}


def valor_publico_en(campo: str, valor: Any) -> Any:
    """Devolve o valor público (inglês) de um valor enumerado interno.

    @param campo Nome do campo em `VALORES_PUBLICOS_EN` (por exemplo `estado_motor`).
    @param valor Valor interno (em português) como o código o guarda e compara.
    @return O valor em inglês; texto fora do mapa e valor que não é texto (None, número) voltam iguais.
    @throws KeyError Campo fora de `VALORES_PUBLICOS_EN` (erro de programação, nunca de dado).
    @llmdoc Ponto único da tradução de valores enumerados nas respostas; só deve ser chamado na saída, nunca antes de
            uma comparação interna.
    """
    mapa = VALORES_PUBLICOS_EN[campo]
    return mapa.get(valor, valor) if isinstance(valor, str) else valor


PAPEIS = ("system", "user", "assistant", "tool")
TIPOS_MIDIA_ACEITOS = ("imagem", "video", "pdf")
"""Tipos de mídia aceitos no campo opcional `midias` de um pedido multimodal."""
MIMES_IMAGEM_ACEITOS = ("image/png", "image/jpeg", "image/webp", "image/gif")
"""Tipos MIME de imagem aceitos no contrato multimodal."""
MIMES_VIDEO_ACEITOS = ("video/mp4", "video/webm", "video/quicktime")
"""Tipos MIME de vídeo aceitos no contrato multimodal."""
MIMES_PDF_ACEITOS = ("application/pdf",)
"""Tipos MIME de PDF visual aceitos no contrato multimodal."""
MARCADOR_IMAGEM = "<|vision_start|><|image_pad|><|vision_end|>"
"""Marcador posicional inserido no texto do prompt para cada imagem ou PDF visual."""
MARCADOR_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
"""Marcador posicional inserido no texto do prompt para cada vídeo."""
LIMITE_MIDIA_ITEM_BYTES = 24 * 1024 * 1024
"""Tamanho máximo seguro por item de mídia decodificado (24 MiB)."""
LIMITE_MIDIA_TOTAL_BYTES = 42 * 1024 * 1024
"""Soma máxima segura de todos os itens de mídia de um pedido (42 MiB brutos ≈ 56 MiB base64 dentro do corpo HTTP de 64 MiB)."""
MARCADORES_VISAO_RESERVADOS = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
"""Marcadores visuais reservados que só podem ser inseridos pelos tradutores para mídias reais validadas."""


def sanitizar_marcadores_visao(texto: str) -> str:
    """Neutraliza marcadores visuais reservados em texto não confiável vindo do cliente.

    @param texto Texto literal enviado pelo cliente (mensagens, `system`, `tool_result`, `document` text/PDF).
    @return Texto com `<|` quebrado por `\\u200b` dentro dos marcadores visuais reservados, preservando
            demais textos intactos e garantindo que só marcadores inseridos pelos tradutores cheguem ao motor.
    @llmdoc Impede injeção/desalinhamento entre marcadores no texto e anexos reais em `pedido["midias"]`.
    """
    if "<|" not in texto:
        return texto
    for marcador in MARCADORES_VISAO_RESERVADOS:
        if marcador in texto:
            texto = texto.replace(marcador, "<\u200b|" + marcador[2:])
    return texto
CHAVES_METRICAS = (
    "prefill_tok_s",
    "decode_tok_s",
    "ttft_ms",
    "tempo_por_token_ms",
    "mtp_aceitacao",
    "engram_faltas",
    "engram_espera_ms",
    "duracao_ms",
)
CONTEXTO_MAX_PADRAO = 131072
MODELO_PADRAO = "Qwen3.8-Flash-Next"
MODOS_GDN_MXFP4 = {"0": 0, "nao": 0, "1": 1, "sim": 1, "2": 2, "sem_ab": 2, "3": 3, "out": 3, "4": 4, "out_miolo": 4}
"""Valores aceitos em `gdn_mxfp4=` e `REDLINE_EXP_GDN_MXFP4`, mapeados ao código numérico canônico (0..4)."""
NOMES_MODO_GDN_MXFP4 = {0: "nao", 1: "sim", 2: "sem_ab", 3: "out", 4: "out_miolo"}
"""Nome canônico de cada código de `MODOS_GDN_MXFP4`."""
MODO_FAST_PADRAO_POR_MODELO = {
    "qwen3.8-flash-next": 1,
    "qwen4-35b-a3b": 3,
}
"""Código `gdn_mxfp4` validado para o modo `-fast` oficial de cada modelo."""
SUFIXO_MODO_FAST = "-fast"


def interpretar_modo_gdn_mxfp4(valor: object) -> int:
    """Converte um valor de opção `gdn_mxfp4` (texto, inteiro ou booleano) no código canônico 0..4.

    @param valor Texto (`"0"`..`"4"`, `"nao"`, `"sim"`, `"sem_ab"`, `"out"`, `"out_miolo"`), int ou bool.
    @return int Código numérico em 0..4.
    @throws ValueError Se o valor não corresponder a um modo admitido.
    @llmdoc Mantém paridade exata com `interpretar_gdn_mxfp4` em `host_win/leiaute_pesos.h`.
    """
    if valor is None:
        return 0
    if isinstance(valor, bool):
        return 1 if valor else 0
    if isinstance(valor, int):
        if valor in NOMES_MODO_GDN_MXFP4:
            return valor
        raise ValueError("gdn_mxfp4 mode outside %s: %r" % (sorted(NOMES_MODO_GDN_MXFP4), valor))
    chave = str(valor).strip().lower()
    if not chave:
        return 0
    if chave in MODOS_GDN_MXFP4:
        return MODOS_GDN_MXFP4[chave]
    raise ValueError("invalid gdn_mxfp4 mode: %r" % (valor,))


def id_no_modo_gdn(id_base: str, modo: int) -> str:
    """Computa o ID público do modelo para um código `gdn_mxfp4` (0..4).

    @param id_base ID base do modelo no modo padrão INT8 (ex.: `Qwen3.8-Flash-Next` ou `Qwen4-35B-A3B`).
    @param modo Código numérico de `NOMES_MODO_GDN_MXFP4` (0..4).
    @return str `id_base` no modo 0; `<id_base>-fast` no modo `-fast` oficial do modelo (1 para Flash-Next,
            3 para Qwen4-35B-A3B); `<id_base>-fast-<nome>` para outros modos parciais.
    @throws ValueError Se `modo` estiver fora de `NOMES_MODO_GDN_MXFP4`.
    @llmdoc Evita expor `redline` e distingue o modo normal INT8 do modo opt-in `-fast` no catálogo e na API.
    """
    if isinstance(modo, bool) or modo not in NOMES_MODO_GDN_MXFP4:
        raise ValueError("gdn_mxfp4 mode outside %s: %r" % (sorted(NOMES_MODO_GDN_MXFP4), modo))
    if modo == 0:
        return id_base
    modo_oficial = MODO_FAST_PADRAO_POR_MODELO.get(id_base.strip().lower(), 1)
    if modo == modo_oficial:
        return id_base + SUFIXO_MODO_FAST
    return id_base + SUFIXO_MODO_FAST + "-" + NOMES_MODO_GDN_MXFP4[modo].replace("_", "-")
MAX_TOKENS_PADRAO = 16384
"""Limite de saída quando o pedido vem sem `max_tokens` (`16.384` tokens por padrão, ainda limitado ao que resta do
contexto). `max_tokens` explícito é limitado por `SAIDA_MAXIMA` (`32.000`) e pelo contexto."""
SAIDA_MAXIMA = 32000
"""Maior `max_tokens` aceito num pedido, qualquer que seja o contexto do motor."""
RECUSA_CONTEXTO_EXCEDIDO = "contexto_excedido"
RECUSA_SAIDA_EXCEDIDA = "saida_excedida"
RECUSA_MOTOR = "recusa_motor"
"""O motor respondeu `recusado <motivo>` à primeira linha da troca, antes de mudar de estado, e saiu com código 0."""
RECUSA_CONTEUDO_INVALIDO = "conteudo_invalido"
"""Pedido recusado por conteúdo ou payload inválido (ex.: mídia corrompida ou formato rejeitado pelo worker)."""
RECUSAS = (RECUSA_CONTEXTO_EXCEDIDO, RECUSA_SAIDA_EXCEDIDA, RECUSA_MOTOR, RECUSA_CONTEUDO_INVALIDO)


class PedidoInvalido(ValueError):
    """Pedido recusado pelo motor, antes de abrir troca ou pela recusa limpa da primeira linha da troca.

    @llmdoc Não contamina o residente e não põe o motor em `erro`: o evento de `evento()` sai com
            `pedido_invalido=True` e o motivo em `recusa`, que os tradutores devolvem como 400 e a fila registra
            com 400. A recusa `recusa_motor` (subclasse `RecusaMotor` em motor/real.py) vem depois de abrir a troca,
            que é encerrada e conferida (código 0, sem contaminação) antes de o evento sair.
    """

    def __init__(self, recusa: str, mensagem: str, tokens_necessarios: int | None = None) -> None:
        """Guarda o motivo da recusa, a mensagem e, no estouro de contexto, os tokens que o pedido precisa.

        @param recusa motivo, um de `RECUSAS`.
        @param mensagem texto para o cliente, em inglês, com os números que levaram à recusa.
        @param tokens_necessarios contexto que o pedido precisaria (prompt mais `max_tokens`, ou prompt mais 1 sem
               `max_tokens`) na recusa `contexto_excedido`; None nas outras recusas.
        @return None
        @throws ValueError motivo fora de `RECUSAS`.
        @llmdoc O motivo deixa o tradutor escolher o código público da API (por exemplo `context_length_exceeded`).
                `tokens_necessarios` deixa o núcleo dizer qual perfil de vagas do mesmo modelo caberia
                (`ControladorTrocaModelo.dica_contexto`).
        """
        if recusa not in RECUSAS:
            raise ValueError("unknown refusal reason: %r" % recusa)
        super().__init__(mensagem)
        self.recusa = recusa
        self.tokens_necessarios = tokens_necessarios

    def evento(self) -> dict:
        """Evento `erro` do contrato para esta recusa.

        @return dict {"tipo": "erro", "mensagem", "pedido_invalido": True, "recusa"} e, no estouro de contexto,
                `tokens_necessarios`.
        @llmdoc Ponto único de montagem do evento, usado pelo motor real e pelo simulado. A mensagem é só o texto em
                inglês da recusa, sem o nome da classe Python (identificador nosso, em português): os tradutores a
                repassam ao cliente no erro 400, e o motivo já vai em `recusa`.
        """
        evento = {"tipo": "erro", "mensagem": str(self), "pedido_invalido": True, "recusa": self.recusa}
        if self.tokens_necessarios is not None:
            evento["tokens_necessarios"] = self.tokens_necessarios
        return evento


def orcamento_saida(tokens_prompt: int, max_tokens: int | None, contexto_max: int) -> int:
    """Limite de tokens de saída de um pedido, conferido contra a saída máxima e o contexto.

    @param tokens_prompt tokens do prompt já tokenizado.
    @param max_tokens `max_tokens` do pedido, ou None quando ausente.
    @param contexto_max tamanho do contexto do motor (o contexto carregado, no motor real).
    @return int limite de saída: o próprio `max_tokens`, ou, sem ele, o menor entre `MAX_TOKENS_PADRAO` e o que
            o prompt deixa livre no contexto.
    @throws PedidoInvalido (`saida_excedida`) `max_tokens` acima de `SAIDA_MAXIMA`; (`contexto_excedido`) prompt
            mais `max_tokens` acima do contexto, ou, sem `max_tokens`, prompt que ocupa o contexto inteiro; a
            mensagem traz os números.
    @llmdoc Conferência única de contexto e saída dos motores, feita antes do `inicio` e de qualquer troca. Os casos
            exatos (`max_tokens` igual a `SAIDA_MAXIMA`, soma igual ao contexto) são aceitos. A recusa por contexto
            leva `tokens_necessarios`, que o núcleo usa para apontar o perfil de vagas que caberia.
    """
    if max_tokens is not None and max_tokens > SAIDA_MAXIMA:
        raise PedidoInvalido(
            RECUSA_SAIDA_EXCEDIDA,
            "max_tokens %d is above the maximum output of %d tokens; lower max_tokens" % (max_tokens, SAIDA_MAXIMA))
    if max_tokens is None:
        livre = contexto_max - tokens_prompt
        if livre < 1:
            raise PedidoInvalido(
                RECUSA_CONTEXTO_EXCEDIDO,
                "prompt of %d tokens fills the whole context of %d tokens and leaves no room to generate; shorten "
                "the prompt" % (tokens_prompt, contexto_max), tokens_necessarios=tokens_prompt + 1)
        return min(MAX_TOKENS_PADRAO, livre)
    soma = tokens_prompt + max_tokens
    if soma > contexto_max:
        raise PedidoInvalido(
            RECUSA_CONTEXTO_EXCEDIDO,
            "prompt of %d tokens + max_tokens %d = %d tokens, above the context of %d tokens; shorten the prompt "
            "or lower max_tokens" % (tokens_prompt, max_tokens, soma, contexto_max), tokens_necessarios=soma)
    return max_tokens


def motor_suporta_multimodal(motor: Any) -> bool:
    """Informa se o motor (ou o motor embrulhado por uma fila) suporta entradas multimodais.

    @param motor Instância de `Motor`, `FilaMultiplexada` ou dublê de teste.
    @return bool True apenas quando o motor declara `suporta_multimodal = True`.
    @llmdoc `FilaMultiplexada` não define `suporta_multimodal`, mas guarda o motor real em `_motor`; checar ambos
            evita acoplar os tradutores à fila e preserva o padrão fail-closed (`False`) para motores texto-only.
    """
    if motor is None:
        return False
    direto = getattr(motor, "suporta_multimodal", None)
    if isinstance(direto, bool):
        return direto
    interno = getattr(motor, "_motor", None)
    if interno is not None:
        return bool(getattr(interno, "suporta_multimodal", False))
    return False


def motor_raciocinio_padrao(motor: Any, *, padrao: bool = False) -> bool:
    """Informa o modo padrão de raciocínio (`raciocinio_padrao`) do motor (ou do motor embrulhado por uma fila).

    @param motor Instância de `Motor`, `FilaMultiplexada` ou dublê de teste.
    @param padrao Fallback usado quando o motor/dublê não declara `raciocinio_padrao` booleano (padrão `False`).
    @return bool `True` quando o motor abre `<think>` por padrão (Thinking); `False` para Non-thinking.
    @llmdoc Espelha `motor_suporta_multimodal` desembrulhando `FilaMultiplexada._motor`, mantendo 100% de
            coerência entre o perfil de amostragem escolhido pelos tradutores HTTP e `Motor._raciocinio_aberto`.
    """
    if motor is None:
        return bool(padrao)
    direto = getattr(motor, "raciocinio_padrao", None)
    if isinstance(direto, bool):
        return direto
    interno = getattr(motor, "_motor", None)
    if interno is not None:
        val_int = getattr(interno, "raciocinio_padrao", None)
        if isinstance(val_int, bool):
            return val_int
    return bool(padrao)


class Motor(ABC):
    """Contrato de um motor de inferência que atende `capacidade` requisições ao mesmo tempo (1 sem o atributo).

    @llmdoc Classe base de `MotorSimulado` (motor/simulado.py), do adaptador do motor real (motor/real.py,
            classe `MotorReal`) e do adaptador MI300X (`MotorMI300`). O núcleo só conversa com o motor por estes
            quatro métodos e por `iniciar_motor`, chamado pela rota `POST /api/motor/iniciar`. `suporta_multimodal`
            começa falso por segurança (motores texto-only como o APU recusam mídia com 400).
    """

    suporta_multimodal: bool = False
    raciocinio_padrao: bool = False

    def iniciar_motor(self) -> dict:
        """Deixa o motor pronto para o primeiro pedido (rota `POST /api/motor/iniciar`).

        @return dict {"phase": "ready"} neste contrato base.
        @llmdoc Os motores simulados não têm processo a abrir: ficam prontos na construção, por isso a base responde
                `ready`. O `MotorReal` sobrescreve e abre a troca (a sessão da DLL sobre o residente) do perfil de
                vagas carregado, pelo mesmo caminho que o primeiro pedido usaria.
        """
        return {"phase": "ready"}

    @abstractmethod
    def gerar(self, pedido: dict) -> Iterator[dict]:
        """Processa um pedido e devolve os eventos da geração em ordem.

        @param pedido dict no formato do contrato: `id` (str), `sistema` (str opcional), `mensagens`
               (lista de {"papel", "conteudo", "chamadas"?, "id_chamada"?} com papel em `PAPEIS`), `max_tokens`
               (int, opcional), `temperatura` (float), `parar` (lista de str, opcional), `modelo` (str),
               `ferramentas` (opcional), `escolha_ferramenta` (opcional) e `chamada_unica` (opcional).
        @return Iterator[dict] eventos `inicio`, `fase` (lendo com progresso, depois gerando), `raciocinio` (com
                `<think>` aberto no prompt), `texto` e `chamada`, e por fim `fim`; ou `erro` como último evento em
                caso de falha.
        @throws Nenhuma exceção para falha de pedido ou do motor: a falha vira evento `erro`.
        @llmdoc Gerador consumido pelo tradutor; fechar o gerador antes do fim cancela a requisição. A interpretação
                das chamadas é a de `ferramentas.interpretar_eventos`, comum aos motores.
        """

    @abstractmethod
    def conferir_pedido(self, pedido: dict) -> None:
        """Confere, sem ocupar o motor nem abrir troca, as recusas que só dependem do tamanho do prompt e da saída.

        @param pedido dict do contrato, o mesmo que irá a `gerar`.
        @return None quando o pedido cabe no motor.
        @throws PedidoInvalido `max_tokens` acima de `SAIDA_MAXIMA` ou prompt mais `max_tokens` acima do contexto
                (`orcamento_saida`); ValueError pedido malformado, ferramentas ou histórico inválidos, ou erro do
                template.
        @llmdoc Os tradutores a chamam antes de abrir a resposta (inclusive SSE), para a recusa sair como 400. É a
                mesma preparação que `gerar` faz antes do `inicio`, que continua conferindo por conta própria.
        """

    @abstractmethod
    def estado(self) -> dict:
        """Devolve o estado instantâneo do motor, seguro para chamar de outra thread.

        @return dict com `state` (em `ESTADOS`), `queue` (int, o motor sempre informa 0; o núcleo soma a
                fila dele), `context_used` (tokens hoje no contexto), `max_context`, `model` e
                `current_request` (None quando ocioso; senão {"id", "tokens", "progress"}, em que
                `tokens` é o tamanho do prompt e `progress` vai de 0 a 1 na fase atual). As chaves são as
                públicas da API (em inglês), porque o dicionário vai direto para `/api/estado`.
        @llmdoc Lido pelo núcleo em `GET /api/estado` e a cada segundo no SSE de `/api/metricas`.
        """

    @abstractmethod
    def contar_tokens(self, mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      escolha_ferramenta: dict | None = None, variaveis_template: dict | None = None) -> int:
        """Conta os tokens que o prompt formado por `sistema`, `mensagens` e `ferramentas` ocuparia.

        @param mensagens lista de mensagens do contrato (com `chamadas` e mensagens `tool`, se houver).
        @param sistema texto de sistema, vazio quando não há.
        @param ferramentas lista `ferramentas` do contrato, ou None sem ferramentas.
        @param escolha_ferramenta `escolha_ferramenta` do contrato, ou None (automática).
        @param variaveis_template `variaveis_template` do pedido (`enable_thinking`, `reasoning_effort`), ou None para
               o padrão do servidor.
        @return int número de tokens do prompt (pode ser aproximado; cada motor documenta a precisão), incluindo o
                prefixo forçado e o raciocínio desligado quando a escolha é obrigatória ou específica, como na geração.
        @throws ValueError ferramentas, escolha, histórico ou variáveis do template inválidos.
        @llmdoc Usado por `POST /v1/messages/count_tokens` e pelo campo `tokens_prompt` do evento `inicio`. O prefixo é
                o de `ferramentas.preparar_ferramentas`, a mesma função da geração; as variáveis do template são as
                mesmas que o pedido levaria a `gerar`, para a contagem casar com o `tokens_prompt` da geração também
                com o raciocínio desligado pelo pedido.
        """
