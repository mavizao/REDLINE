"""Controle da saída de um pedido: semente, penalidades, viés, `logprobs`, orçamento de raciocínio e JSON garantido.

Responsabilidades:
- `VocabularioControle`: o que o controle precisa saber do vocabulário (bytes de cada token, ids de fim, de raciocínio e de
  ferramenta) e as gramáticas já compiladas. Um por motor, montado na carga.
- `ControleSaida`: o estado de um pedido. Recebe a linha de logits do modelo e devolve o token, já com tudo aplicado.

O pedido sem nenhum desses recursos não cria `ControleSaida` e segue o caminho rápido do motor.

@package redline.engine.controle_saida
@llmdoc O sorteio usa pesos inteiros e um número por token vindo da semente. Na mesma placa, a mesma semente com os mesmos
        logits devolve sempre os mesmos tokens. O JSON é garantido por gramática (`llguidance`), byte a byte. Com ferramentas no
        pedido, uma chamada pode sair no lugar do JSON (`ControleSaida.escolher` decide); daí em diante a gramática passa a ser a
        da chamada (`formato_chamada`), com nome e argumentos conferidos.
"""

from __future__ import annotations

import codecs
import json
import math
import random
import threading
from collections import Counter, OrderedDict, deque
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from llguidance import LLMatcher, LLTokenizer

from redline.engine.formato_chamada import gramatica_chamada
from redline.engine.formato_resposta import ErroPedidoControle, conferir_formato_resposta, limites_gramatica

MATCHERS_GUARDADOS = 64
LOGPROB_MINIMO = -9999.0
CANDIDATOS_TOP_P = 1024
_ESCALA_PESO = float(1 << 44)
# `_FASE_JSON` vale para a gramática em curso: a do JSON ou, depois de aberta uma chamada, a da chamada.
_FASE_LIVRE, _FASE_INICIO, _FASE_JSON, _FASE_FIM = range(4)


def _bytes_do_byte_level() -> dict[str, int]:
    """Tabela caractere -> byte da codificação ByteLevel (GPT-2) dos vocabulários Hugging Face.

    @return Dicionário com as 256 entradas.
    """
    visiveis = [*range(33, 127), *range(161, 173), *range(174, 256)]
    tabela = {chr(b): b for b in visiveis}
    ocultos = [b for b in range(256) if b not in set(visiveis)]
    tabela.update({chr(256 + i): b for i, b in enumerate(ocultos)})
    return tabela


class _TokenizadorGramatica:
    """Forma mínima de tokenizador que a `LLTokenizer` pede quando o vocabulário vem por lista de bytes."""

    is_tokenizer_wrapper = True  # marca que a biblioteca procura no lugar do tipo

    def __init__(self, tokens: list[bytes], especiais: list[int], id_fim: int, codificar: Any) -> None:
        """Guarda os campos lidos pela biblioteca.

        @param tokens Bytes de cada token, na ordem dos ids.
        @param especiais Ids que nunca podem casar com texto.
        @param id_fim Um id de fim (a lista completa vai à parte).
        @param codificar Função texto -> ids.
        """
        self.tokens = tokens
        self.special_token_ids = especiais
        self.eos_token_id = id_fim
        self.bos_token_id = None
        self._codificar = codificar

    def __call__(self, texto: Any) -> list[int]:
        """Codifica texto (a biblioteca pode passar bytes)."""
        if isinstance(texto, bytes):
            texto = texto.decode("utf-8", errors="replace")
        return self._codificar(texto)


class VocabularioControle:
    """Vocabulário do motor na forma que o controle usa. Monte uma vez, na carga do motor.

    @llmdoc A montagem leva cerca de 0,6 s no servidor e segura o interpretador em boa parte disso; feita no primeiro pedido,
            pararia as outras vagas. Depois de pronto, pode ser usado por várias threads ao mesmo tempo.
    """

    def __init__(
        self,
        tokens: Sequence[bytes],
        *,
        especiais: Iterable[int],
        ids_fim: Iterable[int],
        codificar: Any,
        id_abre_raciocinio: int | None,
        id_fecha_raciocinio: int | None,
        encerramento_raciocinio: Sequence[int] | None = None,
        separador_pos_raciocinio: Sequence[int] = (),
        id_abre_ferramenta: int | None,
        id_fecha_ferramenta: int | None = None,
        id_args_ferramenta: int | None = None,
        arredondar_bf16: bool,
        temperatura_minima: float,
    ) -> None:
        """Construção direta; os motores usam `de_tokenizador_hf` ou `de_tekken`.

        @param tokens Bytes de cada id da linha de logits (`b""` para id sem token).
        @param especiais Ids de controle, que nunca entram no JSON.
        @param ids_fim Ids que encerram a resposta, os mesmos com que o motor para.
        @param codificar Função texto -> ids, sem tokens especiais automáticos.
        @param id_abre_raciocinio Id que abre o raciocínio, ou None.
        @param id_fecha_raciocinio Id que fecha o raciocínio, ou None.
        @param encerramento_raciocinio Ids forçados quando o orçamento acaba; têm de conter o id que fecha. None usa só ele.
        @param separador_pos_raciocinio Ids que o modelo costuma pôr entre o fechamento e a resposta (vazio = nada). O JSON
               aceita essa sequência uma vez, antes de começar.
        @param id_abre_ferramenta Id que abre uma chamada de ferramenta, ou None.
        @param id_fecha_ferramenta Id que fecha a chamada na forma dos Qwen, ou None.
        @param id_args_ferramenta Id de `[ARGS]`, na forma do Mistral, ou None.
        @param arredondar_bf16 True arredonda em BF16 o logit que recebeu só `presence_penalty`, como fazem os dois Qwen.
        @param temperatura_minima Piso da temperatura (`1e-5` nos dois Qwen, `0.0` no Mistral).
        @throws ValueError Ids fora da linha de logits ou sequência de encerramento sem o id que fecha.
        """
        self.tokens = list(tokens)
        self.tamanho = len(self.tokens)
        # Começo de bloco de código, em que os Qwen costumam pôr o JSON.
        self.ids_cerca = tuple(i for i, b in enumerate(self.tokens) if b.lstrip().startswith(b"`"))
        self.ids_fim = tuple(sorted({int(i) for i in ids_fim}))
        self.id_abre_raciocinio = id_abre_raciocinio
        self.id_fecha_raciocinio = id_fecha_raciocinio
        self.id_abre_ferramenta = id_abre_ferramenta
        self.id_fecha_ferramenta = id_fecha_ferramenta
        self.id_args_ferramenta = id_args_ferramenta
        self.separador_pos_raciocinio = tuple(int(i) for i in separador_pos_raciocinio)
        if encerramento_raciocinio is None:
            encerramento_raciocinio = () if id_fecha_raciocinio is None else (id_fecha_raciocinio,)
        self.encerramento_raciocinio = tuple(int(i) for i in encerramento_raciocinio)
        self.arredondar_bf16 = bool(arredondar_bf16)
        self.temperatura_minima = float(temperatura_minima)

        usados = [*self.ids_fim, *self.separador_pos_raciocinio, *self.encerramento_raciocinio]
        marcas = (id_abre_raciocinio, id_fecha_raciocinio, id_abre_ferramenta, id_fecha_ferramenta, id_args_ferramenta)
        usados += [i for i in marcas if i is not None]
        fora = [i for i in usados if not 0 <= i < self.tamanho]
        if fora or not self.ids_fim:
            raise ValueError(f"invalid control token ids: {fora or 'no end token'} (logits row has {self.tamanho} entries)")
        if id_fecha_raciocinio is not None and id_fecha_raciocinio not in self.encerramento_raciocinio:
            raise ValueError("the sequence that closes the reasoning does not contain its closing token")

        proibidos = {int(i) for i in especiais if 0 <= int(i) < self.tamanho}
        proibidos.update(self.ids_fim)
        proibidos.update(i for i, b in enumerate(self.tokens) if not b)
        # A biblioteca não aceita token especial vazio: o id sem token ganha um nome, que nunca casa com texto.
        nomeados = [b or f"<|unused_{i}|>".encode() for i, b in enumerate(self.tokens)]
        self._ll = LLTokenizer(
            _TokenizadorGramatica(nomeados, sorted(proibidos), self.ids_fim[0], codificar),
            n_vocab=self.tamanho,
            eos_token=list(self.ids_fim),
            slices=LLTokenizer.json_slices(),
        )
        self._matchers: OrderedDict[str, LLMatcher] = OrderedDict()
        self._gramaticas_chamada: OrderedDict[str, str] = OrderedDict()
        self._trava = threading.Lock()

    @classmethod
    def de_tokenizador_hf(
        cls,
        tokenizador: Any,
        *,
        tamanho_logits: int,
        ids_fim: Iterable[int],
        encerramento_raciocinio: str = "</think>",
        separador_pos_raciocinio: str = "",
        abre_raciocinio: str = "<think>",
        fecha_raciocinio: str = "</think>",
        abre_ferramenta: str = "<tool_call>",
        fecha_ferramenta: str = "</tool_call>",
        arredondar_bf16: bool = True,
        temperatura_minima: float = 1e-5,
    ) -> "VocabularioControle":
        """Monta o vocabulário de um tokenizador rápido Hugging Face com codificação ByteLevel (os dois Qwen).

        Uso no Flash:
        `de_tokenizador_hf(tok, tamanho_logits=VOCAB_QWEN38, ids_fim=self.eos_ids,
        encerramento_raciocinio="\\n</think>\\n\\n", separador_pos_raciocinio="\\n\\n")`.
        Uso no Qwen4, cujo template não põe quebra de linha em volta das marcas:
        `de_tokenizador_hf(tok, tamanho_logits=VOCAB_QWEN4, ids_fim=self.eos_ids)`.

        @param tokenizador Tokenizador rápido já carregado.
        @param tamanho_logits Tamanho da linha de logits, que pode ser maior que o vocabulário.
        @param ids_fim Ids com que o motor para (`eos_ids`).
        @param encerramento_raciocinio Texto forçado quando o orçamento de raciocínio acaba.
        @param separador_pos_raciocinio Texto que o modelo põe entre o fechamento do raciocínio e a resposta.
        @param abre_raciocinio Marca que abre o raciocínio.
        @param fecha_raciocinio Marca que fecha o raciocínio.
        @param abre_ferramenta Marca que abre uma chamada de ferramenta.
        @param fecha_ferramenta Marca que fecha uma chamada de ferramenta.
        @param arredondar_bf16 Ver o construtor.
        @param temperatura_minima Ver o construtor.
        @return Vocabulário pronto.
        @throws ValueError Marca que não é um token só, ou vocabulário que não é ByteLevel.
        """
        tabela = _bytes_do_byte_level()
        vocab = tokenizador.get_vocab()
        adicionados = {int(i): str(t) for i, t in tokenizador.added_tokens_decoder.items()}
        tokens = [b""] * int(tamanho_logits)
        for texto, indice in vocab.items():
            if indice >= tamanho_logits or indice in adicionados:
                continue
            try:
                tokens[indice] = bytes(tabela[c] for c in texto)
            except KeyError as erro:
                raise ValueError(f"token {indice} is not ByteLevel encoded: {texto!r}") from erro
        for indice, texto in adicionados.items():
            if indice < tamanho_logits:
                tokens[indice] = texto.encode("utf-8")

        def codificar(texto: str) -> list[int]:
            return list(tokenizador.encode(texto, add_special_tokens=False))

        def marca(texto: str) -> int:
            indice = vocab.get(texto)
            if indice is None or indice not in adicionados:
                raise ValueError(f"the vocabulary has no control token {texto!r}")
            return int(indice)

        amostra = 'Ação "é" 日本 🙂\n{"a": 1}'
        if b"".join(tokens[i] for i in codificar(amostra)) != amostra.encode("utf-8"):
            raise ValueError("the byte table does not reproduce the text of the tokenizer")
        return cls(
            tokens,
            especiais=adicionados,
            ids_fim=ids_fim,
            codificar=codificar,
            id_abre_raciocinio=marca(abre_raciocinio),
            id_fecha_raciocinio=marca(fecha_raciocinio),
            encerramento_raciocinio=codificar(encerramento_raciocinio),
            separador_pos_raciocinio=codificar(separador_pos_raciocinio) if separador_pos_raciocinio else (),
            id_abre_ferramenta=marca(abre_ferramenta),
            id_fecha_ferramenta=marca(fecha_ferramenta),
            arredondar_bf16=arredondar_bf16,
            temperatura_minima=temperatura_minima,
        )

    @classmethod
    def de_tekken(
        cls,
        tokenizador_tekken: Any,
        *,
        tamanho_logits: int | None = None,
        ids_fim: Iterable[int] | None = None,
        arredondar_bf16: bool = False,
        temperatura_minima: float = 0.0,
    ) -> "VocabularioControle":
        """Monta o vocabulário do `TokenizadorTekkenV15` (Mistral), pela lista de bytes.

        @param tokenizador_tekken Instância de `TokenizadorTekkenV15`.
        @param tamanho_logits Tamanho da linha de logits; None usa `vocab_size`.
        @param ids_fim Ids com que o motor para; None usa `eos_token_id`.
        @param arredondar_bf16 Ver o construtor.
        @param temperatura_minima Ver o construtor.
        @return Vocabulário pronto.
        """
        tk = tokenizador_tekken
        tamanho = int(tk.vocab_size if tamanho_logits is None else tamanho_logits)
        return cls(
            [tk.decodificar_bytes([i]) if i < tk.vocab_size else b"" for i in range(tamanho)],
            especiais=range(tk.num_especiais),
            ids_fim=(tk.eos_token_id,) if ids_fim is None else ids_fim,
            codificar=tk.encode,
            id_abre_raciocinio=tk.id_pensar_abre,
            id_fecha_raciocinio=tk.id_pensar_fecha,
            id_abre_ferramenta=tk.id_tool_calls,
            id_args_ferramenta=tk.id_args,
            arredondar_bf16=arredondar_bf16,
            temperatura_minima=temperatura_minima,
        )

    def texto_do_token(self, indice: int) -> str:
        """Texto de um token para os `logprobs`.

        @param indice Id do token.
        @return Texto; byte que não fecha um caractere sai como U+FFFD.
        """
        return self.tokens[indice].decode("utf-8", errors="replace")

    def novo_matcher(self, gramatica: str) -> LLMatcher:
        """Devolve um analisador novo para a gramática, reaproveitando a compilação.

        @param gramatica Texto devolvido por `conferir_formato_resposta`.
        @return Analisador no estado inicial, só deste pedido.
        @throws ErroPedidoControle Gramática que passa dos limites com este vocabulário.
        @llmdoc A compilação roda fora da trava e solta o interpretador; duas threads com o mesmo esquema novo podem compilar
                em dobro, sem outro efeito.
        """
        with self._trava:
            base = self._matchers.get(gramatica)
            if base is not None:
                self._matchers.move_to_end(gramatica)
        if base is None:
            base = LLMatcher(self._ll, gramatica, log_level=0, limits=limites_gramatica())
            if base.is_error():
                raise ErroPedidoControle(f"response_format: unsupported JSON schema: {base.get_error()}")
            with self._trava:
                self._matchers[gramatica] = base
                while len(self._matchers) > MATCHERS_GUARDADOS:
                    self._matchers.popitem(last=False)
        return base.deep_copy()

    def matcher_chamada(self, ferramentas: Any) -> LLMatcher | None:
        """Devolve o analisador do que vem depois do token que abre uma chamada de ferramenta.

        @param ferramentas Ferramentas do pedido.
        @return Analisador no estado inicial, ou None quando o modelo não chama ferramentas ou nenhuma delas tem nome.
        @throws ErroPedidoControle Ferramentas que passam dos limites da gramática até na forma simples.
        @llmdoc Monta e compila uma vez por conjunto de ferramentas. O conjunto grande demais para garantir os esquemas inteiros
                fica com nomes, valores fixos e tipos.
        """
        if self.id_abre_ferramenta is None or (self.id_fecha_ferramenta is None and self.id_args_ferramenta is None):
            return None
        chave = json.dumps(ferramentas, ensure_ascii=False)
        with self._trava:
            gramatica = self._gramaticas_chamada.get(chave)
            if gramatica is not None:
                self._gramaticas_chamada.move_to_end(chave)
        if gramatica is not None:
            return self.novo_matcher(gramatica)
        for simples in (False, True):
            gramatica = gramatica_chamada(
                ferramentas,
                id_abre=self.id_abre_ferramenta,
                id_fecha=self.id_fecha_ferramenta,
                id_args=self.id_args_ferramenta,
                simples=simples,
            )
            if gramatica is None:
                return None
            try:
                matcher = self.novo_matcher(gramatica)
            except ErroPedidoControle as erro:
                if simples:
                    raise ErroPedidoControle(f"tools are too complex to combine with response_format: {erro}") from erro
                continue
            with self._trava:
                self._gramaticas_chamada[chave] = gramatica
                while len(self._gramaticas_chamada) > MATCHERS_GUARDADOS:
                    self._gramaticas_chamada.popitem(last=False)
            return matcher
        return None


def _numero(requisicao: dict[str, Any], campo: str, minimo: float, maximo: float, neutro: float) -> float:
    """Lê um número do pedido e confere a faixa.

    @param requisicao Pedido do worker.
    @param campo Nome do campo.
    @param minimo Menor valor aceito.
    @param maximo Maior valor aceito.
    @param neutro Valor de quem não pediu.
    @return Valor lido.
    @throws ErroPedidoControle Valor que não é número finito na faixa.
    """
    valor = requisicao.get(campo)
    if valor is None:
        return neutro
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not minimo <= valor <= maximo:
        raise ErroPedidoControle(f"{campo} must be a number in [{minimo:g}, {maximo:g}], got {valor!r}")
    return float(valor)


def _inteiro(requisicao: dict[str, Any], campo: str, nome: str, minimo: int | None) -> int | None:
    """Lê um inteiro opcional do pedido.

    @param requisicao Pedido do worker.
    @param campo Nome do campo no protocolo.
    @param nome Nome que o cliente conhece, para a mensagem.
    @param minimo Menor valor aceito, ou None.
    @return Valor lido, ou None quando ausente.
    @throws ErroPedidoControle Valor que não é inteiro ou está abaixo do mínimo.
    """
    valor = requisicao.get(campo)
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, int) or (minimo is not None and valor < minimo):
        faixa = "an integer" if minimo is None else f"an integer >= {minimo}"
        raise ErroPedidoControle(f"{nome} must be {faixa}, got {valor!r}")
    return valor


class ControleSaida:
    """Estado do controle de um pedido. Use numa thread por vez."""

    def __init__(
        self,
        vocabulario: VocabularioControle,
        *,
        semente: int | None = None,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        logit_bias: dict[int, float] | None = None,
        logprobs: int | None = None,
        orcamento_raciocinio: int | None = None,
        matcher: LLMatcher | None = None,
        ferramenta_permitida: bool = False,
        raciocinio_aberto: bool = False,
        raciocinio_pode_abrir: bool = False,
        matcher_chamada: LLMatcher | None = None,
    ) -> None:
        """Construção direta, com valores já conferidos; os motores usam `do_pedido`.

        @param vocabulario Vocabulário do motor.
        @param semente Semente do sorteio, ou None para uma do sistema.
        @param frequency_penalty Desconto por vez que o token já saiu.
        @param repetition_penalty Fator sobre tokens do prompt e da resposta (`1.0` desliga).
        @param logit_bias Soma por id.
        @param logprobs Quantos tokens mais prováveis registrar, ou None para não registrar nada.
        @param orcamento_raciocinio Máximo de tokens de raciocínio, ou None.
        @param matcher Analisador do JSON, ou None.
        @param ferramenta_permitida Se uma chamada de ferramenta pode sair no lugar do JSON.
        @param raciocinio_aberto Se o prompt termina dentro do raciocínio.
        @param raciocinio_pode_abrir Se o modelo pode abrir o raciocínio por conta própria.
        @param matcher_chamada Analisador da chamada, que substitui o do JSON quando ela abre. Sem ele, nenhuma chamada abre.
        """
        self._vocab = vocabulario
        self._sorteio = random.Random() if semente is None else random.Random(f"redline:{semente}")
        self._freq = frequency_penalty
        self._rep = repetition_penalty
        self._vies = dict(logit_bias or {})
        self._num_logprobs = logprobs
        self._orcamento = orcamento_raciocinio
        self._matcher = matcher
        self._matcher_chamada = matcher_chamada if ferramenta_permitida else None
        self._em_chamada = False
        self._em_raciocinio = raciocinio_aberto
        self._pode_abrir = raciocinio_pode_abrir and vocabulario.id_abre_raciocinio is not None

        self._fase = _FASE_LIVRE if matcher is None else _FASE_INICIO
        self._pos_separador: int | None = None
        self._gasto_raciocinio = 0
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self._forcados: deque[int] = deque()
        self._so_orcamento = (
            semente is None
            and frequency_penalty == 0.0
            and repetition_penalty == 1.0
            and not self._vies
            and logprobs is None
            and matcher is None
        )
        self._gerados: Counter[int] = Counter()
        self._ids_prompt: tuple[int, ...] = ()
        self._registros: list[dict[str, Any]] = []
        self._t_vies: torch.Tensor | None = None
        self._t_contagem: torch.Tensor | None = None
        self._t_prompt: torch.Tensor | None = None
        if raciocinio_aberto:
            self._conferir_orcamento()

    @classmethod
    def do_pedido(
        cls,
        requisicao: dict[str, Any],
        *,
        vocabulario: VocabularioControle,
        raciocinio_aberto: bool,
        raciocinio_pode_abrir: bool = False,
    ) -> "ControleSaida | None":
        """Cria o controle a partir do pedido do worker, ou None quando nada dele é preciso.

        @param requisicao Pedido no protocolo do worker (`semente`, `frequency_penalty`, `repetition_penalty`, `logit_bias`,
               `logprobs`, `orcamento_raciocinio`, `formato_resposta`, `ferramentas`, `prefixo_forcado`, `temperatura`).
        @param vocabulario Vocabulário do motor.
        @param raciocinio_aberto True quando o prompt termina com o raciocínio aberto; False quando já vem fechado.
        @param raciocinio_pode_abrir True quando o prompt não abre o raciocínio, mas o modelo pode abri-lo (Mistral com esforço
               de raciocínio). O JSON então aceita essa abertura no lugar do primeiro token.
        @return Controle pronto, ou None: o motor segue o caminho rápido.
        @throws ErroPedidoControle (`ValueError`) Valor inválido ou esquema não suportado; a mensagem vai ao cliente.
        @llmdoc Chame na thread da conexão, antes da fila: é aqui que o esquema compila. Valor neutro (`0`, `1`, `{}`) conta como
                ausente. Semente sozinha com temperatura zero também devolve None, porque não há sorteio. Com
                `prefixo_forcado` a resposta já começa dentro da chamada de ferramenta, e o formato JSON não se aplica.
        """
        semente = _inteiro(requisicao, "semente", "seed", None)
        frequencia = _numero(requisicao, "frequency_penalty", -2.0, 2.0, 0.0)
        repeticao = _numero(requisicao, "repetition_penalty", 0.01, 2.0, 1.0)  # menor que isso, o logit estoura para infinito
        num_logprobs = _inteiro(requisicao, "logprobs", "logprobs", 0)
        if num_logprobs is not None and num_logprobs > vocabulario.tamanho:
            raise ErroPedidoControle(f"logprobs must be at most {vocabulario.tamanho}")
        orcamento = _inteiro(requisicao, "orcamento_raciocinio", "thinking_budget", 0)
        if not (raciocinio_aberto or raciocinio_pode_abrir):
            orcamento = None
        if orcamento is not None and vocabulario.id_fecha_raciocinio is None:
            raise ErroPedidoControle("thinking_budget is not supported by this model")

        vies: dict[int, float] = {}
        bruto = requisicao.get("logit_bias") or {}
        if not isinstance(bruto, dict):
            raise ErroPedidoControle("logit_bias must map token ids to numbers")
        for chave in bruto:
            try:
                indice = int(chave)
            except (TypeError, ValueError) as erro:
                raise ErroPedidoControle(f"logit_bias: invalid token id {chave!r}") from erro
            if not 0 <= indice < vocabulario.tamanho:
                raise ErroPedidoControle(f"logit_bias: token id {indice} is outside the vocabulary")
            try:
                valor = _numero(bruto, chave, -100.0, 100.0, 0.0)
            except ErroPedidoControle as erro:
                raise ErroPedidoControle(f"logit_bias: {erro}") from erro
            if valor != 0.0:
                vies[indice] = valor

        gramatica = conferir_formato_resposta(requisicao.get("formato_resposta"))
        if requisicao.get("prefixo_forcado"):
            gramatica = None

        temperatura = requisicao.get("temperatura")
        sorteia = semente is not None and not (temperatura is not None and temperatura <= 0)
        nada = not vies and num_logprobs is None and orcamento is None and gramatica is None
        if nada and not sorteia and frequencia == 0.0 and repeticao == 1.0:
            return None
        ferramentas = requisicao.get("ferramentas") if gramatica is not None else None
        return cls(
            vocabulario,
            semente=semente if sorteia else None,
            frequency_penalty=frequencia,
            repetition_penalty=repeticao,
            logit_bias=vies,
            logprobs=num_logprobs,
            orcamento_raciocinio=orcamento,
            matcher=None if gramatica is None else vocabulario.novo_matcher(gramatica),
            ferramenta_permitida=bool(ferramentas),
            raciocinio_aberto=raciocinio_aberto,
            raciocinio_pode_abrir=raciocinio_pode_abrir,
            matcher_chamada=vocabulario.matcher_chamada(ferramentas) if ferramentas else None,
        )

    def iniciar_prompt(self, ids_prompt: Iterable[int]) -> None:
        """Informa os tokens do prompt, que a `repetition_penalty` também desconta.

        @param ids_prompt Ids do prompt inteiro, inclusive a parte reaproveitada do cache.
        @return None
        """
        if self._rep != 1.0:
            self._ids_prompt = tuple({int(i) for i in ids_prompt if 0 <= int(i) < self._vocab.tamanho})
            self._t_prompt = None

    def drenar_logprobs(self) -> list[dict[str, Any]]:
        """Devolve e esvazia os registros acumulados, no formato do evento `logprobs`.

        @return Lista de `{"token", "logprob", "top"}`, um por token escolhido desde a última chamada.
        """
        prontos, self._registros = self._registros, []
        return prontos

    def exige_passo_unico(self, margem: int) -> bool:
        """Diz se o próximo passo desta vaga tem de ser de um token só, escolhido por `escolher`.

        @param margem Maior quantidade de tokens que o motor pode aceitar antes de perguntar de novo, contando os passos já em voo.
        @return Sempre True quando há JSON, semente, penalidade, viés ou `logprobs`. Com só o orçamento de raciocínio, True
                enquanto o raciocínio está aberto e faltam `margem` tokens ou menos, ou enquanto o encerramento está saindo.
        @llmdoc Quando o modelo pode abrir o raciocínio sozinho e o orçamento cabe na margem, o primeiro token da resposta também
                exige passo único: um bloco poderia abrir o raciocínio e passar do limite de uma vez.
        """
        if not self._so_orcamento or self._forcados:
            return True
        if self._orcamento is None or self._orcamento - self._gasto_raciocinio > margem:
            return False
        return self._em_raciocinio or (self._pode_abrir and not self._gerados)

    def observar(self, tokens: Iterable[int]) -> None:
        """Avança o estado com tokens que o caminho rápido do motor já aceitou, na ordem.

        @param tokens Ids aceitos. Não inclua os devolvidos por `escolher`, que já avançou o estado.
        @return None
        @throws RuntimeError Se o pedido usa outro recurso além do orçamento: esses tokens não passaram pelo controle.
        @llmdoc Não toca na GPU. Deixa o mesmo estado que `escolher` deixaria com os mesmos tokens. Se o bloco passar do limite, os
                tokens a mais contam como raciocínio, e o encerramento continua marcado para o próximo `escolher`.
        """
        if not self._so_orcamento:
            raise RuntimeError("this request needs every token to be chosen by the output control")
        self._t_contagem = None
        for token in tokens:
            self._sorteio.random()
            self._avancar(int(token))

    @torch.inference_mode()
    def escolher(
        self,
        logits: torch.Tensor,
        *,
        temperatura: float,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
    ) -> int:
        """Escolhe o próximo token e avança o estado do pedido.

        Ordem: `logprobs` do modelo, viés, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, máscara,
        temperatura, `top_k`, `min_p` e `top_p`. Empate fica com o menor id. Onde uma chamada de ferramenta pode sair no lugar do
        JSON, um sorteio sem a máscara decide antes: se der a chamada, ela abre; se der JSON ou uma cerca de código, sai o JSON; se
        der uma frase, vence o mais provável entre a chamada e o JSON.

        @param logits Linha `[V]` (ou `[1, V]`) de logits do modelo, em qualquer tipo e dispositivo. Não é alterada.
        @param temperatura Temperatura; `<= 0` escolhe o maior logit.
        @param top_p Massa acumulada mantida; `<= 0` escolhe o maior logit e `>= 1` desliga.
        @param top_k Quantos tokens manter; `0` desliga.
        @param min_p Piso relativo ao token mais provável; `0` desliga.
        @param presence_penalty Desconto único de cada token já gerado na resposta.
        @return Id do token.
        @throws ValueError Linha de tamanho diferente do vocabulário.
        @throws RuntimeError Logits com NaN ou infinito positivo, ou nenhum token permitido com logit finito.
        @llmdoc Uma única leitura da GPU por token; só o `top_p` que passa dos `CANDIDATOS_TOP_P` maiores refaz a conta com o
                vocabulário inteiro e lê outra vez, com o mesmo resultado que teria de início. Em erro, o estado não avança.
        """
        linha = logits.detach().reshape(-1)
        if linha.numel() != self._vocab.tamanho:
            raise ValueError(f"logits row has {linha.numel()} entries, expected {self._vocab.tamanho}")
        bruto = linha.to(torch.float32)
        invalido = (torch.isnan(bruto) | torch.isposinf(bruto)).any()
        u = self._sorteio.random()

        if self._forcados:
            escolhido = torch.tensor(self._forcados[0], device=bruto.device)
            maximo = bruto.new_zeros(())
        else:
            livre = self._penalizar(bruto, float(presence_penalty))
            z = self._restringir(livre)
            u_livre = None
            if self._chamada_pode_abrir():
                # A chamada abre se o modelo a escolheria sem máscara. Senão, sorteia de novo com outro número: o primeiro já
                # está condicionado a não ter dado a chamada e viciaria o resultado.
                u_livre, u = u, self._sorteio.random()

        n = self._num_logprobs
        if n is not None:
            log_p = torch.log_softmax(bruto.double(), dim=-1)
            topo_n = []
            if n > 0:
                ordem_n = self._maiores(bruto, n)
                topo_n = [ordem_n.double(), log_p[ordem_n]]
        completo = torch.ones((), dtype=torch.bool, device=bruto.device)
        for candidatos in (CANDIDATOS_TOP_P, self._vocab.tamanho):
            if not self._forcados:
                filtros = (float(temperatura), float(top_p), int(top_k), float(min_p), candidatos)
                maximo = z.max()
                escolhido, completo = self._sortear(z, maximo, u, *filtros)
                if u_livre is not None:
                    maximo_livre = livre.max()
                    sem_mascara, completo_livre = self._sortear(livre, maximo_livre, u_livre, *filtros)
                    abriu = sem_mascara == self._vocab.id_abre_ferramenta
                    if self._fase == _FASE_INICIO:
                        # O modelo começaria por uma frase, que não pode sair: a chamada disputa com os começos permitidos.
                        cercas = torch.tensor(self._vocab.ids_cerca, dtype=torch.long, device=z.device)
                        frase = ~(abriu | torch.isfinite(z[sem_mascara]) | (sem_mascara == cercas).any())
                        abre = self._vocab.id_abre_ferramenta
                        com_chamada = z.clone()
                        com_chamada[abre] = livre[abre]
                        maximo_disputa = com_chamada.max()
                        disputa, completo_disputa = self._sortear(com_chamada, maximo_disputa, u, *filtros)
                        escolhido = torch.where(frase, disputa, escolhido)
                        maximo = torch.where(frase, maximo_disputa, maximo)
                        completo = torch.where(frase, completo_disputa, completo)
                    escolhido = torch.where(abriu, sem_mascara, escolhido)
                    maximo = torch.where(abriu, maximo_livre, maximo)
                    completo = completo_livre & (abriu | completo)
            partes = [invalido.double(), maximo.double(), escolhido.double(), completo.double()]
            if n is not None:
                partes += [log_p[escolhido.long()], *topo_n]
            lido = torch.cat([p.reshape(-1) for p in partes]).tolist()
            if lido[0]:
                raise RuntimeError("numerical fault: logits contain NaN or +Inf")
            if lido[3]:
                break

        if not math.isfinite(lido[1]):
            raise RuntimeError("no allowed token has a finite logit")
        token = int(lido[2])
        if n is not None:
            texto = self._vocab.texto_do_token
            topo = zip(lido[5 : 5 + n], lido[5 + n :], strict=True)
            self._registros.append(
                {
                    "token": texto(token),
                    "logprob": max(lido[4], LOGPROB_MINIMO),
                    "top": [[texto(int(i)), max(v, LOGPROB_MINIMO)] for i, v in topo],
                }
            )
        self._avancar(token)
        return token

    def _penalizar(self, z: torch.Tensor, presenca: float) -> torch.Tensor:
        """Aplica viés e penalidades.

        @param z Logits do modelo em FP32.
        @param presenca `presence_penalty` do pedido.
        @return Logits ajustados (o próprio `z` quando não há nada a aplicar).
        @llmdoc Só com `presence_penalty` o resultado arredonda em BF16 nos Qwen, igual ao caminho rápido deles. Junto de outro
                ajuste não arredonda, para não apagar um viés pequeno.
        """
        if self._vies:
            if self._t_vies is None:
                self._t_vies = z.new_zeros(z.shape)
                self._t_vies[list(self._vies)] = z.new_tensor(list(self._vies.values()))
            z = z + self._t_vies
        if self._rep == 1.0 and self._freq == 0.0 and presenca == 0.0:
            return z
        if self._t_contagem is None:
            self._t_contagem = z.new_zeros(z.shape)
            if self._gerados:
                self._t_contagem[list(self._gerados)] = z.new_tensor(list(self._gerados.values()))
        saiu = self._t_contagem > 0
        if self._rep != 1.0:
            if self._t_prompt is None:
                self._t_prompt = torch.zeros_like(saiu)
                if self._ids_prompt:
                    self._t_prompt[list(self._ids_prompt)] = True
            z = torch.where(saiu | self._t_prompt, torch.where(z > 0, z / self._rep, z * self._rep), z)
        if self._freq != 0.0:
            z = z - self._freq * self._t_contagem
        if presenca != 0.0:
            menos = z - presenca
            if self._vocab.arredondar_bf16 and not self._vies and self._rep == 1.0 and self._freq == 0.0:
                menos = menos.to(torch.bfloat16).to(torch.float32)
            z = torch.where(saiu, menos, z)
        return z

    def _chamada_pode_abrir(self) -> bool:
        """Diz se o próximo token pode abrir uma chamada de ferramenta.

        @return True antes de o JSON começar e, depois de uma chamada completa, para a seguinte.
        """
        if self._matcher_chamada is None or self._em_raciocinio:
            return False
        if self._fase == _FASE_INICIO:
            return self._pos_separador in (None, 0, len(self._vocab.separador_pos_raciocinio))
        return self._em_chamada and self._fase == _FASE_JSON and self._matcher.is_accepting()

    def _restringir(self, z: torch.Tensor) -> torch.Tensor:
        """Tira do sorteio os tokens que não podem sair agora (JSON e orçamento de raciocínio).

        @param z Logits ajustados.
        @return Logits com `-inf` nos tokens proibidos.
        """
        v = self._vocab
        if self._em_raciocinio:
            # Sem isto a resposta poderia acabar, ou virar chamada, com o raciocínio aberto e sem JSON nenhum.
            vetados = [*v.ids_fim, *(() if v.id_abre_ferramenta is None else (v.id_abre_ferramenta,))]
            return z.index_fill(0, torch.tensor(vetados, device=z.device), -math.inf) if self._matcher is not None else z
        sem_orcamento = self._orcamento is not None and self._gasto_raciocinio >= self._orcamento
        if self._fase == _FASE_LIVRE:
            if self._pode_abrir and sem_orcamento:
                return z.index_fill(0, torch.tensor([v.id_abre_raciocinio], device=z.device), -math.inf)
            return z

        permitidos = np.zeros(v.tamanho, dtype=bool)
        if self._fase == _FASE_FIM:
            permitidos[list(v.ids_fim)] = True
        else:
            inicio = self._fase == _FASE_INICIO
            falta = v.separador_pos_raciocinio[self._pos_separador :] if inicio and self._pos_separador is not None else ()
            if falta:
                permitidos[falta[0]] = True
            if not falta or self._pos_separador == 0:
                bits = np.frombuffer(self._matcher.compute_bitmask(), dtype=np.uint8)
                if self._matcher.is_error():
                    raise RuntimeError(f"structured output failed: {self._matcher.get_error()}")
                permitidos |= np.unpackbits(bits, count=v.tamanho, bitorder="little").astype(bool)
                if self._em_chamada:
                    permitidos[v.id_abre_ferramenta] = False  # outra chamada só abre pelo sorteio sem máscara
                if inicio and self._pode_abrir and not sem_orcamento and self._pos_separador is None:
                    permitidos[v.id_abre_raciocinio] = True
        mascara = torch.from_numpy(permitidos).to(z.device)
        return torch.where(mascara, z, -math.inf)

    @staticmethod
    def _maiores(z: torch.Tensor, k: int) -> torch.Tensor:
        """Ids dos `k` maiores valores, em ordem decrescente e com o menor id na frente em caso de empate.

        @param z Linha FP32, sem NaN.
        @param k Quantos ids devolver.
        @return Ids, iguais aos da ordenação estável do vocabulário inteiro.
        @llmdoc O empate é comum, porque os logits vêm de BF16, e o `topk` não garante a ordem dele. Por isso a seleção é feita
                numa chave inteira única: o valor na parte alta e o id, descontado, na baixa.
        """
        if k >= z.numel():
            return torch.sort(z, descending=True, stable=True).indices
        bits = (z + 0.0).view(torch.int32)  # a soma junta -0.0 e 0.0, que são iguais
        ordenavel = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).long()
        return torch.topk(ordenavel * (1 << 32) - torch.arange(z.numel(), device=z.device), k).indices

    def _sortear(
        self,
        z: torch.Tensor,
        maximo: torch.Tensor,
        u: float,
        temperatura: float,
        top_p: float,
        top_k: int,
        min_p: float,
        candidatos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sorteia um token dos logits já ajustados.

        @param z Logits ajustados, com `-inf` nos proibidos.
        @param maximo Maior valor de `z`.
        @param u Número do sorteio em `[0, 1)`.
        @param temperatura Temperatura do pedido.
        @param top_p Massa acumulada.
        @param top_k Quantidade máxima.
        @param min_p Piso relativo.
        @param candidatos Quantos dos maiores tokens olhar quando só o `top_p` corta.
        @return `(id, completo)`, tensores escalares. `completo` falso diz que o corte do `top_p` passa dos `candidatos` e que o id
                não vale.
        @llmdoc Os pesos viram inteiros de 44 bits relativos ao maior. A soma acumulada fica exata, então não muda com a ordem
                em que a GPU soma; quem está a menos de `2^-45` do maior tem peso zero. O total também é exato sem ordenar, e por
                isso os maiores bastam para achar o corte do `top_p`.
        """
        completo = torch.ones((), dtype=torch.bool, device=z.device)
        if temperatura <= 0.0 or top_p <= 0.0:
            return torch.argmax(z), completo
        ordem = None
        if 0 < top_k < z.numel():
            ordem = self._maiores(z, top_k)
            z = z[ordem]
        pesos = torch.exp((z.double() - maximo.double()) / max(temperatura, self._vocab.temperatura_minima))
        if min_p > 0.0:
            pesos = torch.where(pesos >= min_p, pesos, 0.0)
        inteiros = torch.nan_to_num(pesos * _ESCALA_PESO).round().long()
        if top_p < 1.0:
            massa = inteiros.sum()
            if ordem is None:
                ordem = self._maiores(z, candidatos)
                inteiros = inteiros[ordem]
            acumulado = torch.cumsum(inteiros, dim=0)
            corte = top_p * massa.double()
            completo = (acumulado[-1] == massa) | (acumulado[-1].double() > corte)
            inteiros = torch.where((acumulado - inteiros).double() <= corte, inteiros, 0)
        acumulado = torch.cumsum(inteiros, dim=0)
        total = acumulado[-1]
        alvo = torch.minimum((u * total.double()).long(), total - 1)
        posicao = torch.searchsorted(acumulado, alvo.reshape(1), right=True).clamp_max(inteiros.numel() - 1)
        return (posicao[0] if ordem is None else ordem[posicao[0]]), completo

    def _conferir_orcamento(self) -> None:
        """Agenda o encerramento do raciocínio quando o orçamento acabou.

        @return None
        @llmdoc Um caractere UTF-8 pela metade adia o encerramento em até três tokens, para o texto não sair quebrado.
        """
        if self._orcamento is None or self._forcados or self._gasto_raciocinio < self._orcamento:
            return
        if self._utf8.getstate()[0] and self._gasto_raciocinio < self._orcamento + 3:
            return
        self._forcados.extend(self._vocab.encerramento_raciocinio)

    def _avancar(self, token: int) -> None:
        """Registra o token escolhido e muda de fase quando é o caso.

        @param token Id escolhido.
        @return None
        @throws RuntimeError Se a gramática recusar um token que ela mesma permitiu.
        """
        v = self._vocab
        self._gerados[token] += 1
        if self._t_contagem is not None:
            self._t_contagem[token] += 1
        if self._forcados:
            if token == self._forcados[0]:
                self._forcados.popleft()
            else:  # só acontece em `observar`: o motor aceitou outro token depois do limite
                self._forcados.clear()

        if self._em_raciocinio:
            if token == v.id_fecha_raciocinio:
                self._em_raciocinio = False
                self._pos_separador = 0
            else:
                self._gasto_raciocinio += 1
                self._utf8.decode(v.tokens[token])
                self._conferir_orcamento()
            return
        if token == v.id_abre_raciocinio and self._pode_abrir and self._fase in (_FASE_LIVRE, _FASE_INICIO):
            self._em_raciocinio = True
            self._utf8.reset()
            self._conferir_orcamento()
            return
        if self._fase == _FASE_INICIO:
            if self._matcher_chamada is not None and token == v.id_abre_ferramenta:
                # A gramática da chamada toma o lugar da do JSON até o fim da resposta.
                self._matcher, self._em_chamada, self._fase = self._matcher_chamada, True, _FASE_JSON
                return
            separador = v.separador_pos_raciocinio
            if self._pos_separador is not None and self._pos_separador < len(separador):
                if token == separador[self._pos_separador]:
                    self._pos_separador += 1
                    return
            self._fase = _FASE_JSON
        if self._fase == _FASE_JSON:
            if token in v.ids_fim:
                self._fase = _FASE_FIM
                return
            if not self._matcher.consume_token(token):
                raise RuntimeError(f"structured output failed: {self._matcher.get_error()}")
            if self._matcher.is_stopped():
                self._fase = _FASE_FIM
