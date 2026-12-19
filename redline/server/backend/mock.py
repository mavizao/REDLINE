"""Motor simulado do servidor HTTP do redline, para desenvolver e testar sem GPU.

Responsabilidades:
- Implementar a interface `Motor` com tempos realistas: prefill a `taxa_prefill` tok/s (padrão 1.500) com
  eventos `fase lendo` e progresso, e decode a `taxa_decode` tok/s (padrão 45) com variação por token.
- Gerar texto determinístico a partir da semente e do prompt, com frases genéricas em inglês (a superfície pública
  do REDLINE é em inglês, e o texto simulado aparece no chat).
- Respeitar `max_tokens` e `parar`, e encerrar com `fim_turno` quando a resposta sorteada termina.
- Simular um cache de prefixo entre requisições: o início comum com o último contexto (prompt mais resposta)
  vira `tokens_reaproveitados` e não paga prefill.
- Emitir métricas do `fim` coerentes com o que foi emitido (tempos simulados, não medidos).
- Permitir injetar erro em uma fase para testar o caminho de falha do núcleo e dos tradutores.
- Conferir o pedido sem ocupar o motor (`conferir_pedido`), pela mesma conta de contexto da geração.
- Aceitar `ferramentas`, `escolha_ferramenta`, `chamada_unica` e o histórico com chamadas do contrato, e interpretar
  chamadas no texto gerado pelo mesmo envoltório do motor real (`ferramentas.interpretar_eventos`). Com
  `resposta_fixa`, a resposta é esse texto exato (em pedaços de 3 caracteres, um por token), o que permite emitir
  `<tool_call>` de forma determinística nos testes; a chamada forçada continua essa resposta depois do prefixo.
- Com `raciocinio_padrao`, imitar o template real que termina o prompt com `<think>` aberto: a resposta (fixa ou
  sorteada) é tratada como começando dentro do raciocínio e separada por `raciocinio.separar_raciocinio` (dentro de
  `ferramentas.interpretar_eventos`), pela mesma regra do motor real (`enable_thinking` falso ou chamada forçada
  fecham o bloco; `enable_thinking` verdadeiro ou `reasoning_effort` o abrem).

Tempo: toda duração é calculada no relógio simulado e o motor dorme `duração × escala_tempo` de verdade.
Com `escala_tempo=1.0` (padrão) o tempo de parede acompanha as métricas; com `escala_tempo=0.0` os testes
rodam instantâneos e as métricas continuam as mesmas.

Tokens: `contar_tokens` é uma APROXIMAÇÃO do simulado, cerca de 4 caracteres por token sobre o prompt
serializado (marcadores de papel incluídos). Não reflete o tokenizador do modelo real.

@package redline.server.backend
@llmdoc Motor simulado determinístico (MotorSimulado) com prefill, decode, cache de prefixo, paradas,
        métricas coerentes e erro injetável; usado com `--motor simulado` e nos testes do servidor.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from typing import Iterator

from .base import CONTEXTO_MAX_PADRAO, FASES, MODELO_PADRAO, PAPEIS, Motor, PedidoInvalido, orcamento_saida
from .tools import PreparoFerramentas, interpretar_eventos, preparar_ferramentas, validar_historico

CARACTERES_POR_TOKEN = 4
CARACTERES_POR_PEDACO_FIXO = 3
FASES_ERRO = ("inicio",) + FASES

FRASES_EXEMPLO = (
    "Sure, I can help with that.",
    "Let's take it step by step to make the explanation clearer.",
    "The first step is to understand what the result should look like.",
    "Next, it is worth checking that the input data is complete.",
    "A good practice is to test with a small example before scaling up.",
    "If something does not work as expected, calmly review the previous step.",
    "The official documentation usually has useful examples.",
    "It also helps to write down each decision made along the way.",
    "That makes the process easier to repeat later.",
    "In short, organize, test, and only then move on.",
    "A small table can summarize the options side by side.",
    "What matters is keeping the main goal in sight.",
    "Remember that each case may need a different adjustment.",
    "When in doubt, start with the simplest option.",
    "After that, just follow the results for a few days.",
    "I hope these ideas are a useful starting point.",
)


def serializar_prompt(mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      prefixo: str = "") -> str:
    """Converte ferramentas, sistema e mensagens no texto contínuo que o simulado "tokeniza".

    @param mensagens lista de mensagens do contrato (`papel`, `conteudo` e, no assistente, `chamadas` opcionais).
    @param sistema texto de sistema, vazio quando não há.
    @param ferramentas lista `ferramentas` do contrato, ou None.
    @param prefixo prefixo forçado da resposta (`PreparoFerramentas.prefixo`), vazio na escolha automática.
    @return str prompt serializado com marcadores de papel e o prefixo forçado no fim, base da contagem e do cache
            de prefixo.
    @llmdoc A resposta do assistente é anexada no mesmo formato (`<assistant>texto\\n`), por isso a
            próxima requisição da mesma conversa casa o prefixo até a primeira chamada. Ferramentas e chamadas
            entram como JSON (`<tools>` e `<tool_call>`), só para pesarem na contagem aproximada. Geração e contagem
            passam o mesmo prefixo.
    """
    partes = []
    if ferramentas:
        partes.append("<tools>" + "\n".join(json.dumps(f, ensure_ascii=False) for f in ferramentas) + "</tools>\n")
    if sistema:
        partes.append(f"<system>{sistema}\n")
    for mensagem in mensagens:
        chamadas = "".join(
            "<tool_call>" + json.dumps({"nome": c["nome"], "argumentos": c["argumentos"]}, ensure_ascii=False)
            + "</tool_call>" for c in mensagem.get("chamadas") or [])
        partes.append(f"<{mensagem['papel']}>{mensagem['conteudo']}{chamadas}\n")
    return "".join(partes) + prefixo


def tokens_de_texto(texto: str) -> int:
    """Aproxima o número de tokens de um texto pelo simulado (cerca de 4 caracteres por token).

    @param texto texto qualquer.
    @return int teto de len(texto)/4, nunca menor que 1 para texto não vazio, 0 para texto vazio.
    @llmdoc Aproximação exclusiva do simulado; o motor real usa o tokenizador do modelo.
    """
    return math.ceil(len(texto) / CARACTERES_POR_TOKEN)


def _prefixo_comum(a: str, b: str) -> int:
    """Mede o tamanho, em caracteres, do início comum de dois textos.

    @param a primeiro texto.
    @param b segundo texto.
    @return int número de caracteres iguais desde o começo.
    @llmdoc Base do cache de prefixo simulado.
    """
    limite = min(len(a), len(b))
    i = 0
    while i < limite and a[i] == b[i]:
        i += 1
    return i


class MotorSimulado(Motor):
    """Motor sem GPU, determinístico e com tempos realistas.

    @llmdoc Implementação de referência da interface `Motor`; o núcleo e os tradutores são testados contra ela.
    """

    def __init__(
        self,
        taxa_prefill: float = 1500.0,
        taxa_decode: float = 45.0,
        variacao_decode: float = 0.15,
        semente: int = 0,
        escala_tempo: float = 1.0,
        contexto_max: int = CONTEXTO_MAX_PADRAO,
        modelo: str = MODELO_PADRAO,
        mtp_aceitacao: float = 0.69,
        tokens_resposta: tuple[int, int] = (40, 220),
        erro_fase: str | None = None,
        erro_mensagem: str = "erro injetado no motor simulado",
        resposta_fixa: str | None = None,
        raciocinio_padrao: bool = False,
    ) -> None:
        """Configura o motor simulado.

        @param taxa_prefill tok/s do prefill (padrão 1.500).
        @param taxa_decode tok/s médio do decode (padrão 45).
        @param variacao_decode fração de variação aleatória do intervalo entre tokens (0.15 = ±15%).
        @param semente semente do texto e das variações; mesma semente e mesmo prompt dão a mesma saída.
        @param escala_tempo multiplicador do sono real (1.0 = tempo de parede; 0.0 = instantâneo).
        @param contexto_max tamanho máximo de contexto informado em `estado()` e conferido no pedido (prompt mais
               `max_tokens`).
        @param modelo nome do modelo informado em `estado()`.
        @param mtp_aceitacao taxa média de aceitação do MTP informada nas métricas.
        @param tokens_resposta faixa (mínimo, máximo) do tamanho natural da resposta, que define o `fim_turno`.
        @param erro_fase quando definido ("inicio", "lendo" ou "gerando"), toda requisição falha nessa fase.
        @param erro_mensagem mensagem do evento `erro` injetado.
        @param resposta_fixa quando definido, toda resposta é exatamente esse texto (um token a cada 3 caracteres),
               terminando com `fim_turno`; None mantém as frases sorteadas.
        @param raciocinio_padrao verdadeiro para o prompt simulado terminar com `<think>` aberto quando o pedido não
               decide (como o template real com `enable_thinking` indefinido); falso (padrão) para nunca abrir.
        @throws ValueError para taxa não positiva, escala negativa, fase de erro desconhecida ou resposta fixa vazia.
        @llmdoc Os parâmetros viram opções de `criar_motor("simulado", ...)`.
        """
        if resposta_fixa is not None and (not isinstance(resposta_fixa, str) or not resposta_fixa):
            raise ValueError("resposta_fixa precisa ser texto não vazio")
        if taxa_prefill <= 0 or taxa_decode <= 0:
            raise ValueError("taxa_prefill e taxa_decode precisam ser positivas")
        if escala_tempo < 0:
            raise ValueError("escala_tempo não pode ser negativa")
        if not 0 <= variacao_decode < 1:
            raise ValueError("variacao_decode precisa estar em [0, 1)")
        if tokens_resposta[0] < 1 or tokens_resposta[1] < tokens_resposta[0]:
            raise ValueError("tokens_resposta precisa ser (mínimo >= 1, máximo >= mínimo)")
        self._validar_fase_erro(erro_fase)
        self.taxa_prefill = float(taxa_prefill)
        self.taxa_decode = float(taxa_decode)
        self.variacao_decode = float(variacao_decode)
        self.semente = semente
        self.escala_tempo = float(escala_tempo)
        self.contexto_max = int(contexto_max)
        self.modelo = modelo
        self.mtp_aceitacao = float(mtp_aceitacao)
        self.tokens_resposta = tokens_resposta
        self.erro_fase = erro_fase
        self.erro_mensagem = erro_mensagem
        self.resposta_fixa = resposta_fixa
        self.raciocinio_padrao = bool(raciocinio_padrao)
        self._erro_unico: tuple[str, str] | None = None
        self._ocupado = threading.Lock()
        self._trava_estado = threading.Lock()
        self._cache_texto = ""
        self._estado = self._estado_ocioso(0)

    @staticmethod
    def _validar_fase_erro(fase: str | None) -> None:
        """Confere se a fase de erro injetado é conhecida.

        @param fase None ou uma de `FASES_ERRO`.
        @return None
        @throws ValueError quando a fase não é conhecida.
        @llmdoc Usado pelo construtor e por `falhar_proxima`.
        """
        if fase is not None and fase not in FASES_ERRO:
            raise ValueError(f"fase de erro desconhecida: {fase!r} (use {FASES_ERRO})")

    def falhar_proxima(self, fase: str = "inicio", mensagem: str = "erro injetado no motor simulado") -> None:
        """Injeta um erro só na próxima requisição.

        @param fase "inicio" (antes do evento inicio), "lendo" (no meio do prefill) ou "gerando" (no meio do decode).
        @param mensagem texto do evento `erro`.
        @return None
        @throws ValueError quando a fase não é conhecida.
        @llmdoc Para testes do núcleo e dos tradutores; o erro permanente fica em `erro_fase`.
        """
        self._validar_fase_erro(fase)
        self._erro_unico = (fase, mensagem)

    def limpar_cache(self) -> None:
        """Esvazia o cache de prefixo simulado.

        @return None
        @llmdoc A próxima requisição paga o prefill inteiro (`tokens_reaproveitados` = 0).
        """
        with self._trava_estado:
            self._cache_texto = ""
            self._estado["contexto_usado"] = 0

    def contar_tokens(self, mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      escolha_ferramenta: dict | None = None, variaveis_template: dict | None = None) -> int:
        """Conta tokens por aproximação do simulado (cerca de 4 caracteres por token).

        @param mensagens lista de mensagens do contrato.
        @param sistema texto de sistema, vazio quando não há.
        @param ferramentas lista `ferramentas` do contrato, ou None.
        @param escolha_ferramenta `escolha_ferramenta` do contrato, ou None (automática).
        @param variaveis_template `variaveis_template` do pedido, ou None; aceito pelo contrato e sem efeito aqui.
        @return int tokens aproximados do prompt serializado com marcadores de papel e o prefixo forçado.
        @throws ValueError ferramentas, escolha ou histórico inválidos.
        @llmdoc Aproximação: não usa o tokenizador do modelo real. Valida e monta o prompt como `gerar` (mesmo
                `preparar_ferramentas` e mesmo `serializar_prompt`), para a contagem não aceitar o que a geração
                recusaria nem divergir do `tokens_prompt` dela. O prompt simulado não tem template, então as
                variáveis dele não mudam a contagem, como também não mudam o `tokens_prompt` da geração.
        """
        validar_historico(mensagens)
        preparo = preparar_ferramentas({"ferramentas": ferramentas, "escolha_ferramenta": escolha_ferramenta})
        return tokens_de_texto(serializar_prompt(mensagens, sistema, preparo.ferramentas, preparo.prefixo))

    def conferir_pedido(self, pedido: dict) -> None:
        """Confere o pedido sem ocupar o motor: formato e contexto, como a geração faria antes do `inicio`.

        @param pedido dict do contrato.
        @return None quando o pedido cabe no contexto.
        @throws ValueError pedido malformado (mensagem de `_validar_pedido`); PedidoInvalido prompt mais `max_tokens`
                acima do contexto.
        @llmdoc Usa `_validar_pedido` e `_orcamento`, a mesma validação e a mesma conta de `_gerar_ocupado`.
        """
        self._orcamento(pedido, self._validar_pedido(pedido))

    def _orcamento(self, pedido: dict, preparo: PreparoFerramentas) -> tuple[str, int, int]:
        """Prompt serializado, tamanho e limite de saída de um pedido já validado.

        @param pedido dict do contrato.
        @param preparo ferramentas validadas (o prefixo forçado entra no fim do prompt).
        @return tuple (texto do prompt, tokens do prompt, limite de saída de `orcamento_saida`).
        @throws PedidoInvalido prompt mais `max_tokens` acima do contexto.
        @llmdoc Ponto único da conta de contexto do simulado, usado por `conferir_pedido` e pela geração.
        """
        texto_prompt = serializar_prompt(pedido["mensagens"], pedido.get("sistema") or "", preparo.ferramentas,
                                         preparo.prefixo)
        tokens_prompt = tokens_de_texto(texto_prompt)
        return texto_prompt, tokens_prompt, orcamento_saida(tokens_prompt, pedido.get("max_tokens"), self.contexto_max)

    def estado(self) -> dict:
        """Devolve uma cópia do estado atual do motor.

        @return dict no formato do contrato (`estado`, `fila`, `contexto_usado`, `contexto_max`, `modelo`,
                `requisicao_atual`).
        @llmdoc Seguro entre threads; `requisicao_atual` traz `consumidos` e `base` (como o motor real, para a vazão
                ao vivo do painel) e, durante o decode, também `tokens_saida`.
        """
        with self._trava_estado:
            copia = dict(self._estado)
            if copia["requisicao_atual"] is not None:
                copia["requisicao_atual"] = dict(copia["requisicao_atual"])
            return copia

    def _estado_ocioso(self, contexto_usado: int) -> dict:
        """Monta o dicionário de estado ocioso.

        @param contexto_usado tokens que ficaram no contexto (cache de prefixo).
        @return dict estado ocioso no formato do contrato.
        @llmdoc Estado inicial e estado após cada requisição bem-sucedida ou cancelada.
        """
        return {
            "estado": "ocioso",
            "fila": 0,
            "contexto_usado": contexto_usado,
            "contexto_max": self.contexto_max,
            "modelo": self.modelo,
            "requisicao_atual": None,
        }

    def _atualizar(self, **campos) -> None:
        """Atualiza campos do estado sob a trava.

        @param campos pares chave e valor; `requisicao` atualiza o dicionário de `requisicao_atual`.
        @return None
        @llmdoc Único ponto de escrita do estado durante a geração.
        """
        with self._trava_estado:
            requisicao = campos.pop("requisicao", None)
            self._estado.update(campos)
            if requisicao is not None:
                if self._estado["requisicao_atual"] is None:
                    self._estado["requisicao_atual"] = {}
                self._estado["requisicao_atual"].update(requisicao)

    def _dormir(self, segundos_simulados: float) -> None:
        """Dorme o tempo simulado multiplicado por `escala_tempo`.

        @param segundos_simulados duração no relógio simulado.
        @return None
        @llmdoc Com escala 0 não dorme; as métricas usam sempre o tempo simulado.
        """
        if self.escala_tempo > 0 and segundos_simulados > 0:
            time.sleep(segundos_simulados * self.escala_tempo)

    def _validar_pedido(self, pedido: dict) -> PreparoFerramentas:
        """Confere o pedido contra o contrato.

        @param pedido dict do contrato.
        @return PreparoFerramentas ferramentas do pedido já validadas.
        @throws ValueError com a mensagem do problema, quando o pedido é inválido.
        @llmdoc `_gerar_ocupado` converte a exceção em evento `erro`; o motor nunca deixa a exceção escapar.
        """
        if not isinstance(pedido, dict):
            raise ValueError("pedido precisa ser um objeto")
        mensagens = pedido.get("mensagens")
        if not isinstance(mensagens, list) or not mensagens:
            raise ValueError("pedido sem mensagens")
        for mensagem in mensagens:
            if not isinstance(mensagem, dict) or mensagem.get("papel") not in PAPEIS:
                raise ValueError(f"mensagem com papel inválido (use {PAPEIS})")
            if not isinstance(mensagem.get("conteudo"), str):
                raise ValueError("mensagem sem conteudo de texto")
        validar_historico(mensagens)
        max_tokens = pedido.get("max_tokens")
        if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
                                       or max_tokens < 1):
            raise ValueError("max_tokens precisa ser inteiro positivo")
        parar = pedido.get("parar") or []
        if not isinstance(parar, list) or not all(isinstance(p, str) and p for p in parar):
            raise ValueError("parar precisa ser lista de textos não vazios")
        sistema = pedido.get("sistema") or ""
        if not isinstance(sistema, str):
            raise ValueError("sistema precisa ser texto")
        return preparar_ferramentas(pedido)

    def _erro(self, mensagem: str) -> dict:
        """Marca o estado como erro e monta o evento de erro.

        @param mensagem texto do erro.
        @return dict evento {"tipo": "erro", "mensagem"}.
        @llmdoc O estado fica em "erro" até a próxima requisição começar.
        """
        self._atualizar(estado="erro", requisicao_atual=None)
        return {"tipo": "erro", "mensagem": mensagem}

    def gerar(self, pedido: dict) -> Iterator[dict]:
        """Simula a geração completa de uma requisição.

        @param pedido dict do contrato (`id`, `sistema`, `mensagens`, `max_tokens`, `temperatura`, `parar`, `modelo`,
               `ferramentas`, `escolha_ferramenta` e `chamada_unica`).
        @return Iterator[dict] eventos inicio, fase lendo (com progresso), fase gerando, raciocinio, texto, chamada e
                fim; ou erro.
        @throws Nenhuma: pedido inválido, motor ocupado e erro injetado viram evento `erro`.
        @llmdoc Uma requisição por vez (trava não bloqueante); fechar o gerador cancela e volta a ocioso.
        """
        if not self._ocupado.acquire(blocking=False):
            yield {"tipo": "erro", "mensagem": "engine busy: the server core must queue requests"}
            return
        try:
            yield from self._gerar_ocupado(pedido)
        finally:
            with self._trava_estado:
                if self._estado["estado"] != "erro":
                    self._estado = self._estado_ocioso(tokens_de_texto(self._cache_texto))
            self._ocupado.release()

    def _gerar_ocupado(self, pedido: dict) -> Iterator[dict]:
        """Corpo de `gerar`, executado com a trava de ocupado tomada.

        @param pedido dict do contrato.
        @return Iterator[dict] eventos da geração.
        @llmdoc Separa a simulação da gestão da trava para que o `finally` de `gerar` sempre libere o motor. O
                contexto é conferido por `_orcamento` (`orcamento_saida`), como no motor real: a recusa sai como
                evento de `PedidoInvalido` e o motor volta a `ocioso`, sem passar por `erro`. O raciocínio é separado
                (dentro de `interpretar_eventos`) quando `_raciocinio_aberto` diz que o prompt abre `<think>`.
        """
        erro_injetado = self._erro_unico or ((self.erro_fase, self.erro_mensagem) if self.erro_fase else None)
        self._erro_unico = None
        self._atualizar(estado="lendo", requisicao_atual=None)

        try:
            preparo = self._validar_pedido(pedido)
        except ValueError as problema:
            yield self._erro(str(problema))
            return
        if erro_injetado and erro_injetado[0] == "inicio":
            yield self._erro(erro_injetado[1])
            return
        try:
            orcamento = self._orcamento(pedido, preparo)
        except PedidoInvalido as recusa:
            yield recusa.evento()
            return
        yield from interpretar_eventos(self._simular(pedido, *orcamento, erro_injetado), preparo,
                                       self._raciocinio_aberto(pedido, preparo))

    def _raciocinio_aberto(self, pedido: dict, preparo: PreparoFerramentas) -> bool:
        """Diz se o prompt simulado deste pedido termina com `<think>` aberto.

        @param pedido dict do contrato (lê `variaveis_template`).
        @param preparo ferramentas validadas (o prefixo forçado fecha o raciocínio).
        @return bool falso com chamada forçada ou `enable_thinking` falso; verdadeiro com `enable_thinking`
                verdadeiro ou `reasoning_effort`; senão `raciocinio_padrao`.
        @llmdoc Mesma regra de `real.variaveis_da_geracao` com `TokenizadorCheckpoint.raciocinio_ligado`, tendo
                `raciocinio_padrao` no lugar do `enable_thinking` da configuração do servidor.
        """
        if preparo.prefixo:
            return False
        variaveis = pedido.get("variaveis_template") or {}
        if variaveis.get("enable_thinking") is False:
            return False
        if variaveis.get("enable_thinking") is True or "reasoning_effort" in variaveis:
            return True
        return self.raciocinio_padrao

    def _simular(self, pedido: dict, texto_prompt: str, tokens_prompt: int, max_tokens: int,
                 erro_injetado: tuple[str, str] | None) -> Iterator[dict]:
        """Simula prefill e decode de um pedido já validado e conferido.

        @param pedido dict do contrato.
        @param texto_prompt prompt serializado (`_orcamento`), com o prefixo forçado no fim.
        @param tokens_prompt tokens do prompt (`_orcamento`).
        @param max_tokens limite de saída já conferido (`_orcamento`).
        @param erro_injetado (fase, mensagem) do erro a injetar em `lendo` ou `gerando`, ou None.
        @return Iterator[dict] eventos inicio, fase, texto cru e fim (sem `raciocinio` nem `chamada`: a separação e a
                interpretação são do envoltório).
        @llmdoc O texto emitido é a continuação depois do prefixo forçado, como no motor real. Com `resposta_fixa`, o
                texto emitido é ela, em pedaços de `CARACTERES_POR_PEDACO_FIXO`.
        """
        id_requisicao = str(pedido.get("id") or "req_simulado")
        parar = pedido.get("parar") or []
        comum = _prefixo_comum(texto_prompt, self._cache_texto)
        reaproveitados = min(comum // CARACTERES_POR_TOKEN, tokens_prompt - 1)
        novos = tokens_prompt - reaproveitados

        self._atualizar(
            contexto_usado=reaproveitados,
            requisicao={"id": id_requisicao, "tokens": tokens_prompt, "progresso": 0.0,
                        "consumidos": reaproveitados, "base": reaproveitados},
        )
        yield {
            "tipo": "inicio",
            "id": id_requisicao,
            "tokens_prompt": tokens_prompt,
            "tokens_reaproveitados": reaproveitados,
        }

        # Prefill: passos de até 512 tokens, no máximo 20 eventos de progresso além do 0.0 inicial.
        duracao_prefill = novos / self.taxa_prefill
        passos = max(1, min(20, math.ceil(novos / 512)))
        yield {"tipo": "fase", "fase": "lendo", "progresso": 0.0}
        for passo in range(1, passos + 1):
            self._dormir(duracao_prefill / passos)
            progresso = passo / passos
            if erro_injetado and erro_injetado[0] == "lendo" and progresso >= 0.5:
                yield self._erro(erro_injetado[1])
                return
            processados = reaproveitados + round(novos * progresso)
            self._atualizar(contexto_usado=processados, requisicao={"progresso": progresso, "consumidos": processados})
            yield {"tipo": "fase", "fase": "lendo", "progresso": progresso}

        semente_texto = hashlib.sha256(f"{self.semente}\0{texto_prompt}".encode("utf-8")).hexdigest()
        sorteio = random.Random(semente_texto)
        if self.resposta_fixa is not None:
            fixos = [self.resposta_fixa[i:i + CARACTERES_POR_PEDACO_FIXO]
                     for i in range(0, len(self.resposta_fixa), CARACTERES_POR_PEDACO_FIXO)]
            tamanho_natural, pedacos = len(fixos), iter(fixos)
        else:
            tamanho_natural, pedacos = sorteio.randint(*self.tokens_resposta), self._pedacos(sorteio)
        self._atualizar(estado="gerando", requisicao={"progresso": 0.0, "tokens_saida": 0})
        yield {"tipo": "fase", "fase": "gerando"}

        acumulado = ""
        emitido = 0
        tokens_saida = 0
        tempo_decode = 0.0
        primeiro_token = 0.0
        motivo = "fim_turno"
        maior_parada = max((len(p) for p in parar), default=0)
        while True:
            intervalo = (1.0 / self.taxa_decode) * (1.0 + sorteio.uniform(-self.variacao_decode, self.variacao_decode))
            self._dormir(intervalo)
            tempo_decode += intervalo
            if tokens_saida == 0:
                primeiro_token = intervalo
            acumulado += next(pedacos)
            tokens_saida += 1
            if erro_injetado and erro_injetado[0] == "gerando" and tokens_saida * 2 >= min(tamanho_natural, max_tokens):
                yield self._erro(erro_injetado[1])
                return
            self._atualizar(
                contexto_usado=reaproveitados + novos + tokens_saida,
                requisicao={"progresso": min(1.0, tokens_saida / max_tokens), "tokens_saida": tokens_saida},
            )

            posicao_parada = self._achar_parada(acumulado, parar, max(0, emitido - maior_parada))
            if posicao_parada is not None:
                if posicao_parada > emitido:
                    yield {"tipo": "texto", "delta": acumulado[emitido:posicao_parada]}
                acumulado = acumulado[:posicao_parada]
                emitido = posicao_parada
                motivo = "parada"
                break
            seguro = len(acumulado) - max(0, maior_parada - 1)
            if seguro > emitido:
                yield {"tipo": "texto", "delta": acumulado[emitido:seguro]}
                emitido = seguro
            if tokens_saida >= max_tokens:
                motivo = "max_tokens"
                break
            if tokens_saida >= tamanho_natural:
                motivo = "fim_turno"
                break
        if emitido < len(acumulado):
            yield {"tipo": "texto", "delta": acumulado[emitido:]}

        with self._trava_estado:
            self._cache_texto = texto_prompt + f"<assistant>{acumulado}\n"
        duracao_total = duracao_prefill + tempo_decode
        metricas = {
            "prefill_tok_s": round(novos / duracao_prefill, 3),
            "decode_tok_s": round(tokens_saida / tempo_decode, 3),
            "ttft_ms": round((duracao_prefill + primeiro_token) * 1000.0, 3),
            "tempo_por_token_ms": round(tempo_decode * 1000.0 / tokens_saida, 3),
            "mtp_aceitacao": round(min(1.0, max(0.0, self.mtp_aceitacao + sorteio.uniform(-0.05, 0.05))), 4),
            "engram_faltas": sorteio.randint(0, 40) * tokens_saida,
            "engram_espera_ms": 0.0,
            "duracao_ms": round(duracao_total * 1000.0, 3),
        }
        yield {"tipo": "fim", "motivo": motivo, "tokens_saida": tokens_saida, "metricas": metricas}

    @staticmethod
    def _pedacos(sorteio: random.Random) -> Iterator[str]:
        """Gera, sem fim, os pedaços de texto que o simulado emite como tokens.

        @param sorteio gerador aleatório semeado pelo prompt.
        @return Iterator[str] palavras com o espaço à frente (a primeira sem espaço), frase após frase.
        @llmdoc Um token simulado é uma palavra; as frases vêm de `FRASES_EXEMPLO`.
        """
        primeiro = True
        while True:
            for palavra in sorteio.choice(FRASES_EXEMPLO).split(" "):
                yield palavra if primeiro else " " + palavra
                primeiro = False

    @staticmethod
    def _achar_parada(texto: str, parar: list[str], inicio: int) -> int | None:
        """Procura a primeira sequência de parada no texto acumulado.

        @param texto texto gerado até agora.
        @param parar sequências de parada do pedido.
        @param inicio posição a partir da qual buscar (o que veio antes já foi conferido).
        @return int | None posição da parada mais à esquerda, ou None.
        @llmdoc O texto a partir dessa posição não é emitido.
        """
        posicoes = [p for p in (texto.find(seq, inicio) for seq in parar) if p >= 0]
        return min(posicoes) if posicoes else None
