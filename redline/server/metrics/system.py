"""Coletor de métricas de sistema do servidor HTTP do redline (APU AI Max 395, apu-target, NPU XDNA, Windows 11).

Responsabilidades:
- No Windows, manter UM processo persistente de `typeperf` (contadores PDH, sem processo novo por amostra) e ler a
  saída CSV linha a linha: uso da GPU (maior motor, regra do Gerenciador de Tarefas, porque o redline_host roda nos
  motores Compute e não no 3D), memória dedicada e compartilhada do adaptador da GPU, CPU, memória disponível,
  leitura e escrita de disco e uso do motor de computação da NPU, quando existir. Os nomes dos contadores são
  traduzidos para o idioma do Windows na subida (o typeperf ignora em silêncio `\\Processor` no Windows em pt-BR);
- ler temperatura e potência da GPU pelo mesmo caminho do portão térmico de 65 °C do projeto (`termica_prefill.py`
  do T762): a `FonteADL` do registrador instalado em `C:\\redline\\build\\REGISTRADOR-RELOGIO-r1\\registrador_relogio.py`
  (ADL legado `atiadlxx.dll`, `ADL2_New_QueryPMLogData_Get`), sensor PMLog 28 (temperatura GFX, a mesma do portão)
  e sensor 23 (potência do ASIC em W, a mesma do recibo do portão);
- fora do Windows, publicar só o que o Linux dá (CPU por `/proc/stat`, RAM por `/proc/meminfo`) e marcar o resto
  como ausente, sem valor inventado;
- publicar no `Registro` do contrato, uma vez por intervalo, só os valores medidos naquela amostra, e expor
  `fontes()` com a origem e a disponibilidade de cada métrica.

Os adaptadores aparecem no PDH só por LUID (que muda a cada boot). A classificação vem da topologia de motores
vista no cabeçalho do `typeperf`: a GPU AMD é o adaptador com motores `3D`, `Copy` e `Compute N` (no 395, 12 tipos);
a NPU XDNA é o adaptador cujo único tipo de motor é `Compute` (MCDM sem 3D); o adaptador que só tem motores `3D`
(sem `Copy`) é o adaptador virtual de exibição e fica de fora. Ambos os LUIDs podem ser forçados por parâmetro.

O `typeperf` expande o curinga `GPU Engine(*)` uma vez, na subida: processo que começa a usar a GPU depois disso não
entra nas colunas. Por isso o processo é renovado a cada `reexpandir_s` segundos (padrão 60), com uma lacuna curta
de amostras na troca.

Unidades: memória em GiB (2^30 bytes), disco em MB/s decimais (10^6 bytes), uso em % (soma dos motores, limitada a
100), temperatura em °C e potência em W inteiros como o ADL entrega.

@package redline.server.metrics
@llmdoc Coletor de sistema do contrato (`ColetorSistema(registro, intervalo_s)`, `iniciar()`, `parar()`,
        `fontes()`). Só leitura: typeperf (PDH) e ADL PMLog; não altera relógio, perfil nem driver. Parser de
        typeperf separado em funções puras (`interpretar_cabecalho`, `classificar_adaptadores`, `interpretar_linha`)
        testadas sobre uma amostra real gravada em `testes/dados/`.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .registry import nome_metrica_en

NO_WINDOWS = sys.platform == "win32"

CAMINHO_TYPEPERF = r"C:\Windows\System32\typeperf.exe"
REGISTRADOR_ADL = Path(r"C:\redline\build\REGISTRADOR-RELOGIO-r1\registrador_relogio.py")
SENSOR_TEMPERATURA_ADL = 28
SENSOR_POTENCIA_ADL = 23

CONTADORES_TYPEPERF = [
    r"\GPU Engine(*)\Utilization Percentage",
    r"\GPU Adapter Memory(*)\Dedicated Usage",
    r"\GPU Adapter Memory(*)\Shared Usage",
    r"\Processor(_Total)\% Processor Time",
    r"\Memory\Available MBytes",
    r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
    r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
]

GIB = float(1 << 30)
MB = 1e6

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
CREATE_NO_WINDOW = 0x08000000

METRICAS_SISTEMA = [
    "gpu_uso_pct", "gpu_mem_dedicada_gb", "gpu_mem_compartilhada_gb", "gpu_temp_c", "potencia_w",
    "cpu_pct", "ram_usada_gb", "ram_total_gb", "disco_leitura_mb_s", "disco_escrita_mb_s", "npu_uso_pct",
]

_RE_COLUNA = re.compile(r"^\\\\[^\\]+\\([^\\(]+)(?:\((.*)\))?\\([^\\]+)$")
_RE_MOTOR = re.compile(r"^pid_(\d+)_luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_\d+_eng_(\d+)_engtype_(.+)$")
_RE_MEMORIA = re.compile(r"^luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_\d+$")


def traduzir_contadores(caminhos: list[str]) -> tuple[list[str], dict]:
    """Converte caminhos de contador em inglês para os nomes do idioma do Windows.

    @param caminhos caminhos em inglês (ex.: `\\Processor(_Total)\\% Processor Time`).
    @return (caminhos localizados na mesma ordem, mapa (objeto local, contador local) → (objeto, contador) em inglês).
    @throws OSError fora do Windows ou PDH sem sucesso numa chamada.
    @llmdoc O typeperf só aceita nomes no idioma do sistema (no 395 em pt-BR, `\\Processor` some em silêncio; os
            contadores da GPU não são traduzidos e passam iguais). Usa PdhAddEnglishCounterW + PdhGetCounterInfoW,
            que devolve os elementos do caminho já localizados.
    """
    import ctypes

    class Informacao(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwType", ctypes.c_uint32), ("CVersion", ctypes.c_uint32),
                    ("CStatus", ctypes.c_uint32), ("lScale", ctypes.c_int32), ("lDefaultScale", ctypes.c_int32),
                    ("dwUserData", ctypes.c_size_t), ("dwQueryUserData", ctypes.c_size_t),
                    ("szFullPath", ctypes.c_wchar_p), ("szMachineName", ctypes.c_wchar_p),
                    ("szObjectName", ctypes.c_wchar_p), ("szInstanceName", ctypes.c_wchar_p),
                    ("szParentInstance", ctypes.c_wchar_p), ("dwInstanceIndex", ctypes.c_uint32),
                    ("szCounterName", ctypes.c_wchar_p), ("szExplainText", ctypes.c_wchar_p)]

    pdh = ctypes.WinDLL("pdh.dll")
    consulta = ctypes.c_void_p()
    rc = pdh.PdhOpenQueryW(None, None, ctypes.byref(consulta))
    if rc != 0:
        raise OSError(f"PdhOpenQueryW 0x{rc & 0xffffffff:08x}")
    localizados, mapa = [], {}
    try:
        for caminho in caminhos:
            achado = re.match(r"^\\([^\\(]+)(?:\((.*)\))?\\([^\\]+)$", caminho)
            if not achado:
                raise OSError(f"invalid counter path: {caminho}")
            contador = ctypes.c_void_p()
            rc = pdh.PdhAddEnglishCounterW(consulta, caminho, None, ctypes.byref(contador))
            if rc != 0:
                raise OSError(f"PdhAddEnglishCounterW({caminho}) 0x{rc & 0xffffffff:08x}")
            tamanho = ctypes.c_uint32(0)
            pdh.PdhGetCounterInfoW(contador, False, ctypes.byref(tamanho), None)
            area = ctypes.create_string_buffer(max(tamanho.value, ctypes.sizeof(Informacao)))
            tamanho.value = len(area)
            rc = pdh.PdhGetCounterInfoW(contador, False, ctypes.byref(tamanho), area)
            if rc != 0:
                raise OSError(f"PdhGetCounterInfoW({caminho}) 0x{rc & 0xffffffff:08x}")
            info = ctypes.cast(area, ctypes.POINTER(Informacao)).contents
            objeto, contador_local = info.szObjectName, info.szCounterName
            instancia = f"({achado.group(2)})" if achado.group(2) is not None else ""
            localizados.append(f"\\{objeto}{instancia}\\{contador_local}")
            mapa[(objeto, contador_local)] = (achado.group(1), achado.group(3))
    finally:
        pdh.PdhCloseQuery(consulta)
    return localizados, mapa


def interpretar_cabecalho(campos: list[str], traducao: Optional[dict] = None) -> list[Optional[dict]]:
    """Descreve cada coluna do cabeçalho CSV do typeperf.

    @param campos campos da linha de cabeçalho, já separados pelo leitor CSV (o primeiro é `(PDH-CSV 4.0)`).
    @param traducao mapa (objeto local, contador local) → (objeto, contador) em inglês, de `traduzir_contadores`;
            None quando os nomes já estão em inglês.
    @return lista paralela às colunas de dados (sem a coluna de hora): dict com `objeto`, `instancia`, `contador`
            (em inglês) e, para motores e memória de GPU, `luid` (e `pid`, `motor`, `tipo_motor`); None para coluna
            não reconhecida.
    @llmdoc `tipo_motor` é o texto depois de `engtype_` ("3D", "Compute 0", "High Priority 3D"); `motor` é o
            índice `eng_N`, que identifica o motor físico somado entre processos.
    """
    descritores: list[Optional[dict]] = []
    for campo in campos[1:]:
        achado = _RE_COLUNA.match(campo.strip())
        if not achado:
            descritores.append(None)
            continue
        objeto, instancia, contador = achado.group(1), achado.group(2) or "", achado.group(3)
        if traducao and (objeto, contador) in traducao:
            objeto, contador = traducao[(objeto, contador)]
        descritor = {"objeto": objeto, "instancia": instancia, "contador": contador}
        if objeto == "GPU Engine":
            motor = _RE_MOTOR.match(instancia)
            if motor:
                descritor.update({"pid": int(motor.group(1)), "luid": motor.group(2).lower(),
                                  "motor": int(motor.group(3)), "tipo_motor": motor.group(4)})
        elif objeto == "GPU Adapter Memory":
            memoria = _RE_MEMORIA.match(instancia)
            if memoria:
                descritor["luid"] = memoria.group(1).lower()
        descritores.append(descritor)
    return descritores


def classificar_adaptadores(descritores: list[Optional[dict]], luid_gpu: Optional[str] = None,
                            luid_npu: Optional[str] = None) -> dict:
    """Escolhe o LUID da GPU AMD e o da NPU pela topologia de motores do cabeçalho.

    @param descritores saída de `interpretar_cabecalho`.
    @param luid_gpu LUID forçado da GPU (formato `0x00000000_0x00015145`) ou None para detectar.
    @param luid_npu LUID forçado da NPU ou None para detectar.
    @return dict com `gpu` e `npu` (LUID ou None) e `motivo_gpu`/`motivo_npu` (texto quando None).
    @llmdoc GPU = adaptador com famílias 3D, Copy e Compute (o de mais tipos de motor, se houver mais de um);
            NPU = adaptador cujo único tipo de motor é exatamente `Compute`. Ambiguidade vira None com motivo,
            nunca um palpite.
    """
    tipos: dict[str, set] = {}
    for d in descritores:
        if d and d.get("tipo_motor") and d["contador"] == "Utilization Percentage":
            tipos.setdefault(d["luid"], set()).add(d["tipo_motor"])
    resultado = {"gpu": None, "npu": None, "motivo_gpu": "", "motivo_npu": ""}
    if luid_gpu:
        resultado["gpu"] = luid_gpu.lower()
    else:
        candidatas = [l for l, t in tipos.items()
                      if {"3D", "Copy"} <= t and any(x.startswith("Compute") for x in t)]
        candidatas.sort(key=lambda l: len(tipos[l]), reverse=True)
        if not candidatas:
            resultado["motivo_gpu"] = "no adapter with 3D, Copy and Compute engines in PDH"
        elif len(candidatas) > 1 and len(tipos[candidatas[0]]) == len(tipos[candidatas[1]]):
            resultado["motivo_gpu"] = f"adapters tied as GPU: {candidatas}"
        else:
            resultado["gpu"] = candidatas[0]
    if luid_npu:
        resultado["npu"] = luid_npu.lower()
    else:
        candidatas = [l for l, t in tipos.items() if t == {"Compute"}]
        if len(candidatas) == 1:
            resultado["npu"] = candidatas[0]
        else:
            resultado["motivo_npu"] = ("no adapter with only a Compute engine (NPU) in PDH" if not candidatas
                                       else f"more than one Compute-only adapter: {candidatas}")
    return resultado


def _numero(texto: str) -> Optional[float]:
    """Converte um valor formatado do typeperf.

    @param texto campo CSV (vazio ou espaço quando o contador não tem valor nesta amostra).
    @return float ou None quando não há valor.
    @llmdoc O typeperf grava ponto decimal independente do idioma; vírgula é aceita por segurança.
    """
    texto = texto.strip()
    if not texto:
        return None
    try:
        return float(texto.replace(",", "."))
    except ValueError:
        return None


def interpretar_linha(descritores: list[Optional[dict]], adaptadores: dict, campos: list[str]) -> dict:
    """Converte uma linha de dados do typeperf nas métricas do contrato.

    @param descritores saída de `interpretar_cabecalho` do mesmo processo.
    @param adaptadores saída de `classificar_adaptadores`.
    @param campos campos da linha de dados (o primeiro é a hora local do typeperf).
    @return dict nome → valor só com as métricas medidas nesta linha (as ausentes não aparecem).
    @throws ValueError linha com número de colunas diferente do cabeçalho.
    @llmdoc Uso da GPU pela regra do Gerenciador de Tarefas: soma cada motor físico (`eng_N`) entre os processos e
            toma o maior motor do LUID da GPU, limitado a 100. A regra "só engtype_3D" do pedido inicial não serve:
            o redline_host usa só os motores Compute (600 linhas `nome=redline_host motor=compute` e nenhuma `3d` nos
            logs do monitor_motores_tf.ps1 do PORTE-395), e o 3D sozinho mostraria GPU ociosa com o motor rodando.
            O 3D somado sai à parte em `gpu_uso_3d_pct` e o Compute somado em `gpu_uso_compute_pct` (fora do
            contrato, para conferência). npu_uso_pct é o maior motor do LUID da NPU. Métrica só sai se ao menos uma
            coluna dela trouxe valor. `ram_usada_gb` exige o total vindo de fora (sai daqui `ram_disponivel_gb`).
    """
    if len(campos) != len(descritores) + 1:
        raise ValueError(f"row with {len(campos)} fields for a header of {len(descritores) + 1}")
    gpu, npu = adaptadores.get("gpu"), adaptadores.get("npu")
    motores: dict[tuple[str, int], float] = {}
    familias: dict[str, float] = {}
    metricas: dict[str, float] = {}
    for descritor, texto in zip(descritores, campos[1:]):
        if descritor is None:
            continue
        valor = _numero(texto)
        if valor is None:
            continue
        objeto, contador = descritor["objeto"], descritor["contador"]
        if objeto == "GPU Engine" and "luid" in descritor:
            luid = descritor["luid"]
            if luid not in (gpu, npu):
                continue
            chave = (luid, descritor["motor"])
            motores[chave] = motores.get(chave, 0.0) + valor
            if luid == gpu and descritor["tipo_motor"] == "3D":
                familias["gpu_uso_3d_pct"] = familias.get("gpu_uso_3d_pct", 0.0) + valor
            elif luid == gpu and re.fullmatch(r"Compute \d+", descritor["tipo_motor"]):
                familias["gpu_uso_compute_pct"] = familias.get("gpu_uso_compute_pct", 0.0) + valor
        elif objeto == "GPU Adapter Memory" and gpu and descritor.get("luid") == gpu:
            if contador == "Dedicated Usage":
                metricas["gpu_mem_dedicada_gb"] = valor / GIB
            elif contador == "Shared Usage":
                metricas["gpu_mem_compartilhada_gb"] = valor / GIB
        elif objeto == "Processor" and contador == "% Processor Time":
            metricas["cpu_pct"] = valor
        elif objeto == "Memory" and contador == "Available MBytes":
            metricas["ram_disponivel_gb"] = valor * (1 << 20) / GIB
        elif objeto == "PhysicalDisk" and contador == "Disk Read Bytes/sec":
            metricas["disco_leitura_mb_s"] = valor / MB
        elif objeto == "PhysicalDisk" and contador == "Disk Write Bytes/sec":
            metricas["disco_escrita_mb_s"] = valor / MB
    for nome, luid in (("gpu_uso_pct", gpu), ("npu_uso_pct", npu)):
        valores = [v for (l, _), v in motores.items() if luid and l == luid]
        if valores:
            metricas[nome] = min(max(valores), 100.0)
    for nome, valor in familias.items():
        metricas[nome] = min(valor, 100.0)
    return metricas


class LeitorTypeperf:
    """Processo persistente do typeperf com leitura por linha numa thread.

    @llmdoc Guarda a última amostra interpretada (`ultima()`), com o instante de chegada. Renova o processo a cada
            `reexpandir_s` para incluir instâncias de motor de processos novos. Linha que não é CSV de dados
            (mensagens do typeperf em português, linha vazia) é ignorada.
    """

    def __init__(self, intervalo_s: float = 1.0, reexpandir_s: float = 60.0, luid_gpu: Optional[str] = None,
                 luid_npu: Optional[str] = None, executavel: str = CAMINHO_TYPEPERF,
                 prioridade: int = BELOW_NORMAL_PRIORITY_CLASS):
        """Prepara o leitor sem iniciar processo.

        @param intervalo_s intervalo de amostra (o typeperf aceita segundos inteiros; mínimo 1).
        @param reexpandir_s período de renovação do processo, em segundos.
        @param luid_gpu LUID forçado da GPU ou None.
        @param luid_npu LUID forçado da NPU ou None.
        @param executavel caminho do typeperf.exe.
        @param prioridade classe de prioridade do processo no Windows (padrão abaixo do normal).
        @return None
        @llmdoc Nada é executado aqui.
        """
        self.intervalo = max(1, int(round(intervalo_s)))
        self.reexpandir_s = reexpandir_s
        self.luid_gpu, self.luid_npu = luid_gpu, luid_npu
        self.executavel = executavel
        self.prioridade = prioridade
        self._trava = threading.Lock()
        self._ultima: Optional[tuple[float, dict]] = None
        self.adaptadores: dict = {"gpu": None, "npu": None, "motivo_gpu": "typeperf has no header yet",
                                  "motivo_npu": "typeperf has no header yet"}
        self.erro = ""
        self.linhas_rejeitadas = 0
        self._parar = threading.Event()
        self._processo: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None

    def iniciar(self) -> None:
        """Inicia a thread que mantém o processo do typeperf.

        @return None
        @llmdoc Thread daemon; idempotente.
        """
        if self._thread and self._thread.is_alive():
            return
        self._parar.clear()
        self._thread = threading.Thread(target=self._laco, name="typeperf-redline", daemon=True)
        self._thread.start()

    def parar(self) -> None:
        """Encerra o processo e a thread.

        @return None
        @llmdoc Mata o processo corrente para desbloquear a leitura e espera a thread.
        """
        self._parar.set()
        self._matar()
        if self._thread:
            self._thread.join(timeout=5)

    def ultima(self) -> Optional[tuple[float, dict]]:
        """Devolve a última amostra interpretada.

        @return tupla (instante unix de chegada, métricas) ou None.
        @llmdoc Leitura sob trava.
        """
        with self._trava:
            return self._ultima

    def diagnostico(self, agora: float) -> str:
        """Explica por que não há amostra recente do typeperf.

        @param agora instante Unix de referência.
        @return texto curto: o erro guardado; senão, quantas linhas de dados chegaram com colunas diferentes do
                cabeçalho; senão, a idade da última amostra (ou que nenhuma chegou ainda).
        @llmdoc Usado como `motivo` de `ColetorSistema.fontes()`.
        """
        if self.erro:
            return self.erro
        ultima = self.ultima()
        if ultima is None:
            if self.linhas_rejeitadas:
                return (f"typeperf has no accepted data line: {self.linhas_rejeitadas} with columns different from "
                        "the header")
            return "typeperf has no data line yet"
        return f"last typeperf sample {agora - ultima[0]:.0f} s ago"

    def _matar(self) -> None:
        """Termina o processo corrente, se houver.

        @return None
        @llmdoc kill direto: o typeperf não guarda estado.
        """
        processo = self._processo
        if processo and processo.poll() is None:
            processo.kill()
            try:
                processo.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    def _abrir(self) -> subprocess.Popen:
        """Abre um processo novo do typeperf.

        @return Popen com stdout binário.
        @throws OSError typeperf ausente.
        @llmdoc Sem janela e com a prioridade configurada; amostras infinitas (`-si` sem `-sc`).
        """
        argumentos = [self.executavel, *self.contadores, "-si", str(self.intervalo)]
        bandeiras = (self.prioridade | CREATE_NO_WINDOW) if NO_WINDOWS else 0
        return subprocess.Popen(argumentos, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                stdin=subprocess.DEVNULL, creationflags=bandeiras)

    def _laco(self) -> None:
        """Traduz os contadores, mantém o processo vivo, renova-o no período e interpreta as linhas.

        @return None
        @llmdoc Falha da tradução ou ao abrir é guardada em `erro` e repetida após 5 s; o cabeçalho de cada
                processo novo refaz a classificação dos adaptadores. Saída decodificada na página OEM do console
                (`oem` no Windows; é nela que o typeperf escreve, também em pipe).
        """
        codificacao = "oem" if NO_WINDOWS else "cp850"
        self.contadores, self.traducao = list(CONTADORES_TYPEPERF), None
        while not self._parar.is_set():
            try:
                if NO_WINDOWS and self.traducao is None:
                    self.contadores, self.traducao = traduzir_contadores(CONTADORES_TYPEPERF)
                self._processo = self._abrir()
            except OSError as erro:
                self.erro = f"typeperf did not start (PDH translation or process): {erro}"
                self._parar.wait(5)
                continue
            inicio = time.monotonic()
            descritores: Optional[list] = None
            aceitas = 0
            renovar = False
            for bruto in self._processo.stdout:
                if self._parar.is_set():
                    break
                linha = bruto.decode(codificacao, "replace").strip()
                if not linha.startswith('"'):
                    continue
                campos = next(csv.reader([linha]))
                if campos and campos[0].startswith("(PDH-CSV"):
                    descritores = interpretar_cabecalho(campos, self.traducao)
                    adaptadores = classificar_adaptadores(descritores, self.luid_gpu, self.luid_npu)
                    with self._trava:
                        self.adaptadores = adaptadores
                    continue
                if descritores is None or len(campos) != len(descritores) + 1:
                    self.linhas_rejeitadas += 1
                    continue
                metricas = interpretar_linha(descritores, self.adaptadores, campos)
                aceitas += 1
                with self._trava:
                    self._ultima = (time.time(), metricas)
                self.erro = ""
                if time.monotonic() - inicio >= self.reexpandir_s:
                    renovar = True
                    break
            self._matar()
            self._processo.stdout.close()
            if self._parar.is_set() or renovar:
                continue
            self.erro = (f"typeperf exited on its own (code {self._processo.returncode}) after {aceitas} "
                         f"accepted data line(s); {self.linhas_rejeitadas} rejected for columns different from the "
                         "header since start")
            self._parar.wait(5)


class TermometroADL:
    """Temperatura e potência da GPU pelo caminho do portão térmico.

    @llmdoc Importa o registrador instalado (o mesmo arquivo que o `termica_prefill.py` do portão de 65 °C usa) e
            abre a `FonteADL` dele; lê o sensor 28 (temperatura GFX, °C) e o 23 (potência do ASIC, W). Não copia
            o código do registrador nem muda perfil.
    """

    def __init__(self, registrador: Path = REGISTRADOR_ADL):
        """Carrega o registrador e abre o ADL.

        @param registrador caminho do registrador_relogio.py instalado no Windows.
        @return None
        @throws OSError registrador ou DLL ausentes; RuntimeError ADL sem PMLog ou sem os sensores 23 e 28.
        @llmdoc Mesma carga por importlib do portão (`registrador_termico_original`).
        """
        caminho = Path(registrador).resolve(strict=True)
        especificacao = importlib.util.spec_from_file_location("registrador_termico_original", caminho)
        if especificacao is None or especificacao.loader is None:
            raise RuntimeError("ADL logger has no loader")
        modulo = importlib.util.module_from_spec(especificacao)
        especificacao.loader.exec_module(modulo)
        self.fonte = modulo.FonteADL()
        if not {SENSOR_TEMPERATURA_ADL, SENSOR_POTENCIA_ADL}.issubset(self.fonte.indices):
            self.fonte.encerrar()
            raise RuntimeError("ADL lacks sensors 23 (power) and 28 (GFX temperature)")
        self.descricao = (f"ADL PMLog (atiadlxx.dll) via FonteADL from {caminho}, adapter {self.fonte.adaptador}, "
                          f"sensor {{}} — the same path as the 65 °C thermal gate (termica_prefill.py)")

    def amostrar(self) -> dict:
        """Lê temperatura e potência.

        @return dict com `gpu_temp_c` e `potencia_w`, só os que vieram nesta leitura.
        @llmdoc Sensor vazio na leitura (não suportado ou código de erro) fica fora, sem zero inventado.
        """
        valores = self.fonte.amostrar()
        sensores = dict(zip(self.fonte.indices, valores))
        resultado = {}
        if sensores.get(SENSOR_TEMPERATURA_ADL, "") != "":
            resultado["gpu_temp_c"] = float(sensores[SENSOR_TEMPERATURA_ADL])
        if sensores.get(SENSOR_POTENCIA_ADL, "") != "":
            resultado["potencia_w"] = float(sensores[SENSOR_POTENCIA_ADL])
        return resultado

    def encerrar(self) -> None:
        """Fecha o contexto ADL.

        @return None
        @llmdoc Chamado uma vez no `parar()` do coletor.
        """
        self.fonte.encerrar()


def ram_total_windows_gb() -> float:
    """Memória física total pelo GlobalMemoryStatusEx.

    @return GiB.
    @throws OSError chamada sem sucesso.
    @llmdoc Lida uma vez na subida; no 395 a memória é unificada (a GPU usa parte dela como compartilhada).
    """
    import ctypes

    class Estado(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]

    estado = Estado()
    estado.dwLength = ctypes.sizeof(Estado)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(estado)):
        raise OSError("GlobalMemoryStatusEx failed")
    return estado.ullTotalPhys / GIB


class LeitorProcLinux:
    """CPU e RAM pelo /proc fora do Windows.

    @llmdoc No WSL mede a máquina virtual, não o Windows; serve só para os testes com o motor simulado.
    """

    def __init__(self, raiz: str = "/proc"):
        """Guarda a raiz do procfs.

        @param raiz diretório do procfs (parâmetro para teste).
        @return None
        @llmdoc A primeira leitura de CPU só fixa a referência.
        """
        self.raiz = raiz
        self._anterior: Optional[tuple[int, int]] = None

    def amostrar(self) -> dict:
        """Lê CPU (delta de /proc/stat) e RAM (/proc/meminfo).

        @return dict com `cpu_pct` (a partir da segunda leitura), `ram_total_gb` e `ram_usada_gb`.
        @llmdoc Ocupada = total − MemAvailable.
        """
        resultado: dict[str, float] = {}
        with open(os.path.join(self.raiz, "stat"), encoding="ascii") as arquivo:
            partes = [int(x) for x in arquivo.readline().split()[1:]]
        ocioso = partes[3] + (partes[4] if len(partes) > 4 else 0)
        total = sum(partes)
        if self._anterior and total > self._anterior[1]:
            resultado["cpu_pct"] = 100.0 * (1 - (ocioso - self._anterior[0]) / (total - self._anterior[1]))
        self._anterior = (ocioso, total)
        info = {}
        with open(os.path.join(self.raiz, "meminfo"), encoding="ascii") as arquivo:
            for linha in arquivo:
                nome, _, resto = linha.partition(":")
                info[nome] = int(resto.split()[0]) * 1024
        if "MemTotal" in info and "MemAvailable" in info:
            resultado["ram_total_gb"] = info["MemTotal"] / GIB
            resultado["ram_usada_gb"] = (info["MemTotal"] - info["MemAvailable"]) / GIB
        return resultado


_RE_SCLK_ATIVO = re.compile(r"(\d+(?:\.\d+)?)\s*mhz\s*\*", re.IGNORECASE)
_RE_CARD_DRM = re.compile(r"^card(\d+)$")


def _valor_e_unidade_amd_smi(entrada: Any) -> tuple[Optional[float], str]:
    """Extrai `(valor_float, unidade_em_minusculas)` de um campo JSON do `amd-smi`.

    @param entrada Número cru, string numérica ou objeto `{"value": ..., "unit": ...}`.
    @return Tupla `(float | None, str)` sem inventar zero quando ausente ou `"N/A"`.
    @llmdoc O `amd-smi metric --json` alterna entre escalares e objetos `{value, unit}` conforme versão do ROCm.
    """
    if entrada is None or isinstance(entrada, bool):
        return None, ""
    if isinstance(entrada, (int, float)):
        return float(entrada), ""
    if isinstance(entrada, str):
        limpo = entrada.strip()
        if not limpo or limpo.upper() == "N/A":
            return None, ""
        partes = limpo.split()
        try:
            return float(partes[0].replace(",", ".")), (partes[1].lower() if len(partes) > 1 else "")
        except ValueError:
            return None, ""
    if isinstance(entrada, dict):
        bruto = entrada.get("value", entrada.get("clk"))
        unidade = str(entrada.get("unit") or "").strip().lower()
        val, uni_interna = _valor_e_unidade_amd_smi(bruto)
        return val, unidade or uni_interna
    return None, ""


def _converter_memoria_para_gb(valor: float, unidade: str) -> float:
    """Converte um valor de memória VRAM do `amd-smi` para GiB.

    @param valor Valor numérico bruto.
    @param unidade Unidade relatada (`b`, `kb`, `kib`, `mb`, `mib`, `gb`, `gib` ou vazia).
    @return Valor em GiB.
    @llmdoc Sem unidade explícita, valores acima de `1e6` são tratados como bytes e os menores como MiB.
    """
    uni = unidade.strip().lower()
    if uni in ("b", "byte", "bytes"):
        return valor / GIB
    if uni in ("kb", "kib"):
        return valor / (1024.0 * 1024.0)
    if uni in ("mb", "mib"):
        return valor / 1024.0
    if uni in ("gb", "gib"):
        return valor
    return (valor / GIB) if valor > 1_000_000 else (valor / 1024.0)


def _converter_potencia_para_w(valor: float, unidade: str) -> float:
    """Converte um valor de potência do `amd-smi` para watts (W).

    @param valor Valor numérico bruto.
    @param unidade Unidade relatada (`uw`, `mw`, `w` ou vazia).
    @return Potência em watts.
    @llmdoc Trata microwatts e miliwatts sem distorcer leituras já em watts.
    """
    uni = unidade.strip().lower()
    if uni in ("uw", "µw"):
        return valor / 1e6
    if uni == "mw":
        return valor / 1e3
    return valor


def _converter_temp_para_c(valor: float, unidade: str) -> float:
    """Converte temperatura do `amd-smi` para graus Celsius (°C).

    @param valor Valor numérico bruto.
    @param unidade Unidade relatada (`mc`, `c`, `°c` ou vazia).
    @return Temperatura em °C.
    @llmdoc Converte miligraus Celsius quando indicado pela unidade ou magnitude acima de 1000.
    """
    uni = unidade.strip().lower()
    if uni in ("mc", "millic") or (not uni and valor > 1000.0):
        return valor / 1000.0
    return valor


def _converter_clock_para_mhz(valor: float, unidade: str) -> float:
    """Converte frequência de clock do `amd-smi` para MHz.

    @param valor Valor numérico bruto.
    @param unidade Unidade relatada (`hz`, `khz`, `mhz`, `ghz` ou vazia).
    @return Frequência em MHz.
    @llmdoc Compatível com `clock.gfx_0.clk` e `clock.sclk`.
    """
    uni = unidade.strip().lower()
    if uni == "hz":
        return valor / 1e6
    if uni == "khz":
        return valor / 1e3
    if uni == "ghz":
        return valor * 1e3
    return valor


def interpretar_json_amd_smi(dados: Any, indice_gpu: int = 0) -> dict[str, float]:
    """Interpreta a saída JSON de `amd-smi metric --json` nas métricas do servidor.

    @param dados Estrutura JSON já decodificada (lista de GPUs ou dict com `gpu_data`/GPU única).
    @param indice_gpu Índice da GPU alvo (padrão 0).
    @return Dicionário com as métricas presentes (`gpu_uso_pct`, `gpu_mem_dedicada_gb`, `gpu_mem_total_gb`,
            `gpu_temp_c`, `potencia_w`, `gpu_sclk_mhz`), sem inventar valores ausentes.
    @throws ValueError Se o JSON não representar lista ou objeto de GPU válido.
    @llmdoc Função pura para testes unitários determinísticos em CPU sem `amd-smi` instalado.
    """
    if isinstance(dados, dict) and isinstance(dados.get("gpu_data"), list):
        lista_gpus = dados["gpu_data"]
    elif isinstance(dados, list):
        lista_gpus = dados
    elif isinstance(dados, dict):
        lista_gpus = [dados]
    else:
        raise ValueError(f"unexpected amd-smi JSON output: {type(dados).__name__}")

    if not lista_gpus:
        return {}

    registro_gpu: Optional[dict[str, Any]] = None
    for item in lista_gpus:
        if isinstance(item, dict) and item.get("gpu") == indice_gpu:
            registro_gpu = item
            break
    if registro_gpu is None:
        if 0 <= indice_gpu < len(lista_gpus) and isinstance(lista_gpus[indice_gpu], dict):
            registro_gpu = lista_gpus[indice_gpu]
        else:
            return {}

    metricas: dict[str, float] = {}

    uso = registro_gpu.get("usage") if isinstance(registro_gpu.get("usage"), dict) else {}
    for candidato in (uso.get("gfx_activity"), uso.get("gpu_activity"), registro_gpu.get("gfx_activity")):
        val, _ = _valor_e_unidade_amd_smi(candidato)
        if val is not None:
            metricas["gpu_uso_pct"] = max(0.0, min(100.0, val))
            break

    mem = registro_gpu.get("mem_usage") if isinstance(registro_gpu.get("mem_usage"), dict) else {}
    if not mem and isinstance(registro_gpu.get("vram"), dict):
        mem = registro_gpu["vram"]
    for candidato in (mem.get("used_vram"), mem.get("vram_used"), mem.get("used"), registro_gpu.get("used_vram")):
        val, uni = _valor_e_unidade_amd_smi(candidato)
        if val is not None:
            metricas["gpu_mem_dedicada_gb"] = _converter_memoria_para_gb(val, uni)
            break
    for candidato in (mem.get("total_vram"), mem.get("vram_total"), mem.get("total"), registro_gpu.get("total_vram")):
        val, uni = _valor_e_unidade_amd_smi(candidato)
        if val is not None:
            metricas["gpu_mem_total_gb"] = _converter_memoria_para_gb(val, uni)
            break

    temp = registro_gpu.get("temperature") if isinstance(registro_gpu.get("temperature"), dict) else {}
    for candidato in (temp.get("hotspot"), temp.get("junction"), temp.get("edge"), temp.get("mem")):
        val, uni = _valor_e_unidade_amd_smi(candidato)
        if val is not None:
            metricas["gpu_temp_c"] = _converter_temp_para_c(val, uni)
            break

    pot = registro_gpu.get("power") if isinstance(registro_gpu.get("power"), dict) else {}
    for candidato in (
        pot.get("socket_power"),
        pot.get("average_socket_power"),
        pot.get("current_socket_power"),
        pot.get("power_usage"),
    ):
        val, uni = _valor_e_unidade_amd_smi(candidato)
        if val is not None:
            metricas["potencia_w"] = _converter_potencia_para_w(val, uni)
            break

    clock = registro_gpu.get("clock") if isinstance(registro_gpu.get("clock"), dict) else {}
    for candidato in (clock.get("gfx_0"), clock.get("sclk"), clock.get("gfx")):
        val, uni = _valor_e_unidade_amd_smi(candidato)
        if val is not None:
            metricas["gpu_sclk_mhz"] = _converter_clock_para_mhz(val, uni)
            break

    return metricas


def _listar_dispositivos_amd_sysfs(raiz_drm: str | os.PathLike[str] = "/sys/class/drm") -> list[Path]:
    """Lista diretórios `card*/device` pertencentes a GPUs AMD em sysfs, ordenados por índice.

    @param raiz_drm Diretório raiz DRM (padrão `/sys/class/drm`, injetável em testes).
    @return Lista ordenada de caminhos `Path` dos diretórios `device` encontrados.
    @llmdoc Reconhece dispositivos com `vendor == 0x1002` ou presença dos arquivos `gpu_busy_percent` /
            `mem_info_vram_used`, ignorando entradas inexistentes ou ilegíveis.
    """
    base = Path(raiz_drm)
    if not base.is_dir():
        return []
    encontrados: list[tuple[int, Path]] = []
    for entrada in base.iterdir():
        casamento = _RE_CARD_DRM.match(entrada.name)
        if not casamento:
            continue
        dispositivo = entrada / "device"
        if not dispositivo.is_dir():
            continue
        eh_amd = False
        arq_vendor = dispositivo / "vendor"
        if arq_vendor.is_file():
            try:
                eh_amd = arq_vendor.read_text(encoding="ascii", errors="ignore").strip().lower() == "0x1002"
            except OSError:
                eh_amd = False
        if not eh_amd and ((dispositivo / "gpu_busy_percent").is_file() or (dispositivo / "mem_info_vram_used").is_file()):
            eh_amd = True
        if eh_amd:
            encontrados.append((int(casamento.group(1)), dispositivo))
    encontrados.sort(key=lambda par: par[0])
    return [disp for _, disp in encontrados]


def _ler_numero_arquivo(caminho: Path) -> Optional[float]:
    """Lê um arquivo sysfs de número único sem lançar exceção quando ausente ou ilegível.

    @param caminho Arquivo sysfs a ler.
    @return Float lido ou None se ausente/inválido.
    @llmdoc Evita inventar zero para sensores inexistentes.
    """
    if not caminho.is_file():
        return None
    try:
        texto = caminho.read_text(encoding="ascii", errors="ignore").strip()
        return float(texto) if texto else None
    except (OSError, ValueError):
        return None


def ler_sysfs_gpu_amd(raiz_drm: str | os.PathLike[str] = "/sys/class/drm", indice_gpu: int = 0) -> dict[str, float]:
    """Lê telemetria da GPU AMD diretamente do sysfs Linux (`/sys/class/drm/card*/device/`).

    @param raiz_drm Diretório raiz DRM (padrão `/sys/class/drm`, injetável em testes CPU).
    @param indice_gpu Índice da GPU AMD na lista ordenada (padrão 0).
    @return Dicionário com as métricas lidas (`gpu_uso_pct`, `gpu_mem_dedicada_gb`, `gpu_mem_total_gb`,
            `gpu_temp_c`, `potencia_w`, `gpu_sclk_mhz`).
    @llmdoc Fallback limpo quando `amd-smi` não está disponível; lê `gpu_busy_percent`, `mem_info_vram_used`,
            `pp_dpm_sclk` e `hwmon/hwmon*/{temp*_input,power1_average,power1_input}`.
    """
    dispositivos = _listar_dispositivos_amd_sysfs(raiz_drm)
    if not (0 <= indice_gpu < len(dispositivos)):
        return {}
    disp = dispositivos[indice_gpu]
    metricas: dict[str, float] = {}

    uso = _ler_numero_arquivo(disp / "gpu_busy_percent")
    if uso is not None:
        metricas["gpu_uso_pct"] = max(0.0, min(100.0, uso))

    vram_usada = _ler_numero_arquivo(disp / "mem_info_vram_used")
    if vram_usada is not None:
        metricas["gpu_mem_dedicada_gb"] = vram_usada / GIB

    vram_total = _ler_numero_arquivo(disp / "mem_info_vram_total")
    if vram_total is not None:
        metricas["gpu_mem_total_gb"] = vram_total / GIB

    arq_sclk = disp / "pp_dpm_sclk"
    if arq_sclk.is_file():
        try:
            for linha in arq_sclk.read_text(encoding="ascii", errors="ignore").splitlines():
                achado = _RE_SCLK_ATIVO.search(linha)
                if achado:
                    metricas["gpu_sclk_mhz"] = float(achado.group(1))
                    break
        except OSError:
            pass

    pasta_hwmon = disp / "hwmon"
    if pasta_hwmon.is_dir():
        hwmons = sorted(p for p in pasta_hwmon.iterdir() if p.is_dir() and p.name.startswith("hwmon"))
        for hwmon in hwmons:
            if "gpu_temp_c" not in metricas:
                for arq_temp in ("temp2_input", "temp1_input", "temp3_input"):
                    valor_mc = _ler_numero_arquivo(hwmon / arq_temp)
                    if valor_mc is not None:
                        metricas["gpu_temp_c"] = valor_mc / 1000.0
                        break
            if "potencia_w" not in metricas:
                for arq_pot in ("power1_average", "power1_input"):
                    valor_uw = _ler_numero_arquivo(hwmon / arq_pot)
                    if valor_uw is not None:
                        metricas["potencia_w"] = valor_uw / 1e6
                        break

    return metricas


class LeitorAmdSmiLinux:
    """Leitor de telemetria GPU AMD no Linux (MI300X/gfx942) via `amd-smi metric --json` com fallback sysfs.

    @llmdoc Para o `/painel` em servidores Linux com GPU AMD: tenta `amd-smi metric --json` e, em caso de
            indisponibilidade ou erro, recorre de forma limpa a `/sys/class/drm/card*/device/`. Suporta
            injeção de `executor` e `raiz_drm` para testes unitários em CPU sem GPU.
    """

    def __init__(
        self,
        indice_gpu: int = 0,
        executavel: str = "amd-smi",
        raiz_drm: str | os.PathLike[str] = "/sys/class/drm",
        executor: Optional[Callable[[list[str]], str]] = None,
        prazo_s: float = 5.0,
    ) -> None:
        """Configura o leitor sem disparar nenhum subprocesso.

        @param indice_gpu Índice da GPU alvo (padrão 0).
        @param executavel Nome ou caminho do binário `amd-smi`.
        @param raiz_drm Raiz DRM para fallback sysfs (padrão `/sys/class/drm`).
        @param executor Função injetável `(comando: list[str]) -> str` substituindo `subprocess.run` em testes.
        @param prazo_s Tempo limite em segundos para o subprocesso `amd-smi`.
        @return None
        @llmdoc Somente leitura; não altera clock, perfil de energia nem trava de GPU.
        """
        self.indice_gpu = int(indice_gpu)
        self.executavel = executavel
        self.raiz_drm = Path(raiz_drm)
        self._executor = executor
        self.prazo_s = float(prazo_s)
        self.origem_ativa = ""
        self.ultimo_erro = ""

    def disponivel(self) -> bool:
        """Diz se há `amd-smi` (ou executor injetado) ou dispositivo AMD visível no sysfs.

        @return True quando alguma fonte Linux de GPU AMD está acessível.
        @llmdoc Evita disparar consultas desnecessárias em ambientes Linux sem GPU AMD (ex.: WSL sem KFD/DRM).
        """
        if self._executor is not None:
            return True
        if shutil.which(self.executavel):
            return True
        return bool(_listar_dispositivos_amd_sysfs(self.raiz_drm))

    def _ler_amd_smi(self) -> dict[str, float]:
        """Executa `amd-smi metric --json` (ou o executor injetado) e interpreta o JSON.

        @return Métricas extraídas ou `{}` quando o binário não está disponível.
        @throws RuntimeError Se o comando falhar ou retornar JSON inválido.
        @llmdoc Quando `executor` não é injetado e `amd-smi` não existe no PATH, retorna `{}` sem erro espúrio.
        """
        comando = [self.executavel, "metric", "--json"]
        if self._executor is not None:
            saida = self._executor(comando)
        else:
            caminho_bin = shutil.which(self.executavel)
            if not caminho_bin:
                return {}
            res = subprocess.run(
                [caminho_bin, "metric", "--json"],
                capture_output=True,
                text=True,
                timeout=self.prazo_s,
                check=False,
            )
            if res.returncode != 0:
                detalhe = (res.stderr or res.stdout or "").strip()
                raise RuntimeError(f"amd-smi returned code {res.returncode}: {detalhe[:200]}")
            saida = res.stdout
        if not saida or not saida.strip():
            return {}
        try:
            dados = json.loads(saida)
        except json.JSONDecodeError as erro:
            raise RuntimeError(f"invalid JSON from amd-smi: {erro}") from erro
        return interpretar_json_amd_smi(dados, self.indice_gpu)

    def amostrar(self) -> dict[str, float]:
        """Coleta uma amostra de telemetria da GPU AMD via `amd-smi` com fallback limpo para sysfs.

        @return Dicionário com as métricas efetivamente medidas nesta amostra.
        @llmdoc Atualiza `origem_ativa` (`"amd-smi"`, `"sysfs"` ou `""`) e `ultimo_erro`.
        """
        try:
            metricas = self._ler_amd_smi()
            if metricas:
                self.origem_ativa = "amd-smi"
                self.ultimo_erro = ""
                return metricas
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as erro:
            self.ultimo_erro = str(erro)

        metricas_sysfs = ler_sysfs_gpu_amd(self.raiz_drm, self.indice_gpu)
        if metricas_sysfs:
            self.origem_ativa = "sysfs"
            return metricas_sysfs

        self.origem_ativa = ""
        return {}


class ColetorSistema:
    """Coletor do contrato: publica as métricas de sistema no registro a cada intervalo.

    @llmdoc Uma thread de publicação; no Windows usa um `LeitorTypeperf` (processo persistente) e um
            `TermometroADL`; fora dele, `LeitorProcLinux`. Amostra do typeperf mais velha que 3 intervalos não é
            republicada (o valor some do registro em vez de congelar).
    """

    def __init__(self, registro, intervalo_s: float = 1.0, reexpandir_s: float = 60.0,
                 luid_gpu: Optional[str] = None, luid_npu: Optional[str] = None,
                 registrador_adl: Path = REGISTRADOR_ADL, relogio: Callable[[], float] = time.time,
                 leitor_gpu_linux: Optional[LeitorAmdSmiLinux] = None):
        """Configura o coletor sem iniciar nada.

        @param registro objeto com `publicar(nome, valor, instante)` (o `Registro` do contrato).
        @param intervalo_s intervalo de publicação, em segundos.
        @param reexpandir_s período de renovação do typeperf.
        @param luid_gpu LUID forçado da GPU ou None para detectar.
        @param luid_npu LUID forçado da NPU ou None para detectar.
        @param registrador_adl caminho do registrador ADL do portão térmico.
        @param relogio função de tempo unix (parâmetro para teste).
        @param leitor_gpu_linux instância opcional de `LeitorAmdSmiLinux` para Linux/MI300X (ou teste CPU).
        @return None
        @llmdoc Nenhum processo nem DLL é aberto aqui.
        """
        self.registro = registro
        self.intervalo_s = intervalo_s
        self.reexpandir_s = reexpandir_s
        self.luid_gpu, self.luid_npu = luid_gpu, luid_npu
        self.registrador_adl = registrador_adl
        self.relogio = relogio
        self._parar = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._typeperf: Optional[LeitorTypeperf] = None
        self._termometro: Optional[TermometroADL] = None
        self._erro_adl = ""
        self._descricao_adl = ""
        self._proc: Optional[LeitorProcLinux] = None
        self._gpu_linux: Optional[LeitorAmdSmiLinux] = leitor_gpu_linux
        self._ram_total: Optional[float] = None
        self._erro_ram_total = ""
        self._ultimos: dict[str, float] = {}

    def iniciar(self) -> None:
        """Abre as fontes disponíveis e inicia a thread de publicação.

        @return None
        @llmdoc Fonte que falha na subida fica registrada em `fontes()` como ausente com o motivo; o coletor
                segue com as demais. Idempotente.
        """
        if self._thread and self._thread.is_alive():
            return
        self._parar.clear()
        if NO_WINDOWS:
            self._typeperf = LeitorTypeperf(self.intervalo_s, self.reexpandir_s, self.luid_gpu, self.luid_npu)
            self._typeperf.iniciar()
            try:
                self._termometro = TermometroADL(self.registrador_adl)
                self._descricao_adl = self._termometro.descricao
            except (OSError, RuntimeError, AttributeError) as erro:
                self._erro_adl = f"thermal gate ADL unavailable: {erro}"
            try:
                self._ram_total = ram_total_windows_gb()
            except OSError as erro:
                self._erro_ram_total = str(erro)
        else:
            self._proc = LeitorProcLinux()
            if self._gpu_linux is None:
                candidato = LeitorAmdSmiLinux()
                if candidato.disponivel():
                    self._gpu_linux = candidato
        self._thread = threading.Thread(target=self._laco, name="coletor-sistema-redline", daemon=True)
        self._thread.start()

    def parar(self) -> None:
        """Para a thread e libera typeperf e ADL.

        @return None
        @llmdoc Idempotente.
        """
        self._parar.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._typeperf:
            self._typeperf.parar()
        if self._termometro:
            self._termometro.encerrar()
            self._termometro = None

    def amostrar(self) -> dict:
        """Junta uma amostra de todas as fontes abertas.

        @return dict nome → valor só com as métricas medidas agora.
        @llmdoc Usado pelo laço e pelos testes; `ram_usada_gb` no Windows = total − disponível do PDH.
        """
        metricas: dict[str, float] = {}
        if self._proc:
            metricas.update(self._proc.amostrar())
        if self._gpu_linux:
            metricas.update(self._gpu_linux.amostrar())
        if self._typeperf:
            ultima = self._typeperf.ultima()
            if ultima and self.relogio() - ultima[0] <= 3 * max(1.0, self.intervalo_s):
                metricas.update(ultima[1])
            disponivel = metricas.pop("ram_disponivel_gb", None)
            if self._ram_total is not None:
                metricas["ram_total_gb"] = self._ram_total
                if disponivel is not None:
                    metricas["ram_usada_gb"] = self._ram_total - disponivel
        if self._termometro:
            try:
                metricas.update(self._termometro.amostrar())
            except OSError as erro:
                self._erro_adl = f"ADL read failed: {erro}"
        return metricas

    def _laco(self) -> None:
        """Publica uma amostra por intervalo até `parar()`.

        @return None
        @llmdoc Espera ancorada no relógio monotônico para não acumular atraso.
        """
        proximo = time.monotonic()
        while not self._parar.is_set():
            instante = self.relogio()
            metricas = self.amostrar()
            for nome, valor in metricas.items():
                if nome in METRICAS_SISTEMA:
                    self.registro.publicar(nome, valor, instante)
            self._ultimos = metricas
            proximo += self.intervalo_s
            self._parar.wait(max(0.0, proximo - time.monotonic()))

    def fontes(self) -> dict:
        """Diz de onde vem cada métrica e se ela está disponível agora.

        @return dict nome → {"source": str, "available": bool, "reason": str}, com o nome da métrica em inglês
                (`nome_metrica_en`, o mesmo do `instantaneo()` do Registro).
        @llmdoc `available` reflete a última publicação; `reason` explica a ausência (fora do Windows, sensor ou
                adaptador não encontrado, typeperf sem amostra recente).
        """
        ultimos = self._ultimos
        if not NO_WINDOWS:
            origem = {"cpu_pct": "/proc/stat (Linux; under WSL this is the VM, not Windows)",
                      "ram_usada_gb": "/proc/meminfo MemTotal − MemAvailable (Linux)",
                      "ram_total_gb": "/proc/meminfo MemTotal (Linux)"}
            if self._gpu_linux is not None and self._gpu_linux.origem_ativa:
                fonte_gpu = (
                    "amd-smi metric --json (Linux/MI300X)"
                    if self._gpu_linux.origem_ativa != "sysfs"
                    else f"{self._gpu_linux.raiz_drm}/card*/device (AMD Linux sysfs)"
                )
                origem.update({
                    "gpu_uso_pct": fonte_gpu,
                    "gpu_mem_dedicada_gb": fonte_gpu,
                    "gpu_temp_c": fonte_gpu,
                    "potencia_w": fonte_gpu,
                })
            motivo_ausente = "outside Windows: no PDH or ADL"
            if self._gpu_linux is not None and self._gpu_linux.ultimo_erro:
                motivo_ausente = f"{motivo_ausente} (amd-smi/sysfs unavailable)"
            return {nome_metrica_en(nome): {"source": origem.get(nome, ""), "available": nome in ultimos,
                           "reason": "" if nome in ultimos else
                           (motivo_ausente if nome not in origem else "no sample yet")}
                    for nome in METRICAS_SISTEMA}
        adaptadores = self._typeperf.adaptadores if self._typeperf else {}
        erro_tp = self._typeperf.diagnostico(self.relogio()) if self._typeperf else "typeperf not started"
        gpu, npu = adaptadores.get("gpu"), adaptadores.get("npu")
        tp = "persistent typeperf (PDH)"
        origem = {
            "gpu_uso_pct": (f"{tp} \\GPU Engine(*)\\Utilization Percentage on LUID {gpu}: each engine summed across "
                            "processes, busiest engine (Task Manager rule; redline_host uses Compute)",
                            adaptadores.get("motivo_gpu", "")),
            "gpu_mem_dedicada_gb": (f"{tp} \\GPU Adapter Memory(LUID {gpu})\\Dedicated Usage",
                                    adaptadores.get("motivo_gpu", "")),
            "gpu_mem_compartilhada_gb": (f"{tp} \\GPU Adapter Memory(LUID {gpu})\\Shared Usage",
                                         adaptadores.get("motivo_gpu", "")),
            "npu_uso_pct": (f"{tp} \\GPU Engine(*engtype_Compute)\\Utilization Percentage on LUID {npu} (NPU), "
                            "busiest engine summed across processes",
                            adaptadores.get("motivo_npu", "")),
            "cpu_pct": (f"{tp} \\Processor(_Total)\\% Processor Time", ""),
            "ram_usada_gb": (f"GlobalMemoryStatusEx total − {tp} \\Memory\\Available MBytes", self._erro_ram_total),
            "ram_total_gb": ("GlobalMemoryStatusEx ullTotalPhys", self._erro_ram_total),
            "disco_leitura_mb_s": (f"{tp} \\PhysicalDisk(_Total)\\Disk Read Bytes/sec", ""),
            "disco_escrita_mb_s": (f"{tp} \\PhysicalDisk(_Total)\\Disk Write Bytes/sec", ""),
        }
        if self._descricao_adl:
            origem["gpu_temp_c"] = (self._descricao_adl.format(SENSOR_TEMPERATURA_ADL), self._erro_adl)
            origem["potencia_w"] = (self._descricao_adl.format(SENSOR_POTENCIA_ADL), self._erro_adl)
        else:
            origem["gpu_temp_c"] = (f"ADL PMLog sensor {SENSOR_TEMPERATURA_ADL} (GFX temperature)", self._erro_adl)
            origem["potencia_w"] = (f"ADL PMLog sensor {SENSOR_POTENCIA_ADL} (ASIC power)", self._erro_adl)
        resultado = {}
        for nome in METRICAS_SISTEMA:
            fonte, motivo = origem[nome]
            disponivel = nome in ultimos
            resultado[nome_metrica_en(nome)] = {"source": fonte, "available": disponivel,
                                                "reason": "" if disponivel else (motivo or erro_tp)}
        return resultado
