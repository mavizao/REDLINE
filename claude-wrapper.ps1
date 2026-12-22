<#
.SYNOPSIS
  Launches Claude Code connected to a local REDLINE server on Windows 11.

.DESCRIPTION
  Responsabilidades:
  - analisar apenas as opções longas explícitas do atalho (`-Model`, `-Url`, `-ContextTokens`, `-Thinking` e `--`)
    sem `[CmdletBinding()]`, preservando todas as flags curtas/longas do Claude Code (`-p`, `-r`, `-c`, `-d`, `-v`,
    etc.) sem colisão por prefixo com parâmetros do PowerShell;
  - limpar credenciais OAuth/API e seletores de provedor de nuvem (`Bedrock`, `Vertex`, `Foundry`, cabeçalhos customizados)
    apenas no processo atual do PowerShell;
  - apontar a API Anthropic (`ANTHROPIC_BASE_URL`) e todas as faixas de modelo do Claude Code (principal, fast,
    Haiku, Sonnet, Opus e subagentes) para o modelo local servido pelo REDLINE;
  - configurar a janela de contexto e desativar telemetria/servidores remotos desnecessários;
  - desligar o raciocínio por padrão para maximizar a velocidade de resposta (ou ligá-lo quando `-Thinking` é
    informado);
  - invocar o binário `claude` repassando os argumentos restantes intactos e restaurando o ambiente anterior ao sair.

  @package redline
  @llmdoc Não usa `[CmdletBinding()]` nem `param(...)` para impedir que o PowerShell capture flags curtas do `claude`
          (como `-p`, `-r`, `-c`, `-d`, `-v`) por prefixo de nome ou parâmetros comuns (`-PipelineVariable`, `-Debug`,
          `-Verbose`). Altera variáveis de ambiente somente na sessão atual do processo, restaurando os valores
          anteriores no `finally`. Textos para a pessoa e opções públicas em inglês; identificadores internos em pt-BR.
#>
$ErrorActionPreference = 'Stop'

$modelo = 'Mistral5-Flash-422B'
$endereco = 'http://127.0.0.1:8080'
$contextoMaximo = 262144
$contextoExplicito = $false
$raciocinio = $false
$argumentosRestantes = New-Object System.Collections.Generic.List[string]

function Converter-InteiroContexto([string]$textoBruto) {
  <#
    @param textoBruto Valor textual informado em `-ContextTokens`.
    @return int Inteiro validado na faixa `[4096, 1048576]`.
    @throws RuntimeException Se o valor não for inteiro ou estiver fora de `[4096, 1048576]`.
    @llmdoc Validação fail-loud equivalente a `[ValidateRange(4096, 1048576)]` sem usar `param(...)`.
  #>
  $numero = 0
  if (-not [int]::TryParse($textoBruto, [ref]$numero) -or $numero -lt 4096 -or $numero -gt 1048576) {
    throw "REDLINE claude-wrapper.ps1: -ContextTokens requires an integer between 4096 and 1048576, got '$textoBruto'."
  }
  return $numero
}

function Converter-BooleanoThinking($valorBruto) {
  <#
    @param valorBruto Valor associado a `-Thinking:<val>` ou `--thinking=<val>`.
    @return bool Estado booleano de ativação do modo thinking.
    @throws RuntimeException Se o valor não puder ser interpretado como booleano.
    @llmdoc Aceita `$true`/`$false`, `true`/`false` e `1`/`0`.
  #>
  if ($valorBruto -is [bool]) {
    return [bool]$valorBruto
  }
  $texto = ([string]$valorBruto).Trim().ToLowerInvariant()
  if ($texto -in @('1', 'true', '$true')) {
    return $true
  }
  if ($texto -in @('0', 'false', '$false')) {
    return $false
  }
  throw "REDLINE claude-wrapper.ps1: -Thinking expects no value or true/false/1/0, got '$valorBruto'."
}

function Detectar-ContextoServidor([string]$urlBase, [string]$idModelo) {
  <#
    @param urlBase URL base do servidor REDLINE (ex.: `http://127.0.0.1:8080`).
    @param idModelo ID do modelo selecionado.
    @return int|null Inteiro validado em `[4096, 1048576]` ou `$null` se indisponível/offline.
    @llmdoc Sonda `/api/state` (e `/v1/models` se necessário) com timeout de 1s; falha silenciosamente para
            manter o padrão seguro `262144` quando o servidor estiver offline.
  #>
  $base = $urlBase.TrimEnd('/')
  foreach ($candidato in @("$base/api/state", "$base/v1/models")) {
    try {
      $resp = Invoke-RestMethod -Uri $candidato -TimeoutSec 1 -ErrorAction Stop
      if ($null -eq $resp) { continue }
      $bruto = $null
      if ($candidato.EndsWith('/api/state')) {
        $modeloResp = if ($resp.PSObject.Properties['model']) { $resp.model } else { $null }
        $modeloAtivo = if ($resp.PSObject.Properties['active_model']) { $resp.active_model } else { $null }
        $modeloAtivoId = if ($null -ne $modeloAtivo -and $modeloAtivo.PSObject.Properties['id']) { $modeloAtivo.id } else { $null }
        if ($modeloResp -eq $idModelo -or $modeloAtivoId -eq $idModelo) {
          if ($resp.PSObject.Properties['max_context'] -and $null -ne $resp.max_context) {
            $bruto = $resp.max_context
          } elseif ($resp.PSObject.Properties['maximum_context'] -and $null -ne $resp.maximum_context) {
            $bruto = $resp.maximum_context
          } elseif ($null -ne $modeloAtivo -and $modeloAtivo.PSObject.Properties['max_context'] -and $null -ne $modeloAtivo.max_context) {
            $bruto = $modeloAtivo.max_context
          } elseif ($null -ne $modeloAtivo -and $modeloAtivo.PSObject.Properties['maximum_context'] -and $null -ne $modeloAtivo.maximum_context) {
            $bruto = $modeloAtivo.maximum_context
          }
        }
      } elseif ($resp.PSObject.Properties['data'] -and $null -ne $resp.data) {
        foreach ($item in $resp.data) {
          if ($null -ne $item -and $item.PSObject.Properties['id'] -and $item.id -eq $idModelo) {
            if ($item.PSObject.Properties['max_context'] -and $null -ne $item.max_context) {
              $bruto = $item.max_context
            } elseif ($item.PSObject.Properties['maximum_context'] -and $null -ne $item.maximum_context) {
              $bruto = $item.maximum_context
            }
            break
          }
        }
      }
      if ($null -ne $bruto -and $bruto -isnot [bool]) {
        $num = 0
        if ([int]::TryParse([string]$bruto, [ref]$num) -and $num -ge 4096 -and $num -le 1048576) {
          return $num
        }
      }
    } catch {
      # Servidor offline/timeout: mantém fallback seguro 262144.
    }
  }
  return $null
}

function Restaurar-SeparadorDuploHifen([object[]]$argumentosBrutos, [string]$linhaInvocacao) {
  <#
  .SYNOPSIS
    Recupera o separador `--` não citado consumido pelo parser do PowerShell antes de popular `$args`.
  .DESCRIPTION
    Quando um script sem bloco `param()` é chamado como `.\claude-wrapper.ps1 -p -- "--verbose"`,
    o próprio PowerShell consome o `--` antes de preencher `$args`. Esta função inspeciona os tokens
    da linha de invocação (`$MyInvocation.Line`) via `Parser::ParseInput` e reinjeta `'--'` na
    posição exata (sem duplicar se o usuário já passou `'--'` entre aspas).
    @llmdoc Garante paridade 1:1 de `--` com `claude-wrapper.sh` no Windows PowerShell 5.1 e PowerShell 7+.
  #>
  $lista = New-Object System.Collections.Generic.List[object]
  foreach ($item in $argumentosBrutos) {
    [void]$lista.Add($item)
  }
  foreach ($item in $argumentosBrutos) {
    if (($item -is [string]) -and ($item -ceq '--')) {
      return ,$lista.ToArray()
    }
  }
  if ([string]::IsNullOrWhiteSpace($linhaInvocacao)) {
    return ,$lista.ToArray()
  }
  try {
    $tokens = $null
    $erros = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseInput($linhaInvocacao, [ref]$tokens, [ref]$erros)
    if ($null -eq $ast -or ($null -ne $erros -and $erros.Count -gt 0)) {
      return ,$lista.ToArray()
    }
    $comandos = $ast.FindAll({
      param($n)
      ($n -is [System.Management.Automation.Language.CommandAst]) -and (
        ($n.GetCommandName() -imatch 'claude-wrapper\.ps1') -or
        ($n.CommandElements.Count -gt 0 -and
         ($n.CommandElements[0] -isnot [System.Management.Automation.Language.ScriptBlockExpressionAst]) -and
         $n.CommandElements[0].Extent.Text -imatch 'claude-wrapper\.ps1')
      )
    }, $true)
    if ($null -eq $comandos -or $comandos.Count -ne 1) {
      return ,$lista.ToArray()
    }
    $elementos = $comandos[0].CommandElements
    $posArg = 0
    for ($e = 1; $e -lt $elementos.Count; $e++) {
      $el = $elementos[$e]
      if ($el -is [System.Management.Automation.Language.VariableExpressionAst] -and $el.Splatted) {
        # Splat antes de `--` tem expansão de tamanho desconhecido: não reinjeta para não deslocar argumentos.
        return ,$lista.ToArray()
      }
      if ($el.Extent.Text -ceq '--') {
        $idxIns = [Math]::Min($posArg, $lista.Count)
        $lista.Insert($idxIns, '--')
        break
      }
      if ($el -is [System.Management.Automation.Language.CommandParameterAst] -and $null -ne $el.Argument) {
        $posArg += 2
      } else {
        $posArg++
      }
    }
  } catch {
    # Fallback seguro: preserva $args originais sem falhar.
  }
  return ,$lista.ToArray()
}

$argsEfetivos = Restaurar-SeparadorDuploHifen $args $MyInvocation.Line

for ($indice = 0; $indice -lt $argsEfetivos.Count; $indice++) {
  $atual = $argsEfetivos[$indice]
  if ($atual -isnot [string]) {
    $argumentosRestantes.Add([string]$atual)
    continue
  }
  if ($atual -ceq '--') {
    [void]$argumentosRestantes.Add('--')
    for ($resto = $indice + 1; $resto -lt $argsEfetivos.Count; $resto++) {
      $argumentosRestantes.Add([string]$argsEfetivos[$resto])
    }
    break
  }
  if ($atual -imatch '^(?:-Model|--model)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=' -or ($separador -eq ':' -and $capturado.Length -gt 0)) {
      $valorModelo = $capturado
    } elseif (($indice + 1) -lt $argsEfetivos.Count) {
      $indice++
      $valorModelo = [string]$argsEfetivos[$indice]
    } else {
      throw 'REDLINE claude-wrapper.ps1: -Model requires a non-empty model ID (e.g. Mistral5-Flash-422B, Qwen3.8-Flash-Next, or Qwen4-35B-A3B).'
    }
    if ([string]::IsNullOrWhiteSpace($valorModelo)) {
      throw 'REDLINE claude-wrapper.ps1: -Model requires a non-empty model ID.'
    }
    $modelo = $valorModelo
    continue
  }
  if ($atual -imatch '^(?:-Url|--url)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=' -or ($separador -eq ':' -and $capturado.Length -gt 0)) {
      $valorEndereco = $capturado
    } elseif (($indice + 1) -lt $argsEfetivos.Count) {
      $indice++
      $valorEndereco = [string]$argsEfetivos[$indice]
    } else {
      throw 'REDLINE claude-wrapper.ps1: -Url requires a non-empty server URL (e.g. http://127.0.0.1:8080).'
    }
    if ([string]::IsNullOrWhiteSpace($valorEndereco)) {
      throw 'REDLINE claude-wrapper.ps1: -Url requires a non-empty server URL.'
    }
    $endereco = $valorEndereco
    continue
  }
  if ($atual -imatch '^(?:-ContextTokens|--context-tokens)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=' -or ($separador -eq ':' -and $capturado.Length -gt 0)) {
      $textoContexto = $capturado
    } elseif (($indice + 1) -lt $argsEfetivos.Count) {
      $indice++
      $textoContexto = [string]$argsEfetivos[$indice]
    } else {
      throw 'REDLINE claude-wrapper.ps1: -ContextTokens requires an integer between 4096 and 1048576.'
    }
    $contextoMaximo = Converter-InteiroContexto $textoContexto
    $contextoExplicito = $true
    continue
  }
  if ($atual -imatch '^(?:-Thinking|--thinking)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=') {
      $raciocinio = Converter-BooleanoThinking $capturado
    } elseif ($separador -eq ':') {
      if ($capturado.Length -gt 0) {
        $raciocinio = Converter-BooleanoThinking $capturado
      } elseif (($indice + 1) -lt $argsEfetivos.Count) {
        $indice++
        $raciocinio = Converter-BooleanoThinking $argsEfetivos[$indice]
      } else {
        throw 'REDLINE claude-wrapper.ps1: -Thinking: requires true/false/1/0.'
      }
    } elseif (($indice + 1) -lt $argsEfetivos.Count -and ($argsEfetivos[$indice + 1] -is [bool])) {
      $indice++
      $raciocinio = [bool]$argsEfetivos[$indice]
    } else {
      $raciocinio = $true
    }
    continue
  }
  $argumentosRestantes.Add($atual)
}

if (-not $contextoExplicito) {
  $detectado = Detectar-ContextoServidor $endereco $modelo
  if ($null -ne $detectado) {
    $contextoMaximo = $detectado
  }
}

$comandoClaude = Get-Command claude -ErrorAction SilentlyContinue
if (-not $comandoClaude) {
  throw 'REDLINE claude-wrapper.ps1: Claude Code CLI ("claude") was not found in PATH. Install it first with: npm install -g @anthropic-ai/claude-code'
}

$chavesAmbiente = @(
  'CLAUDE_CODE_OAUTH_TOKEN',
  'ANTHROPIC_API_KEY',
  'CLAUDE_CODE_USE_BEDROCK',
  'CLAUDE_CODE_USE_VERTEX',
  'CLAUDE_CODE_USE_FOUNDRY',
  'ANTHROPIC_CUSTOM_HEADERS',
  'ANTHROPIC_BEDROCK_BASE_URL',
  'ANTHROPIC_VERTEX_BASE_URL',
  'ANTHROPIC_BASE_URL',
  'ANTHROPIC_AUTH_TOKEN',
  'ANTHROPIC_MODEL',
  'ANTHROPIC_SMALL_FAST_MODEL',
  'ANTHROPIC_DEFAULT_HAIKU_MODEL',
  'ANTHROPIC_DEFAULT_SONNET_MODEL',
  'ANTHROPIC_DEFAULT_OPUS_MODEL',
  'CLAUDE_CODE_SUBAGENT_MODEL',
  'CLAUDE_CODE_MAX_CONTEXT_TOKENS',
  'CLAUDE_CODE_AUTO_COMPACT_WINDOW',
  'CLAUDE_AUTOCOMPACT_PCT_OVERRIDE',
  'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC',
  'ENABLE_CLAUDEAI_MCP_SERVERS',
  'CLAUDE_CODE_AUTO_MODE_SERVER',
  'MAX_THINKING_TOKENS',
  'CLAUDE_CODE_DISABLE_THINKING'
)

$anterior = @{}
foreach ($chave in $chavesAmbiente) {
  $item = Get-Item -Path "Env:$chave" -ErrorAction SilentlyContinue
  $anterior[$chave] = if ($null -ne $item) { $item.Value } else { $null }
}

$codigoSaida = 0
try {
  foreach ($chaveLimpar in @(
    'CLAUDE_CODE_OAUTH_TOKEN',
    'ANTHROPIC_API_KEY',
    'CLAUDE_CODE_USE_BEDROCK',
    'CLAUDE_CODE_USE_VERTEX',
    'CLAUDE_CODE_USE_FOUNDRY',
    'ANTHROPIC_CUSTOM_HEADERS',
    'ANTHROPIC_BEDROCK_BASE_URL',
    'ANTHROPIC_VERTEX_BASE_URL'
  )) {
    Remove-Item -Path "Env:$chaveLimpar" -ErrorAction SilentlyContinue
  }

  $env:ANTHROPIC_BASE_URL = $endereco
  $env:ANTHROPIC_AUTH_TOKEN = 'redline'
  $env:ANTHROPIC_MODEL = $modelo
  $env:ANTHROPIC_SMALL_FAST_MODEL = $modelo
  $env:ANTHROPIC_DEFAULT_HAIKU_MODEL = $modelo
  $env:ANTHROPIC_DEFAULT_SONNET_MODEL = $modelo
  $env:ANTHROPIC_DEFAULT_OPUS_MODEL = $modelo
  $env:CLAUDE_CODE_SUBAGENT_MODEL = $modelo
  $env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = [string]$contextoMaximo
  $env:CLAUDE_CODE_AUTO_COMPACT_WINDOW = [string]$contextoMaximo
  $env:CLAUDE_AUTOCOMPACT_PCT_OVERRIDE = '80'
  $env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = '1'
  $env:ENABLE_CLAUDEAI_MCP_SERVERS = '0'
  $env:CLAUDE_CODE_AUTO_MODE_SERVER = '0'

  if ($raciocinio) {
    Remove-Item Env:MAX_THINKING_TOKENS -ErrorAction SilentlyContinue
    Remove-Item Env:CLAUDE_CODE_DISABLE_THINKING -ErrorAction SilentlyContinue
  } else {
    $env:MAX_THINKING_TOKENS = '0'
    $env:CLAUDE_CODE_DISABLE_THINKING = '1'
  }

  $binarioClaude = $comandoClaude.Source
  $listaRepasse = $argumentosRestantes.ToArray()
  if ($MyInvocation.ExpectingInput) {
    $input | & $binarioClaude --model $modelo @listaRepasse
  } else {
    & $binarioClaude --model $modelo @listaRepasse
  }
  $codigoSaida = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
} finally {
  foreach ($chave in $chavesAmbiente) {
    if ($null -eq $anterior[$chave]) {
      Remove-Item -Path "Env:$chave" -ErrorAction SilentlyContinue
    } else {
      Set-Item -Path "Env:$chave" -Value $anterior[$chave]
    }
  }
}

exit $codigoSaida
