param(
    [ValidateSet('windows','linux','ambos')][string]$Alvo = 'ambos',
    [string]$Pacotes,
    [string]$Nativo,
    [string]$Saida = $PSScriptRoot,
    [switch]$Testes
)
$ErrorActionPreference = 'Stop'
if ($Testes) {
    Push-Location -LiteralPath (Join-Path $PSScriptRoot 'gestor')
    try {
        & go test -v ./...
        if ($LASTEXITCODE -ne 0) { throw 'Falha nos testes do gestor' }
    } finally { Pop-Location }
    return
}
if (!$Nativo) { throw 'Informe -Nativo com a pasta gerada por gestor/compilar_motor.py' }
$parametros = @((Join-Path $PSScriptRoot 'gestor\build.py'), '--saida', $Saida, '--nativo', $Nativo)
if ($Pacotes) { $parametros += @('--pacotes', $Pacotes) }
if ($Alvo -ne 'ambos') { $parametros += @('--alvo', $Alvo) }
& python @parametros
if ($LASTEXITCODE -ne 0) { throw 'Falha ao gerar o pacote do Trio IA' }
