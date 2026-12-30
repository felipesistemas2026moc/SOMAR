# Ponte opcional para um servidor Windows que já aceita PowerShell Remoting.
# Não altera TrustedHosts, firewall, autenticação ou políticas de execução.
param(
    [Parameter(Mandatory=$true)][string]$Servidor,
    [Parameter(Mandatory=$true)][string]$Programa,
    [Parameter(Mandatory=$true)][string]$Modelo,
    [string]$Usuario
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ($Servidor -notmatch '^[a-zA-Z0-9][a-zA-Z0-9.-]*$' -or
    $Programa -notmatch '^[a-zA-Z]:\\(?:[^":<>|?*\r\n]+\\)?(?:TrioIA|SOMAR)\.exe$' -or
    $Modelo -notmatch '^[a-zA-Z]:\\[^":<>|?*\r\n]+\.gguf$') {
    throw 'Verifique servidor, SOMAR.exe e modelo GGUF.'
}

$abrirMotor = {
    param([string]$Binario, [string]$GGUF)
    if (!(Test-Path -LiteralPath $Binario -PathType Leaf) -or !(Test-Path -LiteralPath $GGUF -PathType Leaf)) {
        throw 'Instale o Trio IA e o GGUF nos caminhos indicados no servidor.'
    }
    $op = New-Object System.Diagnostics.ProcessStartInfo
    $op.FileName = $Binario
    $op.Arguments = 'fluxo --agente --modelo "' + $GGUF + '"'
    $op.UseShellExecute = $false
    $op.CreateNoWindow = $true
    $op.RedirectStandardInput = $true
    $op.RedirectStandardOutput = $true
    $op.RedirectStandardError = $true
    $global:TrioMotor = [System.Diagnostics.Process]::Start($op)
    $global:TrioDiagnostico = $global:TrioMotor.StandardError.ReadToEndAsync()
}

$transferir = {
    param([string]$Pedido, [int]$Tamanho)
    $bytes = [Convert]::FromBase64String($Pedido)
    $entrada = $global:TrioMotor.StandardInput.BaseStream
    $saida = $global:TrioMotor.StandardOutput.BaseStream
    $entrada.Write($bytes, 0, $bytes.Length)
    $entrada.Flush()
    if ($Tamanho -eq 0) {
        $linha = New-Object System.IO.MemoryStream
        do {
            $v = $saida.ReadByte()
            if ($v -lt 0 -or $linha.Length -ge 65536) { throw 'Falha ao iniciar o estágio remoto. Verifique o Python e o modelo.' }
            $linha.WriteByte($v)
        } until ($v -eq 10)
        return [Convert]::ToBase64String($linha.ToArray())
    }
    $dados = New-Object byte[] $Tamanho
    $lidos = 0
    while ($lidos -lt $Tamanho) {
        $n = $saida.Read($dados, $lidos, $Tamanho-$lidos)
        if ($n -eq 0) { throw 'Estágio WinRM interrompido.' }
        $lidos += $n
    }
    return [Convert]::ToBase64String($dados)
}

$fecharMotor = {
    if ($global:TrioMotor) {
        try { $global:TrioMotor.StandardInput.Close() } finally {
            if (!$global:TrioMotor.WaitForExit(15000)) { $global:TrioMotor.Kill() }
            $global:TrioMotor.Dispose()
        }
    }
}

$opcoes = @{ComputerName=$Servidor; Authentication='Negotiate'}
if ($Usuario) {
    $opcoes.Credential = Get-Credential -UserName $Usuario -Message ('SOMAR 0.9 - WinRM em ' + $Servidor)
    if (!$opcoes.Credential) { throw 'Autenticação cancelada.' }
}
$sessao = New-PSSession @opcoes
$opcoes.Clear()
try {
    Invoke-Command -Session $sessao -ScriptBlock $abrirMotor -ArgumentList $Programa,$Modelo
    $leitor = New-Object System.IO.BinaryReader ([Console]::OpenStandardInput())
    $escritor = [Console]::OpenStandardOutput()
    while ($true) {
        try { $tamanho = $leitor.ReadUInt32() } catch [System.IO.EndOfStreamException] { break }
        $resposta = $leitor.ReadUInt32()
        if ($tamanho -lt 1 -or $tamanho -gt 1048576 -or $resposta -gt 1048576) { throw 'Quadro WinRM fora dos limites.' }
        $buf = $leitor.ReadBytes($tamanho)
        if ($buf.Length -ne $tamanho) { throw 'Ativação truncada.' }
        $pedido = [Convert]::ToBase64String($buf)
        $texto = Invoke-Command -Session $sessao -ScriptBlock $transferir -ArgumentList $pedido,$resposta
        $dados = [Convert]::FromBase64String($texto)
        $escritor.Write($dados, 0, $dados.Length)
        $escritor.Flush()
    }
} finally {
    try { Invoke-Command -Session $sessao -ScriptBlock $fecharMotor -ErrorAction SilentlyContinue }
    finally { Remove-PSSession -Session $sessao }
}
