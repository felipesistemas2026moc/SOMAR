# Windows PowerShell 5.1. Credentials remain in the native prompt and this process.
param([string]$Address, [string]$User, [string]$Coordinator, [string]$Package, [string]$Digest)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$env:PSModulePath = "$PSHOME\Modules;$env:ProgramFiles\WindowsPowerShell\Modules"
Import-Module Microsoft.PowerShell.Security -ErrorAction Stop
$ProgressPreference = 'SilentlyContinue'
$session = $null
$target = $null
$credential = $null
try {
    $credential = Get-Credential -UserName $User -Message "SOMAR Qwen 32B - Windows Server $Address. Use somente esta janela para a senha."
    if (!$credential) { throw 'Autenticacao cancelada.' }
    $session = New-PSSession -ComputerName $Address -Credential $credential -Authentication Negotiate
    $credential.Password.Dispose()
    $credential = $null
    $target = Invoke-Command -Session $session -ScriptBlock {
        if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 6400000) {
            throw 'Pouca RAM disponivel no Windows Server.'
        }
        $global:SomarBase = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
        $global:SomarDir = Join-Path $global:SomarBase ('somar-chat-'+[guid]::NewGuid().ToString('N'))
        (New-Item -ItemType Directory -Path $global:SomarDir -ErrorAction Stop).FullName
    }
    Copy-Item -LiteralPath $Package -Destination $target -ToSession $session
    Invoke-Command -Session $session -ArgumentList $Digest -ScriptBlock {
        param($Expected)
        $ErrorActionPreference = 'Stop'
        $ProgressPreference = 'SilentlyContinue'
        $archive = Join-Path $global:SomarDir 'node.zip'
        if ((Get-FileHash -LiteralPath $archive).Hash -ne $Expected) { throw 'Pacote inconsistente.' }
        Expand-Archive -LiteralPath $archive -DestinationPath $global:SomarDir
    }
    [Console]::WriteLine('SERVER_READY')
    if ([Console]::ReadLine() -ne 'CONNECT') { throw 'Conexao cancelada.' }
    Invoke-Command -Session $session -ArgumentList $Coordinator -ScriptBlock {
        param($HostIP)
        $ErrorActionPreference = 'Stop'
        Set-Location -LiteralPath $global:SomarDir
        $env:TMP=$env:TEMP=$global:SomarDir
        try {
            $child=Start-Process -FilePath (Join-Path $global:SomarDir 'python.exe') -WindowStyle Hidden -WorkingDirectory $global:SomarDir -ArgumentList @('-B','-u','chat_engine.py','--motor','.','--worker',$HostIP,'--server') -RedirectStandardOutput (Join-Path $global:SomarDir 'worker.out') -RedirectStandardError (Join-Path $global:SomarDir 'worker.err') -Wait -PassThru
            if($child.ExitCode -ne 0) {throw 'O auxiliar do Windows Server foi interrompido.'}
        } finally {
            Set-Location -LiteralPath $global:SomarBase
        }
    }
} catch {
    [Console]::WriteLine('SERVER_ERROR '+$_.Exception.Message)
} finally {
    if ($credential) { $credential.Password.Dispose() }
    if ($session) {
        try {
            if($target) {
                Invoke-Command -Session $session -ArgumentList $target -ScriptBlock {
                    param($Expected)
                    $ErrorActionPreference='Stop'
                    $dir=Get-Item -LiteralPath $global:SomarDir
                    if ($dir.FullName -ne $Expected -or $dir.Parent.FullName -ne $global:SomarBase -or $dir.Name -notmatch '^somar-chat-[0-9a-f]{32}$' -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) -or (Get-ChildItem -LiteralPath $dir.FullName -Recurse -Attributes ReparsePoint)) { throw 'Diretorio inesperado.' }
                    Remove-Item -LiteralPath $dir.FullName -Recurse -ErrorAction Stop
                    if(Test-Path -LiteralPath $Expected) {throw 'Temporarios pendentes.'}
                }
            }
            [Console]::WriteLine('SERVER_CLEAN')
        } finally { Remove-PSSession -Session $session }
    } else {
        [Console]::WriteLine('SERVER_CLEAN')
    }
}
