# Windows PowerShell 5.1, interactive WinRM or an already-authorized test session.
param($ActiveSession,[Parameter(Mandatory)][string]$Work,[string]$Operation='run',[switch]$WaitForClient)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$env:PSModulePath="$PSHOME\Modules;$env:ProgramFiles\WindowsPowerShell\Modules"
Import-Module Microsoft.PowerShell.Security -ErrorAction Stop
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding($false)
$conf=Get-Content -LiteralPath (Join-Path (Split-Path -Parent $PSScriptRoot) '.somar\chat\profile.local.json') -Raw|ConvertFrom-Json
$session=$ActiveSession
$target=$null
$credential=$null
try {
    if (!$session) {
        $credential=Get-Credential -UserName $conf.user -Message "SOMAR Matrix Qwen 32B - Windows Server $($conf.server)"
        if(!$credential){throw 'Cancelado'}
        if($WaitForClient){
            # Never start WinRM if the chat was closed during the credential prompt.
            [IO.File]::WriteAllText((Join-Path $Work 'prompt.done'),'')
            if([Console]::ReadLine() -ne 'connect'){return}
        }
        $session=New-PSSession -ComputerName $conf.server -Credential $credential -Authentication Negotiate
        $credential.Password.Dispose()
        $credential=$null
    }
    if ($Operation -ne "run") {
        Invoke-Command -Session $session -ScriptBlock {
            [pscustomobject]@{
                freeMiB=[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)
                rules=@(Get-NetFirewallRule -DisplayName 'SOMAR-Mesh-*' -ErrorAction SilentlyContinue).Count
                listening=@(Get-NetTCPConnection -State Listen -LocalPort 49328 -ErrorAction SilentlyContinue).Count
                folders=@(Get-ChildItem -LiteralPath ([IO.Path]::GetTempPath()) -Filter 'somar-mesh-*' -Directory).Count
                cacheBytes=(Get-ChildItem -LiteralPath "$env:LOCALAPPDATA\SOMAR\weights" -File -ErrorAction SilentlyContinue|Measure-Object Length -Sum).Sum
            }|ConvertTo-Json -Compress
        }
        return
    }
    $file=Join-Path $Work 'mesh.zip'
    $digest=(Get-FileHash -LiteralPath $file).Hash
    $target=Invoke-Command -Session $session -ScriptBlock {
        $ErrorActionPreference='Stop'
        if((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 6700000){throw 'Memoria insuficiente no Windows Server.'}
        if(Get-NetTCPConnection -State Listen -LocalPort 49328 -ErrorAction SilentlyContinue){throw 'Porta ocupada.'}
        $global:MeshRoot=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
        $global:MeshDir=Join-Path $global:MeshRoot ('somar-mesh-'+[guid]::NewGuid().ToString('N'))
        (New-Item -ItemType Directory -Path $global:MeshDir -ErrorAction Stop).FullName
    }
    Copy-Item -LiteralPath $file -Destination $target -ToSession $session
    Invoke-Command -Session $session -ArgumentList $digest,$conf.server,$conf.local -ScriptBlock {
        param($Digest,$Server,$Client)
        $ErrorActionPreference='Stop'
        $ProgressPreference='SilentlyContinue'
        foreach($ip in @($Server,$Client)){if($ip -notmatch '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[0-1])\.)' -or ([IPAddress]$ip).ToString() -ne $ip){throw 'IP privado esperado.'}}
        $zip=Join-Path $global:MeshDir 'mesh.zip'
        if((Get-FileHash -LiteralPath $zip).Hash -ne $Digest){throw 'Falha no pacote'}
        Expand-Archive -LiteralPath $zip -DestinationPath $global:MeshDir
        $app=Join-Path $global:MeshDir 'python.exe'
        $dir=$global:MeshDir
        $name='SOMAR-Mesh-'+[guid]::NewGuid().ToString('N')
        $env:OMP_WAIT_POLICY='PASSIVE'
        $env:KMP_BLOCKTIME='0'
        $env:TMP=$env:TEMP=$dir
        $child=$null
        try {
            try {
                New-NetFirewallRule -Name $name -DisplayName $name -Direction Inbound -Action Allow -LocalAddress $Server -RemoteAddress $Client -Protocol TCP -LocalPort 49328 -Program $app -Profile Any -ErrorAction Stop |Out-Null
                $child=Start-Process -FilePath $app -WindowStyle Hidden -WorkingDirectory $dir -ArgumentList @('-B','-u','mesh_windows.py',$Server,$Client) -RedirectStandardOutput "$dir\events" -RedirectStandardError "$dir\err" -PassThru
                $started=Get-Date
                while(!(Test-Path -LiteralPath "$dir\paired") -and !$child.HasExited -and (Get-Date) -lt $started.AddSeconds(55)){Start-Sleep -Milliseconds 200}
                if(Test-Path -LiteralPath "$dir\paired"){
                    Write-Output 'PAIRED'
                    $child.WaitForExit()
                }
            } finally {
                if(Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue){Remove-NetFirewallRule -Name $name -ErrorAction Stop}
                if(Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue){throw 'Verifique regra temporaria.'}
                Write-Output 'FIREWALL_RESTORED'
            }
        } finally {
            if ($child -and !$child.HasExited){$child.Kill();$child.WaitForExit()}
            if(Test-Path -LiteralPath "$dir\err"){Get-Content -LiteralPath "$dir\err" -Tail 14}
            if(Test-Path -LiteralPath "$dir\events"){Get-Content -LiteralPath "$dir\events" -Tail 34}
        }
    }
} finally {
    if($credential){$credential.Password.Dispose()}
    if($session){
        try {
            if($target){
                Invoke-Command -Session $session -ArgumentList $target -ScriptBlock {
                    param($target)
                    $ErrorActionPreference="Stop"
                    $dir=Get-Item -LiteralPath $target
                    if($dir.FullName -ne $global:MeshDir -or $dir.Parent.FullName -ne $global:MeshRoot -or $dir.Name -notmatch '^somar-mesh-[0-9a-f]{32}$' -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) -or (Get-ChildItem -LiteralPath $target -Recurse -Attributes ReparsePoint)){throw 'Pasta inesperada.'}
                    $env:TMP=$env:TEMP=$global:MeshRoot
                    Remove-Item -LiteralPath $dir.FullName -Recurse -ErrorAction Stop
                    if(Test-Path -LiteralPath $target){throw 'Limpeza pendente.'}
                    Write-Output 'SERVER_CLEAN'
                }
            }
        } finally {if(!$ActiveSession){Remove-PSSession -Session $session}}
    }
}
