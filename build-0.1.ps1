param([string]$ArquivoMotor, [switch]$Testes, [string]$ModeloTeste, [string]$Saida)
$ErrorActionPreference = 'Stop'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$stage = Join-Path ([IO.Path]::GetTempPath()) ('trio-build-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path "$stage\bin"
try {
    [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12
    if (!$ArquivoMotor) {
        $ArquivoMotor = Join-Path $stage 'cpu.zip'
        Invoke-WebRequest 'https://github.com/ggml-org/llama.cpp/releases/download/b13801/llama-b13801-bin-win-cpu-x64.zip' -UseBasicParsing -OutFile $ArquivoMotor
    }
    if ((Get-FileHash -LiteralPath $ArquivoMotor -Algorithm SHA256).Hash -ne '2623467740c065b615f2632c3a93070618eb891d316ddfc3dd1ebd5fb372f2e2') { throw 'Arquivo do motor divergente' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($ArquivoMotor)
    try {
        foreach ($f in $zip.Entries) {
            if ($f.Name -match '^(ggml.*\.dll|ggml-rpc-server\.exe|llama-server(-impl\.dll|\.exe)|llama(-common)?\.dll|mtmd\.dll|libomp\.dll|LICENSE-LLVM-OpenMP)$') {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($f,(Join-Path "$stage\bin" $f.Name))
            }
        }
    } finally { $zip.Dispose() }
    Copy-Item -LiteralPath "$PSScriptRoot\LICENSE-llama.cpp.txt" -Destination "$stage\bin"
    [IO.Compression.ZipFile]::CreateFromDirectory("$stage\bin","$stage\motor.zip")
    $options = @('/nologo','/optimize+','/codepage:65001','/platform:x64','/r:System.IO.Compression.dll','/r:System.Web.Extensions.dll','/r:System.Xaml.dll',"/r:$framework\WPF\WindowsBase.dll","/r:$framework\WPF\PresentationCore.dll","/r:$framework\WPF\PresentationFramework.dll","/resource:$stage\motor.zip,motor.zip")
    $sources = @(Get-ChildItem "$PSScriptRoot\src\*.cs" | ForEach-Object FullName)
    if (Test-Path "$PSScriptRoot\src\Main.xaml") {$options += "/resource:$PSScriptRoot\src\Main.xaml,Main.xaml"}
    if (Test-Path "$PSScriptRoot\src\Trio.ico") {$options += "/win32icon:$PSScriptRoot\src\Trio.ico"}
    if ($Testes) {
        & "$framework\csc.exe" @options /target:exe /main:Trio.Check "/out:$stage\Check.exe" @sources "$PSScriptRoot\tests\Check.cs"
        if ($LASTEXITCODE -ne 0) {throw 'Falha na compilacao dos testes'}
        & "$stage\Check.exe" $ModeloTeste
        if ($LASTEXITCODE -ne 0) {throw 'Testes falharam'}
    } else {
        if (!$Saida) { $Saida = Join-Path $PSScriptRoot 'TrioIA-0.1.exe' }
        & "$framework\csc.exe" @options /target:winexe /main:Trio.App "/out:$stage\TrioIA.exe" @sources
        if ($LASTEXITCODE -ne 0) {throw 'Falha na compilacao'}
        Copy-Item -LiteralPath "$stage\TrioIA.exe" -Destination $Saida -Force
        Get-FileHash -LiteralPath $Saida
    }
} finally {
    if ((Split-Path -Leaf $stage) -match '^trio-build-[0-9a-f]{32}$' -and (Split-Path -Parent $stage) -eq [IO.Path]::GetTempPath().TrimEnd('\')) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
