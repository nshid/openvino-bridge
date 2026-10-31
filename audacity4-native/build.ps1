param([string]$OutputPath = '')

$ErrorActionPreference = 'Stop'
$SourceDir = $PSScriptRoot
$BuildDir = Join-Path $SourceDir 'build\windows\x86_64'
if (-not $OutputPath) {
    $OutputPath = Join-Path $BuildDir 'openvino_bridge_native.dll'
}
$OutputPath = [System.IO.Path]::GetFullPath($OutputPath)
$SourcePath = Join-Path $SourceDir 'native\openvino_bridge_native.cpp'

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw 'MSVC cl.exe is unavailable. Run this from a Visual Studio Developer PowerShell with the Windows SDK installed.'
}
if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
    throw "Native source is missing: $SourcePath"
}
New-Item -ItemType Directory -Force -Path $BuildDir, (Split-Path -Parent $OutputPath) | Out-Null
Push-Location $BuildDir
try {
    & cl.exe /nologo /std:c++17 /EHsc /O2 /LD /W4 "/Fo:$BuildDir\openvino_bridge_native.obj" `
        $SourcePath /link "/OUT:$OutputPath" "/IMPLIB:$BuildDir\openvino_bridge_native.lib"
    if ($LASTEXITCODE -ne 0) { throw "Native extension build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
Write-Host "Built $OutputPath"
