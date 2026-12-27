param([string]$OutputPath = '')

$ErrorActionPreference = 'Stop'
$SourceDir = $PSScriptRoot
$BuildDir = Join-Path $SourceDir 'build\windows\x86_64'
if (-not $OutputPath) {
    $OutputPath = Join-Path $BuildDir 'openvino_bridge_native.dll'
}
$OutputPath = [System.IO.Path]::GetFullPath($OutputPath)
$prebuilt = $env:OPENVINO_BRIDGE_PREBUILT_NATIVE
if ($prebuilt) {
    if (-not (Test-Path -LiteralPath $prebuilt -PathType Leaf)) { throw "Missing packaged native DLL: $prebuilt" }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutputPath) | Out-Null
    if (-not [System.IO.Path]::GetFullPath($prebuilt).Equals($OutputPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        Copy-Item -LiteralPath $prebuilt -Destination $OutputPath -Force
    }
    $bytes = [System.IO.File]::ReadAllBytes($OutputPath)
    $peOffset = [System.BitConverter]::ToInt32($bytes, 0x3c)
    if ([System.BitConverter]::ToUInt16($bytes, $peOffset + 4) -ne 0x8664) { throw 'Packaged native DLL is not x64.' }
    Write-Host "Using packaged $OutputPath"
    return
}
$SourcePath = Join-Path $SourceDir 'native\openvino_bridge_native.cpp'
$ImportLibrary = Join-Path $BuildDir ('openvino_bridge_native.' + [guid]::NewGuid().ToString('N') + '.lib')

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw 'MSVC cl.exe is unavailable. Run this from a Visual Studio Developer PowerShell with the Windows SDK installed.'
}
$sdkHeaderReady = $false
foreach ($dir in ($env:INCLUDE -split ';')) {
    if ($dir -and (Test-Path -LiteralPath (Join-Path $dir.Trim('"') 'windows.h') -PathType Leaf)) {
        $sdkHeaderReady = $true
        break
    }
}
if (-not $sdkHeaderReady) {
    throw 'MSVC cannot resolve windows.h. Close this shell and open a new Visual Studio Developer PowerShell after the Windows SDK installation.'
}
if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
    throw "Native source is missing: $SourcePath"
}
New-Item -ItemType Directory -Force -Path $BuildDir, (Split-Path -Parent $OutputPath) | Out-Null
Push-Location $BuildDir
try {
    & cl.exe /nologo /std:c++17 /EHsc /O2 /LD /W4 "/Fo:$BuildDir\openvino_bridge_native.obj" `
        $SourcePath /link "/OUT:$OutputPath" "/IMPLIB:$ImportLibrary"
    if ($LASTEXITCODE -ne 0) { throw "Native extension build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
$bytes = [System.IO.File]::ReadAllBytes($OutputPath)
$peOffset = [System.BitConverter]::ToInt32($bytes, 0x3c)
$machine = [System.BitConverter]::ToUInt16($bytes, $peOffset + 4)
if ($machine -ne 0x8664) {
    throw ('Native extension is not x64 (PE machine 0x{0:X4}). Activate the x64 Visual Studio developer shell with -Arch amd64 and rebuild.' -f $machine)
}
Write-Host "Built $OutputPath"
