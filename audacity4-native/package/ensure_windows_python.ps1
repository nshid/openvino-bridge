param(
    [string]$LogPath = ''
)

$ErrorActionPreference = 'Stop'
$expectedHash = '1F2AB53880FC67EA323398C6388E05AF28ADDC99A8E389209F08A51FDFF4B149'
$url = 'https://github.com/astral-sh/python-build-standalone/releases/download/20261026/cpython-3.12.16%2B20261026-x86_64-pc-windows-msvc-install_only_stripped.tar.gz'
$bridgeRoot = Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'
$runtimeRoot = Join-Path $bridgeRoot 'python-3.12.16-portable'
$runtimePython = Join-Path $runtimeRoot 'python.exe'

function Test-BridgePython([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        & $Path -c 'import sys, pip, venv, ensurepip, ssl, hashlib; assert sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32' 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) { return $false }
        & $Path -m pip --version 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) { return $false }
        & $Path -m ensurepip --version 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

if (Test-BridgePython $runtimePython) { return $runtimePython }

$launcher = Get-Command py.exe -ErrorAction SilentlyContinue
if ($launcher) {
    try {
        $candidate = (& $launcher.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null | Select-Object -Last 1)
        if (Test-BridgePython $candidate) { return $candidate }
    } catch { }
}

$pythonOnPath = Get-Command python.exe -ErrorAction SilentlyContinue
if ($pythonOnPath -and (Test-BridgePython $pythonOnPath.Source)) { return $pythonOnPath.Source }

$tar = Get-Command tar.exe -ErrorAction SilentlyContinue
$prerequisites = Join-Path $bridgeRoot 'prerequisites'
New-Item -ItemType Directory -Path $prerequisites -Force | Out-Null
$archive = Join-Path $prerequisites 'cpython-3.12.16-windows-portable.tar.gz'
if ((-not (Test-Path -LiteralPath $archive -PathType Leaf)) -or
    (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedHash) {
    $pending = "$archive.download"
    if ($LogPath) { Add-Content -LiteralPath $LogPath -Value "Downloading portable Python 3.12: $url" }
    Write-Host 'Downloading the portable Python 3.12 prerequisite.'
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $pending -UseBasicParsing -TimeoutSec 600
        $actualHash = (Get-FileHash -LiteralPath $pending -Algorithm SHA256).Hash
        if ($actualHash -ne $expectedHash) { throw "Portable Python SHA-256 mismatch: $actualHash" }
        Move-Item -LiteralPath $pending -Destination $archive -Force
    } finally {
        if (Test-Path -LiteralPath $pending -PathType Leaf) { Remove-Item -LiteralPath $pending -Force }
    }
}

$stage = Join-Path $bridgeRoot ('python-stage-' + [guid]::NewGuid().ToString('N'))
$bridgePrefix = [System.IO.Path]::GetFullPath($bridgeRoot).TrimEnd('\') + '\'
if (-not [System.IO.Path]::GetFullPath($stage).StartsWith($bridgePrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Portable Python staging path escaped the bridge runtime directory.'
}
New-Item -ItemType Directory -Path $stage -Force | Out-Null
try {
    if ($LogPath) { Add-Content -LiteralPath $LogPath -Value "Extracting portable Python 3.12: $runtimeRoot" }
    Write-Host 'Preparing portable Python for the bridge.'
    if ($tar) {
        & $tar.Source -xzf $archive -C $stage
        if ($LASTEXITCODE -ne 0) { throw "Portable Python extraction failed (exit $LASTEXITCODE)." }
    } else {
        $managedExtractor = Join-Path $PSScriptRoot 'expand_tar_gz.ps1'
        if (-not (Test-Path -LiteralPath $managedExtractor -PathType Leaf)) { throw 'Portable Python extractor is missing from setup.' }
        & $managedExtractor -Archive $archive -Destination $stage | Out-Null
    }
    $extracted = Join-Path $stage 'python'
    if (-not (Test-BridgePython (Join-Path $extracted 'python.exe'))) {
        throw 'The extracted portable Python does not have usable pip and venv modules.'
    }
    if (Test-Path -LiteralPath $runtimeRoot) {
        Move-Item -LiteralPath $runtimeRoot -Destination ($runtimeRoot + '.invalid-' + [guid]::NewGuid().ToString('N'))
    }
    Move-Item -LiteralPath $extracted -Destination $runtimeRoot
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
if (-not (Test-BridgePython $runtimePython)) {
    throw "Portable Python is not runnable after extraction: $runtimePython"
}
return $runtimePython
