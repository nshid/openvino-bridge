$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$tooling = Join-Path $project 'release\tooling'
$archive = Join-Path $tooling 'cpython-3.12.16-windows-portable.tar.gz'
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw "Download the portable Python archive first: $archive" }

$probe = Join-Path $tooling ('portable-bootstrap-smoke-' + [guid]::NewGuid().ToString('N'))
$safeRoot = [System.IO.Path]::GetFullPath($tooling).TrimEnd('\') + '\'
if (-not [System.IO.Path]::GetFullPath($probe).StartsWith($safeRoot, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'The bootstrap test path escaped the build tooling directory.'
}
$bin = Join-Path $probe 'bin'
$cache = Join-Path $probe 'OpenVINO-Bridge\prerequisites'
New-Item -ItemType Directory -Path $bin, $cache -Force | Out-Null
Copy-Item -LiteralPath $archive -Destination (Join-Path $cache 'cpython-3.12.16-windows-portable.tar.gz')

$oldPath = $env:PATH
$oldLocalAppData = $env:LOCALAPPDATA
try {
    $env:PATH = $bin
    $env:LOCALAPPDATA = $probe
    if (Get-Command tar.exe -ErrorAction SilentlyContinue) { throw 'The no-tar bootstrap test still sees tar.exe.' }
    $python = & (Join-Path $project 'audacity4-native\package\ensure_windows_python.ps1')
    if (-not $python.StartsWith($probe, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Bootstrap used a system interpreter instead of the portable one: $python"
    }
    $venv = Join-Path $probe 'venv-check'
    & $python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Portable Python could not create a virtual environment.' }
    & (Join-Path $venv 'Scripts\python.exe') -c 'import sys, pip; assert sys.version_info[:2] == (3, 12)'
    if ($LASTEXITCODE -ne 0) { throw 'Portable Python virtual environment could not import pip.' }
    Write-Host 'Portable Python bootstrap without tar.exe, venv, and pip: OK'
} finally {
    $env:PATH = $oldPath
    $env:LOCALAPPDATA = $oldLocalAppData
    if (Test-Path -LiteralPath $probe) { Remove-Item -LiteralPath $probe -Recurse -Force }
}
