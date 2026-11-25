# Bounded diagnostic: require actual DirectML nodes for MusicGen's logits stage.
param([int[]]$DeviceIds = @(0, 1))

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions\openvino-bridge-music-separation\bridge_config.json'
$outputDir = Join-Path $project 'trial-output\musicgen-gpu-probe'
if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw 'Install the Windows Music Separation bridge to provide the tested DirectML Python runtime.'
}
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$python = $config.music_separation.onnx_python_dml
if (-not $python -or -not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'The configured Windows DirectML Python runtime is missing.'
}
foreach ($file in @('lm_heads.onnx', 'lm_reference.npz')) {
    if (-not (Test-Path -LiteralPath (Join-Path $outputDir $file) -PathType Leaf)) {
        throw "Missing saved MusicGen logits probe input: $file"
    }
}

$arguments = @((Join-Path $PSScriptRoot 'probe_musicgen_gpu.py'), 'directml',
               '--output-dir', $outputDir)
foreach ($id in $DeviceIds) {
    if ($id -lt 0) { throw 'DirectML adapter IDs must be nonnegative.' }
    $arguments += @('--device-id', [string]$id)
}
Write-Output 'Probing saved MusicGen logits on Windows DirectML; CPU fallback will fail.'
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "MusicGen DirectML logits probe failed (exit $LASTEXITCODE)." }
