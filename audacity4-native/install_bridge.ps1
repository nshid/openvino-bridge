param(
    [ValidateSet('All', 'AudioSR', 'NoiseSuppression', 'MusicSeparation', 'Transcription', 'MusicGeneration')]
    [string[]]$Effects = @('All'),
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'),
    [string]$MusicGenModelRoot = '',
    [ValidateSet('Auto', 'Enable', 'Disable')]
    [string]$MusicGenStereo = 'Auto',
    [ValidateSet('Auto', 'Enable', 'Disable')]
    [string]$MusicGenAmdGpu = 'Auto',
    [ValidateSet('Auto', 'Enable', 'Disable')]
    [string]$MusicGenIntelGpu = 'Auto',
    [string]$MusicGenGpuDecoderOnnx = '',
    [string]$MusicCpuModel = '',
    [string]$MusicDmlModel = '',
    [string]$WhisperModelRoot = '',
    [string]$VsDevShell = '',
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$ordered = @('AudioSR', 'NoiseSuppression', 'MusicSeparation', 'Transcription', 'MusicGeneration')
if ($Effects -contains 'All') { $Effects = $ordered }
$selected = @($ordered | Where-Object { $Effects -contains $_ })
$base = Join-Path $ExtensionRoot 'openvino-bridge'
$baseConfig = Join-Path $base 'bridge_config.json'
if (-not (Test-Path -LiteralPath $baseConfig -PathType Leaf)) {
    throw "Install the Audacity 4 AudioSR bridge first; its configuration is missing: $baseConfig"
}
if ($VsDevShell) {
    if (-not (Test-Path -LiteralPath $VsDevShell -PathType Leaf)) { throw "Missing Visual Studio shell: $VsDevShell" }
    & $VsDevShell -Arch amd64 -HostArch amd64
}
if (-not $CheckOnly -and (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue)) {
    throw 'Close Audacity 4 before installing the bridge extensions.'
}
Write-Host "OpenVINO Bridge bundle: $($selected -join ', ')"
Write-Host "Existing AudioSR extension: $base"

foreach ($effect in $selected) {
    if ($effect -eq 'AudioSR') {
        Write-Host 'AudioSR: existing Windows extension preserved; this development bundle does not install it from scratch.'
        continue
    }
    switch ($effect) {
        'NoiseSuppression' {
            $arguments = @{ AudioSrExtension = $base; RuntimeDir = $RuntimeDir }
            $installer = Join-Path $PSScriptRoot 'install_windows_noise.ps1'
        }
        'MusicSeparation' {
            $arguments = @{ ExtensionRoot = $ExtensionRoot; RuntimeDir = $RuntimeDir }
            if ($MusicCpuModel) { $arguments.CpuModel = $MusicCpuModel }
            if ($MusicDmlModel) { $arguments.DmlModel = $MusicDmlModel }
            $installer = Join-Path $PSScriptRoot 'install_windows_music.ps1'
        }
        'Transcription' {
            $arguments = @{ ExtensionRoot = $ExtensionRoot; RuntimeDir = $RuntimeDir }
            if ($WhisperModelRoot) { $arguments.ModelRoot = $WhisperModelRoot }
            $installer = Join-Path $PSScriptRoot 'install_windows_transcription.ps1'
        }
        'MusicGeneration' {
            $arguments = @{ ExtensionRoot = $ExtensionRoot; RuntimeDir = $RuntimeDir;
                            Stereo = $MusicGenStereo; AmdGpu = $MusicGenAmdGpu;
                            IntelGpu = $MusicGenIntelGpu }
            if ($MusicGenModelRoot) { $arguments.ModelRoot = $MusicGenModelRoot }
            if ($MusicGenGpuDecoderOnnx) { $arguments.GpuDecoderOnnx = $MusicGenGpuDecoderOnnx }
            $installer = Join-Path $PSScriptRoot 'install_windows_music_generation.ps1'
        }
    }
    if ($CheckOnly) { $arguments.CheckOnly = $true }
    Write-Host "Checking $effect with $(Split-Path -Leaf $installer)"
    & $installer @arguments
    if (-not $?) { throw "$effect installer failed." }
}
if ($CheckOnly) { Write-Host 'Bundle preflight completed. Check each reported model and build-tool status before installing.' }
else { Write-Host 'Bundle installation completed. Restart Audacity 4 and check the Effect and Generate extension menus.' }
