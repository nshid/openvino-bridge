param(
    [ValidateSet('All', 'AudioSR', 'NoiseSuppression', 'MusicSeparation', 'Transcription', 'MusicGeneration')]
    [string[]]$Effects = @('All'),
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'),
    [string]$ModelRoot = '',
    [string]$FfmpegBin = '',
    [ValidateSet('fp16', 'fp32')][string[]]$AudioSrPrecisions = @(),
    [ValidateSet('basic', 'speech')][string[]]$AudioSrModels = @('basic', 'speech'),
    [string]$AudioSrFp32ModelDir = '',
    [string]$AudioSrFp16ModelDir = '',
    [string]$AudioSrDmlPython = '',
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
    [ValidateSet('deepfilternet2', 'deepfilternet3', 'denseunet')]
    [string[]]$NoiseModels = @('deepfilternet3'),
    [ValidateSet('Auto', 'Enable', 'Disable')]
    [string]$WhisperSpeakerTurns = 'Auto',
    [ValidateSet('Base', 'Small', 'SmallEnglish', 'Medium', 'LargeV1', 'LargeV2', 'LargeV3')][string]$WhisperModel = 'Base',
    [ValidateSet('Base', 'Small', 'SmallEnglish', 'Medium', 'LargeV1', 'LargeV2', 'LargeV3')][string[]]$WhisperModels = @(),
    [string]$VsDevShell = '',
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$ordered = @('AudioSR', 'NoiseSuppression', 'MusicSeparation', 'Transcription', 'MusicGeneration')
if ($Effects -contains 'All') { $Effects = $ordered }
$selected = @($ordered | Where-Object { $Effects -contains $_ })
$base = Join-Path $ExtensionRoot 'openvino-bridge'
$baseConfig = Join-Path $base 'bridge_config.json'
if (-not (Test-Path -LiteralPath $baseConfig -PathType Leaf) -and
    ($selected -contains 'NoiseSuppression') -and -not ($selected -contains 'AudioSR') -and
    -not $ModelRoot) {
    throw 'Noise suppression needs a selected model root or an existing AudioSR model configuration.'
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
        $arguments = @{ ExtensionRoot = $ExtensionRoot; RuntimeDir = $RuntimeDir;
                        Precisions = $AudioSrPrecisions;
                        Models = $AudioSrModels;
                        Fp32ModelDir = $AudioSrFp32ModelDir;
                        Fp16ModelDir = $AudioSrFp16ModelDir;
                        DmlPython = $AudioSrDmlPython }
        if ($ModelRoot) { $arguments.ModelRoot = $ModelRoot }
        if ($FfmpegBin) { $arguments.FfmpegBin = $FfmpegBin }
        if ($CheckOnly) { $arguments.CheckOnly = $true }
        & (Join-Path $PSScriptRoot 'install_windows_audio_sr.ps1') @arguments
        if (-not $?) { throw 'AudioSR installer failed.' }
        if (-not $CheckOnly) { Write-Host 'bridge_task_done=AudioSR' }
        continue
    }
    switch ($effect) {
        'NoiseSuppression' {
            $arguments = @{ AudioSrExtension = $base; RuntimeDir = $RuntimeDir; NoiseModels = $NoiseModels }
            if ($ModelRoot) { $arguments.ModelRoot = $ModelRoot }
            if ($env:OPENVINO_BRIDGE_PREBUILT_NATIVE) {
                $arguments.NativeDll = $env:OPENVINO_BRIDGE_PREBUILT_NATIVE
            }
            $installer = Join-Path $PSScriptRoot 'install_windows_noise.ps1'
        }
        'MusicSeparation' {
            $arguments = @{ ExtensionRoot = $ExtensionRoot; RuntimeDir = $RuntimeDir }
            if ($MusicCpuModel) { $arguments.CpuModel = $MusicCpuModel }
            if ($MusicDmlModel) { $arguments.DmlModel = $MusicDmlModel }
            if ($ModelRoot -and
                (Test-Path -LiteralPath (Join-Path $ModelRoot 'htdemucs_v4.xml') -PathType Leaf) -and
                (Test-Path -LiteralPath (Join-Path $ModelRoot 'htdemucs_v4.bin') -PathType Leaf)) {
                $arguments.OpenVinoModelRoot = $ModelRoot
            }
            $installer = Join-Path $PSScriptRoot 'install_windows_music.ps1'
        }
        'Transcription' {
            $arguments = @{ ExtensionRoot = $ExtensionRoot; RuntimeDir = $RuntimeDir; SpeakerTurns = $WhisperSpeakerTurns;
                WhisperModels = $(if ($WhisperModels.Count) { $WhisperModels } else { @($WhisperModel) }) }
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
    if (-not $CheckOnly) { Write-Host "bridge_task_done=$effect" }
}
if ($CheckOnly) { Write-Host 'Bundle preflight completed. Check each reported model and build-tool status before installing.' }
else { Write-Host 'Bundle installation completed. Restart Audacity 4 and check the Effect and Generate extension menus.' }
