param(
    [ValidateSet('AudioSR','NoiseSuppression','MusicSeparation','Transcription','MusicGeneration')]
    [string[]]$Effects = @(),
    [string]$EffectList = '',
    [string]$AudacityExe = '',
    [string]$ExtensionRoot = '',
    [string]$ModelRoot = '',
    [string]$MusicModel = '',
    [string]$MusicDmlModel = '',
    [string]$WhisperModelRoot = '',
    [string]$NoiseModelList = 'deepfilternet3',
    [string]$AudioSrModelList = 'basic,speech',
    [string]$AudioSrPrecisionList = '',
    [string]$AudioSrFp32ModelDir = '',
    [string]$AudioSrFp16ModelDir = '',
    [string]$AudioSrDmlPython = '',
    [ValidateSet('Auto', 'Enable', 'Disable')][string]$WhisperSpeakerTurns = 'Auto',
    [ValidateSet('Base', 'Small', 'SmallEnglish', 'Medium', 'LargeV1', 'LargeV2', 'LargeV3')][string]$WhisperModel = 'Base',
    [string]$WhisperModelList = '',
    [string]$MusicGenModelRoot = '',
    [string]$FfmpegBin = '',
    [ValidateSet('Auto','Enable','Disable')][string]$MusicGenStereo = 'Auto',
    [ValidateSet('Auto','Enable','Disable')][string]$MusicGenAmdGpu = 'Auto',
    [ValidateSet('Auto','Enable','Disable')][string]$MusicGenIntelGpu = 'Auto',
    [string]$MusicGenGpuDecoderOnnx = '',
    [string]$SetupLogDir = '',
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$logDir = if ($SetupLogDir) { $SetupLogDir } else { Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge\setup-logs' }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ('setup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
Set-Content -LiteralPath $log -Value "Bridge setup started: $(Get-Date -Format o)" -Encoding UTF8
function Write-SetupLog([string]$Message) {
    for ($attempt = 1; $attempt -le 10; $attempt++) {
        try {
            Add-Content -LiteralPath $log -Value $Message -Encoding UTF8 -ErrorAction Stop
            return
        } catch {
            if ($attempt -eq 10) { throw }
            Start-Sleep -Milliseconds 100
        }
    }
}
function Tee-SetupLog {
    process {
        Write-SetupLog ([string]$_)
        $_
    }
}
function Get-SetupInput([string]$Message) {
    if ($env:OPENVINO_BRIDGE_UNATTENDED -eq '1') {
        throw "Unattended setup needs an explicit value: $Message"
    }
    return Read-Host $Message
}
trap {
    $message = "Bridge setup stopped before installation: $($_.Exception.Message)"
    Write-SetupLog $message
    Write-Host "$message`nSetup log: $log" -ForegroundColor Red
    exit 1
}

if (-not $AudacityExe) {
    $candidates = @()
    foreach ($root in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if ($root) { $candidates += (Join-Path $root 'Audacity 4\bin\Audacity4.exe') }
    }
    foreach ($hive in @('HKCU:', 'HKLM:')) {
        $key = "$hive\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\Audacity4.exe"
        try {
            $entry = Get-Item -LiteralPath $key -ErrorAction Stop
            if ($entry.GetValue('')) { $candidates += $entry.GetValue('') }
        } catch {
            Write-Verbose "Registry path unavailable: $key"
        }
    }
    foreach ($drive in (Get-PSDrive -PSProvider FileSystem)) {
        $candidates += (Join-Path $drive.Root 'Program Files\Audacity 4\bin\Audacity4.exe')
    }
    $AudacityExe = @($candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf -ErrorAction SilentlyContinue } | Select-Object -First 1)[0]
}
if (-not $AudacityExe -and -not $CheckOnly) {
    $AudacityExe = Get-SetupInput 'Full path to Audacity4.exe (the executable, not the bridge destination)'
}
if ($AudacityExe) {
    $AudacityExe = [System.IO.Path]::GetFullPath($AudacityExe.Trim('"'))
    if ((Split-Path -Leaf $AudacityExe) -ine 'Audacity4.exe' -or -not (Test-Path -LiteralPath $AudacityExe -PathType Leaf)) {
        throw "Select an existing Audacity4.exe: $AudacityExe"
    }
} elseif (-not $CheckOnly) {
    throw 'Audacity 4 was not found. Supply -AudacityExe with the path to Audacity4.exe.'
}
if (-not $ExtensionRoot) { $ExtensionRoot = Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions' }
$ExtensionRoot = [System.IO.Path]::GetFullPath($ExtensionRoot.Trim('"'))
if ((Split-Path -Leaf $ExtensionRoot) -ine 'extensions') {
    throw 'The Audacity 4 extension destination must be a directory named extensions.'
}
Write-Host "Audacity 4 executable: $AudacityExe"
Write-Host "Audacity 4 user extensions: $ExtensionRoot"
$native = Join-Path $PSScriptRoot 'build\windows\x86_64\openvino_bridge_native.dll'
if (-not (Test-Path -LiteralPath $native -PathType Leaf)) { throw "Packaged native library is missing: $native" }
if ($EffectList) { $Effects = @($EffectList -split ',' | ForEach-Object { $_.Trim() }) }
if (-not $Effects.Count) {
    if ($CheckOnly) { throw 'Pass -EffectList or -Effects for a noninteractive preflight.' }
    Write-Host 'Select effects: AudioSR, NoiseSuppression, MusicSeparation, Transcription, MusicGeneration'
    $answer = Get-SetupInput 'Comma-separated effects (default: AudioSR)'
    if (-not $answer) { $Effects = @('AudioSR') }
    else { $Effects = @($answer -split ',' | ForEach-Object { $_.Trim() }) }
}
foreach ($effect in $Effects) {
    if ($effect -notin @('AudioSR','NoiseSuppression','MusicSeparation','Transcription','MusicGeneration')) {
        throw "Unknown effect: $effect"
    }
}
Write-SetupLog "Selected effects: $($Effects -join ', ')"
if (-not $CheckOnly -and (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue)) {
    throw 'Close Audacity 4 before installing bridge effects.'
}
$defaultModelRoot = Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge\models'
if (-not $ModelRoot -and $MusicGenModelRoot -and $Effects -contains 'MusicGeneration') {
    $ModelRoot = Split-Path -Parent ([System.IO.Path]::GetFullPath($MusicGenModelRoot.Trim('"')))
}
if (-not $ModelRoot -and $WhisperModelRoot -and $Effects -contains 'Transcription') {
    $ModelRoot = $WhisperModelRoot
}
if (-not $ModelRoot -and ($Effects | Where-Object { $_ -in @('AudioSR','NoiseSuppression','MusicSeparation','Transcription','MusicGeneration') })) {
    $answer = if ($CheckOnly) { '' } else { Get-SetupInput "OpenVINO model root [$defaultModelRoot] (existing models are reused)" }
    $ModelRoot = if ($answer) { $answer } else { $defaultModelRoot }
}
if ($ModelRoot) { $ModelRoot = [System.IO.Path]::GetFullPath($ModelRoot.Trim('"')) }
if (-not $MusicGenModelRoot -and $Effects -contains 'MusicGeneration') {
    $MusicGenModelRoot = Join-Path $ModelRoot 'musicgen'
}
if ($MusicGenModelRoot -and $Effects -contains 'MusicGeneration' -and
    ([System.IO.Path]::GetFullPath($MusicGenModelRoot.Trim('"')) -ine (Join-Path $ModelRoot 'musicgen'))) {
    throw 'MusicGen model files must be in the musicgen subdirectory of the selected model root. Select its parent directory on the Model Location page.'
}
if (-not $WhisperModelRoot -and $Effects -contains 'Transcription') {
    $WhisperModelRoot = $ModelRoot
}
if ($WhisperModelRoot -and $Effects -contains 'Transcription' -and
    ([System.IO.Path]::GetFullPath($WhisperModelRoot.Trim('"')) -ine $ModelRoot)) {
    throw 'Whisper model files must be in the selected model root. Select that directory on the Model Location page.'
}

if (-not $CheckOnly) {
    Write-Output 'bridge_stage=Checking Microsoft Visual C++ runtime'
    & (Join-Path $PSScriptRoot 'package\ensure_windows_vc_runtime.ps1') -LogPath $log *>&1 | Tee-SetupLog
    if (-not $?) { throw 'The Microsoft Visual C++ runtime prerequisite could not be installed.' }
    Write-Output 'bridge_task_done=Visual C++ prerequisite'
    Write-Output 'bridge_stage=Preparing Python prerequisite'
    $pythonPrerequisite = Join-Path $PSScriptRoot 'package\ensure_windows_python.ps1'
    $bootstrapPython = & $pythonPrerequisite -LogPath $log
    if (-not $bootstrapPython -or -not (Test-Path -LiteralPath $bootstrapPython -PathType Leaf)) {
        throw 'The bundled Python prerequisite did not produce a runnable interpreter.'
    }
    $env:OPENVINO_BRIDGE_BOOTSTRAP_PYTHON = $bootstrapPython
    Write-SetupLog "Python prerequisite ready: $bootstrapPython"
    if ($Effects -contains 'AudioSR' -and -not $FfmpegBin) {
        $existingFfmpeg = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
        if ($existingFfmpeg) {
            $FfmpegBin = Split-Path -Parent $existingFfmpeg.Source
        } else {
            $FfmpegBin = Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge\tools'
            $ffmpegExe = Join-Path $FfmpegBin 'ffmpeg.exe'
            if (-not (Test-Path -LiteralPath $ffmpegExe -PathType Leaf)) {
                Write-Output 'bridge_stage=Installing FFmpeg prerequisite'
                & $bootstrapPython -m pip install --disable-pip-version-check --only-binary=:all: --no-deps 'imageio-ffmpeg==0.8.2' *>&1 | Tee-SetupLog
                if ($LASTEXITCODE -ne 0) { throw 'FFmpeg prerequisite download failed.' }
                $ffmpegSource = & $bootstrapPython -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'
                if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $ffmpegSource -PathType Leaf)) {
                    throw 'FFmpeg prerequisite wheel did not contain an executable.'
                }
                New-Item -ItemType Directory -Path $FfmpegBin -Force | Out-Null
                Copy-Item -LiteralPath $ffmpegSource -Destination $ffmpegExe -Force
            }
            & $ffmpegExe -version *> $null
            if ($LASTEXITCODE -ne 0) { throw 'FFmpeg prerequisite could not start.' }
            Write-Output 'bridge_task_done=FFmpeg prerequisite'
        }
    }
}

$modelAssets = [System.Collections.Generic.List[object]]::new()
function Add-ModelAsset([string]$Key, [string[]]$Required, [string]$Root = $ModelRoot) {
    $missing = @($Required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Root $_) -PathType Leaf) })
    if ($missing.Count) { $modelAssets.Add($Key) }
}
if ($Effects -contains 'AudioSR') {
    Add-ModelAsset 'audiosr-base' @('audiosr\mel_24000_cpu.raw')
    foreach ($name in @($AudioSrModelList -split ',' | Where-Object { $_ })) {
        Add-ModelAsset "audiosr-$name" @("audiosr\$name\ddpm.xml", "audiosr\$name\ddpm.bin")
    }
}
if ($Effects -contains 'NoiseSuppression') {
    if ($NoiseModelList -match 'deepfilternet2') { Add-ModelAsset 'noise-df2' @('deepfilternet2\enc.xml','deepfilternet2\erb_dec.xml','deepfilternet2\df_dec.xml') }
    if ($NoiseModelList -match 'deepfilternet3') { Add-ModelAsset 'noise-df3' @('deepfilternet3\enc.xml','deepfilternet3\erb_dec.xml','deepfilternet3\df_dec.xml') }
    if ($NoiseModelList -match 'denseunet') {
        Add-ModelAsset 'noise-denseunet-bin' @('noise-suppression-denseunet-ll-0001.bin')
        Add-ModelAsset 'noise-denseunet-xml' @('noise-suppression-denseunet-ll-0001.xml')
    }
}
if ($Effects -contains 'MusicSeparation' -and -not $MusicModel) {
    Add-ModelAsset 'musicsep-ir-bin' @('htdemucs_v4.bin')
    Add-ModelAsset 'musicsep-ir-xml' @('htdemucs_v4.xml')
}
if ($Effects -contains 'Transcription') {
    $whisperKeys = @{ Base='whisper-base'; Small='whisper-small'; SmallEnglish='whisper-small-english'; Medium='whisper-medium'; LargeV1='whisper-large-v1'; LargeV2='whisper-large-v2'; LargeV3='whisper-large-v3' }
    $whisperFiles = @{ Base='ggml-base.bin'; Small='ggml-small.bin'; SmallEnglish='ggml-small.en-tdrz.bin'; Medium='ggml-medium.bin'; LargeV1='ggml-large-v1.bin'; LargeV2='ggml-large-v2.bin'; LargeV3='ggml-large-v3.bin' }
    $selectedWhisperNames = if ($WhisperModelList) { $WhisperModelList -split ',' } else { @($WhisperModel) }
    foreach ($name in $selectedWhisperNames) {
        Add-ModelAsset $whisperKeys[$name] @($whisperFiles[$name]) $WhisperModelRoot
    }
}
if ($Effects -contains 'MusicGeneration') {
    Add-ModelAsset 'musicgen-shared' @('t5.xml','musicgen-small-tokenizer.xml','encodec_5s.xml','encodec_20s.xml') $MusicGenModelRoot
    Add-ModelAsset 'musicgen-mono' @('mono\musicgen_decoder_static.xml','mono\musicgen_decoder_static0_5s.xml') $MusicGenModelRoot
    if ($MusicGenStereo -eq 'Enable') {
        Add-ModelAsset 'musicgen-stereo' @('stereo\musicgen_decoder_static.xml','stereo\musicgen_decoder_static0_5s.xml') $MusicGenModelRoot
    }
}
if (-not $CheckOnly) {
    Write-Output "bridge_total_tasks=$($modelAssets.Count + $Effects.Count + 3)"
    Write-Output 'bridge_task_done=Python prerequisite'
    Write-Output 'bridge_stage=Downloading selected models'
}
if ($modelAssets.Count -and -not $CheckOnly) {
    $fetchArgs = @((Join-Path $PSScriptRoot 'fetch_models.py'), '--models', $ModelRoot, '--yes')
    foreach ($key in $modelAssets) { $fetchArgs += @('--model', $key) }
    Write-SetupLog "Downloading missing verified models: $($modelAssets -join ', ')"
    & $bootstrapPython @fetchArgs *>&1 | Tee-SetupLog
    if ($LASTEXITCODE -ne 0) { throw "Model download failed. See $log" }
} elseif ($modelAssets.Count) {
    Write-SetupLog "Missing selected model assets: $($modelAssets -join ', ')"
}
if (-not $ModelRoot -and -not $CheckOnly -and ($Effects -contains 'AudioSR' -or $Effects -contains 'NoiseSuppression')) {
    $ModelRoot = Get-SetupInput 'OpenVINO model root containing audiosr and deepfilternet3 (blank to reuse existing config)'
}
if (-not $FfmpegBin -and $Effects -contains 'AudioSR' -and
    -not (Test-Path -LiteralPath (Join-Path $ExtensionRoot 'openvino-bridge\bridge_config.json') -PathType Leaf) -and
    -not (Get-Command ffmpeg.exe -ErrorAction SilentlyContinue)) {
    $FfmpegBin = Get-SetupInput 'Directory containing ffmpeg.exe'
}
if (-not $MusicModel -and -not $ModelRoot -and -not $CheckOnly -and $Effects -contains 'MusicSeparation') {
    $ModelRoot = Get-SetupInput 'OpenVINO HTDemucs model root (blank to use a separate CPU ONNX model)'
}
if (-not $MusicModel -and -not $CheckOnly -and $Effects -contains 'MusicSeparation' -and
    (-not $ModelRoot -or
     -not (Test-Path -LiteralPath (Join-Path $ModelRoot 'htdemucs_v4.xml') -PathType Leaf) -or
     -not (Test-Path -LiteralPath (Join-Path $ModelRoot 'htdemucs_v4.bin') -PathType Leaf))) {
    $MusicModel = Get-SetupInput 'Full path to the htdemucs CPU ONNX model'
}
if (-not $WhisperModelRoot -and -not $CheckOnly -and $Effects -contains 'Transcription') {
    $WhisperModelRoot = Get-SetupInput 'Directory containing the selected GGML Whisper model'
}
if (-not $MusicGenModelRoot -and -not $CheckOnly -and $Effects -contains 'MusicGeneration') {
    $MusicGenModelRoot = Get-SetupInput 'MusicGen model root containing t5.xml (blank to discover from AudioSR config)'
}
if (-not $MusicGenGpuDecoderOnnx -and $Effects -contains 'MusicGeneration') {
    $priorMusicGen = Join-Path $ExtensionRoot 'openvino-bridge-music-generation\bridge_config.json'
    if (Test-Path -LiteralPath $priorMusicGen -PathType Leaf) {
        $MusicGenGpuDecoderOnnx = (Get-Content -LiteralPath $priorMusicGen -Raw | ConvertFrom-Json).music_generation.gpu.decoder_onnx
    }
    if (-not $MusicGenGpuDecoderOnnx -and -not $CheckOnly -and $MusicGenAmdGpu -eq 'Enable') {
        $MusicGenGpuDecoderOnnx = Get-SetupInput 'Optional validated stereo INT8 GPU decoder ONNX path (blank for CPU / Intel OpenVINO GPU)'
    }
}
$env:OPENVINO_BRIDGE_PREBUILT_NATIVE = $native
$arguments = @{ Effects = $Effects; CheckOnly = $CheckOnly; ExtensionRoot = $ExtensionRoot }
if ($ModelRoot) { $arguments.ModelRoot = $ModelRoot }
if ($FfmpegBin) { $arguments.FfmpegBin = $FfmpegBin }
if ($MusicModel) { $arguments.MusicCpuModel = $MusicModel }
if ($MusicDmlModel) { $arguments.MusicDmlModel = $MusicDmlModel }
if ($WhisperModelRoot) { $arguments.WhisperModelRoot = $WhisperModelRoot }
if ($MusicGenModelRoot) { $arguments.MusicGenModelRoot = $MusicGenModelRoot }
$arguments.MusicGenStereo = $MusicGenStereo
$arguments.AudioSrPrecisions = @($AudioSrPrecisionList -split ',' | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ })
$arguments.AudioSrModels = @($AudioSrModelList -split ',' | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ })
if ($AudioSrFp32ModelDir) { $arguments.AudioSrFp32ModelDir = $AudioSrFp32ModelDir }
if ($AudioSrFp16ModelDir) { $arguments.AudioSrFp16ModelDir = $AudioSrFp16ModelDir }
if ($AudioSrDmlPython) { $arguments.AudioSrDmlPython = $AudioSrDmlPython }
$arguments.WhisperSpeakerTurns = $WhisperSpeakerTurns
$arguments.WhisperModels = @($(if ($WhisperModelList) { $WhisperModelList -split ',' } else { @($WhisperModel) }) |
    ForEach-Object { $_.Trim() } | Where-Object { $_ })
$arguments.NoiseModels = @($NoiseModelList -split ',' | ForEach-Object { $_.Trim() } |
    Where-Object { $_ })
$arguments.MusicGenAmdGpu = $MusicGenAmdGpu
$arguments.MusicGenIntelGpu = $MusicGenIntelGpu
if ($MusicGenGpuDecoderOnnx) { $arguments.MusicGenGpuDecoderOnnx = $MusicGenGpuDecoderOnnx }
try {
    if (-not $CheckOnly) {
        Write-Output 'bridge_stage=Checking selected effects'
        $preflight = $arguments.Clone()
        $preflight.CheckOnly = $true
        & (Join-Path $PSScriptRoot 'install_bridge.ps1') @preflight *>&1 | Tee-SetupLog
        if (-not $?) { throw 'A selected effect failed preflight; no extension was changed.' }
        Write-Output 'bridge_task_done=Effect checks'
        Write-Output 'bridge_stage=Installing selected effects'
    }
    & (Join-Path $PSScriptRoot 'install_bridge.ps1') @arguments *>&1 | Tee-SetupLog
    if (-not $?) { throw 'Bridge setup failed.' }
    Write-Host "Setup log: $log"
} catch {
    $message = "Setup failed; see $log. $($_.ToString()) $($_.InvocationInfo.PositionMessage)"
    Write-SetupLog $message
    Write-Host $message -ForegroundColor Red
    exit 1
}
