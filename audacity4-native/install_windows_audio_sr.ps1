param(
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'),
    [string]$ModelRoot = '',
    [string]$Python = '',
    [string]$FfmpegBin = '',
    [ValidateSet('fp16', 'fp32')][string[]]$Precisions = @(),
    [ValidateSet('basic', 'speech')][string[]]$Models = @('basic', 'speech'),
    [string]$Fp32ModelDir = '',
    [string]$Fp16ModelDir = '',
    [string]$DmlPython = '',
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$target = Join-Path $ExtensionRoot 'openvino-bridge'
$previous = Join-Path $target 'bridge_config.json'
$priorConfig = if (Test-Path -LiteralPath $previous -PathType Leaf) {
    Get-Content -LiteralPath $previous -Raw | ConvertFrom-Json
} else { $null }
$nativeDll = Join-Path $PSScriptRoot 'build\windows\x86_64\openvino_bridge_native.dll'
if ($env:OPENVINO_BRIDGE_PREBUILT_NATIVE) { $nativeDll = $env:OPENVINO_BRIDGE_PREBUILT_NATIVE }
if (-not $ModelRoot -and (Test-Path -LiteralPath $previous -PathType Leaf)) {
    $ModelRoot = (Get-Content -LiteralPath $previous -Raw | ConvertFrom-Json).model_root
}
if (-not $FfmpegBin -and (Test-Path -LiteralPath $previous -PathType Leaf)) {
    $FfmpegBin = (Get-Content -LiteralPath $previous -Raw | ConvertFrom-Json).ffmpeg_bin
}
if (-not $Python -and (Test-Path -LiteralPath $previous -PathType Leaf)) {
    $priorPython = (Get-Content -LiteralPath $previous -Raw | ConvertFrom-Json).super_resolution.openvino_python
    if ($priorPython -and (Test-Path -LiteralPath $priorPython -PathType Leaf)) { $Python = $priorPython }
}
if (-not $Python) { $Python = Join-Path $RuntimeDir 'venv-audiosr\Scripts\python.exe' }
if (-not $FfmpegBin) {
    $ffmpeg = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
    if ($ffmpeg) { $FfmpegBin = Split-Path -Parent $ffmpeg.Source }
}
if (-not $Models.Count) { throw 'Select at least one AudioSR model.' }
if ($Precisions.Count -and $Models -notcontains 'basic') {
    throw 'DirectML FP32/FP16 diffusion models require the Basic AudioSR model.'
}
$modelReady = [bool]$ModelRoot
$sharedModels = @('vae_feature_extract', 'post_quant_conv', 'audiosr_decoder', 'vocoder')
foreach ($name in $sharedModels) {
    foreach ($extension in @('xml', 'bin')) {
        if (-not $ModelRoot -or -not (Test-Path -LiteralPath (Join-Path $ModelRoot "audiosr\$name.$extension") -PathType Leaf)) {
            $modelReady = $false
        }
    }
}
if (-not $ModelRoot -or -not (Test-Path -LiteralPath (Join-Path $ModelRoot 'audiosr\mel_24000_cpu.raw') -PathType Leaf)) {
    $modelReady = $false
}
foreach ($variant in $Models) {
    foreach ($extension in @('xml', 'bin')) {
        if (-not $ModelRoot -or -not (Test-Path -LiteralPath (Join-Path $ModelRoot "audiosr\$variant\ddpm.$extension") -PathType Leaf)) {
            $modelReady = $false
        }
    }
}
$ffmpegReady = $FfmpegBin -and (Test-Path -LiteralPath (Join-Path $FfmpegBin 'ffmpeg.exe') -PathType Leaf)
$nativeReady = Test-Path -LiteralPath $nativeDll -PathType Leaf
$precisionDirs = @{ fp32 = $Fp32ModelDir; fp16 = $Fp16ModelDir }
foreach ($precision in $Precisions) {
    if (-not $precisionDirs[$precision] -and $priorConfig) {
        $precisionDirs[$precision] = $priorConfig.super_resolution.("ddpm_${precision}_model_dir")
    }
    if (-not $precisionDirs[$precision] -and -not $CheckOnly) {
        if ($env:OPENVINO_BRIDGE_UNATTENDED -eq '1') {
            throw "Selected $precision DirectML model needs its ddpm.onnx directory."
        }
        $precisionDirs[$precision] = Read-Host "Directory containing the $($precision.ToUpperInvariant()) DirectML ddpm.onnx and ddpm.onnx.data"
    }
}
if ($Precisions.Count -and -not $DmlPython -and $priorConfig) {
    $DmlPython = $priorConfig.super_resolution.ddpm_directml_python
}
if ($Precisions.Count -and -not $DmlPython -and -not $CheckOnly) {
    if ($env:OPENVINO_BRIDGE_UNATTENDED -eq '1') {
        throw 'Selected DirectML precision needs a Python environment with onnxruntime-directml.'
    }
    $DmlPython = Read-Host 'Full path to a Windows Python with onnxruntime-directml installed'
}
$precisionReady = $true
foreach ($precision in $Precisions) {
    $dir = $precisionDirs[$precision]
    $ready = $false
    if ($dir) {
        $ready = (Test-Path -LiteralPath (Join-Path $dir 'ddpm.onnx') -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $dir 'ddpm.onnx.data') -PathType Leaf)
    }
    Write-Host "AudioSR $($precision.ToUpperInvariant()) DirectML model: $dir; ready: $ready"
    if (-not $ready) { $precisionReady = $false }
}
$dmlReady = -not $Precisions.Count
if ($Precisions.Count -and $DmlPython -and (Test-Path -LiteralPath $DmlPython -PathType Leaf)) {
    try {
        & $DmlPython -c 'import onnxruntime as ort; assert "DmlExecutionProvider" in ort.get_available_providers()' 2>$null
        $dmlReady = $LASTEXITCODE -eq 0
    } catch { $dmlReady = $false }
}
if ($Precisions.Count) { Write-Host "AudioSR DirectML Python: $DmlPython; ready: $dmlReady" }
Write-Host "AudioSR models: $ModelRoot; ready: $modelReady"
Write-Host "AudioSR variants: $($Models -join ', ')"
Write-Host "FFmpeg: $FfmpegBin; ready: $ffmpegReady"
Write-Host "Native library: $nativeDll; ready: $nativeReady"
if (-not $modelReady) { throw 'Provide -ModelRoot with an audiosr model directory.' }
if (-not $ffmpegReady) { throw 'Install FFmpeg or pass -FfmpegBin with ffmpeg.exe.' }
if (-not $nativeReady) { throw 'The packaged x64 native DLL is missing.' }
if (-not $precisionReady) { throw 'A selected AudioSR precision model is missing ddpm.onnx or ddpm.onnx.data.' }
if (-not $dmlReady) { throw 'Selected AudioSR precision requires a Windows Python with onnxruntime-directml.' }
if ($CheckOnly) { return }
if (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue) { throw 'Close Audacity 4 before installation.' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    & (Join-Path $PSScriptRoot 'package\create_windows_venv.ps1') -BasePython $env:OPENVINO_BRIDGE_BOOTSTRAP_PYTHON -Target (Split-Path -Parent (Split-Path -Parent $Python))
}
$depsReady = $false
try {
    & $Python -c 'import numpy, openvino, torch, torchaudio' 2>$null
    $depsReady = $LASTEXITCODE -eq 0
} catch { $depsReady = $false }
if (-not $depsReady) {
    # In Windows PowerShell 5.1, pip notices on stderr become terminating
    # NativeCommandError records under Stop even when pip exits successfully.
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        Write-Host 'bridge_stage=Installing AudioSR OpenVINO dependencies'
        & $Python -m pip install 'numpy==1.26.4' openvino 2>&1 |
            ForEach-Object { Write-Host ([string]$_) }
        $pipExit = $LASTEXITCODE
        if ($pipExit -ne 0) { throw "Could not install AudioSR OpenVINO dependencies (pip exit $pipExit)." }
        Write-Host 'bridge_stage=Installing AudioSR PyTorch CPU dependencies'
        & $Python -m pip install 'torch==2.4.1' 'torchaudio==2.4.1' --index-url https://download.pytorch.org/whl/cpu 2>&1 |
            ForEach-Object { Write-Host ([string]$_) }
        $pipExit = $LASTEXITCODE
        if ($pipExit -ne 0) { throw "Could not install AudioSR PyTorch CPU dependencies (pip exit $pipExit)." }
    } finally {
        $ErrorActionPreference = $previousErrorAction
    }
}
New-Item -ItemType Directory -Force -Path $ExtensionRoot, (Join-Path $RuntimeDir 'extension-backups'), (Join-Path $RuntimeDir 'work\audacity4-jobs') | Out-Null
$stage = Join-Path $ExtensionRoot ('.openvino-bridge-stage-' + [guid]::NewGuid().ToString('N'))
$backup = $null
try {
    New-Item -ItemType Directory -Force -Path $stage, (Join-Path $stage 'effects'), (Join-Path $stage 'platform\windows\x86_64') | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'manifest.json') -Destination (Join-Path $stage 'manifest.json')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'effects\super_resolution.js') -Destination (Join-Path $stage 'effects')
    Copy-Item -LiteralPath $nativeDll -Destination (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    Copy-Item -Path (Join-Path $project 'effects\audio_sr\audio_sr_*.py') -Destination $stage
    Copy-Item -Path (Join-Path $project 'effects\audio_sr\linux_dml_*.py') -Destination $stage
    foreach ($name in @('patch_audiosr_groupnorm.py','openvino_device.py')) {
        Copy-Item -LiteralPath (Join-Path $project "effects\audio_sr\$name") -Destination $stage
    }
    foreach ($name in @('ov_bridge.py','awake_clock.py','job_expiry.py','job_sleep_guard.py',
                         'openvino_effect_assets.py','wsl_windows_offload.py','wsl_windows_job_host.py')) {
        Copy-Item -LiteralPath (Join-Path $project $name) -Destination $stage
    }
    if (Test-Path -LiteralPath $previous -PathType Leaf) {
        Copy-Item -LiteralPath $previous -Destination (Join-Path $stage 'bridge_config.json')
    } else {
        $config = @{
            model_root = [System.IO.Path]::GetFullPath($ModelRoot)
            ffmpeg_bin = [System.IO.Path]::GetFullPath($FfmpegBin)
            super_resolution = @{
                enabled = $true; backend = 'openvino'; device = 'CPU'
                openvino_python = [System.IO.Path]::GetFullPath($Python)
                steps = 50; guidance = 3.5; seed = 42; threads = 0
                job_root = [System.IO.Path]::GetFullPath((Join-Path $RuntimeDir 'work\audacity4-jobs'))
                prevent_sleep_during_job = $true; max_job_duration_hours = 12
            }
        }
        [System.IO.File]::WriteAllText((Join-Path $stage 'bridge_config.json'),
            (($config | ConvertTo-Json -Depth 6) + "`n"), [System.Text.UTF8Encoding]::new($false))
    }
    # An upgrade can reuse performance settings, but explicit setup paths must
    # replace paths copied from the previous installation.
    $configPath = Join-Path $stage 'bridge_config.json'
    $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    $config | Add-Member -NotePropertyName 'model_root' -NotePropertyValue ([System.IO.Path]::GetFullPath($ModelRoot)) -Force
    $config | Add-Member -NotePropertyName 'ffmpeg_bin' -NotePropertyValue ([System.IO.Path]::GetFullPath($FfmpegBin)) -Force
    $config.super_resolution | Add-Member -NotePropertyName 'openvino_python' -NotePropertyValue ([System.IO.Path]::GetFullPath($Python)) -Force
    [System.IO.File]::WriteAllText($configPath,
        (($config | ConvertTo-Json -Depth 12) + "`n"), [System.Text.UTF8Encoding]::new($false))
    if ($Precisions.Count) {
        $configPath = Join-Path $stage 'bridge_config.json'
        $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
        $sr = $config.super_resolution
        $preferred = if ($Precisions -contains 'fp32') { 'fp32' } else { 'fp16' }
        foreach ($precision in @('fp32', 'fp16')) {
            $value = if ($Precisions -contains $precision) {
                [System.IO.Path]::GetFullPath($precisionDirs[$precision])
            } else { '' }
            $sr | Add-Member -NotePropertyName "ddpm_${precision}_model_dir" -NotePropertyValue $value -Force
        }
        $sr | Add-Member -NotePropertyName 'ddpm_directml_experimental' -NotePropertyValue $true -Force
        $sr | Add-Member -NotePropertyName 'ddpm_directml_python' -NotePropertyValue ([System.IO.Path]::GetFullPath($DmlPython)) -Force
        $sr | Add-Member -NotePropertyName 'ddpm_directml_precision' -NotePropertyValue $preferred -Force
        $sr | Add-Member -NotePropertyName 'ddpm_directml_model_dir' -NotePropertyValue ([System.IO.Path]::GetFullPath($precisionDirs[$preferred])) -Force
        [System.IO.File]::WriteAllText($configPath,
            (($config | ConvertTo-Json -Depth 12) + "`n"), [System.Text.UTF8Encoding]::new($false))
    } else {
        $configPath = Join-Path $stage 'bridge_config.json'
        $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
        $sr = $config.super_resolution
        foreach ($name in @('ddpm_fp32_model_dir', 'ddpm_fp16_model_dir',
                            'ddpm_directml_model_dir', 'ddpm_directml_python')) {
            $sr | Add-Member -NotePropertyName $name -NotePropertyValue '' -Force
        }
        $sr | Add-Member -NotePropertyName 'ddpm_directml_experimental' -NotePropertyValue $false -Force
        [System.IO.File]::WriteAllText($configPath,
            (($config | ConvertTo-Json -Depth 12) + "`n"), [System.Text.UTF8Encoding]::new($false))
    }
    $configPath = Join-Path $stage 'bridge_config.json'
    $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    $config.super_resolution | Add-Member -NotePropertyName 'available_models' -NotePropertyValue @($Models) -Force
    [System.IO.File]::WriteAllText($configPath,
        (($config | ConvertTo-Json -Depth 12) + "`n"), [System.Text.UTF8Encoding]::new($false))
    & $Python (Join-Path $project 'tests\test_native.py') (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    if ($LASTEXITCODE -ne 0) { throw 'Native ABI test failed.' }
    if (Test-Path -LiteralPath $target) {
        $backup = Join-Path $RuntimeDir ('extension-backups\openvino-bridge.backup-' + [guid]::NewGuid().ToString('N'))
        Move-Item -LiteralPath $target -Destination $backup
    }
    try { Move-Item -LiteralPath $stage -Destination $target }
    catch {
        if ($backup -and -not (Test-Path -LiteralPath $target)) { Move-Item -LiteralPath $backup -Destination $target }
        throw
    }
    Write-Host "Installed: $target"
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
