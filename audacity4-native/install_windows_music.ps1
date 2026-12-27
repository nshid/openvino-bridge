param(
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'),
    [string]$CpuModel = '',
    [string]$DmlModel = '',
    [string]$TorchPython = '',
    [string]$OpenVinoModelRoot = '',
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if (-not $PSBoundParameters.ContainsKey('DmlModel') -and -not $DmlModel) {
    $candidate = Join-Path $project 'trial-output\htdemucs_dml_convtranspose2d_full.onnx'
    if (Test-Path -LiteralPath $candidate -PathType Leaf) { $DmlModel = $candidate }
}
if (-not $TorchPython) { $TorchPython = Join-Path $RuntimeDir 'venv-noise-openvino\Scripts\python.exe' }
if (-not $OpenVinoModelRoot) {
    $audioSrConfig = Join-Path $ExtensionRoot 'openvino-bridge\bridge_config.json'
    if (Test-Path -LiteralPath $audioSrConfig -PathType Leaf) {
        $baseConfig = Get-Content -LiteralPath $audioSrConfig -Raw | ConvertFrom-Json
        if ($baseConfig.model_root) {
            foreach ($candidate in @($baseConfig.model_root, (Split-Path -Parent $baseConfig.model_root))) {
                if ((Test-Path -LiteralPath (Join-Path $candidate 'htdemucs_v4.xml') -PathType Leaf) -and
                    (Test-Path -LiteralPath (Join-Path $candidate 'htdemucs_v4.bin') -PathType Leaf)) {
                    $OpenVinoModelRoot = $candidate
                    break
                }
            }
        }
    }
}
$ortPython = Join-Path $RuntimeDir 'venv-music-onnx-dml\Scripts\python.exe'
$target = Join-Path $ExtensionRoot 'openvino-bridge-music-separation'
$nativeDll = Join-Path $PSScriptRoot 'build\windows\x86_64\openvino_bridge_native.dll'

$cpuOnnxReady = [bool]$CpuModel -and (Test-Path -LiteralPath $CpuModel -PathType Leaf)
if ($PSBoundParameters.ContainsKey('CpuModel') -and -not $cpuOnnxReady) { throw "Missing CPU ONNX model: $CpuModel" }
if ($DmlModel -and -not (Test-Path -LiteralPath $DmlModel -PathType Leaf)) { throw "Missing DirectML ONNX model: $DmlModel" }
$openVinoFilesReady = $OpenVinoModelRoot -and
    (Test-Path -LiteralPath (Join-Path $OpenVinoModelRoot 'htdemucs_v4.xml') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $OpenVinoModelRoot 'htdemucs_v4.bin') -PathType Leaf)
$useOpenVinoCpu = -not $cpuOnnxReady -and $openVinoFilesReady
if (-not $cpuOnnxReady -and -not $useOpenVinoCpu) {
    throw 'Music separation needs an HTDemucs CPU ONNX model or the OpenVINO XML/BIN model pair.'
}
if (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue) {
    if (-not $CheckOnly) { throw 'Close Audacity 4 before installing music separation.' }
}
$canBuild = [bool](Get-Command cl.exe -ErrorAction SilentlyContinue) -or [bool]$env:OPENVINO_BRIDGE_PREBUILT_NATIVE
$headerReady = $false
foreach ($dir in ($env:INCLUDE -split ';')) {
    if ($dir -and (Test-Path -LiteralPath (Join-Path $dir.Trim('"') 'windows.h') -PathType Leaf)) {
        $headerReady = $true
        break
    }
}
Write-Host "Target: $target"
Write-Host "CPU model: $CpuModel"
Write-Host "CPU backend: $(if ($useOpenVinoCpu) { 'OpenVINO' } else { 'ONNX Runtime' })"
Write-Host "DirectML model: $DmlModel"
Write-Host "Intel GPU OpenVINO model root: $OpenVinoModelRoot"
Write-Host "PyTorch Python: $TorchPython"
Write-Host "ONNX Runtime Python: $ortPython"
Write-Host "Native build or packaged DLL ready: $(($canBuild -and $headerReady) -or [bool]$env:OPENVINO_BRIDGE_PREBUILT_NATIVE)"
Write-Host "Visual Studio target architecture: $env:VSCMD_ARG_TGT_ARCH"
if ($CheckOnly) { return }
if (-not $env:OPENVINO_BRIDGE_PREBUILT_NATIVE -and (-not $canBuild -or -not $headerReady)) {
    throw 'Open a Visual Studio Developer PowerShell with the Windows SDK, then rerun the installer.'
}
if ($env:VSCMD_ARG_TGT_ARCH -and $env:VSCMD_ARG_TGT_ARCH -notin @('x64', 'amd64')) {
    throw 'Audacity 4 needs an x64 DLL. Activate the x64 Visual Studio developer shell with -Arch amd64, then rerun.'
}
& (Join-Path $PSScriptRoot 'build.ps1') -OutputPath $nativeDll
if (-not $?) { throw 'Music bridge native build failed.' }
$bytes = [System.IO.File]::ReadAllBytes($nativeDll)
if (-not [System.Text.Encoding]::ASCII.GetString($bytes).Contains('Invalid music separation run settings')) {
    throw 'Native DLL does not contain the music separation handoff.'
}

if (-not (Test-Path -LiteralPath $TorchPython -PathType Leaf)) {
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    & (Join-Path $PSScriptRoot 'package\create_windows_venv.ps1') -BasePython $env:OPENVINO_BRIDGE_BOOTSTRAP_PYTHON -Target (Split-Path -Parent (Split-Path -Parent $TorchPython))
    & $TorchPython -m pip install 'numpy==1.26.4'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install NumPy.' }
    & $TorchPython -m pip install 'torch==2.4.1' --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Could not install PyTorch.' }
}
& $TorchPython -c 'import numpy, torch'
if ($LASTEXITCODE -ne 0) { throw 'PyTorch environment is not runnable.' }
$openVinoReady = $false
if ($OpenVinoModelRoot) {
    foreach ($name in @('htdemucs_v4.xml', 'htdemucs_v4.bin')) {
        if (-not (Test-Path -LiteralPath (Join-Path $OpenVinoModelRoot $name) -PathType Leaf)) {
            throw "Missing Intel GPU OpenVINO model file: $name"
        }
    }
    & $TorchPython -c 'import openvino, torch, numpy' 2>$null
    $openVinoReady = $LASTEXITCODE -eq 0
    if (-not $openVinoReady -and $useOpenVinoCpu) {
        & $TorchPython -m pip install openvino
        if ($LASTEXITCODE -ne 0) { throw 'Could not install OpenVINO for CPU music separation.' }
        & $TorchPython -c 'import openvino, torch, numpy'
        $openVinoReady = $LASTEXITCODE -eq 0
    }
    if (-not $openVinoReady) {
        if ($PSBoundParameters.ContainsKey('OpenVinoModelRoot') -or $useOpenVinoCpu) {
            throw 'The selected Python needs OpenVINO for music separation.'
        }
        Write-Host 'Intel GPU route skipped: the selected Python has no OpenVINO.'
    }
}
if (($cpuOnnxReady -or $DmlModel) -and -not (Test-Path -LiteralPath $ortPython -PathType Leaf)) {
    & (Join-Path $PSScriptRoot 'package\create_windows_venv.ps1') -BasePython $env:OPENVINO_BRIDGE_BOOTSTRAP_PYTHON -Target (Split-Path -Parent (Split-Path -Parent $ortPython))
}
if ($cpuOnnxReady -or $DmlModel) {
    $ortPackage = if ($DmlModel) { 'onnxruntime-directml==1.24.4' } else { 'onnxruntime==1.24.4' }
    & $ortPython -m pip install 'numpy==1.26.4' $ortPackage
    if ($LASTEXITCODE -ne 0) { throw 'Could not install ONNX Runtime.' }
    & $ortPython -c "import onnxruntime as ort; assert 'CPUExecutionProvider' in ort.get_available_providers()"
    if ($LASTEXITCODE -ne 0) { throw 'ONNX Runtime CPU provider is unavailable.' }
    if ($DmlModel) {
        & $ortPython -c "import onnxruntime as ort; assert 'DmlExecutionProvider' in ort.get_available_providers()"
        if ($LASTEXITCODE -ne 0) { throw 'ONNX Runtime DirectML provider is unavailable.' }
    }
}

$extensions = [System.IO.Path]::GetFullPath($ExtensionRoot)
$target = [System.IO.Path]::GetFullPath($target)
$runtime = [System.IO.Path]::GetFullPath($RuntimeDir)
$withinExtensions = $extensions.TrimEnd('\') + '\'
if (-not $target.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Music extension target must stay in the Audacity extensions directory.'
}
New-Item -ItemType Directory -Force -Path $extensions,
    (Join-Path $runtime 'work\audacity4-jobs'),
    (Join-Path $runtime 'extension-backups') | Out-Null
$stage = Join-Path $extensions ('.openvino-bridge-music-stage-' + [guid]::NewGuid().ToString('N'))
$stage = [System.IO.Path]::GetFullPath($stage)
if (-not $stage.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Music extension stage must stay in the Audacity extensions directory.'
}
$backup = ''
try {
    foreach ($dir in @('effects','effects\music_separation','effects\noise_suppression',
                        'effects\audio_sr','platform\windows\x86_64')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $stage $dir) | Out-Null
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'manifest_music.json') -Destination (Join-Path $stage 'manifest.json')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'effects\music_separation.js') -Destination (Join-Path $stage 'effects')
    Copy-Item -LiteralPath $nativeDll -Destination (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    foreach ($name in @('ov_bridge.py','awake_clock.py','job_expiry.py','job_sleep_guard.py')) {
        Copy-Item -LiteralPath (Join-Path $project $name) -Destination $stage
    }
    Copy-Item -LiteralPath (Join-Path $project 'effects\music_separation\htdemucs_onnx_worker.py') -Destination (Join-Path $stage 'effects\music_separation')
    Copy-Item -LiteralPath (Join-Path $project 'effects\music_separation\htdemucs_worker.py') -Destination (Join-Path $stage 'effects\music_separation')
    Copy-Item -LiteralPath (Join-Path $project 'effects\noise_suppression\denseunet_noise_probe.py') -Destination (Join-Path $stage 'effects\noise_suppression')
    foreach ($name in @('audio_sr_float_wav.py','audio_sr_eta_history.py')) {
        Copy-Item -LiteralPath (Join-Path $project "effects\audio_sr\$name") -Destination (Join-Path $stage 'effects\audio_sr')
    }
    $musicConfig = @{
        music_separation = @{
            torch_python = [System.IO.Path]::GetFullPath($TorchPython)
            device = 'CPU'
            job_root = (Join-Path $runtime 'work\audacity4-jobs')
            prevent_sleep_during_job = $true
            max_job_duration_hours = 12
            window_timeout_seconds = 240
        }
    }
    if ($useOpenVinoCpu) {
        $musicConfig.music_separation.cpu_backend = 'openvino'
    } else {
        $musicConfig.music_separation.onnx_python_cpu = [System.IO.Path]::GetFullPath($ortPython)
        $musicConfig.music_separation.onnx_model_cpu = [System.IO.Path]::GetFullPath($CpuModel)
    }
    if ($DmlModel) {
        $musicConfig.music_separation.onnx_python_dml = [System.IO.Path]::GetFullPath($ortPython)
        $musicConfig.music_separation.onnx_model_dml = [System.IO.Path]::GetFullPath($DmlModel)
    }
    if ($openVinoReady) {
        $musicConfig.music_separation.openvino_python = [System.IO.Path]::GetFullPath($TorchPython)
        $musicConfig.music_separation.openvino_model_root = [System.IO.Path]::GetFullPath($OpenVinoModelRoot)
    }
    [System.IO.File]::WriteAllText((Join-Path $stage 'bridge_config.json'),
        (($musicConfig | ConvertTo-Json -Depth 6) + "`n"), [System.Text.UTF8Encoding]::new($false))
    & $TorchPython (Join-Path $project 'tests\test_native.py') (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    if ($LASTEXITCODE -ne 0) { throw 'Native ABI test failed.' }
    if (Test-Path -LiteralPath $target) {
        $backup = Join-Path $runtime ('extension-backups\openvino-bridge-music.backup-' + [guid]::NewGuid().ToString('N'))
        $backup = [System.IO.Path]::GetFullPath($backup)
        $withinBackups = ([System.IO.Path]::GetFullPath((Join-Path $runtime 'extension-backups'))).TrimEnd('\') + '\'
        if (-not $backup.StartsWith($withinBackups, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'Music extension backup must stay in the runtime backup directory.'
        }
        Move-Item -LiteralPath $target -Destination $backup
    }
    try { Move-Item -LiteralPath $stage -Destination $target }
    catch {
        if ($backup -and -not (Test-Path -LiteralPath $target)) {
            Move-Item -LiteralPath $backup -Destination $target
        }
        throw
    }
    Write-Host "Installed: $target"
    Write-Host 'Restart Windows Audacity 4, then select Effect > Extension > OpenVINO Music Separation.'
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
