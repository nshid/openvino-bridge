param(
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'),
    [string]$ModelRoot = '',
    [string]$Python = '',
    [ValidateSet('Auto', 'Enable', 'Disable')]
    [string]$Stereo = 'Auto',
    [ValidateSet('Auto', 'Enable', 'Disable')]
    [string]$AmdGpu = 'Auto',
    [ValidateSet('Auto', 'Enable', 'Disable')]
    [string]$IntelGpu = 'Auto',
    [string]$GpuDecoderOnnx = '',
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$target = Join-Path $ExtensionRoot 'openvino-bridge-music-generation'
if (-not $ModelRoot) {
    $baseConfigPath = Join-Path $ExtensionRoot 'openvino-bridge\bridge_config.json'
    if (Test-Path -LiteralPath $baseConfigPath -PathType Leaf) {
        $baseConfig = Get-Content -LiteralPath $baseConfigPath -Raw | ConvertFrom-Json
        if ($baseConfig.model_root) {
            foreach ($candidate in @((Join-Path $baseConfig.model_root 'musicgen'),
                                     (Join-Path (Split-Path -Parent $baseConfig.model_root) 'musicgen'))) {
                if (Test-Path -LiteralPath (Join-Path $candidate 't5.xml') -PathType Leaf) {
                    $ModelRoot = $candidate
                    break
                }
            }
        }
    }
}
if (-not $Python) { $Python = Join-Path $RuntimeDir 'venv-musicgen\Scripts\python.exe' }
$nativeDll = Join-Path $PSScriptRoot 'build\windows\x86_64\openvino_bridge_native.dll'
$modelReady = $ModelRoot -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 't5.xml') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'musicgen-small-tokenizer.xml') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'mono\musicgen_decoder_static.xml') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'mono\musicgen_decoder_static0_5s.xml') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'encodec_encoder_5s.xml') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'encodec_encoder_combined_weights.bin') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'attention_mask_from_prepare_4d_causal_5s.raw') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'encodec_5s.xml') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ModelRoot 'encodec_20s.xml') -PathType Leaf)
$stereoReady = [bool]$modelReady
foreach ($file in @('stereo\enc_to_dec_proj.xml', 'stereo\embed_tokens.xml',
                   'stereo\lm_heads.xml', 'stereo\initial_cross_attn_kv_producer.xml',
                   'stereo\musicgen_decoder_static.xml', 'stereo\musicgen_decoder_static0_5s.xml',
                   'stereo\musicgen_decoder_combined_weights.bin',
                   'stereo\sinusoidal_positional_embedding_weights_2048_1024.raw')) {
    if (-not (Test-Path -LiteralPath (Join-Path $ModelRoot $file) -PathType Leaf)) { $stereoReady = $false }
}
if ($Stereo -eq 'Enable' -and -not $stereoReady) {
    throw 'Stereo was selected, but the native stereo MusicGen model assets are incomplete.'
}
$stereoEnabled = $stereoReady -and $Stereo -ne 'Disable'
$gpuModelReady = [bool]$GpuDecoderOnnx -and
    (Test-Path -LiteralPath $GpuDecoderOnnx -PathType Leaf) -and
    (Test-Path -LiteralPath ($GpuDecoderOnnx + '.data') -PathType Leaf)
if ($AmdGpu -eq 'Enable' -and (-not $stereoEnabled -or -not $gpuModelReady)) {
    throw 'AMD GPU requires enabled stereo and a validated INT8 ONNX decoder with external data.'
}
$gpuEnabled = $stereoEnabled -and $gpuModelReady -and $AmdGpu -ne 'Disable'
$canBuild = [bool](Get-Command cl.exe -ErrorAction SilentlyContinue) -or [bool]$env:OPENVINO_BRIDGE_PREBUILT_NATIVE
$headerReady = $false
foreach ($dir in ($env:INCLUDE -split ';')) {
    if ($dir -and (Test-Path -LiteralPath (Join-Path $dir.Trim('"') 'windows.h') -PathType Leaf)) {
        $headerReady = $true
        break
    }
}
$archReady = (-not $env:VSCMD_ARG_TGT_ARCH -or $env:VSCMD_ARG_TGT_ARCH -in @('x64', 'amd64'))
Write-Host "Target: $target"
Write-Host "MusicGen models: $ModelRoot"
Write-Host "Python: $Python"
Write-Host "Models ready: $modelReady"
Write-Host "Native stereo models ready: $stereoReady"
Write-Host "Stereo option: $Stereo; enabled in MusicGen: $stereoEnabled"
Write-Host "AMD GPU option: $AmdGpu; decoder ready: $gpuModelReady; enabled: $gpuEnabled"
Write-Host "Intel GPU option: $IntelGpu"
Write-Host "Native build or packaged DLL ready: $(($canBuild -and $headerReady -and $archReady) -or [bool]$env:OPENVINO_BRIDGE_PREBUILT_NATIVE)"
if (-not $modelReady) { throw 'Pass -ModelRoot to the directory with the MusicGen XML and binary models.' }
if ($CheckOnly) {
    $intelGpuProbe = ''
    if ($IntelGpu -ne 'Disable' -and (Test-Path -LiteralPath $Python -PathType Leaf)) {
        try {
            $intelGpuProbe = & $Python (Join-Path $PSScriptRoot 'probe_musicgen_openvino_gpu.py') --device 2>$null
            if ($LASTEXITCODE -ne 0) { $intelGpuProbe = '' }
        } catch { $intelGpuProbe = '' }
    }
    Write-Host "Intel OpenVINO GPU device: $(if ($intelGpuProbe) { $intelGpuProbe } else { 'none detected' })"
    # The bundle preflight runs before this effect's Python environment exists.
    # Check the requested GPU again after installing the compatible runtime.
    if ($IntelGpu -eq 'Enable' -and -not $intelGpuProbe) {
        Write-Host 'Intel GPU runtime validation will run after its Python environment is installed.'
    }
    return
}
if (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue) {
    throw 'Close Audacity 4 before installing MusicGen.'
}
if (-not $modelReady) { throw 'Pass -ModelRoot to the directory with the MusicGen XML and binary models.' }
if (-not $env:OPENVINO_BRIDGE_PREBUILT_NATIVE -and (-not $canBuild -or -not $headerReady -or -not $archReady)) {
    throw 'Open an x64 Visual Studio Developer PowerShell with the Windows SDK, then rerun.'
}
& (Join-Path $PSScriptRoot 'build.ps1') -OutputPath $nativeDll
if (-not $?) { throw 'MusicGen native build failed.' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    & (Join-Path $PSScriptRoot 'package\create_windows_venv.ps1') -BasePython $env:OPENVINO_BRIDGE_BOOTSTRAP_PYTHON -Target (Split-Path -Parent (Split-Path -Parent $Python))
}
function Invoke-MusicGenPip {
    param([string[]]$PipArguments)
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Python -m pip @PipArguments 2>&1 | ForEach-Object { Write-Host ([string]$_) }
        $pipExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorAction
    }
    if ($pipExit -ne 0) { throw "MusicGen pip command failed (exit $pipExit)." }
}
$intelAdapterPresent = $false
try {
    $intelAdapterPresent = [bool](Get-CimInstance Win32_VideoController -ErrorAction Stop |
        Where-Object { $_.Name -match 'Intel' } | Select-Object -First 1)
} catch { $intelAdapterPresent = $false }
$intelRuntime = $IntelGpu -eq 'Enable' -or ($IntelGpu -eq 'Auto' -and $intelAdapterPresent)
$openvinoVersion = if ($intelRuntime) { '2024.6.0' } else { '2026.4.1' }
$tokenizerVersion = if ($intelRuntime) { '2024.6.0.0' } else { '2026.4.1.0' }
$numpyRequirement = if ($intelRuntime) { 'numpy==1.26.4' } else { 'numpy>=1.26,<3' }
Write-Host "MusicGen OpenVINO runtime: $openvinoVersion (Intel GPU compatibility: $intelRuntime)"
Invoke-MusicGenPip -PipArguments @('install', "openvino==$openvinoVersion", "openvino-tokenizers==$tokenizerVersion", $numpyRequirement)
if ($gpuEnabled) {
    Invoke-MusicGenPip -PipArguments @('install', 'onnxruntime-directml==1.24.4')
    & $Python -c 'import onnxruntime as ort; assert "DmlExecutionProvider" in ort.get_available_providers()'
    if ($LASTEXITCODE -ne 0) { throw 'DirectML provider is unavailable in MusicGen Python.' }
}
$ovVersion = & $Python -c 'import openvino as ov, openvino_tokenizers; print(ov.__version__)'
if ($LASTEXITCODE -ne 0 -or $ovVersion -notlike "$openvinoVersion*") {
    throw "MusicGen requires OpenVINO $openvinoVersion and its matching tokenizer extension."
}
$openvinoGpuDevice = & $Python (Join-Path $PSScriptRoot 'probe_musicgen_openvino_gpu.py') --device
if ($LASTEXITCODE -ne 0) {
    throw 'Could not inspect available OpenVINO GPU devices.'
}
if ($IntelGpu -eq 'Enable' -and -not $openvinoGpuDevice) {
    throw 'Intel GPU was selected, but OpenVINO cannot see an Intel GPU.'
}
if ($IntelGpu -eq 'Disable') { $openvinoGpuDevice = '' }
Write-Host "Intel OpenVINO GPU device: $(if ($openvinoGpuDevice) { $openvinoGpuDevice } else { 'none' })"

$extensionPath = [System.IO.Path]::GetFullPath($ExtensionRoot)
$withinExtensions = $extensionPath.TrimEnd('\') + '\'
$target = [System.IO.Path]::GetFullPath($target)
if (-not $target.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'MusicGen target must stay within the Audacity extensions directory.'
}
$backupRoot = Join-Path $RuntimeDir 'extension-backups'
$jobRoot = Join-Path $RuntimeDir 'work\audacity4-jobs'
New-Item -ItemType Directory -Force -Path $extensionPath, $backupRoot, $jobRoot | Out-Null
$stage = Join-Path $extensionPath ('.openvino-bridge-musicgen-stage-' + [guid]::NewGuid().ToString('N'))
$backup = ''
try {
    foreach ($dir in @('effects', 'effects\music_generation', 'effects\audio_sr', 'platform\windows\x86_64')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $stage $dir) | Out-Null
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'manifest_music_generation.json') -Destination (Join-Path $stage 'manifest.json')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'effects\music_generation.js') -Destination (Join-Path $stage 'effects')
    Copy-Item -LiteralPath $nativeDll -Destination (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    foreach ($name in @('ov_bridge.py', 'awake_clock.py', 'job_expiry.py', 'job_sleep_guard.py')) {
        Copy-Item -LiteralPath (Join-Path $project $name) -Destination $stage
    }
    Copy-Item -LiteralPath (Join-Path $project 'effects\music_generation\musicgen_mono_worker.py') -Destination (Join-Path $stage 'effects\music_generation')
    foreach ($name in @('musicgen_dml_decoder.py', 'musicgen_windows_handoff.py',
                       'musicgen_seams.py')) {
        Copy-Item -LiteralPath (Join-Path $project "effects\music_generation\$name") -Destination (Join-Path $stage 'effects\music_generation')
    }
    foreach ($name in @('audio_sr_float_wav.py', 'audio_sr_eta_history.py')) {
        Copy-Item -LiteralPath (Join-Path $project "effects\audio_sr\$name") -Destination (Join-Path $stage 'effects\audio_sr')
    }
    $config = @{ music_generation = @{
        python = [System.IO.Path]::GetFullPath($Python)
        model_root = [System.IO.Path]::GetFullPath($ModelRoot)
        stereo_available = [bool]$stereoEnabled
        gpu_stereo_available = [bool]$gpuEnabled
        openvino_gpu_available = [bool]$openvinoGpuDevice
        openvino_gpu_device = [string]$openvinoGpuDevice
        gpu = @{ decoder_onnx = $(if ($gpuEnabled) { [System.IO.Path]::GetFullPath($GpuDecoderOnnx) } else { '' }); device_id = 0 }
        job_root = [System.IO.Path]::GetFullPath($jobRoot)
        prevent_sleep_during_job = $true
        max_job_duration_hours = 36
    }}
    [System.IO.File]::WriteAllText((Join-Path $stage 'bridge_config.json'),
        (($config | ConvertTo-Json -Depth 5) + "`n"), [System.Text.UTF8Encoding]::new($false))
    & $Python (Join-Path $project 'tests\test_native.py') (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    if ($LASTEXITCODE -ne 0) { throw 'Native ABI test failed.' }
    if (Test-Path -LiteralPath $target) {
        $backup = Join-Path $backupRoot ('openvino-bridge-musicgen.backup-' + [guid]::NewGuid().ToString('N'))
        Move-Item -LiteralPath $target -Destination $backup
    }
    try { Move-Item -LiteralPath $stage -Destination $target }
    catch {
        if ($backup -and -not (Test-Path -LiteralPath $target)) { Move-Item -LiteralPath $backup -Destination $target }
        throw
    }
    & (Join-Path $PSScriptRoot 'repair_windows_music_generation_registry.ps1') `
      -ExtensionRoot $extensionPath `
      -RegistryPath (Join-Path (Split-Path -Parent $extensionPath) 'known_audio_plugins.json')
    Write-Host "Installed: $target"
    Write-Host 'Restart Audacity 4, then select Generate > Extension > OpenVINO Bridge > OpenVINO Music Generation.'
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
