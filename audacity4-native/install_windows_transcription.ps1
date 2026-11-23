param(
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'),
    [string]$ModelRoot = '',
    [string]$Python = '',
    [string]$SpeakerModel = '',
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$target = Join-Path $ExtensionRoot 'openvino-bridge-transcription'
$baseConfigPath = Join-Path $ExtensionRoot 'openvino-bridge\bridge_config.json'
if (-not $ModelRoot -and (Test-Path -LiteralPath $baseConfigPath -PathType Leaf)) {
    $baseConfig = Get-Content -LiteralPath $baseConfigPath -Raw | ConvertFrom-Json
    if ($baseConfig.model_root) {
        foreach ($candidate in @($baseConfig.model_root, (Split-Path -Parent $baseConfig.model_root))) {
            if (Test-Path -LiteralPath (Join-Path $candidate 'ggml-base.bin') -PathType Leaf) {
                $ModelRoot = $candidate
                break
            }
        }
    }
}
if (-not $Python) { $Python = Join-Path $RuntimeDir 'venv-transcription\Scripts\python.exe' }
if (-not $SpeakerModel) { $SpeakerModel = Join-Path $RuntimeDir 'models\transcription\voxceleb_resnet34.onnx' }
$nativeDll = Join-Path $PSScriptRoot 'build\windows\x86_64\openvino_bridge_native.dll'
$canBuild = [bool](Get-Command cl.exe -ErrorAction SilentlyContinue)
$targetArch = $env:VSCMD_ARG_TGT_ARCH
$targetArchReady = (-not $targetArch -or $targetArch -in @('x64', 'amd64'))
$headerReady = $false
foreach ($dir in ($env:INCLUDE -split ';')) {
    if ($dir -and (Test-Path -LiteralPath (Join-Path $dir.Trim('"') 'windows.h') -PathType Leaf)) {
        $headerReady = $true
        break
    }
}
Write-Host "Target: $target"
Write-Host "Whisper model root: $ModelRoot"
Write-Host "Python: $Python"
Write-Host "WeSpeaker model: $SpeakerModel"
Write-Host "Visual Studio target architecture: $(if ($targetArch) { $targetArch } else { 'not reported' })"
Write-Host "MSVC, Windows SDK, and x64 target ready: $($canBuild -and $headerReady -and $targetArchReady)"
$baseReady = $false
$speakerReady = $false
if ($ModelRoot) {
    $baseReady = Test-Path -LiteralPath (Join-Path $ModelRoot 'ggml-base.bin') -PathType Leaf
    $speakerReady = Test-Path -LiteralPath (Join-Path $ModelRoot 'ggml-small.en-tdrz.bin') -PathType Leaf
}
Write-Host "Base model ready: $baseReady"
Write-Host "Speaker-turn model ready: $speakerReady"
Write-Host "WeSpeaker model present: $(Test-Path -LiteralPath $SpeakerModel -PathType Leaf)"
if ($CheckOnly) { return }
if (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue) {
    throw 'Close Audacity 4 before installing transcription.'
}
if (-not $baseReady) {
    throw 'Set -ModelRoot to the directory with ggml-base.bin.'
}
if (-not $speakerReady) {
    throw 'The experimental speaker option needs ggml-small.en-tdrz.bin.'
}
if (-not $canBuild -or -not $headerReady) {
    throw 'Open an x64 Visual Studio Developer PowerShell with the Windows SDK, then rerun.'
}
if (-not $targetArchReady) {
    throw 'Activate the x64 Visual Studio developer shell with -Arch amd64.'
}
& (Join-Path $PSScriptRoot 'build.ps1') -OutputPath $nativeDll
if ($LASTEXITCODE -ne 0) { throw 'Transcription native build failed.' }
$bytes = [System.IO.File]::ReadAllBytes($nativeDll)
if (-not [System.Text.Encoding]::ASCII.GetString($bytes).Contains('Invalid transcription run settings')) {
    throw 'Native DLL lacks the transcription handoff.'
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    $basePython = (Get-Command python.exe -ErrorAction Stop).Source
    & $basePython -m venv (Split-Path -Parent (Split-Path -Parent $Python))
    if ($LASTEXITCODE -ne 0) { throw 'Could not create transcription Python environment.' }
}
& $Python -m pip install 'numpy==1.26.4' 'scipy==1.14.1' 'soundfile==0.13.1' 'onnxruntime==1.24.4' 'kaldi-native-fbank==1.23.3'
if ($LASTEXITCODE -ne 0) { throw 'Could not install transcription dependencies.' }
function Install-PortableWhisper {
    $previousCmakeArgs = $env:CMAKE_ARGS
    $previousParallel = $env:CMAKE_BUILD_PARALLEL_LEVEL
    $previousGenerator = $env:CMAKE_GENERATOR
    try {
        # The public wheel can contain instructions unsupported by older CPUs.
        # Disable native tuning and instruction sets beyond this portable baseline.
        $env:CMAKE_ARGS = '-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF'
        $env:CMAKE_BUILD_PARALLEL_LEVEL = '2'
        # pywhispercpp's Windows wheel repair expects Visual Studio's bin/Release layout.
        $env:CMAKE_GENERATOR = 'Visual Studio 17 2022'
        Write-Host 'Building CPU-compatible pywhispercpp from source (this can take several minutes).'
        & $Python -m pip install --no-deps --no-binary=pywhispercpp --no-cache-dir --force-reinstall 'pywhispercpp==1.5.1'
        if ($LASTEXITCODE -ne 0) { throw 'CPU-compatible pywhispercpp source build failed.' }
    } finally {
        $env:CMAKE_ARGS = $previousCmakeArgs
        $env:CMAKE_BUILD_PARALLEL_LEVEL = $previousParallel
        $env:CMAKE_GENERATOR = $previousGenerator
    }
}
$avx2 = & $Python -c 'import ctypes; print(int(bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))))'
if ($LASTEXITCODE -ne 0) { throw 'Could not determine Windows CPU instruction support.' }
$modelToTest = Join-Path $ModelRoot 'ggml-base.bin'
$smokeScript = Join-Path $PSScriptRoot 'smoke_whisper_model.py'
$portableMarker = Join-Path (Split-Path -Parent (Split-Path -Parent $Python)) 'pywhispercpp-portable-1.5.1.txt'
$portableReady = $false
if ($avx2.Trim() -eq '0') {
    $installedPackage = Join-Path (Split-Path -Parent (Split-Path -Parent $Python)) 'Lib\site-packages\pywhispercpp'
    if ((Test-Path -LiteralPath $portableMarker -PathType Leaf) -or
        (Test-Path -LiteralPath $installedPackage -PathType Container)) {
        & $Python $smokeScript $modelToTest
        $portableReady = $LASTEXITCODE -eq 0
    }
    if (-not $portableReady) { Install-PortableWhisper }
} else {
    & $Python -m pip install 'pywhispercpp==1.5.1'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install pywhispercpp.' }
}
& $Python -c 'import _pywhispercpp, numpy, scipy, soundfile, onnxruntime, kaldi_native_fbank; from pywhispercpp import model'
if ($LASTEXITCODE -ne 0) { throw 'Transcription Python environment is not runnable.' }
if (-not $portableReady) {
    & $Python $smokeScript $modelToTest
    $smokeExit = $LASTEXITCODE
    if ($smokeExit -eq -1073741795 -and $avx2.Trim() -ne '0') {
        Write-Host 'The Whisper wheel used an unsupported CPU instruction; rebuilding from source.'
        Install-PortableWhisper
        & $Python $smokeScript $modelToTest
        $smokeExit = $LASTEXITCODE
    }
    if ($smokeExit -ne 0) { throw "Whisper model-load smoke test failed ($smokeExit); the Audacity extension was not replaced." }
}
if ($avx2.Trim() -eq '0') {
    [System.IO.File]::WriteAllText($portableMarker, 'pywhispercpp 1.5.1; model load verified', [System.Text.UTF8Encoding]::new($false))
}
& $Python (Join-Path $PSScriptRoot 'download_wespeaker.py') $SpeakerModel
if ($LASTEXITCODE -ne 0) { throw 'Could not verify or download the WeSpeaker model.' }

$extensions = [System.IO.Path]::GetFullPath($ExtensionRoot)
$target = [System.IO.Path]::GetFullPath($target)
$withinExtensions = $extensions.TrimEnd('\') + '\'
if (-not $target.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Extension target must stay in the Audacity extensions directory.'
}
New-Item -ItemType Directory -Force -Path $extensions, (Join-Path $RuntimeDir 'work\audacity4-jobs'),
    (Join-Path $RuntimeDir 'extension-backups') | Out-Null
$stage = Join-Path $extensions ('.openvino-bridge-transcription-stage-' + [guid]::NewGuid().ToString('N'))
$stage = [System.IO.Path]::GetFullPath($stage)
if (-not $stage.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Extension stage must stay in the Audacity extensions directory.'
}
$backup = ''
try {
    foreach ($dir in @('effects', 'effects\transcription', 'platform\windows\x86_64')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $stage $dir) | Out-Null
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'manifest_transcription.json') -Destination (Join-Path $stage 'manifest.json')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'effects\transcription.js') -Destination (Join-Path $stage 'effects')
    Copy-Item -LiteralPath $nativeDll -Destination (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    foreach ($name in @('ov_bridge.py', 'awake_clock.py', 'job_expiry.py', 'job_sleep_guard.py')) {
        Copy-Item -LiteralPath (Join-Path $project $name) -Destination $stage
    }
    Copy-Item -LiteralPath (Join-Path $project 'effects\audio_sr\audio_sr_eta_history.py') -Destination $stage
    Copy-Item -LiteralPath (Join-Path $project 'effects\transcription\whisper_worker.py') -Destination (Join-Path $stage 'effects\transcription')
    Copy-Item -LiteralPath (Join-Path $project 'effects\transcription\speaker_matcher.py') -Destination (Join-Path $stage 'effects\transcription')
    $config = @{ transcription = @{
        python = [System.IO.Path]::GetFullPath($Python)
        model_root = [System.IO.Path]::GetFullPath($ModelRoot)
        speaker_embedding_model = [System.IO.Path]::GetFullPath($SpeakerModel)
        openvino_gpu = $false
        job_root = (Join-Path $RuntimeDir 'work\audacity4-jobs')
        prevent_sleep_during_job = $true
        max_job_duration_hours = 12
    } }
    [System.IO.File]::WriteAllText((Join-Path $stage 'bridge_config.json'),
        ($config | ConvertTo-Json -Depth 5), [System.Text.UTF8Encoding]::new($false))
    & $Python -m py_compile (Join-Path $stage 'ov_bridge.py') (Join-Path $stage 'effects\transcription\whisper_worker.py') (Join-Path $stage 'effects\transcription\speaker_matcher.py')
    if ($LASTEXITCODE -ne 0) { throw 'Transcription Python syntax check failed.' }
    if (Test-Path -LiteralPath $target) {
        $backup = Join-Path $RuntimeDir ('extension-backups\openvino-bridge-transcription.backup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + $PID)
        Move-Item -LiteralPath $target -Destination $backup
    }
    try { Move-Item -LiteralPath $stage -Destination $target }
    catch {
        if ($backup -and -not (Test-Path -LiteralPath $target)) { Move-Item -LiteralPath $backup -Destination $target }
        throw
    }
    Write-Host "Installed: $target"
    & (Join-Path $PSScriptRoot 'repair_windows_transcription_registry.ps1') -ExtensionRoot $extensions
    Write-Host 'Restart Windows Audacity 4, then select Effect > Extension > OpenVINO Bridge > OpenVINO Whisper Transcription.'
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
