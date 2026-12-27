param(
    [string]$AudioSrExtension = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions\openvino-bridge'),
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge'),
    [string]$NativeDll = '',
    [string]$ModelRoot = '',
    [string]$Python = '',
    [ValidateSet('deepfilternet2', 'deepfilternet3', 'denseunet')]
    [string[]]$NoiseModels = @('deepfilternet3'),
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$extensions = [System.IO.Path]::GetFullPath((Split-Path -Parent $AudioSrExtension))
$target = Join-Path $extensions 'openvino-bridge-noise-suppression'
$audioSrConfig = Join-Path $AudioSrExtension 'bridge_config.json'
if (Test-Path -LiteralPath $audioSrConfig -PathType Leaf) {
    $config = Get-Content -LiteralPath $audioSrConfig -Raw | ConvertFrom-Json
    if ($ModelRoot) { $config.model_root = $ModelRoot }
} elseif ($ModelRoot) {
    $config = [pscustomobject]@{ model_root = $ModelRoot; ffmpeg_bin = '' }
} else {
    throw 'Select a noise model root or install the AudioSR bridge first.'
}
$NoiseModels = @($NoiseModels | Select-Object -Unique)
if (-not $NoiseModels.Count) { throw 'Select at least one noise suppression model.' }
foreach ($variant in $NoiseModels) {
    if ($variant -eq 'denseunet') {
        $names = @('noise-suppression-denseunet-ll-0001')
        $folder = $config.model_root
    } else {
        $names = @('enc','erb_dec','df_dec')
        $folder = Join-Path $config.model_root $variant
    }
    foreach ($name in $names) {
        foreach ($suffix in @('.xml','.bin')) {
            $file = Join-Path $folder ($name + $suffix)
            if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing model: $file" }
        }
    }
}

if (-not $NativeDll) {
    $NativeDll = Join-Path $PSScriptRoot 'build\windows\x86_64\openvino_bridge_native.dll'
}
$nativeReady = Test-Path -LiteralPath $NativeDll -PathType Leaf
$sdkRoots = @()
if ($env:WindowsSdkDir) { $sdkRoots += $env:WindowsSdkDir }
foreach ($key in @('HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots',
                   'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots')) {
    if (Test-Path -LiteralPath $key) {
        $installed = Get-ItemProperty -LiteralPath $key
        foreach ($property in @('KitsRoot10', 'KitsRoot11')) {
            if ($installed.$property) { $sdkRoots += $installed.$property }
        }
    }
}
if (${env:ProgramFiles(x86)}) {
    $sdkRoots += Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10'
    $sdkRoots += Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\11'
}
$sdkRoot = $null
foreach ($root in ($sdkRoots | Select-Object -Unique)) {
    $header = Get-ChildItem -Path (Join-Path $root 'Include\*\um\windows.h') -ErrorAction SilentlyContinue |
        Select-Object -First 1
    $library = Get-ChildItem -Path (Join-Path $root 'Lib\*\um\x64\kernel32.lib') -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($header -and $library) { $sdkRoot = $root; break }
}
$includeReady = $false
foreach ($dir in ($env:INCLUDE -split ';')) {
    if ($dir -and (Test-Path -LiteralPath (Join-Path $dir.Trim('"') 'windows.h') -PathType Leaf)) {
        $includeReady = $true
        break
    }
}
$libraryReady = $false
foreach ($dir in ($env:LIB -split ';')) {
    if ($dir -and (Test-Path -LiteralPath (Join-Path $dir.Trim('"') 'kernel32.lib') -PathType Leaf)) {
        $libraryReady = $true
        break
    }
}
$sdkReady = [bool](Get-Command cl.exe -ErrorAction SilentlyContinue) -and
    [bool]$sdkRoot -and $includeReady -and $libraryReady

Write-Host "Audacity extension: $AudioSrExtension"
Write-Host "Noise extension target: $target"
Write-Host "Noise models: $($NoiseModels -join ', ')"
Write-Host "Runtime: $RuntimeDir"
Write-Host "Native DLL ready: $nativeReady"
Write-Host "Windows SDK root: $sdkRoot"
Write-Host "Compiler can resolve windows.h: $includeReady"
Write-Host "Linker can resolve kernel32.lib: $libraryReady"
Write-Host "Developer PowerShell build environment ready: $sdkReady"
if ($CheckOnly) { return }
if (-not $sdkReady -and -not $nativeReady) {
    throw 'Install the Windows SDK through Visual Studio Installer, then run this installer from a Developer PowerShell. The existing AudioSR DLL predates noise suppression.'
}

# Build the current native handoff when the toolchain is available. A supplied
# DLL is for machines that cannot build locally; it must support denoise jobs.
if (-not $PSBoundParameters.ContainsKey('NativeDll')) {
    if (-not $sdkReady) { throw 'The current source needs the Windows SDK to build its native DLL.' }
    & (Join-Path $PSScriptRoot 'build.ps1') -OutputPath $NativeDll
}
$dllBytes = [System.IO.File]::ReadAllBytes($NativeDll)
$dllAscii = [System.Text.Encoding]::ASCII.GetString($dllBytes)
$dllWide = [System.Text.Encoding]::Unicode.GetString($dllBytes)
if (-not $dllAscii.Contains('Invalid noise suppression device') -or -not $dllWide.Contains('denoise')) {
    throw 'The native DLL does not contain the noise suppression handoff.'
}

$venv = Join-Path $RuntimeDir 'venv-noise-openvino'
if (-not $Python) { $Python = Join-Path $venv 'Scripts\python.exe' }
$python = $Python
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    if ($PSBoundParameters.ContainsKey('Python')) { throw "Selected noise Python is missing: $python" }
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    & (Join-Path $PSScriptRoot 'package\create_windows_venv.ps1') -BasePython $env:OPENVINO_BRIDGE_BOOTSTRAP_PYTHON -Target $venv
}
$depsReady = $false
try {
    & $python -c 'import numpy, openvino, torch, torchaudio' 2>$null
    $depsReady = $LASTEXITCODE -eq 0
} catch { $depsReady = $false }
if (-not $depsReady) {
    # PowerShell 5.1 turns native stderr (including harmless pip notices) into
    # error records when the parent captures all streams. Check pip's exit code.
    $savedErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $python -m pip install 'numpy==1.26.4' openvino 2>&1 | ForEach-Object { Write-Output ([string]$_) }
        $pipExit = $LASTEXITCODE
        if ($pipExit -ne 0) { throw 'Could not install OpenVINO dependencies.' }
        & $python -m pip install 'torch==2.4.1' 'torchaudio==2.4.1' --index-url https://download.pytorch.org/whl/cpu 2>&1 | ForEach-Object { Write-Output ([string]$_) }
        $pipExit = $LASTEXITCODE
        if ($pipExit -ne 0) { throw 'Could not install PyTorch CPU dependencies.' }
    } finally { $ErrorActionPreference = $savedErrorAction }
    & $python -c 'import numpy, openvino, torch, torchaudio'
    if ($LASTEXITCODE -ne 0) { throw 'Noise suppression Python imports failed.' }
}
Write-Host 'Noise suppression dependencies: OK'

New-Item -ItemType Directory -Force -Path $extensions, (Join-Path $RuntimeDir 'work\audacity4-jobs') | Out-Null
$stage = Join-Path $extensions ('.openvino-bridge-noise-stage-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $stage, (Join-Path $stage 'effects'),
    (Join-Path $stage 'platform\windows\x86_64') | Out-Null
try {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'manifest_noise.json') -Destination (Join-Path $stage 'manifest.json')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'effects\noise_suppression.js') -Destination (Join-Path $stage 'effects')
    Copy-Item -LiteralPath $NativeDll -Destination (Join-Path $stage 'platform\windows\x86_64\openvino_bridge_native.dll')
    foreach ($name in @('ov_bridge.py','awake_clock.py','job_expiry.py','job_sleep_guard.py',
                        'openvino_effect_assets.py','wsl_windows_offload.py','wsl_windows_job_host.py')) {
        Copy-Item -LiteralPath (Join-Path $project $name) -Destination $stage
    }
    Copy-Item -LiteralPath (Join-Path $project 'effects\noise_suppression\deepfilternet3_worker.py') -Destination $stage
    Copy-Item -LiteralPath (Join-Path $project 'effects\noise_suppression\denseunet_noise_probe.py') -Destination $stage
    Copy-Item -Path (Join-Path $project 'effects\audio_sr\audio_sr_*.py') -Destination $stage
    Copy-Item -Path (Join-Path $project 'effects\audio_sr\linux_dml_*.py') -Destination $stage

    $noiseConfig = @{
        model_root = $config.model_root
        ffmpeg_bin = $config.ffmpeg_bin
        noise_suppression = @{
            openvino_python = $python
            device = 'CPU'
            available_models = $NoiseModels
            job_root = (Join-Path $RuntimeDir 'work\audacity4-jobs')
            prevent_sleep_during_job = $true
            max_job_duration_hours = 12
        }
    }
    $json = $noiseConfig | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText((Join-Path $stage 'bridge_config.json'), $json + "`n", [System.Text.UTF8Encoding]::new($false))
    $stageFull = [System.IO.Path]::GetFullPath($stage)
    $targetFull = [System.IO.Path]::GetFullPath($target)
    $withinExtensions = $extensions.TrimEnd('\') + '\'
    if (-not $stageFull.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not $targetFull.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Noise extension stage and target must stay within the Audacity extensions directory.'
    }
    $backup = $null
    if (Test-Path -LiteralPath $targetFull) {
        $backupRoot = Join-Path $RuntimeDir 'extension-backups'
        New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null
        $backup = Join-Path $backupRoot ('openvino-bridge-noise.backup-' + [guid]::NewGuid().ToString('N'))
        Move-Item -LiteralPath $targetFull -Destination $backup
    }
    try { Move-Item -LiteralPath $stageFull -Destination $targetFull }
    catch {
        if ($backup -and -not (Test-Path -LiteralPath $targetFull)) {
            Move-Item -LiteralPath $backup -Destination $targetFull
        }
        throw
    }
    if ($backup) { Write-Host "Previous noise extension backed up: $backup" }
    Write-Host "Installed: $target"
    Write-Host 'Restart Windows Audacity 4, then select Effect > Extension > OpenVINO Bridge Noise Suppression.'
} finally {
    $stageFull = [System.IO.Path]::GetFullPath($stage)
    $withinExtensions = $extensions.TrimEnd('\') + '\'
    if (-not $stageFull.StartsWith($withinExtensions, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Noise extension cleanup path is outside the Audacity extensions directory.'
    }
    if (Test-Path -LiteralPath $stageFull) { Remove-Item -LiteralPath $stageFull -Recurse -Force }
}
