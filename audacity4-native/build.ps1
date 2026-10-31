$ErrorActionPreference = 'Stop'
$Source = $PSScriptRoot
$Bridge = Split-Path -Parent $Source
$Output = Join-Path $Bridge 'release\audacity4-openvino-bridge-local-test'
$NativeOutput = Join-Path $Output 'platform\windows\x86_64'
$BuildDir = Join-Path $Source 'build'
$VcVars = 'C:\path\to\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$SdkRoot = Join-Path $Bridge 'packages\windows-sdk-cpp-10.0.26100.9169\c'
$SdkInclude = Join-Path $SdkRoot 'Include\10.0.26100.0'
$Manifest = Get-Content -LiteralPath (Join-Path $Source 'manifest.json') -Raw | ConvertFrom-Json
if ($Manifest.PSObject.Properties.Name -notcontains 'actions') {
    throw 'Audacity 4 requires an actions array in manifest.json, even for an effect-only extension'
}
if ($Manifest.PSObject.Properties.Name -notcontains 'contributes' -or
    $Manifest.contributes.PSObject.Properties.Name -notcontains 'audacity.effects') {
    throw 'manifest.json must declare audacity.effects'
}

if (-not (Test-Path -LiteralPath $VcVars)) { throw "Visual Studio compiler setup missing: $VcVars" }
if (-not (Test-Path -LiteralPath (Join-Path $SdkInclude 'um\Windows.h'))) {
    throw "Portable Windows SDK headers missing: $SdkInclude"
}
if (-not (Test-Path -LiteralPath (Join-Path $SdkRoot 'um\x64\kernel32.Lib'))) {
    throw "Portable Windows SDK x64 libraries missing: $SdkRoot"
}
New-Item -ItemType Directory -Force -Path $NativeOutput | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Output 'effects') | Out-Null
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$CompilerArgs = 'call "{0}" >nul && cl /nologo /std:c++17 /EHsc /O2 /LD /W4 /I"{4}\ucrt" /I"{4}\shared" /I"{4}\um" /Fo:"{3}\openvino_bridge_native.obj" "{1}" /link /LIBPATH:"{5}\um\x64" /LIBPATH:"{5}\ucrt\x64" /OUT:"{2}" /IMPLIB:"{3}\openvino_bridge_native.lib"' -f `
    $VcVars, (Join-Path $Source 'native\openvino_bridge_native.cpp'), `
    (Join-Path $NativeOutput 'openvino_bridge_native.dll'), $BuildDir, $SdkInclude, $SdkRoot
Push-Location $NativeOutput
try {
    & cmd.exe /d /s /c $CompilerArgs
    if ($LASTEXITCODE -ne 0) { throw "Native extension build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}

Copy-Item -LiteralPath (Join-Path $Source 'manifest.json') -Destination $Output
Copy-Item -LiteralPath (Join-Path $Source 'effects\super_resolution.js') -Destination (Join-Path $Output 'effects')
Copy-Item -LiteralPath (Join-Path $Bridge 'bridge_config.example.json') -Destination (Join-Path $Output 'bridge_config.json')
foreach ($Name in @('ov_bridge.py', 'audio_sr_eta_history.py', 'awake_clock.py', 'job_expiry.py', 'audio_sr_runner.py', 'audio_sr_condition_resample.py', 'audio_sr_float_wav.py', 'audio_sr_silence_policy.py', 'audio_sr_window_level.py', 'patch_audiosr_groupnorm.py', 'audio_sr_hybrid_vocoder_probe.py')) {
    Copy-Item -LiteralPath (Join-Path $Bridge $Name) -Destination $Output
}
$Zip = Join-Path $Bridge 'release\audacity4-openvino-bridge-local-test.zip'
Compress-Archive -LiteralPath $Output -DestinationPath $Zip -Force
Write-Host "Audacity 4 extension bundle: $Output"
Write-Host "Installable archive: $Zip"
Write-Host 'Local test build only. It references this PC''s model and Python paths.'
