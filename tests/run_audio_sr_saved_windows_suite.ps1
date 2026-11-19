param(
    [Parameter(Mandatory)][string]$WindowsJob50,
    [Parameter(Mandatory)][string]$WindowsJob100,
    [Parameter(Mandatory)][string]$OutputBase,
    [Parameter(Mandatory)][string]$LinuxPython,
    [Parameter(Mandatory)][string]$LinuxOutputDir,
    [string]$Distro = 'Ubuntu-22.04',
    [ValidateSet(50, 100)][int[]]$StepsToRun = @(50, 100),
    [ValidateRange(600, 7200)][int]$MaxTrialSeconds = 3600,
    [string]$ResumeRunDir,
    [switch]$ConfirmJobStopped,
    [switch]$ConfirmGpuRisk,
    [switch]$PlanOnly,
    [switch]$PreflightOnly
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if (-not $ConfirmJobStopped -or -not $ConfirmGpuRisk) {
    throw 'Confirm all AudioSR jobs are stopped and that you accept the isolated GPU trial.'
}
foreach ($path in @($WindowsJob50, $WindowsJob100)) {
    if (-not (Test-Path -LiteralPath (Join-Path $path 'output.wav.audiosr-work\run.json') -PathType Leaf)) {
        throw "Saved Windows job missing its run manifest: $path"
    }
}
if (-not (Test-Path -LiteralPath $OutputBase -PathType Container)) { throw "Output base missing: $OutputBase" }
$project = Split-Path $PSScriptRoot -Parent
$runId = if ($ResumeRunDir) { Split-Path -Leaf $ResumeRunDir } else { 'saved-parity-' + (Get-Date -Format 'yyyyMMdd-HHmmss') }
$runDir = if ($ResumeRunDir) { $ResumeRunDir } else { Join-Path $OutputBase $runId }
if ($ResumeRunDir) {
    if (-not (Test-Path -LiteralPath $runDir -PathType Container)) { throw "Resume directory missing: $runDir" }
} elseif (Test-Path -LiteralPath $runDir) { throw "Output exists: $runDir" }
Write-Host "Sequential saved-job stereo comparison: $runDir"
Write-Host "Order: validate saved jobs, verify conditioning, then run/compare $($StepsToRun -join ', ') steps sequentially."
Write-Host 'The Windows reference jobs are read-only; installed effects are unchanged.'
if ($PlanOnly) { return }

function Assert-Exit([string]$phase) {
    if ($LASTEXITCODE -ne 0) { throw "$phase failed with exit $LASTEXITCODE. Later phases were not run." }
}
function Wsl-Path([string]$path) {
    $value = & wsl.exe -d $Distro -- wslpath -u ($path.Replace('\', '/'))
    Assert-Exit 'wslpath'
    return ($value | Select-Object -Last 1).Trim()
}

$wslProject = Wsl-Path $project
$wslRunDir = Wsl-Path $runDir
$wslJob50 = Wsl-Path $WindowsJob50
$wslJob100 = Wsl-Path $WindowsJob100
$windows100 = Get-Content -LiteralPath (Join-Path $WindowsJob100 'output.wav.audiosr-work\run.json') -Raw | ConvertFrom-Json
$basisFile = Join-Path $windows100.models 'mel_24000_cpu.raw'
if (-not (Test-Path -LiteralPath $basisFile -PathType Leaf)) { throw "Saved Windows mel basis missing: $basisFile" }
$wslBasis = Wsl-Path $basisFile
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AudioSrSavedSuitePowerRequest {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$powerRequest = [AudioSrSavedSuitePowerRequest]::SetThreadExecutionState([uint32]2147483649)
if ($powerRequest -eq 0) { throw 'Could not acquire the Windows system-required power request.' }
Write-Host 'suite=power-request-acquired display_may_turn_off=true'
try {
    & wsl.exe -d $Distro -- $LinuxPython --version
    Assert-Exit 'Linux Python preflight'
    & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/verify_saved_audio_sr_jobs.py" `
        --job-50 $wslJob50 --job-100 $wslJob100
    Assert-Exit 'saved Windows jobs validation'
    & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/test_linux_dml_windows.py"
    Assert-Exit 'assembly test'
    & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/test_audio_sr_cross_platform.py"
    Assert-Exit 'comparison test'
    if (-not $ResumeRunDir) { New-Item -ItemType Directory -Path $runDir -ErrorAction Stop | Out-Null }
    $wslFixture = "$wslRunDir/source_10p14s.wav"
    if ($ResumeRunDir) {
        if (-not (Test-Path -LiteralPath (Join-Path $runDir 'source_10p14s.wav') -PathType Leaf)) {
            throw 'Resume fixture is missing.'
        }
    } else {
        & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/extract_audio_sr_excerpt.py" `
            --input "$wslJob50/input.wav" --output $wslFixture --duration-seconds 10.14
        Assert-Exit 'fixture extraction'
    }
    $prepared = "$wslJob100/output.wav.audiosr-work/channel_00.chunk_00000.hybrid-vocoder/prepared.npz"
    & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/diagnose_audio_sr_frontend.py" `
        --source-wav "$wslJob100/input.wav" --windows-prepared $prepared `
        --mel-basis $wslBasis --use-backend --report "$wslRunDir/frontend_wsl.json"
    Assert-Exit 'Windows conditioning parity'
    $frontend = Get-Content -LiteralPath (Join-Path $runDir 'frontend_wsl.json') -Raw | ConvertFrom-Json
    if (-not $frontend.mel_basis_exact -or $frontend.windows_rebuilt_wave.rmse -ne 0 -or `
            $frontend.windows_rebuilt_mel.rmse -ne 0) {
        throw 'Linux conditioning differs from the saved Windows window; GPU phases were not run.'
    }
    Write-Host 'suite=conditioning-parity-passed'
    & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/diagnose_audio_sr_rng.py" `
        --windows-work "$wslJob100/output.wav.audiosr-work" --seed 42
    Assert-Exit 'Windows random-sequence parity'
    Write-Host 'suite=rng-parity-passed'
    if ($PreflightOnly) {
        Write-Host "suite=preflight-complete path=$runDir"
        return
    }
    $timings = @()
    foreach ($step in $StepsToRun) {
        $job = if ($step -eq 50) { $wslJob50 } else { $wslJob100 }
        $windowsManifest = Get-Content -LiteralPath (Join-Path $(if ($step -eq 50) { $WindowsJob50 } else { $WindowsJob100 }) 'output.wav.audiosr-work\run.json') -Raw | ConvertFrom-Json
        $legacySeedArgs = @()
        if (-not $windowsManifest.seed_schedule -or $windowsManifest.seed_schedule -eq 'increment_each_window_v1') {
            $stride = [int64]$windowsManifest.chunk_samples - [int64]$windowsManifest.overlap_samples
            if ($stride -le 0) { throw 'Saved Windows job has an invalid window stride.' }
            $savedWindowCount = [int][math]::Ceiling(([double]$windowsManifest.samples - [double]$windowsManifest.overlap_samples) / $stride)
            $legacySeedArgs = @('--legacy-increment-seed-for-saved-job', '--legacy-seed-windows-per-channel', [string]$savedWindowCount)
        }
        $linuxOutput = "$LinuxOutputDir/$runId-linux_${step}.wav"
        $resumeArgs = if ($ResumeRunDir) { @('--resume') } else { @() }
        Write-Host "phase=linux-start steps=$step"
        $started = Get-Date
        & wsl.exe -d $Distro -- timeout --signal=TERM --kill-after=15s `
            "${MaxTrialSeconds}s" $LinuxPython "$wslProject/tests/run_linux_window_parity_trial.py" `
            --input $wslFixture --window-seconds 5.12 --duration-seconds 10.14 `
            --steps $step --guidance 3.5 --output-rms off --output $linuxOutput `
            --keep-stage-artifacts $legacySeedArgs $resumeArgs `
            *>&1 | Tee-Object -FilePath (Join-Path $runDir "linux_${step}.log")
        Assert-Exit "Linux $step-step job"
        $elapsed = [math]::Round(((Get-Date) - $started).TotalSeconds, 2)
        & wsl.exe -d $Distro -- cp -- $linuxOutput "$wslRunDir/linux_${step}.wav"
        Assert-Exit "Linux $step-step audio copy"
        Write-Host "phase=compare-start steps=$step"
        & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/compare_audio_sr_cross_platform.py" `
            --windows-work "$job/output.wav.audiosr-work" `
            --linux-work "$linuxOutput.audiosr-work" `
            --windows-input "$job/input.wav" `
            --linux-input "${LinuxOutputDir}/${runId}-linux_${step}.input.wav" `
            --windows-output "$job/output.wav" --linux-output $linuxOutput `
            --report "$wslRunDir/report_${step}.json" --allow-windows-prefix `
            *>&1 | Tee-Object -FilePath (Join-Path $runDir "compare_${step}.log")
        Assert-Exit "stage comparison $step-step"
        $timings += [PSCustomObject]@{steps=$step; linux_seconds=$elapsed; windows_reference='saved full-song job'}
        $timings | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $runDir 'timings.json') -Encoding utf8
        Write-Host "phase=complete steps=$step report=$(Join-Path $runDir "report_${step}.json")"
    }
    Write-Host "suite=complete path=$runDir"
} finally {
    $released = [AudioSrSavedSuitePowerRequest]::SetThreadExecutionState([uint32]2147483648)
    Write-Host "suite=power-request-released success=$($released -ne 0)"
}
