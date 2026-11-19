param(
    [Parameter(Mandatory)][string]$LinuxPython,
    [Parameter(Mandatory)][string]$LinuxInput,
    [Parameter(Mandatory)][string]$LinuxOutput,
    [Parameter(Mandatory)][string]$WindowsReference,
    [Parameter(Mandatory)][string]$ReportDir,
    [ValidateSet(2,20,50,100)][int]$Steps = 50,
    [double]$Guidance = 2.6,
    [ValidateSet('fp32','fp16')][string]$Precision = 'fp32',
    [ValidateRange(0,4)][int]$VocoderTilesPerWorker = 2,
    [string]$Distro = 'Ubuntu-22.04',
    [string]$LinuxProject,
    [ValidateRange(600,7200)][int]$MaxTrialSeconds = 3600,
    [switch]$Resume,
    [switch]$CrossChannelGroup
)

$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
if (-not (Test-Path -LiteralPath $ReportDir)) {
    New-Item -ItemType Directory -Path $ReportDir | Out-Null
}
$wslProject = $LinuxProject
if (-not $wslProject) {
    $wslProject = (& wsl.exe -d $Distro -- wslpath -u $project.Replace('\','/')).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $wslProject) { throw 'Could not resolve WSL project path' }
}
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AudioSrCasePowerRequest {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$acquired = [AudioSrCasePowerRequest]::SetThreadExecutionState([uint32]2147483649)
if ($acquired -eq 0) { throw 'Could not acquire system-required power request' }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$log = Join-Path $ReportDir "case-$stamp.log"
try {
    $resumeArg = if ($Resume) { @('--resume') } else { @() }
    $groupArg = if ($CrossChannelGroup) { @('--cross-channel-group') } else { @() }
    $started = Get-Date
    & wsl.exe -d $Distro -- timeout --signal=TERM --kill-after=15s "${MaxTrialSeconds}s" `
        $LinuxPython "$wslProject/tests/run_linux_window_parity_trial.py" `
        --input $LinuxInput --window-seconds 5.12 --duration-seconds 5.12 `
        --steps $Steps --guidance $Guidance --precision $Precision `
        --vocoder-tiles-per-worker $VocoderTilesPerWorker `
        --output-rms off --output $LinuxOutput $resumeArg $groupArg `
        *>&1 | Tee-Object -FilePath $log
    $status = $LASTEXITCODE
    $seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 2)
    "status=$status seconds=$seconds output=$LinuxOutput" | Add-Content -LiteralPath $log
    if ($status -ne 0) { throw "GPU trial failed (exit $status); see $log" }
    & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/compare_audio_sr_wavs.py" `
        --source $LinuxInput --reference $WindowsReference --candidate $LinuxOutput `
        --prefix-to-candidate *>&1 |
        Tee-Object -FilePath (Join-Path $ReportDir "levels-$stamp.json")
    if ($LASTEXITCODE -ne 0) { throw 'Level comparison failed' }
} finally {
    $released = [AudioSrCasePowerRequest]::SetThreadExecutionState([uint32]2147483648)
    "power_request_released=$($released -ne 0)" | Add-Content -LiteralPath $log
}
