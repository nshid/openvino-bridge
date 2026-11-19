param(
    [Parameter(Mandatory)][string]$LinuxPython,
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][string]$SavedWindow,
    [Parameter(Mandatory)][string]$OutputDir,
    [ValidateRange(1,3)][int]$TilesPerWorker = 2,
    [ValidateRange(600,7200)][int]$MaxTrialSeconds = 2400,
    [string]$Distro = 'Ubuntu-22.04',
    [string]$LinuxProject
)

$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
if (-not $LinuxProject) {
    $LinuxProject = (& wsl.exe -d $Distro -- wslpath -u $project.Replace('\','/')).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $LinuxProject) { throw 'Could not resolve WSL project path' }
}
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AudioSrVocoderGraphPowerRequest {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$acquired = [AudioSrVocoderGraphPowerRequest]::SetThreadExecutionState([uint32]2147483649)
if ($acquired -eq 0) { throw 'Could not acquire system-required power request' }
try {
    $started = Get-Date
    & wsl.exe -d $Distro -- timeout --signal=TERM --kill-after=15s "${MaxTrialSeconds}s" `
        $LinuxPython "$LinuxProject/tests/run_linux_vocoder_graph_trial.py" `
        --config $Config --saved-window $SavedWindow --output-dir $OutputDir `
        --tiles-per-worker $TilesPerWorker
    $status = $LASTEXITCODE
    "trial_status=$status elapsed_seconds=$([math]::Round(((Get-Date) - $started).TotalSeconds, 2))"
    if ($status -ne 0) { throw "Vocoder graph trial failed (exit $status)" }
} finally {
    $released = [AudioSrVocoderGraphPowerRequest]::SetThreadExecutionState([uint32]2147483648)
    "power_request_released=$($released -ne 0)"
}
