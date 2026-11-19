param(
    [Parameter(Mandatory)][string]$LinuxPython,
    [Parameter(Mandatory)][string]$LinuxProject,
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][string]$InputWav,
    [Parameter(Mandatory)][string]$OutputWav,
    [Parameter(Mandatory)][string]$LogPath,
    [ValidateSet(50,100)][int]$Steps = 100,
    [ValidateRange(1,10)][double]$Guidance = 2.6,
    [ValidateSet('fp32','fp16')][string]$Precision = 'fp32',
    [ValidateRange(1,2147483647)][int]$Seed = 42,
    [ValidateSet('off','intel-per-channel')][string]$OutputRms = 'intel-per-channel',
    [ValidateRange(3600,43200)][int]$MaxJobSeconds = 43200,
    [string]$Distro = 'Ubuntu-22.04',
    [switch]$DryRun,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'
$logDirectory = Split-Path -Parent $LogPath
if (-not (Test-Path -LiteralPath $logDirectory)) {
    New-Item -ItemType Directory -Path $logDirectory | Out-Null
}
if (Test-Path -LiteralPath $LogPath) { throw 'Use a fresh log path for each attempt' }
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AudioSrFullSongPowerRequest {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$acquired = [AudioSrFullSongPowerRequest]::SetThreadExecutionState([uint32]2147483649)
if ($acquired -eq 0) { throw 'Could not acquire system-required power request' }
try {
    "timestamp=$([DateTime]::UtcNow.ToString('o')) wrapper_pid=$PID event=start distro=$Distro steps=$Steps guidance=$Guidance precision=$Precision resume=$Resume dry_run=$DryRun input=$InputWav output=$OutputWav" | Set-Content -LiteralPath $LogPath
    "timestamp=$([DateTime]::UtcNow.ToString('o')) event=power-request-acquired" | Add-Content -LiteralPath $LogPath
    $workerArgs = @('-d', $Distro, '--', 'timeout', '--signal=TERM', '--kill-after=15s',
                    "$($MaxJobSeconds + 120)s", $LinuxPython,
                    "$LinuxProject/ov_bridge.py", '--config', $Config,
                    'super-resolve', '--input', $InputWav, '--output', $OutputWav,
                    '--model', 'basic', '--steps', "$Steps", '--guidance', "$Guidance",
                    '--seed', "$Seed", '--precision', $Precision, '--threads', '2',
                    '--output-rms', $OutputRms,
                    '--overall-timeout-seconds', "$MaxJobSeconds")
    if ($Resume) { $workerArgs += '--resume' }
    if ($DryRun) { $workerArgs += '--dry-run' }
    "timestamp=$([DateTime]::UtcNow.ToString('o')) event=wsl-launch command=wsl.exe distro=$Distro" | Add-Content -LiteralPath $LogPath
    $ErrorActionPreference = 'Continue'
    & wsl.exe @workerArgs *>> $LogPath
    $status = $LASTEXITCODE
    "timestamp=$([DateTime]::UtcNow.ToString('o')) event=end exit_code=$status" | Add-Content -LiteralPath $LogPath
} catch {
    "timestamp=$([DateTime]::UtcNow.ToString('o')) event=launcher-failure detail=$($_.Exception.Message)" | Add-Content -LiteralPath $LogPath
    $status = 1
} finally {
    $released = [AudioSrFullSongPowerRequest]::SetThreadExecutionState([uint32]2147483648)
    "timestamp=$([DateTime]::UtcNow.ToString('o')) event=power-request-released success=$($released -ne 0)" | Add-Content -LiteralPath $LogPath
}
exit $status
