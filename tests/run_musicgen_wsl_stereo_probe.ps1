# Launch the Linux stereo probe from an interactive Windows PowerShell session.
param([switch]$RestartWslService)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$script = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'run_musicgen_wsl_stereo_probe.sh')).Path
if ($script -notmatch '^[A-Za-z]:\\') {
    throw 'The stereo probe must be on a Windows drive mounted in WSL.'
}
$linuxScript = '/mnt/' + $script.Substring(0, 1).ToLowerInvariant() + $script.Substring(2).Replace('\', '/')

if ($RestartWslService) {
    Restart-Service -Name WslService -Force -ErrorAction Stop
    Write-Output 'WSL service restarted before the single Ubuntu launch.'
}

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class MusicGenStereoSleepRequest {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@

$previous = [MusicGenStereoSleepRequest]::SetThreadExecutionState([uint32]2147483649)
if ($previous -eq 0) { throw 'Could not prevent Windows system sleep during the probe.' }
try {
    Write-Output "Starting bounded Ubuntu stereo probe from $project"
    & wsl.exe -d Ubuntu-22.04 -- bash $linuxScript
    if ($LASTEXITCODE -ne 0) { throw "Ubuntu stereo probe failed (exit $LASTEXITCODE)." }
} finally {
    $released = [MusicGenStereoSleepRequest]::SetThreadExecutionState([uint32]2147483648)
    Write-Output "Windows system-sleep request released: $released"
}
