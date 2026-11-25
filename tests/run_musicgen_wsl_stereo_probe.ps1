# Launch the Linux stereo probe from an interactive Windows PowerShell session.
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$script = Join-Path $PSScriptRoot 'run_musicgen_wsl_stereo_probe.sh'
$linuxScript = (& wsl.exe -d Ubuntu-22.04 -- wslpath -u $script).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxScript) {
    throw 'Could not map the stereo probe path into Ubuntu-22.04.'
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
