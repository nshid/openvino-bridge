param(
    [Parameter(Mandatory)][string]$WindowsJob,
    [Parameter(Mandatory)][string]$OutputBase,
    [string]$Distro = 'Ubuntu-22.04',
    [Parameter(Mandatory)][string]$LinuxPython,
    [ValidateRange(1, 100)][int]$ProbeSteps = 2,
    [switch]$Chained,
    [switch]$ConfirmJobStopped,
    [switch]$ConfirmGpuRisk
)

$ErrorActionPreference = 'Stop'
if (-not $ConfirmJobStopped -or -not $ConfirmGpuRisk) {
    throw 'Confirm AudioSR jobs are stopped and that you accept the bounded GPU trial.'
}
$work = Join-Path $WindowsJob 'output.wav.audiosr-work'
if (-not (Test-Path -LiteralPath (Join-Path $work 'run.json') -PathType Leaf)) {
    throw "Saved Windows job work is missing: $work"
}
if (-not (Test-Path -LiteralPath $OutputBase -PathType Container)) {
    throw "Output base missing: $OutputBase"
}
$project = Split-Path $PSScriptRoot -Parent
$name = 'linux-ddim-first-steps-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$folder = Join-Path $OutputBase $name
New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
$wslProject = (& wsl.exe -d $Distro -- wslpath -u ($project.Replace('\', '/')) | Select-Object -Last 1).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Could not resolve project path in WSL' }
$wslWork = (& wsl.exe -d $Distro -- wslpath -u ($work.Replace('\', '/')) | Select-Object -Last 1).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Could not resolve saved job path in WSL' }
$wslFolder = (& wsl.exe -d $Distro -- wslpath -u ($folder.Replace('\', '/')) | Select-Object -Last 1).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Could not resolve output path in WSL' }

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AudioSrDdimProbePower {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$request = [AudioSrDdimProbePower]::SetThreadExecutionState([uint32]2147483649)
if ($request -eq 0) { throw 'Could not acquire Windows system-required power request' }
Write-Host "probe=start folder=$folder distro=$Distro steps=$ProbeSteps chained=$Chained power_request=acquired"
try {
    $probeArgs = @("$wslProject/tests/probe_linux_ddim_first_steps.py", '--windows-work',
                   $wslWork, '--report', "$wslFolder/report.json", '--probe-steps',
                   [string]$ProbeSteps)
    if ($Chained) { $probeArgs += '--chained' }
    & wsl.exe -d $Distro -- timeout --signal=TERM --kill-after=15s 900s $LinuxPython `
        @probeArgs `
        *>&1 | Tee-Object -FilePath (Join-Path $folder 'probe.log')
    if ($LASTEXITCODE -ne 0) { throw "DDIM probe failed with exit $LASTEXITCODE; see $folder\probe.log" }
    Write-Host "probe=complete report=$(Join-Path $folder 'report.json')"
} finally {
    $released = [AudioSrDdimProbePower]::SetThreadExecutionState([uint32]2147483648)
    Write-Host "probe=power-request-released success=$($released -ne 0)"
}
