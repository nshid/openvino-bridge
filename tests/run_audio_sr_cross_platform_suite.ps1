param(
    [Parameter(Mandatory)][string]$InputWav,
    [Parameter(Mandatory)][string]$OutputBase,
    [Parameter(Mandatory)][string]$LinuxPython,
    [Parameter(Mandatory)][string]$LinuxOutputDir,
    [string]$Distro = 'Ubuntu-22.04',
    [string]$WindowsConfig = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions\openvino-bridge\bridge_config.json'),
    [int[]]$Steps = @(50, 100),
    [double]$Guidance = 3.5,
    [double]$StartSeconds = 0,
    [switch]$ConfirmJobStopped,
    [switch]$ConfirmGpuRisk,
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if (-not $ConfirmJobStopped -or -not $ConfirmGpuRisk) {
    throw 'Confirm that Audacity jobs are stopped and that you accept the isolated GPU trial.'
}
if (-not (Test-Path -LiteralPath $InputWav -PathType Leaf)) { throw "Input WAV missing: $InputWav" }
if (-not (Test-Path -LiteralPath $OutputBase -PathType Container)) { throw "Output base missing: $OutputBase" }
if (-not (Test-Path -LiteralPath $WindowsConfig -PathType Leaf)) { throw "Windows config missing: $WindowsConfig" }
if (@($Steps | Where-Object { $_ -notin @(50, 100) }).Count -or $Steps.Count -ne (@($Steps | Select-Object -Unique)).Count) {
    throw 'Steps must contain 50 and/or 100 without duplicates.'
}
if ($Guidance -lt 1 -or $Guidance -gt 10) { throw 'Guidance must be 1 to 10.' }
if ($StartSeconds -lt 0) { throw 'StartSeconds must be nonnegative.' }
$config = Get-Content -LiteralPath $WindowsConfig -Raw | ConvertFrom-Json
$sr = $config.super_resolution
if (-not $sr.ddpm_directml_experimental -or $sr.ddpm_directml_precision -ne 'fp32' -or
    -not $sr.conditioner_directml_experimental -or -not $sr.gpu_vae_experimental -or
    -not $sr.vocoder_directml_primary) {
    throw 'Windows config does not enable the expected FP32 DirectML stages.'
}
$windowsPython = [string]$sr.openvino_python
if (-not (Test-Path -LiteralPath $windowsPython -PathType Leaf)) { throw "Windows Python missing: $windowsPython" }
$project = Split-Path $PSScriptRoot -Parent
$runId = 'cross-platform-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$runDir = Join-Path $OutputBase $runId
if (Test-Path -LiteralPath $runDir) { throw "Output already exists: $runDir" }
Write-Host "Sequential stereo AudioSR comparison: $runDir"
Write-Host "Order: assembly test, fixture, then Windows -> Linux -> stage comparison for each step count."
Write-Host "Steps: $($Steps -join ', '); guidance: $Guidance; start: $StartSeconds s; input: $InputWav"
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
$wslInput = Wsl-Path $InputWav
$wslFixture = "$wslRunDir/source_6s.wav"
$linuxRunner = "$wslProject/tests/run_linux_window_parity_trial.py"
$comparator = "$wslProject/tests/compare_audio_sr_cross_platform.py"
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AudioSrSuitePowerRequest {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$powerRequest = [AudioSrSuitePowerRequest]::SetThreadExecutionState([uint32]2147483649)
if ($powerRequest -eq 0) { throw 'Could not acquire the Windows system-required power request.' }
Write-Host 'suite=power-request-acquired display_may_turn_off=true'
try {
& $windowsPython --version
Assert-Exit 'Windows Python preflight'
& wsl.exe -d $Distro -- $LinuxPython --version
Assert-Exit 'Linux Python preflight'
& wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/test_linux_dml_windows.py"
Assert-Exit 'assembly test'
& wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/test_audio_sr_cross_platform.py"
Assert-Exit 'comparison test'
New-Item -ItemType Directory -Path $runDir -ErrorAction Stop | Out-Null
$fixture = Join-Path $runDir 'source_6s.wav'
& wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/extract_audio_sr_excerpt.py" `
    --input $wslInput --output $wslFixture --start-seconds $StartSeconds --duration-seconds 6
Assert-Exit 'fixture extraction'

$timings = @()
foreach ($step in $Steps) {
    $windowsOutput = Join-Path $runDir "windows_${step}.wav"
    $linuxOutput = "$LinuxOutputDir/$runId-linux_${step}.wav"
    $wslWindowsOutput = "$wslRunDir/windows_${step}.wav"
    $wslLinuxCopy = "$wslRunDir/linux_${step}.wav"
    Write-Host "phase=windows-start steps=$step"
    $started = Get-Date
    & $windowsPython (Join-Path $project 'ov_bridge.py') --config $WindowsConfig super-resolve `
        --input $fixture --output $windowsOutput --model basic --precision fp32 `
        --steps $step --guidance $Guidance --seed 42 --output-rms intel-per-channel `
        --prevent-sleep-during-job on --overall-timeout-seconds 43200 `
        *>&1 | Tee-Object -FilePath (Join-Path $runDir "windows_${step}.log")
    Assert-Exit "Windows $step-step job"
    $windowsSeconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 2)
    Write-Host "phase=linux-start steps=$step"
    $started = Get-Date
    & wsl.exe -d $Distro -- $LinuxPython $linuxRunner --input $wslFixture `
        --window-seconds 5.12 --duration-seconds 6 --steps $step --guidance $Guidance `
        --output $linuxOutput --keep-stage-artifacts `
        *>&1 | Tee-Object -FilePath (Join-Path $runDir "linux_${step}.log")
    Assert-Exit "Linux $step-step job"
    $linuxSeconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 2)
    & wsl.exe -d $Distro -- cp -- $linuxOutput $wslLinuxCopy
    Assert-Exit "Linux $step-step audio copy"
    Write-Host "phase=compare-start steps=$step"
    & wsl.exe -d $Distro -- $LinuxPython $comparator `
        --windows-work "$wslWindowsOutput.audiosr-work" `
        --linux-work "$linuxOutput.audiosr-work" `
        --windows-input $wslFixture `
        --linux-input "${LinuxOutputDir}/${runId}-linux_${step}.input.wav" `
        --windows-output $wslWindowsOutput --linux-output $linuxOutput `
        --report "$wslRunDir/report_${step}.json" `
        *>&1 | Tee-Object -FilePath (Join-Path $runDir "compare_${step}.log")
    Assert-Exit "stage comparison $step-step"
    $timings += [PSCustomObject]@{ steps = $step; windows_seconds = $windowsSeconds; linux_seconds = $linuxSeconds }
    $timings | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $runDir 'timings.json') -Encoding utf8
    Write-Host "phase=complete steps=$step report=$(Join-Path $runDir "report_${step}.json")"
}
Write-Host "suite=complete path=$runDir"
} finally {
    $released = [AudioSrSuitePowerRequest]::SetThreadExecutionState([uint32]2147483648)
    Write-Host "suite=power-request-released success=$($released -ne 0)"
}
