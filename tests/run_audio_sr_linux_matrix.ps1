param(
    [Parameter(Mandatory)][string]$LinuxPython,
    [Parameter(Mandatory)][string]$LinuxInput,
    [Parameter(Mandatory)][string]$LinuxOutputDir,
    [Parameter(Mandatory)][string]$WindowsJob50,
    [Parameter(Mandatory)][string]$WindowsJob100,
    [Parameter(Mandatory)][string]$ReportDir,
    [string]$Distro = 'Ubuntu-22.04',
    [ValidateRange(600, 7200)][int]$MaxTrialSeconds = 3600
)

$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
$cases = @(
    @{ name='fp32_20_g2p6'; steps=20; guidance=2.6; precision='fp32'; reference=50 },
    @{ name='fp16_20_g2p6'; steps=20; guidance=2.6; precision='fp16'; reference=50 },
    @{ name='fp32_50_g2p6'; steps=50; guidance=2.6; precision='fp32'; reference=50 },
    @{ name='fp32_50_g3p5'; steps=50; guidance=3.5; precision='fp32'; reference=50 },
    @{ name='fp16_50_g2p6'; steps=50; guidance=2.6; precision='fp16'; reference=50 },
    @{ name='fp32_100_g2p6'; steps=100; guidance=2.6; precision='fp32'; reference=100 },
    @{ name='fp16_100_g2p6'; steps=100; guidance=2.6; precision='fp16'; reference=100 }
)

if (Test-Path -LiteralPath $ReportDir) { throw "Fresh report directory required: $ReportDir" }
New-Item -ItemType Directory -Path $ReportDir | Out-Null
$wslProject = (& wsl.exe -d $Distro -- wslpath -u $project.Replace('\','/')).Trim()
if ($LASTEXITCODE -ne 0 -or -not $wslProject) { throw 'Could not resolve WSL project path' }

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AudioSrMatrixPowerRequest {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@

$result = [AudioSrMatrixPowerRequest]::SetThreadExecutionState([uint32]2147483649)
if ($result -eq 0) { throw 'Could not acquire system-required power request' }
try {
    $runId = 'matrix-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
    $summary = @()
    foreach ($case in $cases) {
        $name = $case.name
        $output = "$LinuxOutputDir/$runId-$name.wav"
        $reference = if ($case.reference -eq 100) { $WindowsJob100 } else { $WindowsJob50 }
        $started = Get-Date
        "start=$($started.ToString('o')) case=$name output=$output" | Add-Content -LiteralPath (Join-Path $ReportDir 'events.log')
        & wsl.exe -d $Distro -- timeout --signal=TERM --kill-after=15s "${MaxTrialSeconds}s" `
            $LinuxPython "$wslProject/tests/run_linux_window_parity_trial.py" `
            --input $LinuxInput --window-seconds 5.12 --duration-seconds 5.12 `
            --steps $case.steps --guidance $case.guidance --precision $case.precision `
            --output-rms off --cross-channel-group --output $output `
            *>&1 | Tee-Object -FilePath (Join-Path $ReportDir "$name.log")
        $code = $LASTEXITCODE
        $elapsed = [math]::Round(((Get-Date) - $started).TotalSeconds, 2)
        $row = [pscustomobject]@{ case=$name; steps=$case.steps; guidance=$case.guidance;
            precision=$case.precision; seconds=$elapsed; exit=$code; output=$output }
        $summary += $row
        $summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $ReportDir 'summary.json')
        "end=$((Get-Date).ToString('o')) case=$name exit=$code seconds=$elapsed" |
            Add-Content -LiteralPath (Join-Path $ReportDir 'events.log')
        if ($code -ne 0) { throw "Trial $name failed; later GPU trials were not started" }
        & wsl.exe -d $Distro -- $LinuxPython "$wslProject/tests/compare_audio_sr_wavs.py" `
            --source $LinuxInput --reference "$reference/output.wav" --candidate $output `
            --prefix-to-candidate *>&1 | Tee-Object -FilePath (Join-Path $ReportDir "$name-levels.json")
        if ($LASTEXITCODE -ne 0) { throw "Level comparison failed for $name" }
    }
} finally {
    $released = [AudioSrMatrixPowerRequest]::SetThreadExecutionState([uint32]2147483648)
    "power_request_released=$($released -ne 0) time=$((Get-Date).ToString('o'))" |
        Add-Content -LiteralPath (Join-Path $ReportDir 'events.log')
}
