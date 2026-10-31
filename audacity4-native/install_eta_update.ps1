[CmdletBinding()]
param([switch]$EnableGpuPrimary, [switch]$EnableGpuDiffusion,
      [switch]$EnableGpuOverlap, [switch]$EnableGpuHelper,
      [switch]$DisableGpuHelper, [switch]$EnableCpuGpuVocoderParallel,
      [switch]$DisableCpuGpuVocoderParallel,
      [switch]$EnableGpuVae, [switch]$DisableGpuVae,
      [switch]$EnableFp32Quality, [switch]$DisableFp32Quality,
      [switch]$EnableShortTail, [switch]$DisableShortTail,
      [switch]$EnableTail128, [switch]$DisableTail128,
      [switch]$EnableStageReuse, [switch]$DisableStageReuse,
      [switch]$EnableTwelveWindowStageReuse, [switch]$DisableTwelveWindowStageReuse,
      [switch]$EnableFastGpuStages, [switch]$DisableFastGpuStages,
      [switch]$EnableFixedShapeDdpm, [switch]$DisableFixedShapeDdpm,
      [switch]$EnableFixedShapeDdpm100, [switch]$DisableFixedShapeDdpm100,
      [switch]$EnableGroupedGpuTail, [switch]$DisableGroupedGpuTail,
      [switch]$EnableGroupedShortTail, [switch]$DisableGroupedShortTail,
      [switch]$EnableFourWindowGpuTail, [switch]$DisableFourWindowGpuTail,
      [switch]$EnableTwelveWindowGpuTail,
      [switch]$EnablePrecisionChoices,
      [switch]$IntelStyleAudioSr,
      [switch]$EnableDataDriveJobs,
      [string]$JobRoot = '',
      [string]$ShortTailTrialReport = '',
      [string]$Fp16ModelDir = 'C:\path\to\OpenVINO-Bridge\work\ddpm_directml_probe_01\model-fp16',
      [string]$Fp32ModelDir = 'C:\path\to\OpenVINO-Bridge\work\ddpm_fp32_trial_01\model-fp32',
      [string]$Fp32TrialReport = 'C:\path\to\OpenVINO-Bridge\work\controlled_fp32_and_conditioner_trial_01\precision\controlled_precision_report.json',
      [string]$GroupedGpuTailReport = 'C:\path\to\OpenVINO-Bridge\work\grouped_gpu_pipeline_trial_01\report.json',
      [string]$TwelveWindowTrialReport = '',
      [string]$TwelveWindowStageReuseReport = '',
      [string]$FixedShapeTrialReport = '',
      [string]$FixedShape100TrialReport = '')

$GroupedShortTailReport = Join-Path (Split-Path -Parent $PSScriptRoot) 'trial-output\short-tail-group-20261027-000252\report.json'

$FourWindowTrialReport = Join-Path (Split-Path -Parent $PSScriptRoot) 'trial-output\vocoder-group-size-20261026-011411\report.json'
$Tail128TrialReport = Join-Path (Split-Path -Parent $PSScriptRoot) 'trial-output\isolated-speed-20261025-235425\tail-1p28\report.json'
$DefaultTwelveWindowTrialReport = Join-Path (Split-Path -Parent $PSScriptRoot) 'trial-output\bounded-gpu-tail-20261026-053548\report.json'
$DefaultTwelveWindowStageReuseReport = Join-Path (Split-Path -Parent $PSScriptRoot) 'trial-output\long-stage-reuse-20261026-113518\report.json'

$ErrorActionPreference = 'Stop'
$Source = Join-Path (Split-Path -Parent $PSScriptRoot) 'release\audacity4-openvino-bridge-local-test'
$BridgeSource = Split-Path -Parent $PSScriptRoot
if (-not $ShortTailTrialReport) {
    $ShortTailTrialReport = Join-Path $BridgeSource 'trial-output\full-tail-20261025-133839\report.json'
}
if (-not $TwelveWindowTrialReport) {
    $TwelveWindowTrialReport = $DefaultTwelveWindowTrialReport
}
if (-not $TwelveWindowStageReuseReport) {
    $TwelveWindowStageReuseReport = $DefaultTwelveWindowStageReuseReport
}
if (-not $FixedShapeTrialReport) {
    $FixedShapeTrialReport = Join-Path $BridgeSource 'trial-output\ddim-fixed-group-20261026-185511\report.json'
}
$Destination = Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions\openvino-bridge'

if (Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^Audacity' }) {
    throw 'Close Audacity 4 before installing the updated effect.'
}
if (-not (Test-Path -LiteralPath (Join-Path $Destination 'manifest.json'))) {
    throw "Installed OpenVINO Bridge extension not found: $Destination"
}
$InstalledConfig = Join-Path $Destination 'bridge_config.json'
if ($EnableGpuHelper -and $DisableGpuHelper) {
    throw 'Choose either -EnableGpuHelper or -DisableGpuHelper.'
}
if ($EnableCpuGpuVocoderParallel -and $DisableCpuGpuVocoderParallel) {
    throw 'Choose either -EnableCpuGpuVocoderParallel or -DisableCpuGpuVocoderParallel.'
}
if ($EnableGpuVae -and $DisableGpuVae) {
    throw 'Choose either -EnableGpuVae or -DisableGpuVae.'
}
if ($EnableFp32Quality -and $DisableFp32Quality) {
    throw 'Choose either -EnableFp32Quality or -DisableFp32Quality.'
}
if ($EnableShortTail -and $DisableShortTail) {
    throw 'Choose either -EnableShortTail or -DisableShortTail.'
}
if ($EnableTail128 -and $DisableTail128) {
    throw 'Choose either -EnableTail128 or -DisableTail128.'
}
if ($EnableTail128 -and $DisableShortTail) {
    throw '1.28-second tail requires short-tail processing.'
}
if ($EnableStageReuse -and $DisableStageReuse) {
    throw 'Choose either -EnableStageReuse or -DisableStageReuse.'
}
if ($EnableTwelveWindowStageReuse -and $DisableTwelveWindowStageReuse) {
    throw 'Choose either -EnableTwelveWindowStageReuse or -DisableTwelveWindowStageReuse.'
}
if ($EnableTwelveWindowStageReuse -and ($DisableStageReuse -or $DisableFp32Quality)) {
    throw 'Twelve-window stage reuse requires FP32 GPU stage reuse to remain enabled.'
}
if ($EnableFastGpuStages -and $DisableFastGpuStages) {
    throw 'Choose either -EnableFastGpuStages or -DisableFastGpuStages.'
}
if ($EnableFixedShapeDdpm -and $DisableFixedShapeDdpm) {
    throw 'Choose either -EnableFixedShapeDdpm or -DisableFixedShapeDdpm.'
}
if ($EnableFixedShapeDdpm100 -and $DisableFixedShapeDdpm100) {
    throw 'Choose either -EnableFixedShapeDdpm100 or -DisableFixedShapeDdpm100.'
}
if ($EnableFixedShapeDdpm100 -and ($DisableFixedShapeDdpm -or $DisableStageReuse -or $DisableFp32Quality)) {
    throw '100-step fixed shape conflicts with disabling FP32 fixed-shape stage reuse.'
}
if ($EnableGroupedGpuTail -and $DisableGroupedGpuTail) {
    throw 'Choose either -EnableGroupedGpuTail or -DisableGroupedGpuTail.'
}
if ($EnableGroupedShortTail -and $DisableGroupedShortTail) {
    throw 'Choose either -EnableGroupedShortTail or -DisableGroupedShortTail.'
}
if ($EnableGroupedShortTail -and ($DisableGroupedGpuTail -or $DisableShortTail -or
                                 $DisableTail128 -or $DisableStageReuse -or $DisableGpuVae)) {
    throw 'Grouped short tail conflicts with a required GPU or 1.28-second tail path.'
}
if ($EnableFourWindowGpuTail -and $DisableFourWindowGpuTail) {
    throw 'Choose either -EnableFourWindowGpuTail or -DisableFourWindowGpuTail.'
}
if ($EnableFourWindowGpuTail -and $DisableGroupedGpuTail) {
    throw 'Four-window grouping requires grouped GPU tail.'
}
if ($EnableTwelveWindowGpuTail -and
    ($EnableFourWindowGpuTail -or $DisableFourWindowGpuTail -or $DisableGroupedGpuTail -or
     $DisableStageReuse -or $DisableGpuVae -or $DisableFp32Quality)) {
    throw 'Twelve-window grouping conflicts with the requested GPU stage change.'
}
if ($EnableGroupedGpuTail -and ($DisableStageReuse -or $DisableGpuVae -or $DisableFp32Quality)) {
    throw 'Grouped GPU tail cannot be enabled while disabling its required GPU stages.'
}
if ($JobRoot -and -not $EnableDataDriveJobs) {
    throw 'Use -EnableDataDriveJobs with -JobRoot.'
}
$ConfigUpdateRequested = ($EnableGpuPrimary -or $EnableGpuDiffusion -or $EnableGpuOverlap -or $EnableGpuHelper -or
    $DisableGpuHelper -or $EnableCpuGpuVocoderParallel -or $DisableCpuGpuVocoderParallel -or
    $EnableGpuVae -or $DisableGpuVae -or $EnableFp32Quality -or $DisableFp32Quality -or
    $EnableShortTail -or $DisableShortTail -or $EnableTail128 -or $DisableTail128 -or
    $EnableStageReuse -or $DisableStageReuse -or
    $EnableTwelveWindowStageReuse -or $DisableTwelveWindowStageReuse -or
    $EnableFastGpuStages -or $DisableFastGpuStages -or
    $EnableFixedShapeDdpm -or $DisableFixedShapeDdpm -or
    $EnableFixedShapeDdpm100 -or $DisableFixedShapeDdpm100 -or
    $EnableGroupedGpuTail -or $DisableGroupedGpuTail -or
    $EnableGroupedShortTail -or $DisableGroupedShortTail -or
    $EnableFourWindowGpuTail -or $DisableFourWindowGpuTail -or
    $EnableTwelveWindowGpuTail -or $EnablePrecisionChoices -or $EnableDataDriveJobs -or
    $IntelStyleAudioSr)
if ($ConfigUpdateRequested) {
    if (-not (Test-Path -LiteralPath $InstalledConfig -PathType Leaf)) {
        throw "Bridge config not found: $InstalledConfig"
    }
    $BridgeConfig = Get-Content -LiteralPath $InstalledConfig -Raw | ConvertFrom-Json
    $SR = $BridgeConfig.super_resolution
    if ($null -eq $SR) { throw 'super_resolution is missing from bridge_config.json.' }
}
if ($EnableDataDriveJobs) {
    $RuntimePython = [System.IO.Path]::GetFullPath([string]$SR.openvino_python)
    $RuntimeScripts = Split-Path -Parent $RuntimePython
    if ((Split-Path -Leaf $RuntimePython) -ne 'python.exe' -or
        (Split-Path -Leaf $RuntimeScripts) -ne 'Scripts') {
        throw 'Cannot derive the bridge installation from super_resolution.openvino_python; supply -JobRoot.'
    }
    $BridgeHome = Split-Path -Parent (Split-Path -Parent $RuntimeScripts)
    $SelectedJobRoot = if ($JobRoot) { $JobRoot } else {
        Join-Path $BridgeHome 'work\audacity4-jobs'
    }
    $SelectedJobRoot = [System.IO.Path]::GetFullPath($SelectedJobRoot)
    if ($SelectedJobRoot -eq [System.IO.Path]::GetPathRoot($SelectedJobRoot) -or
        [System.IO.Path]::GetPathRoot($SelectedJobRoot) -ne
            [System.IO.Path]::GetPathRoot($RuntimePython)) {
        throw 'AudioSR job root must be a subdirectory on the bridge installation drive.'
    }
    if ($SelectedJobRoot -match '(?i)[\\/]Program Files[\\/]') {
        throw 'Place writable AudioSR jobs outside Program Files.'
    }
    if (Test-Path -LiteralPath $SelectedJobRoot) {
        if (-not (Test-Path -LiteralPath $SelectedJobRoot -PathType Container) -or
            ((Get-Item -LiteralPath $SelectedJobRoot).Attributes -band
                [System.IO.FileAttributes]::ReparsePoint)) {
            throw "AudioSR job root must be an ordinary directory: $SelectedJobRoot"
        }
    } else {
        New-Item -ItemType Directory -Path $SelectedJobRoot -Force -ErrorAction Stop | Out-Null
    }
}
if ($EnableShortTail) {
    if (-not (Test-Path -LiteralPath $ShortTailTrialReport -PathType Leaf)) {
        throw "Short-tail trial report missing: $ShortTailTrialReport"
    }
    $TailResult = Get-Content -LiteralPath $ShortTailTrialReport -Raw | ConvertFrom-Json
    if ($TailResult.status -ne 'audio_ready_for_listening' -or
        $TailResult.window_seconds -ne 2.56 -or $TailResult.channels -ne 2 -or
        -not (Test-Path -LiteralPath (Join-Path $TailResult.output_dir 'short_tail_2p56_stereo.wav') -PathType Leaf)) {
        throw 'The full stereo 2.56-second tail trial did not pass.'
    }
    if (-not (($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32') -and
              ($EnableGpuPrimary -or $SR.vocoder_directml_primary) -and
              ($EnableGpuVae -or $SR.gpu_vae_experimental) -and
              ($EnableFp32Quality -or $SR.conditioner_directml_experimental) -and
              $SR.backend -eq 'pytorch' -and $SR.vocoder_tile_frames -eq 128)) {
        throw 'Short tail requires FP32 diffusion, GPU conditioner, VAE, and 128-frame GPU vocoder.'
    }
}
if ($EnableTail128) {
    if (-not ($EnableShortTail -or $SR.short_tail_256_experimental)) {
        throw 'Enable the validated short-tail path before selecting 1.28 seconds.'
    }
    if (-not (Test-Path -LiteralPath $Tail128TrialReport -PathType Leaf)) {
        throw "1.28-second stereo trial report missing: $Tail128TrialReport"
    }
    $Tail128Trial = Get-Content -LiteralPath $Tail128TrialReport -Raw | ConvertFrom-Json
    if ($Tail128Trial.status -ne 'audio_ready_for_listening' -or
        $Tail128Trial.production_modified -ne $false -or
        $Tail128Trial.window_seconds -ne 1.28 -or $Tail128Trial.channels -ne 2 -or
        -not (Test-Path -LiteralPath (Join-Path $Tail128Trial.output_dir 'short_tail_1.28s_stereo.wav') -PathType Leaf)) {
        throw 'The saved full-stereo 1.28-second tail trial did not pass.'
    }
}
if ($EnableStageReuse -and -not (($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32') -and
                                ($EnableFp32Quality -or $SR.conditioner_directml_experimental) -and
                                ($EnableGpuDiffusion -or $SR.ddpm_directml_experimental))) {
    throw 'Stage reuse requires FP32 DirectML diffusion and the GPU conditioner.'
}
if ($EnableTwelveWindowStageReuse) {
    if (-not (($EnableStageReuse -or $SR.gpu_stage_reuse_experimental) -and
              ($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32') -and
              ($EnableFp32Quality -or $SR.conditioner_directml_experimental))) {
        throw 'Twelve-window stage reuse needs FP32 GPU stage reuse and conditioner.'
    }
    if (-not (Test-Path -LiteralPath $TwelveWindowStageReuseReport -PathType Leaf)) {
        throw "Twelve-window stage reuse trial report missing: $TwelveWindowStageReuseReport"
    }
    $StageReuseTrial = Get-Content -LiteralPath $TwelveWindowStageReuseReport -Raw | ConvertFrom-Json
    if ($StageReuseTrial.status -ne 'measured' -or $StageReuseTrial.production_modified -ne $false) {
        throw 'Twelve-window stage reuse trial did not complete safely.'
    }
    foreach ($StageName in @('conditioner', 'ddim')) {
        $StageResult = $StageReuseTrial.stages.$StageName
        if ($null -eq $StageResult -or $StageResult.arms.long.group_size -ne 12 -or
            $StageResult.arms.long.outputs.Count -ne 12 -or
            $StageResult.comparison.Count -ne 12 -or
            $StageResult.speedup -le 1 -or
            @($StageResult.comparison | Where-Object { -not $_.exact }).Count -ne 0) {
            throw "Twelve-window $StageName reuse trial failed the equivalence/speed gate."
        }
    }
}
if ($EnableFastGpuStages -and -not (($EnableStageReuse -or $SR.gpu_stage_reuse_experimental) -and
                                   -not $DisableStageReuse -and
                                   ($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32'))) {
    throw 'Fast GPU stages require enabled FP32 GPU stage reuse.'
}
if ($EnableFixedShapeDdpm) {
    if (-not (($EnableStageReuse -or $SR.gpu_stage_reuse_experimental) -and
              -not $DisableStageReuse -and
              ($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32') -and
              ($EnableGpuDiffusion -or $SR.ddpm_directml_experimental))) {
        throw 'Fixed DDIM shape requires FP32 GPU stage reuse and DirectML diffusion.'
    }
    if (-not (Test-Path -LiteralPath $FixedShapeTrialReport -PathType Leaf)) {
        throw "Fixed-shape trial report missing: $FixedShapeTrialReport"
    }
    $FixedTrial = Get-Content -LiteralPath $FixedShapeTrialReport -Raw | ConvertFrom-Json
    if ($FixedTrial.status -ne 'measured' -or $FixedTrial.production_modified -ne $false -or
        $FixedTrial.precision -ne 'fp32' -or $FixedTrial.fixed.vs_saved.Count -ne 4 -or
        @($FixedTrial.fixed.vs_saved | Where-Object { -not $_.exact }).Count -ne 0 -or
        @($FixedTrial.fixed_vs_baseline | Where-Object { -not $_.exact }).Count -ne 0) {
        throw 'The saved FP32 fixed-shape trial did not pass the four-window exactness gate.'
    }
}
if ($EnableFixedShapeDdpm100) {
    if (-not (($EnableFixedShapeDdpm -or $SR.ddim_fixed_shape_experimental) -and
              ($EnableStageReuse -or $SR.gpu_stage_reuse_experimental) -and
              ($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32'))) {
        throw '100-step fixed shape requires enabled FP32 50-step fixed-shape stage reuse.'
    }
    if (-not $FixedShape100TrialReport -or
        -not (Test-Path -LiteralPath $FixedShape100TrialReport -PathType Leaf)) {
        throw 'Provide -FixedShape100TrialReport from the completed isolated 100-step gate.'
    }
    $Fixed100Trial = Get-Content -LiteralPath $FixedShape100TrialReport -Raw | ConvertFrom-Json
    if ($Fixed100Trial.status -ne 'measured' -or $Fixed100Trial.production_modified -ne $false -or
        $Fixed100Trial.precision -ne 'fp32' -or $Fixed100Trial.steps -ne 100 -or
        $Fixed100Trial.fixture_kind -ne 'generated_100_from_saved_50_condition' -or
        $Fixed100Trial.speedup_inference -le 1 -or
        $Fixed100Trial.fixed.windows.Count -ne 4 -or
        $Fixed100Trial.fixed_vs_baseline.Count -ne 4 -or
        @($Fixed100Trial.fixed_vs_baseline | Where-Object { -not $_.exact }).Count -ne 0) {
        throw '100-step FP32 fixed-shape trial did not pass four-window exactness.'
    }
}
if ($EnableGroupedGpuTail) {
    if (-not (($EnableStageReuse -or $SR.gpu_stage_reuse_experimental) -and
              -not $DisableStageReuse -and
              ($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32') -and
              ($EnableGpuVae -or $SR.gpu_vae_experimental) -and
              ($EnableGpuPrimary -or $SR.vocoder_directml_primary) -and
              $SR.backend -eq 'pytorch' -and $SR.vocoder_tile_frames -eq 128)) {
        throw 'Grouped GPU tail requires FP32 stage reuse, GPU VAE and 128-frame GPU vocoder.'
    }
    # A venv launcher can exist even when its pyvenv.cfg base interpreter has
    # been removed. Fail before copying files or changing the installed config.
    foreach ($Runtime in @(
        @{ Name = 'OpenVINO'; Path = [string]$SR.openvino_python; Modules = 'import openvino, numpy, torch' },
        @{ Name = 'DirectML'; Path = [string]$SR.directml_python; Modules = 'import torch, torch_directml, numpy' },
        @{ Name = 'ONNX DirectML'; Path = [string]$SR.ddpm_directml_python; Modules = 'import onnxruntime, numpy' }
    )) {
        $RuntimePython = [string]$Runtime.Path
        if (-not $RuntimePython -or -not (Test-Path -LiteralPath $RuntimePython -PathType Leaf)) {
            throw "Grouped GPU tail requires a valid $($Runtime.Name) Python: $RuntimePython"
        }
        $RuntimeCheck = & $RuntimePython -c ([string]$Runtime.Modules) 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "Grouped GPU tail $($Runtime.Name) runtime cannot start/import its modules: $RuntimePython. $RuntimeCheck"
        }
    }
    if (-not (Test-Path -LiteralPath $GroupedGpuTailReport -PathType Leaf)) {
        throw "Grouped GPU trial report missing: $GroupedGpuTailReport"
    }
    $GroupedTrial = Get-Content -LiteralPath $GroupedGpuTailReport -Raw | ConvertFrom-Json
    if ($GroupedTrial.status -ne 'passed' -or $GroupedTrial.production_modified -ne $false -or
        $GroupedTrial.speedup -le 1 -or
        $GroupedTrial.grouped.vae.mel_comparisons.Count -ne 2 -or
        $GroupedTrial.grouped.vocoder.tile_comparisons.Count -ne 8) {
        throw 'Grouped GPU VAE/vocoder trial did not pass the two-window gate.'
    }
    foreach ($Comparison in $GroupedTrial.grouped.vae.mel_comparisons) {
        if ($Comparison.relative_rmse -gt 0.001 -or $Comparison.max_abs_difference -gt 0.01) {
            throw 'Grouped GPU VAE trial output differs from its reference.'
        }
    }
    foreach ($Comparison in $GroupedTrial.grouped.vocoder.tile_comparisons) {
        if ($Comparison.rmse -gt 0.0001 -or $Comparison.max_abs_difference -gt 0.005 -or
            $Comparison.correlation -lt 0.9999) {
            throw 'Grouped GPU vocoder trial output differs from its reference.'
        }
    }
}
if ($EnableGroupedShortTail) {
    if (-not (($EnableGroupedGpuTail -or $SR.grouped_gpu_tail_experimental) -and
              ($EnableShortTail -or $SR.short_tail_256_experimental) -and
              ($EnableTail128 -or $SR.short_tail_frames -eq 128) -and
              ($EnableStageReuse -or $SR.gpu_stage_reuse_experimental) -and
              ($EnableGpuVae -or $SR.gpu_vae_experimental))) {
        throw 'Grouped short tail requires enabled FP32 stage reuse, GPU VAE, grouping and 1.28-second tail.'
    }
    if (-not (Test-Path -LiteralPath $GroupedShortTailReport -PathType Leaf)) {
        throw "Grouped short-tail trial report missing: $GroupedShortTailReport"
    }
    $ShortGroupTrial = Get-Content -LiteralPath $GroupedShortTailReport -Raw | ConvertFrom-Json
    if ($ShortGroupTrial.status -ne 'passed' -or $ShortGroupTrial.production_modified -ne $false -or
        $ShortGroupTrial.short_tail_frames -ne 128 -or $ShortGroupTrial.speedup -le 1 -or
        $ShortGroupTrial.grouped.vae.mel_comparisons.Count -ne 2 -or
        $ShortGroupTrial.grouped.vocoder.tile_comparisons.Count -ne 2) {
        throw 'Grouped 1.28-second tail trial did not pass its output and timing gate.'
    }
    foreach ($Comparison in @($ShortGroupTrial.grouped.vae.mel_comparisons) +
                             @($ShortGroupTrial.grouped.vocoder.tile_comparisons)) {
        if ($Comparison.max_abs_difference -ne 0) {
            throw 'Grouped 1.28-second tail differs from the saved reference.'
        }
    }
}
if ($EnableFourWindowGpuTail) {
    if (-not ($EnableGroupedGpuTail -or $SR.grouped_gpu_tail_experimental)) {
        throw 'Enable two-window GPU grouping before four-window grouping.'
    }
    if (-not (Test-Path -LiteralPath $FourWindowTrialReport -PathType Leaf)) {
        throw "Four-window timing report missing: $FourWindowTrialReport"
    }
    $FourWindowTrial = Get-Content -LiteralPath $FourWindowTrialReport -Raw | ConvertFrom-Json
    $PassedGroups = @($FourWindowTrial.phases | Where-Object {
        $_.label -in @('group_a', 'group_b') -and $_.passed
    })
    if ($FourWindowTrial.status -ne 'passed' -or $FourWindowTrial.production_modified -ne $false -or
        $FourWindowTrial.timing.effective_speedup_including_retries -le 1 -or
        $PassedGroups.Count -ne 2) {
        throw 'Four-window vocoder comparison did not pass its timing and output gate.'
    }
    foreach ($Group in $PassedGroups) {
        $GoodAttempts = @($Group.attempts | Where-Object { $_.passed -and $_.comparisons.Count -eq 16 })
        if ($GoodAttempts.Count -lt 1) {
            throw "Four-window vocoder trial lacks 16 validated tiles: $($Group.label)"
        }
        foreach ($Tile in $GoodAttempts[-1].comparisons) {
            if ($Tile.max_abs_difference -gt 0.005 -or $Tile.correlation -lt 0.9999) {
                throw "Four-window vocoder tile differs from reference: $($Group.label)"
            }
        }
    }
}
if ($EnableTwelveWindowGpuTail) {
    if (-not ($SR.grouped_gpu_tail_experimental -and $SR.gpu_stage_reuse_experimental -and
              $SR.gpu_vae_experimental -and $SR.vocoder_directml_primary -and
              $SR.ddpm_directml_precision -eq 'fp32' -and $SR.backend -eq 'pytorch' -and
              $SR.vocoder_tile_frames -eq 128)) {
        throw 'Twelve-window grouping requires the already enabled FP32 GPU stage-reuse and grouped-tail path.'
    }
    if (-not (Test-Path -LiteralPath $TwelveWindowTrialReport -PathType Leaf)) {
        throw "Twelve-window trial report missing: $TwelveWindowTrialReport"
    }
    $TwelveTrial = Get-Content -LiteralPath $TwelveWindowTrialReport -Raw | ConvertFrom-Json
    $TwelveArm = @($TwelveTrial.arms | Where-Object { $_.group_size -eq 12 -and $_.passed })
    if ($TwelveTrial.status -ne 'passed' -or $TwelveTrial.production_modified -ne $false -or
        $TwelveTrial.fixture_count -ne 12 -or $TwelveArm.Count -ne 1 -or
        $TwelveArm[0].speedup_vs_four -le 1 -or
        $TwelveArm[0].vs_four.windows_compared -ne 12 -or
        $TwelveArm[0].vs_four.tiles_compared -ne 48 -or
        $TwelveArm[0].vs_four.max_abs_difference -gt 0.005 -or
        $TwelveArm[0].vs_four.minimum_correlation -lt 0.9999 -or
        $TwelveArm[0].groups.Count -ne 1 -or
        $TwelveArm[0].groups[0].minimum_sampled_gpu_headroom_bytes -lt 268435456) {
        throw 'Twelve-window GPU tail trial did not pass its output, timing, and memory-headroom gate.'
    }
}
if ($EnablePrecisionChoices) {
    if (-not ($EnableFp32Quality -or $SR.ddpm_directml_precision -eq 'fp32') -or
        -not ($EnableGpuDiffusion -or $SR.ddpm_directml_experimental)) {
        throw 'Install and enable validated FP32 DirectML diffusion before registering both precision choices.'
    }
    $Fp16Hashes = @{
        'ddpm.onnx' = '065f25be2b01a1657ed3172d58bbb47eb5944dd6344d0323c5f9a7aa5a509552'
        'ddpm.onnx.data' = '8252eed02bbb37da929bdd2bd62d6f56c90627339154676f20b83604eed62619'
        'manifest.json' = 'b638644e4d819ad5393fa82af4880781b1da511f30c8c84f441b69581dfa229c'
    }
    foreach ($Name in $Fp16Hashes.Keys) {
        $Asset = Join-Path $Fp16ModelDir $Name
        if (-not (Test-Path -LiteralPath $Asset -PathType Leaf) -or
            (Get-FileHash -LiteralPath $Asset -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Fp16Hashes[$Name]) {
            throw "FP16 model missing or failed SHA-256: $Asset"
        }
    }
    $Fp16GpuReport = Join-Path (Split-Path -Parent $Fp16ModelDir) 'gpu_report.json'
    if (-not (Test-Path -LiteralPath $Fp16GpuReport -PathType Leaf)) {
        throw "FP16 DirectML validation report missing: $Fp16GpuReport"
    }
    $Fp16Result = Get-Content -LiteralPath $Fp16GpuReport -Raw | ConvertFrom-Json
    if ($Fp16Result.status -ne 'passed' -or
        $Fp16Result.node_provider_counts.DmlExecutionProvider -le 0) {
        throw 'FP16 DirectML validation did not pass.'
    }
}
if ($EnableGpuOverlap -and -not (($EnableGpuPrimary -or $SR.vocoder_directml_primary) -and
                                ($EnableGpuDiffusion -or $SR.ddpm_directml_experimental))) {
    throw 'GPU overlap requires both GPU-primary vocoder and GPU diffusion. Enable both first.'
}
if ($EnableGpuHelper -and -not ($EnableGpuOverlap -or $SR.gpu_overlap_experimental)) {
    throw 'GPU mel helper requires GPU overlap. Enable both together.'
}
if ($EnableGpuPrimary) {
    if ($null -eq $SR -or $SR.backend -ne 'pytorch' -or $SR.vocoder_tile_frames -ne 128) {
        throw 'GPU-primary vocoder requires the PyTorch backend and 128-frame tiles in bridge_config.json.'
    }
    foreach ($Required in @($SR.directml_python, $SR.directml_generator_source)) {
        if (-not $Required -or -not (Test-Path -LiteralPath $Required -PathType Leaf)) {
            throw "GPU-primary runtime input not found: $Required"
        }
    }
}
if ($EnableCpuGpuVocoderParallel -and
    ($SR.backend -ne 'pytorch' -or $SR.vocoder_tile_frames -ne 128 -or
     -not ($EnableGpuPrimary -or $SR.vocoder_directml_primary -or $SR.vocoder_parallel_directml))) {
    throw 'CPU/GPU vocoder parallelism requires PyTorch, 128-frame tiles, and DirectML-first vocoder.'
}
if ($EnableCpuGpuVocoderParallel) {
    foreach ($Required in @($SR.directml_python, $SR.directml_generator_source)) {
        if (-not $Required -or -not (Test-Path -LiteralPath $Required -PathType Leaf)) {
            throw "CPU/GPU vocoder parallelism needs the DirectML runtime and generator source: $Required"
        }
    }
}
if ($EnableGpuDiffusion) {
    $DiffusionPython = if ($SR.ddpm_directml_python) { [string]$SR.ddpm_directml_python } `
        else { 'C:\path\to\OpenVINO-Bridge\onnx-dml-probe-venv\Scripts\python.exe' }
    $DiffusionModelDir = if ($SR.ddpm_directml_model_dir) { [string]$SR.ddpm_directml_model_dir } `
        else { 'C:\path\to\OpenVINO-Bridge\work\ddpm_directml_probe_01\model-fp16' }
    foreach ($Required in @($DiffusionPython, (Join-Path $DiffusionModelDir 'ddpm.onnx'),
                             (Join-Path $DiffusionModelDir 'ddpm.onnx.data'))) {
        if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) {
            throw "GPU diffusion runtime/model not found: $Required"
        }
    }
}
if ($EnableFp32Quality -or $EnablePrecisionChoices) {
    $SelectedFp32Dir = if ($EnableFp32Quality) { $Fp32ModelDir } else { [string]$SR.ddpm_directml_model_dir }
    $SelectedFp32Report = if ($EnableFp32Quality) { $Fp32TrialReport } else { [string]$SR.ddpm_fp32_validation_report }
    $Fp32Python = if ($SR.ddpm_directml_python) { [string]$SR.ddpm_directml_python } `
        else { 'C:\path\to\OpenVINO-Bridge\onnx-dml-probe-venv\Scripts\python.exe' }
    $RequiredHashes = @{
        'ddpm.onnx' = 'e628b9af14425806ef3b5899dda910bbe414a46d12e46989a290acdfde60a81a'
        'ddpm.onnx.data' = '290cee7bc4123c0c59244dc2d2d437e034d0f5dd085a26e2b2739b739fa90971'
        'vae_feature_extract.onnx' = 'f84279cfa0ed31a025b3a3bf9e0fb725d87a91a88d12c30d3b2e05b6ec604949'
    }
    foreach ($Name in $RequiredHashes.Keys) {
        $Asset = Join-Path $SelectedFp32Dir $Name
        if (-not (Test-Path -LiteralPath $Asset -PathType Leaf) -or
            (Get-FileHash -LiteralPath $Asset -Algorithm SHA256).Hash.ToLowerInvariant() -ne $RequiredHashes[$Name]) {
            throw "FP32 trial asset missing or failed SHA-256: $Asset"
        }
    }
    if (-not (Test-Path -LiteralPath $Fp32Python -PathType Leaf) -or
        -not (Test-Path -LiteralPath $SelectedFp32Report -PathType Leaf)) {
        throw 'FP32 runtime or controlled trial report is missing.'
    }
    $TrialResult = Get-Content -LiteralPath $SelectedFp32Report -Raw | ConvertFrom-Json
    if ($TrialResult.status -ne 'passed') {
        throw 'The controlled FP32 trial did not pass.'
    }
}
if ($EnableGpuVae) {
    if ($SR.backend -ne 'pytorch') {
        throw 'GPU VAE requires the PyTorch vocoder backend and its AudioSR checkpoint.'
    }
    $GpuVaePython = [string]$SR.directml_python
    $CpuPython = [string]$SR.pytorch_python
    $VaeCheckpoint = [string]$SR.pytorch_checkpoint
    $AudiosrPackage = Join-Path (Split-Path -Parent (Split-Path -Parent $CpuPython)) 'Lib\site-packages\audiosr'
    foreach ($Required in @($GpuVaePython, $CpuPython, $VaeCheckpoint, $AudiosrPackage)) {
        if (-not $Required -or -not (Test-Path -LiteralPath $Required)) {
            throw "GPU VAE runtime input not found: $Required"
        }
    }
}

$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($RelativePath in @('manifest.json', 'effects\super_resolution.js', 'ov_bridge.py',
                             'audio_sr_eta_history.py',
                             'awake_clock.py',
                             'job_expiry.py',
                             'audio_sr_runner.py', 'audio_sr_condition_resample.py', 'audio_sr_float_wav.py', 'audio_sr_silence_policy.py',
                             'audio_sr_window_level.py',
                             'audio_sr_hybrid_vocoder_probe.py',
                             'audio_sr_gpu_mel_helper.py',
                             'audio_sr_gpu_vae.py', 'audio_sr_gpu_vae_trial.py',
                             'audio_sr_gpu_memory.py', 'audio_sr_gpu_preload_queue.py',
                             'audio_sr_gpu_stage_batch_worker.py',
                             'audio_sr_vae_window_reuse_trial.py',
                             'audio_sr_vocoder_window_reuse_trial.py',
                             'audio_sr_parallel_tile_trial.py',
                             'audio_sr_directml_ddim_worker.py', 'audio_sr_ddpm_directml_probe.py',
                             'audio_sr_fp32_ddpm_probe.py', 'audio_sr_directml_conditioner_worker.py',
                             'platform\windows\x86_64\openvino_bridge_native.dll')) {
    $From = if ($RelativePath -in @('ov_bridge.py',
                                   'audio_sr_eta_history.py', 'awake_clock.py', 'job_expiry.py',
                                   'audio_sr_runner.py', 'audio_sr_condition_resample.py', 'audio_sr_float_wav.py', 'audio_sr_silence_policy.py',
                                   'audio_sr_window_level.py',
                                   'audio_sr_hybrid_vocoder_probe.py',
                                   'audio_sr_gpu_mel_helper.py',
                                   'audio_sr_gpu_vae.py', 'audio_sr_gpu_vae_trial.py',
                                   'audio_sr_gpu_memory.py', 'audio_sr_gpu_preload_queue.py',
                                   'audio_sr_gpu_stage_batch_worker.py',
                                   'audio_sr_vae_window_reuse_trial.py',
                                   'audio_sr_vocoder_window_reuse_trial.py',
                                   'audio_sr_parallel_tile_trial.py',
                                   'audio_sr_directml_ddim_worker.py', 'audio_sr_ddpm_directml_probe.py',
                                   'audio_sr_fp32_ddpm_probe.py', 'audio_sr_directml_conditioner_worker.py')) {
        Join-Path $BridgeSource $RelativePath
    } elseif ($RelativePath -eq 'effects\super_resolution.js') {
        Join-Path $PSScriptRoot $RelativePath
    } else {
        Join-Path $Source $RelativePath
    }
    $To = Join-Path $Destination $RelativePath
    if (-not (Test-Path -LiteralPath $From)) { throw "Update file missing: $From" }
    if (Test-Path -LiteralPath $To) {
        Copy-Item -LiteralPath $To -Destination "$To.backup-$Stamp" -ErrorAction Stop
    }
    Copy-Item -LiteralPath $From -Destination $To -Force -ErrorAction Stop
}

if ($ConfigUpdateRequested) {
    $ConfigBackup = "$InstalledConfig.backup-$Stamp"
    Copy-Item -LiteralPath $InstalledConfig -Destination $ConfigBackup -ErrorAction Stop
    if ($EnableDataDriveJobs) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName job_root `
            -NotePropertyValue $SelectedJobRoot -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName job_retention_days `
            -NotePropertyValue 30 -Force
    }
    if ($IntelStyleAudioSr) {
        $BridgeConfig.super_resolution.PSObject.Properties.Remove('hp_codecx')
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName output_rms `
            -NotePropertyValue 'intel-per-channel' -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName short_tail_256_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableGpuPrimary) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName vocoder_directml_primary `
            -NotePropertyValue $true -Force
    }
    if ($EnableCpuGpuVocoderParallel) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName vocoder_parallel_cpu_gpu `
            -NotePropertyValue $true -Force
    }
    if ($DisableCpuGpuVocoderParallel) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName vocoder_parallel_cpu_gpu `
            -NotePropertyValue $false -Force
    }
    if ($EnableGpuDiffusion) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_experimental `
            -NotePropertyValue $true -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_python `
            -NotePropertyValue $DiffusionPython -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_model_dir `
            -NotePropertyValue $DiffusionModelDir -Force
    }
    if ($EnableFp32Quality) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_experimental `
            -NotePropertyValue $true -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_python `
            -NotePropertyValue $Fp32Python -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_model_dir `
            -NotePropertyValue $Fp32ModelDir -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_precision `
            -NotePropertyValue 'fp32' -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_fp32_validation_report `
            -NotePropertyValue $Fp32TrialReport -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName conditioner_directml_experimental `
            -NotePropertyValue $true -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName conditioner_directml_python `
            -NotePropertyValue $Fp32Python -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName conditioner_directml_model `
            -NotePropertyValue (Join-Path $Fp32ModelDir 'vae_feature_extract.onnx') -Force
    }
    if ($DisableFp32Quality) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_precision `
            -NotePropertyValue 'fp16' -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_directml_model_dir `
            -NotePropertyValue 'C:\path\to\OpenVINO-Bridge\work\ddpm_directml_probe_01\model-fp16' -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName conditioner_directml_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_100_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableShortTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName short_tail_256_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableShortTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName short_tail_256_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableTail128) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName short_tail_frames `
            -NotePropertyValue 128 -Force
    }
    if ($DisableTail128) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName short_tail_frames `
            -NotePropertyValue 256 -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableStageReuse) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_reuse_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableStageReuse) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_reuse_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_reuse_max_windows `
            -NotePropertyValue 4 -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_fast_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_100_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableTwelveWindowStageReuse) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_reuse_max_windows `
            -NotePropertyValue 12 -Force
    }
    if ($DisableTwelveWindowStageReuse) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_reuse_max_windows `
            -NotePropertyValue 4 -Force
    }
    if ($EnableFastGpuStages) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_fast_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableFastGpuStages) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_stage_fast_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableFixedShapeDdpm) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableFixedShapeDdpm) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_100_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableFixedShapeDdpm100) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_100_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableFixedShapeDdpm100) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddim_fixed_shape_100_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableGroupedGpuTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableGroupedGpuTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableGroupedShortTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableGroupedShortTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableFourWindowGpuTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_windows `
            -NotePropertyValue 4 -Force
    }
    if ($DisableFourWindowGpuTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_windows `
            -NotePropertyValue 2 -Force
    }
    if ($EnableTwelveWindowGpuTail) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_windows `
            -NotePropertyValue 12 -Force
    }
    if ($EnablePrecisionChoices) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_fp16_model_dir `
            -NotePropertyValue $Fp16ModelDir -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName ddpm_fp32_model_dir `
            -NotePropertyValue $SelectedFp32Dir -Force
    }
    if ($EnableGpuOverlap) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_overlap_experimental `
            -NotePropertyValue $true -Force
    }
    if ($EnableGpuHelper) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_mel_helper_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableGpuHelper) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_mel_helper_experimental `
            -NotePropertyValue $false -Force
    }
    if ($EnableGpuVae) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_vae_experimental `
            -NotePropertyValue $true -Force
    }
    if ($DisableGpuVae) {
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName gpu_vae_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_gpu_tail_experimental `
            -NotePropertyValue $false -Force
        $BridgeConfig.super_resolution | Add-Member -NotePropertyName grouped_short_tail_experimental `
            -NotePropertyValue $false -Force
    }
    $PendingConfig = "$InstalledConfig.pending-$Stamp"
    try {
        [System.IO.File]::WriteAllText($PendingConfig,
            ($BridgeConfig | ConvertTo-Json -Depth 20),
            [System.Text.UTF8Encoding]::new($false))
        Move-Item -LiteralPath $PendingConfig -Destination $InstalledConfig -Force -ErrorAction Stop
    } finally {
        if (Test-Path -LiteralPath $PendingConfig) {
            Remove-Item -LiteralPath $PendingConfig -Force
        }
    }
    Write-Host "Requested OpenVINO Bridge settings updated. Previous config backed up at $ConfigBackup"
} else {
    Write-Host 'OpenVINO Bridge updated. Your bridge_config.json was not changed.'
}
if (Test-Path -LiteralPath $InstalledConfig) {
    try {
        $BridgeConfig = Get-Content -LiteralPath $InstalledConfig -Raw | ConvertFrom-Json
        $DirectMLRequested = if ($null -ne $BridgeConfig.super_resolution.vocoder_directml_primary) {
            $BridgeConfig.super_resolution.vocoder_directml_primary
        } else {
            $BridgeConfig.super_resolution.vocoder_parallel_directml
        }
        $DirectMLState = if ($DirectMLRequested) {
            'enabled'
        } else {
            'disabled'
        }
        Write-Host "DirectML-first vocoder is $DirectMLState in the preserved config; CPU handles missing tiles."
        $DiffusionState = if ($BridgeConfig.super_resolution.ddpm_directml_experimental) {
            'enabled (experimental, CPU fallback on worker failure)'
        } else { 'disabled' }
        Write-Host "DirectML diffusion is $DiffusionState."
        Write-Host "DirectML diffusion precision is $($BridgeConfig.super_resolution.ddpm_directml_precision)."
        if ($BridgeConfig.super_resolution.ddpm_fp16_model_dir -and
            $BridgeConfig.super_resolution.ddpm_fp32_model_dir) {
            Write-Host 'AudioSR dialog precision choices: FP32 default, FP16 optional.'
        }
        $ConditionerState = if ($BridgeConfig.super_resolution.conditioner_directml_experimental) {
            'enabled (experimental, ONNX CPU then OpenVINO CPU fallback)'
        } else { 'disabled' }
        Write-Host "DirectML conditioner is $ConditionerState."
        $OverlapState = if ($BridgeConfig.super_resolution.gpu_overlap_experimental) {
            'enabled (experimental model-load overlap)'
        } else { 'disabled' }
        Write-Host "GPU overlap is $OverlapState."
        $HelperState = if ($BridgeConfig.super_resolution.gpu_mel_helper_experimental) {
            'enabled (experimental, auto-disables on failure or slowness)'
        } else { 'disabled' }
        Write-Host "GPU mel helper is $HelperState."
        $VaeState = if ($BridgeConfig.super_resolution.gpu_vae_experimental) {
            'enabled (experimental, OpenVINO CPU fallback)'
        } else { 'disabled' }
        Write-Host "GPU VAE is $VaeState."
        if ($BridgeConfig.super_resolution.ddpm_directml_precision -eq 'fp32') {
            Write-Host 'FP32 DirectML uses validated 5.12-second windows; an optional short GPU tail retries at 5.12 on failure.'
        } else {
            Write-Host 'Short DirectML windows use the existing 5.12s CPU and GPU validation reports when they match the installed models.'
        }
        Write-Host 'Conditioner compile/inference timing and a persistent CPU compiled-model cache are enabled.'
        $TailState = if ($BridgeConfig.super_resolution.short_tail_256_experimental) { 'enabled' } else { 'disabled' }
        $TailFrames = if ($BridgeConfig.super_resolution.short_tail_frames -eq 128) { 128 } else { 256 }
        Write-Host "Experimental final-tail window is $TailState (minimum $($TailFrames / 100) seconds)."
        $ReuseState = if ($BridgeConfig.super_resolution.gpu_stage_reuse_experimental) { 'enabled' } else { 'disabled' }
        $StageReuseWindows = if ($BridgeConfig.super_resolution.gpu_stage_reuse_max_windows -eq 12) { 12 } else { 4 }
        Write-Host "Experimental sequential GPU conditioner/DDIM stage reuse is $ReuseState (bounded batches of $StageReuseWindows windows)."
        $FastState = if ($BridgeConfig.super_resolution.gpu_stage_fast_experimental) { 'enabled' } else { 'disabled' }
        Write-Host "Fast GPU stages (no per-node traces) are $FastState."
        $FixedShapeState = if ($BridgeConfig.super_resolution.ddim_fixed_shape_experimental) { 'enabled' } else { 'disabled' }
        Write-Host "Validated FP32 50-step fixed-shape DDIM is $FixedShapeState (up to four 5.12-second windows per GPU session)."
        $Fixed100State = if ($BridgeConfig.super_resolution.ddim_fixed_shape_100_experimental) { 'enabled' } else { 'disabled' }
        Write-Host "Gated FP32 100-step fixed-shape DDIM is $Fixed100State (up to four 5.12-second windows per GPU session)."
        $GroupedState = if ($BridgeConfig.super_resolution.grouped_gpu_tail_experimental) { 'enabled' } else { 'disabled' }
        $GroupWindows = if ($BridgeConfig.super_resolution.grouped_gpu_tail_windows -in @(2, 4, 8, 12)) {
            $BridgeConfig.super_resolution.grouped_gpu_tail_windows
        } else { 2 }
        Write-Host "Sequential $GroupWindows-window GPU VAE/vocoder grouping is $GroupedState (experimental, CPU fallback)."
        $ShortGroupState = if ($BridgeConfig.super_resolution.grouped_short_tail_experimental) { 'enabled' } else { 'disabled' }
        Write-Host "Sequential two-window 1.28-second GPU tail grouping is $ShortGroupState (experimental, normal-path fallback)."
        Write-Host 'AudioSR uses Intel-style per-window source RMS by default; the dialog can turn it off.'
        Write-Host 'Whole-window silence bypass is disabled by default.'
        if ($BridgeConfig.super_resolution.gpu_vae_experimental -and
            $BridgeConfig.super_resolution.gpu_overlap_experimental) {
            Write-Host 'GPU vocoder preload queue is enabled; overlap requires a completed tile memory profile and measured headroom.'
        }
        $CpuGpuState = if ($BridgeConfig.super_resolution.vocoder_parallel_cpu_gpu) {
            'enabled (experimental, one CPU tile alongside one GPU worker)'
        } else { 'disabled' }
        Write-Host "CPU/GPU vocoder parallelism is $CpuGpuState."
        if ($BridgeConfig.super_resolution.job_root) {
            Write-Host "AudioSR jobs: $($BridgeConfig.super_resolution.job_root); idle jobs expire after $($BridgeConfig.super_resolution.job_retention_days) days on the next AudioSR run."
        }
    } catch {
        Write-Warning "Could not read DirectML setting from $InstalledConfig`: $_"
    }
}
Write-Host 'Restart Audacity 4 to load the updated extension.'
