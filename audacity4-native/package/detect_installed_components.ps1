param(
    [Parameter(Mandatory)][string]$ExtensionRoot,
    [Parameter(Mandatory)][string]$OutputFile
)

$ErrorActionPreference = 'Stop'
$selected = [System.Collections.Generic.List[string]]::new()

function Read-BridgeConfig([string]$name) {
    $path = Join-Path (Join-Path $ExtensionRoot $name) 'bridge_config.json'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    try { return Get-Content -LiteralPath $path -Raw | ConvertFrom-Json }
    catch { return $null }
}

function Select-Component([string]$name) {
    if (-not $selected.Contains($name)) { $selected.Add($name) }
}

$sr = Read-BridgeConfig 'openvino-bridge'
if ($sr -and $sr.super_resolution) {
    $models = @($sr.super_resolution.available_models | Where-Object { $_ })
    $hasBasic = $models -contains 'basic'
    $hasSpeech = $models -contains 'speech'
    if (-not $models.Count) { $hasBasic = $true }
    if ($hasBasic -or $hasSpeech) {
        Select-Component 'audiosr'
        if ($hasBasic) { Select-Component 'audiosr\basic' }
        if ($hasSpeech) { Select-Component 'audiosr\speech' }
        if ($hasBasic) {
            if ($sr.super_resolution.ddpm_fp32_model_dir) { Select-Component 'audiosr\fp32' }
            if ($sr.super_resolution.ddpm_fp16_model_dir) { Select-Component 'audiosr\fp16' }
        }
    }
}

$noise = Read-BridgeConfig 'openvino-bridge-noise-suppression'
if ($noise -and $noise.noise_suppression) {
    $variants = @($noise.noise_suppression.available_models | Where-Object { $_ })
    if ($variants.Count) {
        Select-Component 'noise'
        foreach ($variant in @('deepfilternet2', 'deepfilternet3', 'denseunet')) {
            if ($variants -contains $variant) { Select-Component "noise\$variant" }
        }
    }
}

$music = Read-BridgeConfig 'openvino-bridge-music-separation'
if ($music -and $music.music_separation) { Select-Component 'music' }

$transcription = Read-BridgeConfig 'openvino-bridge-transcription'
if ($transcription -and $transcription.transcription) {
    $models = @($transcription.transcription.available_models | Where-Object { $_ })
    if (-not $models.Count -and $transcription.transcription.model_name) {
        $models = @($transcription.transcription.model_name)
    }
    $modelMap = @{
        'ggml-base.bin' = 'base'; 'ggml-small.bin' = 'small_standard'
        'ggml-small.en-tdrz.bin' = 'small'; 'ggml-medium.bin' = 'medium'
        'ggml-large-v1.bin' = 'large_v1'; 'ggml-large-v2.bin' = 'large_v2'
        'ggml-large-v3.bin' = 'large_v3'
    }
    if ($models.Count) {
        Select-Component 'transcription'
        foreach ($model in $models) {
            $key = ([string]$model).ToLowerInvariant()
            if ($modelMap.ContainsKey($key)) { Select-Component "transcription\$($modelMap[$key])" }
        }
        if ($transcription.transcription.speaker_turns_available -and $selected.Contains('transcription\small')) {
            Select-Component 'transcription\speaker'
        }
    }
}

$musicgen = Read-BridgeConfig 'openvino-bridge-music-generation'
if ($musicgen -and $musicgen.music_generation) {
    Select-Component 'musicgen'
    Select-Component 'musicgen\mono'
    if ($musicgen.music_generation.stereo_available) { Select-Component 'musicgen\stereo' }
}

[System.IO.File]::WriteAllText([System.IO.Path]::GetFullPath($OutputFile),
    ($selected -join ','), [System.Text.UTF8Encoding]::new($false))
