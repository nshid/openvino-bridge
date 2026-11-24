$ErrorActionPreference = 'Stop'
$trialRoot = [System.IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $PSScriptRoot) 'trial-output'))
$root = [System.IO.Path]::GetFullPath((Join-Path $trialRoot ('musicgen-registry-test-' + [guid]::NewGuid().ToString('N'))))
if (-not $root.StartsWith($trialRoot.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Test directory escaped trial-output.'
}
$extensionRoot = Join-Path $root 'extensions'
$manifestDir = Join-Path $extensionRoot 'openvino-bridge-music-generation'
$manifestPath = Join-Path $manifestDir 'manifest.json'
$registryPath = Join-Path $root 'known_audio_plugins.json'
$repair = Join-Path (Split-Path -Parent $PSScriptRoot) 'audacity4-native\repair_windows_music_generation_registry.ps1'
try {
    New-Item -ItemType Directory -Path $manifestDir -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path (Split-Path -Parent $PSScriptRoot) 'audacity4-native\manifest_music_generation.json') -Destination $manifestPath
    $stale = @{ path = $manifestPath; meta = @{ attributes = @{
        module = 'muse://extensions/openvino-bridge-music-generation'; type = 'Effect'
    } } }
    $other = @{ path = (Join-Path $root 'other\manifest.json'); meta = @{ attributes = @{
        module = 'muse://extensions/other'; type = 'Effect'
    } } }
    @{ plugins = @($stale, $other) } | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $registryPath
    & $repair -ExtensionRoot $extensionRoot -RegistryPath $registryPath -CheckOnly
    if (@((Get-Content -LiteralPath $registryPath -Raw | ConvertFrom-Json).plugins).Count -ne 2) { throw 'CheckOnly changed the registry.' }
    & $repair -ExtensionRoot $extensionRoot -RegistryPath $registryPath
    $remaining = @((Get-Content -LiteralPath $registryPath -Raw | ConvertFrom-Json).plugins)
    if ($remaining.Count -ne 1 -or $remaining[0].meta.attributes.module -ne 'muse://extensions/other') {
        throw 'Repair removed the wrong plugin entry.'
    }
    if (@(Get-ChildItem -LiteralPath $root -Filter 'known_audio_plugins.json.backup-*').Count -ne 1) { throw 'Registry backup missing.' }
    & $repair -ExtensionRoot $extensionRoot -RegistryPath $registryPath
    Write-Output 'Windows MusicGen registry repair: OK'
} finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
