param(
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RegistryPath = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\known_audio_plugins.json'),
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$manifestPath = Join-Path $ExtensionRoot 'openvino-bridge-music-generation\manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "MusicGen manifest is missing: $manifestPath"
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$effect = @($manifest.contributes.'audacity.effects') | Where-Object {
    $_.id -eq 'openvino-bridge-music-generation'
} | Select-Object -First 1
if (-not $effect -or $effect.group -ne 'generate' -or
    $manifest.uri -ne 'muse://extensions/openvino-bridge-music-generation') {
    throw 'The installed MusicGen manifest is not registered as a generator.'
}
if (-not (Test-Path -LiteralPath $RegistryPath -PathType Leaf)) {
    Write-Host 'No Audacity plugin registry exists yet; the next launch will discover MusicGen.'
    return
}
$registry = Get-Content -LiteralPath $RegistryPath -Raw | ConvertFrom-Json
if ($null -eq $registry.plugins) { throw 'Unexpected Audacity plugin registry format.' }
$module = 'muse://extensions/openvino-bridge-music-generation'
$expectedPath = [System.IO.Path]::GetFullPath($manifestPath)
$stale = @($registry.plugins | Where-Object {
    $_.meta.attributes.module -eq $module -and
    $_.meta.attributes.type -ne 'Generator' -and
    [System.IO.Path]::GetFullPath($_.path).Equals(
        $expectedPath, [System.StringComparison]::OrdinalIgnoreCase)
})
Write-Host "Stale MusicGen registry entries: $($stale.Count)"
if ($CheckOnly -or $stale.Count -eq 0) { return }
if (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue) {
    throw 'Close Audacity 4 before refreshing its MusicGen plugin registry.'
}
$originalCount = @($registry.plugins).Count
$registry.plugins = @($registry.plugins | Where-Object {
    $_.meta.attributes.module -ne $module -or
    $_.meta.attributes.type -eq 'Generator' -or
    -not [System.IO.Path]::GetFullPath($_.path).Equals(
        $expectedPath, [System.StringComparison]::OrdinalIgnoreCase)
})
$temporary = "$RegistryPath.tmp-$([guid]::NewGuid().ToString('N'))"
$backup = "$RegistryPath.backup-$([guid]::NewGuid().ToString('N'))"
try {
    [System.IO.File]::WriteAllText($temporary,
        ($registry | ConvertTo-Json -Depth 64), [System.Text.UTF8Encoding]::new($false))
    $check = Get-Content -LiteralPath $temporary -Raw | ConvertFrom-Json
    if (@($check.plugins).Count + $stale.Count -ne $originalCount) {
        throw 'Updated Audacity plugin registry failed validation.'
    }
    [System.IO.File]::Replace($temporary, $RegistryPath, $backup)
    Write-Host "Removed $($stale.Count) stale MusicGen entry; Audacity will rediscover the generator on launch."
    Write-Host "Plugin registry backup: $backup"
} finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
}
