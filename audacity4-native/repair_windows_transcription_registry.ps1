param(
    [string]$ExtensionRoot = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions'),
    [string]$RegistryPath = (Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\known_audio_plugins.json')
)

$ErrorActionPreference = 'Stop'
if (Get-Process -Name Audacity4 -ErrorAction SilentlyContinue) {
    throw 'Close Audacity 4 before refreshing its transcription plugin registry.'
}

$manifestPath = Join-Path $ExtensionRoot 'openvino-bridge-transcription\manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "Transcription manifest is missing: $manifestPath"
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$effect = @($manifest.contributes.'audacity.effects') | Where-Object {
    $_.id -eq 'openvino-bridge-transcription'
} | Select-Object -First 1
if (-not $effect -or $effect.group -ne 'effect' -or
    $effect.title -ne 'OpenVINO Whisper Transcription') {
    throw 'The installed transcription manifest does not register the expected Effect entry.'
}
if (-not (Test-Path -LiteralPath $RegistryPath -PathType Leaf)) {
    Write-Host 'No Audacity plugin registry exists yet; the next launch will scan extensions.'
    return
}

$registry = Get-Content -LiteralPath $RegistryPath -Raw | ConvertFrom-Json
if ($null -eq $registry.plugins) { throw 'Unexpected Audacity plugin registry format.' }
$originalCount = @($registry.plugins).Count
$module = 'muse://extensions/openvino-bridge-transcription'
$expectedPath = [System.IO.Path]::GetFullPath($manifestPath)
$stale = @($registry.plugins | Where-Object {
    $_.meta.attributes.module -eq $module -and
    [System.IO.Path]::GetFullPath($_.path).Equals(
        $expectedPath, [System.StringComparison]::OrdinalIgnoreCase)
})
if ($stale.Count -eq 0) {
    Write-Host 'No cached transcription entry needs refreshing.'
    return
}
$registry.plugins = @($registry.plugins | Where-Object {
    $_.meta.attributes.module -ne $module -or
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
    Write-Host "Removed $($stale.Count) cached transcription entry; Audacity will rediscover the Effect on launch."
    Write-Host "Plugin registry backup: $backup"
} finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
}
