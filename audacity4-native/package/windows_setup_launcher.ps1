param(
    [string]$AudacityExe,
    [string]$ExtensionRoot,
    [string]$ModelRoot,
    [string]$EffectList,
    [string]$AudioSrModelList,
    [string]$AudioSrPrecisionList,
    [string]$NoiseModelList,
    [string]$MusicGenStereo,
    [string]$WhisperSpeakerTurns,
    [string]$WhisperModelList,
    [string]$ProgressFile,
    [string]$StatusFile,
    [string]$CancelFile
)

$ErrorActionPreference = 'Stop'
$env:OPENVINO_BRIDGE_UNATTENDED = '1'
$logDir = Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge\setup-logs'
$writer = $null
$exitCode = 0
$transaction = $null
$snapshots = @{}
$progressWriter = $null
$rollbackFailed = $false
function Format-BridgeDetailLine([string]$Line) {
    $text = $Line.Trim()
    if (-not $text) { return $null }
    if ($text -match '^bridge_(stage|task_done|total_tasks)=') { return $text }
    if ($text -match '^(Requirement already satisfied:|Using cached |\[notice\]|Windows SDK root:|Compiler can resolve |Linker can resolve |Developer PowerShell build environment ready:)') { return $null }
    if ($text -match '^Downloading https?://\S+/([^/\s]+)\s+\(([^)]+)\)') {
        $packageName = [uri]::UnescapeDataString($Matches[1])
        return "Downloading Python package: $packageName ($($Matches[2]))"
    }
    if ($text -match '^\s*[-━]+\s+([\d.]+/[\d.]+\s+[KMG]B.*)$') {
        return "Python package download: $($Matches[1])"
    }
    if ($text -match '^Collecting (.+)$') { return "Resolving Python package: $($Matches[1])" }
    if ($text -match '^Installing collected packages: (.+)$') { return "Installing Python packages: $($Matches[1])" }
    if ($text -match '^Successfully installed (.+)$') { return "Python packages installed: $($Matches[1])" }
    return $text
}
try {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    if ($StatusFile) { [System.IO.File]::WriteAllText($StatusFile, 'running') }
    if ($ProgressFile) {
        $progressWriter = [System.IO.StreamWriter]::new($ProgressFile, $false, [System.Text.UTF8Encoding]::new($false))
        $progressWriter.AutoFlush = $true
    }
    $log = Join-Path $logDir ('launcher-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
    $writer = [System.IO.StreamWriter]::new($log, $false, [System.Text.UTF8Encoding]::new($false))
    $writer.AutoFlush = $true
    $writer.WriteLine("Launcher started: $(Get-Date -Format o)")
    if ((Split-Path -Leaf $ExtensionRoot) -ine 'extensions') {
        throw 'Extension destination must be a directory named extensions.'
    }
    $transaction = Join-Path $logDir ('transaction-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $transaction -Force | Out-Null
    $effectNames = @{
        AudioSR = 'openvino-bridge'; NoiseSuppression = 'openvino-bridge-noise-suppression'
        MusicSeparation = 'openvino-bridge-music-separation'
        Transcription = 'openvino-bridge-transcription'
        MusicGeneration = 'openvino-bridge-music-generation'
    }
    foreach ($effect in ($EffectList -split ',')) {
        $name = $effectNames[$effect.Trim()]
        if (-not $name) { throw "Unknown effect in transaction: $effect" }
        $target = Join-Path $ExtensionRoot $name
        $exists = Test-Path -LiteralPath $target -PathType Container
        if ($exists) {
            Copy-Item -LiteralPath $target -Destination (Join-Path $transaction $name) -Recurse -Force
        }
        $snapshots[$name] = $exists
    }
    $writer.WriteLine("Extension rollback snapshot ready: $transaction")
    $setup = Join-Path (Split-Path -Parent $PSScriptRoot) 'setup_package_windows.ps1'
    $parameters = @{
        AudacityExe = $AudacityExe; ExtensionRoot = $ExtensionRoot
        ModelRoot = $ModelRoot; EffectList = $EffectList
        AudioSrModelList = $AudioSrModelList
        AudioSrPrecisionList = $AudioSrPrecisionList
        NoiseModelList = $NoiseModelList
        MusicGenStereo = $MusicGenStereo
        WhisperSpeakerTurns = $WhisperSpeakerTurns
        WhisperModelList = $WhisperModelList
    }
    & $setup @parameters *>&1 | ForEach-Object {
        $line = [string]$_
        $writer.WriteLine($line)
        $detail = Format-BridgeDetailLine $line
        if ($progressWriter -and $null -ne $detail) { $progressWriter.WriteLine($detail) }
        Write-Output $line
        if ($CancelFile -and (Test-Path -LiteralPath $CancelFile)) {
            throw 'Installation canceled by user.'
        }
    }
    if (-not $?) { throw "Bridge setup returned an error. See $log" }
} catch {
    $message = "Launcher failure: $($_.ToString())"
    if ($writer) { $writer.WriteLine($message) }
    if ($progressWriter) { $progressWriter.WriteLine('bridge_stage=Restoring previous extensions') }
    if ($progressWriter) { $progressWriter.WriteLine($message) }
    Write-Output $message
    $exitCode = 1
    if ($transaction -and $snapshots.Count) {
        foreach ($name in $snapshots.Keys) {
            try {
                $target = Join-Path $ExtensionRoot $name
                if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
                if ($snapshots[$name]) {
                    Copy-Item -LiteralPath (Join-Path $transaction $name) -Destination $target -Recurse -Force
                }
                $line = "Rolled back extension: $name"
                if ($writer) { $writer.WriteLine($line) }
                if ($progressWriter) { $progressWriter.WriteLine($line) }
            } catch {
                $rollbackFailed = $true
                $line = "ROLLBACK FAILED for ${name}: $($_.ToString())"
                if ($writer) { $writer.WriteLine($line) }
                if ($progressWriter) { $progressWriter.WriteLine($line) }
            }
        }
    }
} finally {
    if ($transaction -and -not $rollbackFailed -and (Test-Path -LiteralPath $transaction)) {
        try { Remove-Item -LiteralPath $transaction -Recurse -Force }
        catch { if ($writer) { $writer.WriteLine("Snapshot cleanup failed: $($_.ToString())") } }
    }
    if ($StatusFile) { [System.IO.File]::WriteAllText($StatusFile, [string]$exitCode) }
    if ($writer) { $writer.Dispose() }
    if ($progressWriter) { $progressWriter.Dispose() }
}
exit $exitCode
