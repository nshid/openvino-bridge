param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [Parameter(Mandatory = $true)][string]$Destination
)

$ErrorActionPreference = 'Stop'

function Read-TarBytes([System.IO.Stream]$Stream, [byte[]]$Buffer, [int]$Offset, [int]$Count) {
    $filled = 0
    while ($filled -lt $Count) {
        $read = $Stream.Read($Buffer, $Offset + $filled, $Count - $filled)
        if ($read -le 0) { throw 'Portable Python archive ended unexpectedly.' }
        $filled += $read
    }
}

function Get-TarText([byte[]]$Header, [int]$Offset, [int]$Count) {
    $text = [Text.Encoding]::UTF8.GetString($Header, $Offset, $Count)
    return ($text.Split([char]0)[0]).TrimEnd()
}

$archivePath = [IO.Path]::GetFullPath($Archive)
if (-not (Test-Path -LiteralPath $archivePath -PathType Leaf)) { throw 'Portable Python archive is missing.' }
$destinationPath = [IO.Path]::GetFullPath($Destination)
[IO.Directory]::CreateDirectory($destinationPath) | Out-Null
$destinationPrefix = $destinationPath.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
$source = [IO.File]::OpenRead($archivePath)
$gzip = $null
try {
    $gzip = New-Object IO.Compression.GZipStream($source, [IO.Compression.CompressionMode]::Decompress)
    $header = New-Object byte[] 512
    $buffer = New-Object byte[] 65536
    $entries = 0
    [long]$totalBytes = 0
    while ($true) {
        $first = $gzip.Read($header, 0, 512)
        if ($first -eq 0) { throw 'Portable Python archive has no end marker.' }
        if ($first -lt 512) { Read-TarBytes $gzip $header $first (512 - $first) }
        $isEnd = $true
        foreach ($value in $header) { if ($value -ne 0) { $isEnd = $false; break } }
        if ($isEnd) { break }

        $name = Get-TarText $header 0 100
        $prefix = Get-TarText $header 345 155
        if ($prefix) { $name = "$prefix/$name" }
        $sizeText = (Get-TarText $header 124 12).Trim()
        if ($sizeText -notmatch '^[0-7]+$') { throw 'Portable Python archive has an invalid tar size.' }
        [long]$size = [Convert]::ToInt64($sizeText, 8)
        if ($size -lt 0 -or $size -gt 1073741824) { throw 'Portable Python archive has an invalid file length.' }
        $type = [char]$header[156]
        if ($type -ne [char]0 -and $type -ne '0' -and $type -ne '5') {
            throw "Unsupported portable Python archive entry type: $type"
        }
        if ($name -notmatch '^python/') { throw 'Portable Python archive contains an unexpected path.' }
        $relative = $name.Replace('/', [IO.Path]::DirectorySeparatorChar).TrimEnd('\', '/')
        $path = [IO.Path]::GetFullPath((Join-Path $destinationPath $relative))
        if (-not $path.StartsWith($destinationPrefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Portable Python archive contains a path outside the staging directory.'
        }
        if ($type -eq '5') {
            if ($size -ne 0) { throw 'Portable Python archive has a nonempty directory entry.' }
            [IO.Directory]::CreateDirectory($path) | Out-Null
        } else {
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($path)) | Out-Null
            $target = [IO.File]::Create($path)
            try {
                [long]$remaining = $size
                while ($remaining -gt 0) {
                    $count = [int][Math]::Min($buffer.Length, $remaining)
                    $read = $gzip.Read($buffer, 0, $count)
                    if ($read -le 0) { throw 'Portable Python archive ended during a file.' }
                    $target.Write($buffer, 0, $read)
                    $remaining -= $read
                }
            } finally { $target.Dispose() }
        }
        $padding = [int]((512 - ($size % 512)) % 512)
        if ($padding -gt 0) { Read-TarBytes $gzip $buffer 0 $padding }
        $totalBytes += $size
        $entries++
        if ($entries -gt 100000 -or $totalBytes -gt 4294967296) {
            throw 'Portable Python archive exceeds extraction limits.'
        }
    }
    if ($entries -eq 0) { throw 'Portable Python archive is empty.' }
    "Extracted $entries portable Python files."
} finally {
    if ($gzip) { $gzip.Dispose() } else { $source.Dispose() }
}
