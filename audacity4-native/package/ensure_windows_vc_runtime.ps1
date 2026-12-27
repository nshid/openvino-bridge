param([string]$LogPath = '')

$ErrorActionPreference = 'Stop'
$key = 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64'
$runtime = Get-ItemProperty -Path $key -ErrorAction SilentlyContinue
if ($runtime -and $runtime.Installed -eq 1) {
    Write-Host "Microsoft Visual C++ x64 runtime ready: $($runtime.Version)"
    return
}

$root = Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge\prerequisites'
New-Item -ItemType Directory -Force -Path $root | Out-Null
$installer = Join-Path $root 'vc_redist.x64.exe'
$download = "$installer.download"
function Test-MicrosoftSignature([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    return $signature.Status -eq 'Valid' -and
        $signature.SignerCertificate -and
        $signature.SignerCertificate.Subject -match 'Microsoft Corporation'
}
if (-not (Test-MicrosoftSignature $installer)) {
    if ($LogPath) { Add-Content -LiteralPath $LogPath -Value 'Downloading Microsoft Visual C++ x64 Redistributable.' }
    Write-Host 'Downloading Microsoft Visual C++ x64 Redistributable.'
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri 'https://aka.ms/vc14/vc_redist.x64.exe' -OutFile $download -UseBasicParsing -TimeoutSec 600
        if (-not (Test-MicrosoftSignature $download)) { throw 'Downloaded Visual C++ runtime does not have a valid Microsoft signature.' }
        Move-Item -LiteralPath $download -Destination $installer -Force
    } finally {
        if (Test-Path -LiteralPath $download -PathType Leaf) { Remove-Item -LiteralPath $download -Force }
    }
}
if ($LogPath) { Add-Content -LiteralPath $LogPath -Value 'Installing Microsoft Visual C++ x64 Redistributable.' }
Write-Host 'Installing Microsoft Visual C++ x64 Redistributable. Windows may ask for administrator approval.'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($isAdmin) {
    $process = Start-Process -FilePath $installer -ArgumentList @('/install', '/quiet', '/norestart') -WindowStyle Hidden -Wait -PassThru
} else {
    # The bridge itself is a per-user install; only this machine-wide prerequisite needs UAC.
    $process = Start-Process -FilePath $installer -ArgumentList @('/install', '/quiet', '/norestart') -Verb RunAs -WindowStyle Hidden -Wait -PassThru
}
if ($process.ExitCode -notin @(0, 3010, 1638)) { throw "Microsoft Visual C++ runtime installation failed (exit $($process.ExitCode))." }
$runtime = Get-ItemProperty -Path $key -ErrorAction SilentlyContinue
if (-not $runtime -or $runtime.Installed -ne 1) { throw 'Microsoft Visual C++ runtime installation did not register the x64 runtime.' }
if ($process.ExitCode -eq 3010) { throw 'Microsoft Visual C++ runtime installed; restart Windows and run bridge setup again.' }
Write-Host "Microsoft Visual C++ x64 runtime ready: $($runtime.Version)"
