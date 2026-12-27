param(
    [string]$BasePython = '',
    [Parameter(Mandatory = $true)][string]$Target
)

$ErrorActionPreference = 'Stop'
if (-not $BasePython) {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $candidate = (& $launcher.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null | Select-Object -Last 1)
        if ($LASTEXITCODE -eq 0 -and $candidate) { $BasePython = $candidate }
    }
    if (-not $BasePython) { $BasePython = (Get-Command python.exe -ErrorAction Stop).Source }
}
if (-not (Test-Path -LiteralPath $BasePython -PathType Leaf)) {
    throw "Python for virtual environment is missing: $BasePython"
}
$venvPython = Join-Path $Target 'Scripts\python.exe'
if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
    & $venvPython -m pip --version 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { return }
}
Write-Host "Creating Python environment: $Target"
& $BasePython -m venv --without-pip $Target
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "Could not create Python environment: $Target"
}
for ($attempt = 1; $attempt -le 3; $attempt++) {
    & $venvPython -m ensurepip --upgrade --default-pip 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {
        & $venvPython -m pip --version 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { return }
    }
    if ($attempt -lt 3) {
        Write-Host "Retrying Python pip bootstrap ($attempt/3)."
        Start-Sleep -Seconds 2
    }
}
throw "Python pip bootstrap failed after three attempts: $Target"
