<#
.SYNOPSIS
  Creates the project's own virtual environment (.venv) and installs the pinned
  dependencies into it. Nothing is installed into any existing Python.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\install.ps1
  powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Dev   # also installs pytest
#>
param(
    [switch]$Dev
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Find-Python {
    # Supported: CPython 3.11, 3.12, 3.13 (64-bit). 3.12 is the tested version.
    foreach ($version in '3.12', '3.13', '3.11') {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $path = & py "-$version" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $path) { return $path.Trim() }
        }
    }
    $candidate = Get-Command python -ErrorAction SilentlyContinue
    if ($candidate) {
        $ok = & $candidate.Source -c "import sys; print(int((3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32))" 2>$null
        if ($ok -eq '1') { return $candidate.Source }
    }
    return $null
}

$python = Find-Python
if (-not $python) {
    Write-Host 'No supported Python found (need 64-bit CPython 3.11, 3.12 or 3.13).' -ForegroundColor Red
    Write-Host 'Install it with:  winget install Python.Python.3.12'
    Write-Host 'then open a new terminal and run this script again.'
    exit 1
}
Write-Host "Using Python: $python"

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPython)) {
    Write-Host 'Creating virtual environment .venv ...'
    & $python -m venv (Join-Path $root '.venv')
    if ($LASTEXITCODE -ne 0) { Write-Host 'Could not create the virtual environment.' -ForegroundColor Red; exit 1 }
}

& $venvPython -m pip install --upgrade pip --quiet
$requirements = 'requirements.txt'
if ($Dev) { $requirements = 'requirements-dev.txt' }
Write-Host "Installing $requirements ..."
& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) { Write-Host 'Dependency installation failed.' -ForegroundColor Red; exit 1 }

# Make the "facefx" package importable from the virtual environment.
& $venvPython -m pip install --no-deps -e . --quiet
if ($LASTEXITCODE -ne 0) { Write-Host 'Could not install the facefx package.' -ForegroundColor Red; exit 1 }

Write-Host ''
Write-Host 'Phase 1 hardware check:' -ForegroundColor Cyan
& $venvPython -m facefx.hardware
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host ''
Write-Host 'Done. Next: powershell -ExecutionPolicy Bypass -File scripts\benchmark.ps1' -ForegroundColor Green
