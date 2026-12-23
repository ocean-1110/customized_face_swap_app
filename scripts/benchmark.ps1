<#
.SYNOPSIS
  Phase 2: downloads the candidate models (if missing) and benchmarks every
  model on every inference backend this computer offers.

  Close other programs first and keep the laptop on mains power: background
  load and battery power limits change the numbers.

.PARAMETER AcceptRestricted
  Also download the face models whose licence is non-commercial, research-only
  or not published (see docs\model-selection.md). Without it only the
  detector, landmark and verification models are benchmarked.

.PARAMETER Quick
  Shorter measurement (about a third of the time), for a first look.

.PARAMETER Camera
  Webcam index (usually 0) for an extra pipeline run on real camera frames.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\benchmark.ps1 -AcceptRestricted -Camera 0
#>
param(
    [switch]$AcceptRestricted,
    [switch]$Quick,
    [int]$Camera = -1,
    [string]$Models = '',
    [string]$Backends = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPython)) {
    Write-Host 'Run scripts\install.ps1 first.' -ForegroundColor Red
    exit 1
}

$download = @('-m', 'facefx.models.download')
if ($Models) { $download += @('--models', $Models) }
if ($AcceptRestricted) { $download += '--accept-restricted' }
& $venvPython @download
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Some downloads failed; benchmarking the models that are present.' -ForegroundColor Yellow
}

$bench = @('-m', 'facefx.bench')
if ($Quick) { $bench += '--quick' }
if ($Camera -ge 0) { $bench += @('--camera', "$Camera") }
if ($Models) { $bench += @('--models', $Models) }
if ($Backends) { $bench += @('--backends', $Backends) }
& $venvPython @bench
exit $LASTEXITCODE
