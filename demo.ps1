# demo.ps1 - one command demo: deploy (idempotent) + run on the bundled sample face
#
#   .\demo.ps1                       -> samples\sample_3d\  (obj + mtl + texture + report + preview)
#   .\demo.ps1 -Out D:\demo          -> custom output folder

param([string]$Out = "")

$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$py = $null
foreach ($cand in @("python", "python3", "py")) {
    try { & $cand --version 2>&1 | Out-Null; if ($LASTEXITCODE -eq 0) { $py = $cand; break } } catch { }
}
if (-not $py) { Write-Host "ERROR: python not found in PATH." -ForegroundColor Red; exit 1 }

Write-Host "--- 1/2 deploy (idempotent) ---"
& $py (Join-Path $here "deploy.py")
if ($LASTEXITCODE -ne 0) {
    Write-Host "deploy failed - put face3d_assets.zip next to deploy.py and retry" -ForegroundColor Yellow
    exit $LASTEXITCODE
}

$img = Join-Path $here "samples\sample_face.png"
if (-not (Test-Path $img)) { Write-Host "ERROR: samples\sample_face.png missing" -ForegroundColor Red; exit 4 }
if (-not $Out) { $Out = Join-Path $here "samples\sample_3d" }

Write-Host "`n--- 2/2 run on the bundled sample ---"
& $py (Join-Path $here "face3d.py") $img --out $Out --preview
$rc = $LASTEXITCODE
if ($rc -eq 0) { Write-Host "`nDEMO OK -> $Out" -ForegroundColor Green }
exit $rc
