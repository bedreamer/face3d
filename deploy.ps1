# deploy.ps1 - one-shot setup for the face3d tool (Windows / PowerShell)
#
#   .\deploy.ps1              install deps + download assets + self-test
#   .\deploy.ps1 -Check       only report what is missing, change nothing
#
# After this succeeds:
#   .\run.ps1 -Image C:\path\to\face.jpg -Preview

param(
    [switch]$Check,
    [switch]$SkipPip,
    [string]$ModelsDir = "",
    [string]$Pack = ""      # path to face3d_assets.zip (optional, auto-detected)
)

$ErrorActionPreference = "Continue"   # native stderr must not be treated as an exception
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

# --- locate a python interpreter -------------------------------------------------
$py = $null
foreach ($cand in @("python", "python3", "py")) {
    try {
        $v = & $cand --version 2>&1
        if ($LASTEXITCODE -eq 0) { $py = $cand; break }
    } catch { }
}
if (-not $py) {
    Write-Host "ERROR: python not found in PATH. Install Python 3.9+ and retry." -ForegroundColor Red
    exit 1
}
Write-Host "using interpreter: $py ($(& $py --version 2>&1))"

# --- delegate to deploy.py --------------------------------------------------------
$argsList = @("$here\deploy.py")
if ($Check)   { $argsList += "--check" }
if ($SkipPip) { $argsList += "--skip-pip" }
if ($ModelsDir) { $argsList += @("--models-dir", $ModelsDir) }
if ($Pack)      { $argsList += @("--pack", $Pack) }

& $py @argsList
exit $LASTEXITCODE
