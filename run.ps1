# run.ps1 - face photo -> 3D model (Windows / PowerShell)
#
#   .\run.ps1 -Image C:\pics\face.jpg
#   .\run.ps1 -Image C:\pics\face.jpg -Out D:\models\alice -Preview
#   .\run.ps1 -Image C:\pics\face.jpg -Subdiv 1 -NoTexture
#   .\run.ps1 -Image C:\pics\face.jpg -NoBlend        # skip model.blend (needs Blender)
#
# Output (default <image dir>\<image stem>_3d\):
#   model.obj  model.mtl  model_texture.png  model.glb  model.blend  model_report.json  [preview.png]

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Image,
    [string]$Out = "",
    [ValidateRange(0, 3)][int]$Subdiv = 2,
    [ValidateRange(0.0, 1.0)][double]$Alpha = 1.0,
    [int]$TextureSize = 1024,
    [switch]$Preview,
    [switch]$NoTexture,
    [switch]$NoBlend,
    [string]$BlenderExe = ""
)

$ErrorActionPreference = "Continue"   # native stderr must not be treated as an exception
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$py = $null
foreach ($cand in @("python", "python3", "py")) {
    try {
        & $cand --version 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) { $py = $cand; break }
    } catch { }
}
if (-not $py) {
    Write-Host "ERROR: python not found in PATH." -ForegroundColor Red
    exit 1
}

$argsList = @("$here\face3d.py", $Image, "--subdiv", "$Subdiv", "--alpha", "$Alpha", "--texture-size", "$TextureSize")
if ($Out)        { $argsList += @("--out", $Out) }
if ($Preview)    { $argsList += "--preview" }
if ($NoTexture)  { $argsList += "--no-texture" }
if ($NoBlend)    { $argsList += "--no-blend" }
if ($BlenderExe) { $argsList += @("--blender", $BlenderExe) }

& $py @argsList
$rc = $LASTEXITCODE
if ($rc -eq 2) { Write-Host "no face found in the image" -ForegroundColor Yellow }
if ($rc -eq 3) { Write-Host "assets missing - run .\deploy.ps1 first" -ForegroundColor Yellow }
exit $rc
