# Installs the Scan2BIM add-in for the current user.
#   powershell -ExecutionPolicy Bypass -File install.ps1 [-RevitVersion 2025] [-Server http://host:8800]
param([string]$RevitVersion = "2025", [string]$Server = "")
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$proj = Join-Path $here "Scan2BIM.Revit\Scan2BIM.Revit.csproj"
dotnet build $proj -c Release -p:RevitVersion=$RevitVersion
$bin = Join-Path $here "Scan2BIM.Revit\bin\Release\net8.0-windows"
$target = Join-Path $env:APPDATA "Autodesk\Revit\Addins\$RevitVersion"
$dllDir = Join-Path $target "Scan2BIM"
New-Item -ItemType Directory -Force -Path $dllDir | Out-Null
Copy-Item (Join-Path $bin "Scan2BIM.Revit.dll") $dllDir -Force
$manifest = (Get-Content (Join-Path $bin "Scan2BIM.addin") -Raw) -replace "<Assembly>Scan2BIM.Revit.dll</Assembly>", "<Assembly>$dllDir\Scan2BIM.Revit.dll</Assembly>"
Set-Content -Path (Join-Path $target "Scan2BIM.addin") -Value $manifest -Encoding UTF8
if ($Server) {
  $cfgDir = Join-Path $env:APPDATA "Scan2BIM"
  New-Item -ItemType Directory -Force -Path $cfgDir | Out-Null
  @{ ServerUrl = $Server; Token = "" } | ConvertTo-Json | Set-Content (Join-Path $cfgDir "settings.json")
}
Write-Host "Scan2BIM installed for Revit $RevitVersion. Restart Revit; the 'Scan2BIM' ribbon tab appears."
