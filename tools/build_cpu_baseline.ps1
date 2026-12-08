# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

# Build native CPU baseline (MSVC via CMake). Does not alter GPU/global settings.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Src = Join-Path $Root "src\cpu"
$Build = Join-Path $Root "build-cpu"

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ tools not found" }

New-Item -ItemType Directory -Force -Path $Build | Out-Null
Push-Location $Build
try {
  cmake -G "Visual Studio 17 2022" -A x64 $Src
  cmake --build . --config Release
} finally {
  Pop-Location
}

$exe = Join-Path $Build "Release\eca_cpu_baseline.exe"
if (-not (Test-Path $exe)) {
  # Multi-config vs single-config layout
  $alt = Get-ChildItem -Path $Build -Recurse -Filter eca_cpu_baseline.exe | Select-Object -First 1
  if ($alt) { $exe = $alt.FullName }
}
Write-Host "Built: $exe"
& $exe selfcheck
