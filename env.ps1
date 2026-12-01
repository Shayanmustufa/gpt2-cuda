# env.ps1 — sets up the build/run environment for this project in the CURRENT PowerShell session.
# Usage:  . .\env.ps1        (note the leading dot: it must be dot-sourced)
#
# What it does:
#   * imports the MSVC 14.44 (VS 2022 v143) compiler environment — the newest MSVC that nvcc 12.8 supports
#   * puts CUDA 12.8 bin (nvcc, cublas DLLs) and the project venv (python, cmake, ninja) on PATH
#   * points Hugging Face / pip caches at D:\PDC_PROJECT\cache
# It is idempotent: running it twice does nothing the second time.

$savedErrorAction = $ErrorActionPreference  # restored at the end: this file is dot-sourced into the user's shell
$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$CudaRoot    = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$MsvcVersion = '14.44'
$VsInstaller = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer"

function Import-MsvcEnv {
    if ($env:VCToolsVersion -and $env:VCToolsVersion.StartsWith($MsvcVersion)) { return }
    $vswhere = Join-Path $VsInstaller 'vswhere.exe'
    $vsPath  = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { $vsPath = & $vswhere -latest -products * -property installationPath }
    $vcvars  = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found under $vsPath" }
    $dump = cmd /c "set `"PATH=$VsInstaller;%PATH%`" && `"$vcvars`" -vcvars_ver=$MsvcVersion >nul 2>&1 && set"
    if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat -vcvars_ver=$MsvcVersion failed" }
    foreach ($line in $dump) {
        if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
    }
    if (-not $env:VCToolsVersion.StartsWith($MsvcVersion)) { throw "Expected MSVC $MsvcVersion, got $env:VCToolsVersion" }
}

Import-MsvcEnv

$prepend = @("$CudaRoot\bin", "$CudaRoot\libnvvp", "$ProjectRoot\.venv\Scripts")
foreach ($p in $prepend) {
    if (-not ($env:PATH -split ';' | Where-Object { $_ -eq $p })) { $env:PATH = "$p;$env:PATH" }
}
$env:CUDA_PATH     = $CudaRoot
$env:HF_HOME       = "$ProjectRoot\cache\hf"
$env:PIP_CACHE_DIR = "$ProjectRoot\cache\pip"
$env:PYTHONUTF8    = '1'

Write-Host "env: MSVC $env:VCToolsVersion | CUDA $CudaRoot | venv $ProjectRoot\.venv" -ForegroundColor DarkGray
$ErrorActionPreference = $savedErrorAction
