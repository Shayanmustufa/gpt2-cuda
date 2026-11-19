# build.ps1 — one-command build.
# Usage:  .\build.ps1                 (Release build of all targets)
#         .\build.ps1 -Config Debug
#         .\build.ps1 -Clean          (wipe the build dir first)
#         .\build.ps1 -Target gpt2    (build a single target)
# Output: build\<Config>\bin\*.exe
param(
    [ValidateSet('Release', 'Debug', 'RelWithDebInfo')][string]$Config = 'Release',
    [switch]$Clean,
    [string]$Target = ''
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\env.ps1"

$buildDir = Join-Path $PSScriptRoot "build\$Config"
if ($Clean -and (Test-Path $buildDir)) { Remove-Item -Recurse -Force $buildDir }

if (-not (Test-Path (Join-Path $buildDir 'build.ninja'))) {
    & cmake -S $PSScriptRoot -B $buildDir -G Ninja `
        "-DCMAKE_BUILD_TYPE=$Config" `
        "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" `
        "-DCMAKE_MAKE_PROGRAM=$PSScriptRoot/.venv/Scripts/ninja.exe"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
}

$buildArgs = @('--build', $buildDir)
if ($Target) { $buildArgs += @('--target', $Target) }
& cmake @buildArgs
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
Write-Host "Build OK -> $buildDir\bin" -ForegroundColor Green
