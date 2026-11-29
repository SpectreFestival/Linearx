# Build PyLinearx and copy the extension plus its type stub into this example directory.
#
# Usage (PowerShell):
#   .\build.ps1
#   $env:PYTHON = "A:\Msys2\ucrt64\bin\python.exe"; .\build.ps1
#
# The Python executable used here must match the executable used to run demo.py.

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ExampleDir = $PSScriptRoot
$RootDir = (Resolve-Path (Join-Path $ExampleDir "..\..")).Path
$BuildDir = Join-Path $ExampleDir "build"

$Cmake = if ($env:CMAKE) { $env:CMAKE } else { "cmake" }
$PythonExe = if ($env:PYTHON) {
    $env:PYTHON
} else {
    (Get-Command python -ErrorAction Stop).Source
}

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

Write-Host "Root:      $RootDir"
Write-Host "Build dir: $BuildDir"
Write-Host "Python:    $PythonExe"

& $Cmake -S $RootDir -B $BuildDir `
    -DCMAKE_BUILD_TYPE=Release `
    -DLINEARX_BUILD_BENCHMARKS=OFF `
    -DLINEARX_BUILD_TESTS=OFF `
    -DLINEARX_BUILD_PYTHON=ON `
    "-DPython_EXECUTABLE=$PythonExe"

if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE"
}

& $Cmake --build $BuildDir --config Release --target PyLinearx

if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE"
}

$Extension = Get-ChildItem -LiteralPath $BuildDir -Recurse -File |
    Where-Object { $_.Name -like "linearx*.pyd" -or $_.Name -like "linearx*.so" } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if ($null -eq $Extension) {
    throw "Could not find linearx*.pyd or linearx*.so under $BuildDir"
}

Get-ChildItem -LiteralPath $ExampleDir -File |
    Where-Object { $_.Name -like "linearx*.pyd" -or $_.Name -like "linearx*.so" } |
    Remove-Item -Force

Copy-Item -LiteralPath $Extension.FullName -Destination $ExampleDir -Force
Copy-Item -LiteralPath (Join-Path $RootDir "Python\linearx.pyi") `
    -Destination (Join-Path $ExampleDir "linearx.pyi") -Force

Write-Host "Copied: $($Extension.Name)"
Write-Host "Run:"
Write-Host "  & `"$PythonExe`" `"$(Join-Path $ExampleDir 'demo.py')`""
