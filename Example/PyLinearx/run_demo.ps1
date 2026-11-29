# Build PyLinearx when needed and run the demo with the selected Python interpreter.

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ExampleDir = $PSScriptRoot
$PythonExe = if ($env:PYTHON) {
    $env:PYTHON
} else {
    (Get-Command python -ErrorAction Stop).Source
}

$Extension = Get-ChildItem -LiteralPath $ExampleDir -File |
    Where-Object { $_.Name -like "linearx*.pyd" -or $_.Name -like "linearx*.so" } |
    Select-Object -First 1

if ($null -eq $Extension) {
    & (Join-Path $ExampleDir "build.ps1")
}

& $PythonExe (Join-Path $ExampleDir "demo.py")
