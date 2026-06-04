param(
    [string]$Python = "python",
    [string]$VenvDir = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

if ([string]::IsNullOrWhiteSpace($VenvDir)) {
    $VenvDir = Join-Path ([System.IO.Path]::GetTempPath()) "stl-hole-tool-gui-venv"
}

Write-Host "Creating GUI build virtual environment..."
if (Test-Path $VenvDir) {
    Remove-Item -Recurse -Force -LiteralPath $VenvDir
}
& $Python -m venv $VenvDir
if ($LASTEXITCODE -ne 0) { throw "venv creation failed with exit code $LASTEXITCODE" }

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
Write-Host "Installing GUI build dependencies..."
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed with exit code $LASTEXITCODE" }
& $VenvPython -m pip install -r requirements-gui.txt
if ($LASTEXITCODE -ne 0) { throw "dependency install failed with exit code $LASTEXITCODE" }

$env:PYTHONPATH = Join-Path $Root "src"
Write-Host "Building Windows EXE..."
& $VenvPython -m PyInstaller STLHoleTool.spec --noconfirm
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host "Build complete:"
Write-Host (Join-Path $Root "dist\STLHoleTool\STLHoleTool.exe")
