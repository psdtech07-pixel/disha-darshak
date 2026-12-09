$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        Write-Error "Python not found. Create .venv or add Python to PATH."
        exit 1
    }
    $python = $pythonCommand.Source
}

& $python (Join-Path $ProjectRoot "simulation\simulation.py")
exit $LASTEXITCODE
