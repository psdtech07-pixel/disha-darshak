$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        Write-Error "Python not found. Create .venv or add Python to PATH."
        exit 1
    }
    $python = $pythonCommand.Source
}

& $python (Join-Path $PSScriptRoot "simulation\simulation.py")
exit $LASTEXITCODE
