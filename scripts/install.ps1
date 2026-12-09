$ErrorActionPreference = "Stop"

$RemoteInstall = [string]::IsNullOrWhiteSpace($PSScriptRoot)
if ($RemoteInstall) {
    $ProjectRoot = Join-Path $HOME "disha-darshak"
} else {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}

$UserLocalBin = Join-Path $HOME ".local\bin"
$CargoBin = Join-Path $HOME ".cargo\bin"
$env:PATH = "$UserLocalBin;$CargoBin;$env:PATH"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    irm https://astral.sh/uv/install.ps1 | iex
    $env:PATH = "$UserLocalBin;$CargoBin;$env:PATH"
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv installation failed or uv is not on PATH."
}

if ($RemoteInstall) {
    $RepositoryUrl = "https://github.com/psdtech07-pixel/disha-darshak.git"
    $GitCommand = Get-Command git -ErrorAction SilentlyContinue
    if ($GitCommand) {
        if (Test-Path -LiteralPath (Join-Path $ProjectRoot ".git")) {
            & $GitCommand.Source -C $ProjectRoot pull --ff-only
            if ($LASTEXITCODE -ne 0) {
                throw "Unable to update $ProjectRoot from GitHub."
            }
        } elseif (Test-Path -LiteralPath $ProjectRoot) {
            throw "$ProjectRoot exists but is not a Git repository."
        } else {
            & $GitCommand.Source clone $RepositoryUrl $ProjectRoot
            if ($LASTEXITCODE -ne 0) {
                throw "Unable to clone Disha Darshak."
            }
        }
    } else {
        if (Test-Path -LiteralPath $ProjectRoot) {
            throw "$ProjectRoot already exists and Git is unavailable; move it before installing."
        }
        $TemporaryRoot = Join-Path ([IO.Path]::GetTempPath()) "disha-darshak-$([guid]::NewGuid().ToString('N'))"
        $ExtractRoot = Join-Path $TemporaryRoot "extracted"
        $ArchivePath = Join-Path $TemporaryRoot "repository.zip"
        New-Item -ItemType Directory -Path $ExtractRoot -Force | Out-Null
        try {
            Invoke-WebRequest `
                -Uri "https://github.com/psdtech07-pixel/disha-darshak/archive/refs/heads/main.zip" `
                -OutFile $ArchivePath
            Expand-Archive -LiteralPath $ArchivePath -DestinationPath $ExtractRoot
            $RepositoryDirectories = @(Get-ChildItem -LiteralPath $ExtractRoot -Directory)
            if ($RepositoryDirectories.Count -ne 1) {
                throw "The downloaded repository archive has an unexpected layout."
            }
            Move-Item -LiteralPath $RepositoryDirectories[0].FullName -Destination $ProjectRoot
        } finally {
            if (Test-Path -LiteralPath $TemporaryRoot) {
                Remove-Item -LiteralPath $TemporaryRoot -Recurse -Force
            }
        }
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot "requirements.txt"))) {
    throw "requirements.txt was not found in $ProjectRoot."
}

Push-Location $ProjectRoot
try {
    & uv venv --python 3.12
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to create the Python 3.12 virtual environment."
    }
    & uv pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to install requirements.txt."
    }
} finally {
    Pop-Location
}

$PythonWindowed = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
if (-not (Test-Path -LiteralPath $PythonWindowed)) {
    throw "The virtual environment did not create pythonw.exe."
}
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Disha Darshak.lnk"
$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $PythonWindowed
$Shortcut.Arguments = "main.py"
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.Save()

Write-Host "Installation complete. Desktop shortcut created: $ShortcutPath"
$LaunchNow = Read-Host "Launch Disha Darshak now? (Y/n)"
if ([string]::IsNullOrWhiteSpace($LaunchNow) -or $LaunchNow -match "^(y|yes)$") {
    Start-Process `
        -FilePath $PythonWindowed `
        -ArgumentList "main.py" `
        -WorkingDirectory $ProjectRoot
}
