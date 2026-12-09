#!/usr/bin/env bash
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SOURCE" && -f "$SCRIPT_SOURCE" ]]; then
    PROJECT_DIR="$(cd -- "$(dirname -- "$SCRIPT_SOURCE")/.." && pwd)"
    REMOTE_INSTALL=false
else
    PROJECT_DIR="$HOME/disha-darshak"
    REMOTE_INSTALL=true
fi

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl is required to install Disha Darshak." >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv installation failed or uv is not on PATH." >&2
    exit 1
fi

if [[ "$REMOTE_INSTALL" == true ]]; then
    REPOSITORY_URL="https://github.com/psdtech07-pixel/disha-darshak.git"
    if command -v git >/dev/null 2>&1; then
        if [[ -d "$PROJECT_DIR/.git" ]]; then
            git -C "$PROJECT_DIR" pull --ff-only
        elif [[ -e "$PROJECT_DIR" ]]; then
            echo "Error: $PROJECT_DIR exists but is not a Git repository." >&2
            exit 1
        else
            git clone "$REPOSITORY_URL" "$PROJECT_DIR"
        fi
    else
        if [[ -e "$PROJECT_DIR" ]]; then
            echo "Error: $PROJECT_DIR already exists and Git is unavailable; move it before installing." >&2
            exit 1
        fi
        TEMP_DIR="$(mktemp -d)"
        trap 'rm -rf -- "$TEMP_DIR"' EXIT
        ARCHIVE_URL="https://github.com/psdtech07-pixel/disha-darshak/archive/refs/heads/main.zip"
        curl -fLsS "$ARCHIVE_URL" -o "$TEMP_DIR/repository.zip"
        mkdir "$TEMP_DIR/extracted"
        if command -v unzip >/dev/null 2>&1; then
            unzip -q "$TEMP_DIR/repository.zip" -d "$TEMP_DIR/extracted"
        else
            uv python install 3.12
            PYTHON_EXECUTABLE="$(uv python find 3.12)"
            "$PYTHON_EXECUTABLE" - "$TEMP_DIR/repository.zip" "$TEMP_DIR/extracted" <<'PY'
import sys
import zipfile
from pathlib import Path

archive_path = Path(sys.argv[1])
destination = Path(sys.argv[2]).resolve()
with zipfile.ZipFile(archive_path) as archive:
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != destination and destination not in target.parents:
            raise ValueError(f"Unsafe archive path: {member.filename}")
    archive.extractall(destination)
PY
        fi
        shopt -s nullglob
        REPOSITORY_DIRS=("$TEMP_DIR/extracted"/*/)
        if [[ "${#REPOSITORY_DIRS[@]}" -ne 1 ]]; then
            echo "Error: the downloaded repository archive has an unexpected layout." >&2
            exit 1
        fi
        mkdir -p "$(dirname "$PROJECT_DIR")"
        mv "${REPOSITORY_DIRS[0]%/}" "$PROJECT_DIR"
    fi
fi

if [[ ! -f "$PROJECT_DIR/requirements.txt" ]]; then
    echo "Error: requirements.txt was not found in $PROJECT_DIR." >&2
    exit 1
fi

cd "$PROJECT_DIR"
if ! uv python find 3.12 >/dev/null 2>&1; then
    uv python install 3.12
fi
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

printf '\nInstallation complete. Launch Disha Darshak with:\n  cd "%s" && .venv/bin/python main.py\n' "$PROJECT_DIR"
