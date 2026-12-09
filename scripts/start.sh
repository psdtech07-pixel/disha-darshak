#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_EXECUTABLE="$PYTHON"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    PYTHON_EXECUTABLE="$PROJECT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXECUTABLE="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PYTHON_EXECUTABLE="$(command -v python)"
else
    echo "[ERROR] Python not found. Create .venv or set PYTHON." >&2
    exit 1
fi

echo "[RUN] Launching Disha Darshak vision localization..."
exec "$PYTHON_EXECUTABLE" "$PROJECT_DIR/main.py" "$@"
