#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_EXECUTABLE="$PYTHON"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    PYTHON_EXECUTABLE="$PROJECT_DIR/.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
    exec uv run --with-requirements "$PROJECT_DIR/requirements.txt" python "$PROJECT_DIR/simulation/shriram_warehouse_sim.py" "$@"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXECUTABLE="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PYTHON_EXECUTABLE="$(command -v python)"
else
    echo "[ERROR] Python not found. Create .venv, install uv, or set PYTHON." >&2
    exit 1
fi

exec "$PYTHON_EXECUTABLE" "$PROJECT_DIR/simulation/shriram_warehouse_sim.py" "$@"
