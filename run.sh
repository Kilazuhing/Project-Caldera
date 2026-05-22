#!/usr/bin/env bash
# ─────────────────────────────────────────────
# Procedural Terrain Engine — quick start
# ─────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo "╔══════════════════════════════════════╗"
echo "║   PROCEDURAL TERRAIN ENGINE v1.0    ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ── Python check ──────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "❌  python3 not found. Please install Python 3.9+"
  exit 1
fi

PYTHON=$(command -v python3)
echo "✓ Python: $($PYTHON --version)"

# ── Virtual env ────────────────────────────────
VENV_DIR="$SCRIPT_DIR/.venv"
if [ ! -d "$VENV_DIR" ]; then
  echo "→ Creating virtual environment..."
  $PYTHON -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
echo "✓ Virtual environment activated"

# ── Install dependencies ───────────────────────
echo "→ Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r "$SCRIPT_DIR/requirements.txt"
echo "✓ Dependencies installed"

# ── Start backend ──────────────────────────────
cd "$SCRIPT_DIR/backend"
echo ""
echo "→ Starting FastAPI backend on http://localhost:8000"
echo "→ Open frontend: file://$SCRIPT_DIR/frontend/index.html"
echo ""
echo "  Press Ctrl+C to stop"
echo ""

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
