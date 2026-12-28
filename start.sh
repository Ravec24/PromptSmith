#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
DIST_DIR="$FRONTEND_DIR/dist"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
FORCE_BUILD=0

for arg in "$@"; do
  case "$arg" in
    --build)
      FORCE_BUILD=1
      ;;
  esac
done

if [[ ! -d "$BACKEND_DIR/.venv" ]]; then
  echo "→ Setting up Python environment with uv..."
  uv sync --directory "$BACKEND_DIR"
fi

if [[ "$FORCE_BUILD" -eq 1 || ! -d "$DIST_DIR" ]]; then
  if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
    echo "→ Installing frontend dependencies..."
    npm --prefix "$FRONTEND_DIR" install
  fi
  echo "→ Building PromptSmith web UI..."
  npm --prefix "$FRONTEND_DIR" run build
fi

echo ""
echo "✓ Starting PromptSmith at http://${HOST}:${PORT}"
echo "  Press Ctrl+C to stop."
echo ""

exec "$BACKEND_DIR/.venv/bin/uvicorn" main:app \
  --app-dir "$BACKEND_DIR" \
  --host "$HOST" \
  --port "$PORT"
