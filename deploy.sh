#!/usr/bin/env sh
# deploy.sh - one-shot setup for the face3d tool (Linux / macOS)
#   ./deploy.sh            install deps + download assets + self-test
#   ./deploy.sh --check    only report what is missing
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "ERROR: python3 not found. Set PYTHON=... or install Python 3.9+." >&2
    exit 1
fi
exec "$PY" "$HERE/deploy.py" "$@"
