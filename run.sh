#!/usr/bin/env sh
# run.sh - face photo -> 3D model (Linux / macOS)
#   ./run.sh face.jpg
#   ./run.sh face.jpg --out out/alice --preview
#   ./run.sh face.jpg --subdiv 1 --no-texture
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
if [ $# -lt 1 ]; then
    echo "usage: $0 <face image> [--out DIR] [--subdiv 0-3] [--alpha 0-1] [--preview] [--no-texture]" >&2
    exit 4
fi
exec "$PY" "$HERE/face3d.py" "$@"
