#!/usr/bin/env sh
# demo.sh - one command demo: deploy (idempotent) + run on the bundled sample face
#   ./demo.sh                 -> samples/sample_3d/
#   ./demo.sh --out out/demo
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"

echo "--- 1/2 deploy (idempotent) ---"
"$PY" "$HERE/deploy.py"

IMG="$HERE/samples/sample_face.png"
[ -f "$IMG" ] || { echo "ERROR: samples/sample_face.png missing" >&2; exit 4; }

echo ""
echo "--- 2/2 run on the bundled sample ---"
if [ $# -gt 0 ]; then
    exec "$PY" "$HERE/face3d.py" "$IMG" "$@" --preview
else
    exec "$PY" "$HERE/face3d.py" "$IMG" --out "$HERE/samples/sample_3d" --preview
fi
