#!/usr/bin/env bash
# Launch SketchCAD from its virtual environment.
here="$(cd "$(dirname "$0")" && pwd)"
exec "$here/.venv/bin/python" -m sketchcad "$@"
