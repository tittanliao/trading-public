#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.12}
"$PY" site/build.py --check
"$PY" site/check.py
"$PY" -m unittest discover -s tests
"$PY" site/check_workspace.py
echo "ALL GREEN"
