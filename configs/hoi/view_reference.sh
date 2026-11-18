#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${SMHOI_PYTHON:-$ROOT/.venv/bin/python}"
exec "$PYTHON_BIN" -m supermimic.hoi.view_reference "$@"
