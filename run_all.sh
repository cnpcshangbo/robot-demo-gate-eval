#!/usr/bin/env bash
# Rebuilds all tables from the included CSV/JSON files, checks them and the README numbers, and runs the unit tests.
# The fresh tables go to build/; results/ stays as shipped. Under one minute on a laptop. No download, no GPU. Setup: pip install -r requirements.txt
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
PY="${PYTHON:-python3}"
"$PY" -W ignore -m demogate.fit_hold
"$PY" -W ignore reproduce_tables.py --out build "$@"
"$PY" -W ignore -m pytest -q -p no:cacheprovider tests
echo "all checks passed"
