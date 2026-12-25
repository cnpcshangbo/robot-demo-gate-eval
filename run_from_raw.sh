#!/usr/bin/env bash
# Part 1 from the public recordings: about 14 GB of downloads and 3 CPU hours of optical flow. Overwrites the scored files in data/,
# so `git diff --stat` shows afterwards whether anything changed. Setup: pip install -r requirements-raw.txt, plus ffmpeg.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY="${PYTHON:-python3}"
WORKERS="${WORKERS:-4}"
for x in round1 screen round2; do
  "$PY" -W ignore -m transfer.download "$x"
  "$PY" -W ignore -m demogate.extract_flow "$x" "$WORKERS"
done
"$PY" -W ignore -m demogate.fit_reference
"$PY" -W ignore -m demogate.fit_hold --from-raw
for x in main screen faults; do "$PY" -W ignore -m transfer.score_round1 "$x" "$WORKERS"; done
"$PY" -W ignore -m transfer.score_round2 "$WORKERS"
./run_all.sh
