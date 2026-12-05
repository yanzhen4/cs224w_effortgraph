#!/bin/bash
# The whole expansion run as one detached process: screening -> score -> select -> completion -> score -> retest list
# -> retest -> score -> finalize -> report. Stops at the first stage that fails; run.py exits 3 on a TRAPI block
# (401/403/404). Every stage is resumable: answered calls are skipped and LiveBench scores are cached, so rerunning
# this script continues where it stopped. START_AT=<stage number> skips earlier stages.
#
#   setsid nohup data/expansion_1000/run_pipeline.sh > runs/expand1000_pipeline.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
SET=data/expansion_1000/all.jsonl
DIR=data/expansion_1000
# 429s: each call is tried up to 6 times, then skipped; later passes retry what is still missing.
RUNARGS=(--set "$SET" --workers "${WORKERS:-6}" --tpm "${TPM:-400000}" --rate-limit-tries 6 --no-breaker)
START_AT=${START_AT:-1}

stamp() { echo "=== $(date -u +%FT%TZ) $*"; }

missing() {  # number of calls still to make for: <run> <selector args...>
  local run=$1; shift
  $PY baseline/run.py --run "$run" "${RUNARGS[@]}" "$@" --dry-run | sed -nE '1s/.*; ([0-9]+) calls to make.*/\1/p'
}

answer() {  # answer <run> <selector args...>: passes until no call is missing
  local run=$1; shift
  local before after
  before=$(missing "$run" "$@")
  for pass in $(seq 1 "${PASSES:-8}"); do
    if [ "$before" -eq 0 ]; then return 0; fi
    stamp "$run pass $pass: $before calls to make"
    $PY baseline/run.py --run "$run" "${RUNARGS[@]}" "$@"
    after=$(missing "$run" "$@")
    if [ "$after" -gt 0 ]; then
      stamp "$run: $after calls still missing after pass $pass; next pass in 10 min"
      sleep 600
    fi
    before=$after
  done
  [ "$before" -eq 0 ] || { stamp "$run: $before calls still missing after all passes"; exit 4; }
}

score() {  # score <run>; every response must end up scored
  stamp "score $1"
  $PY baseline/score.py --run "$1" --set "$SET"
  $PY - "$1" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(f'runs/{sys.argv[1]}/scores.jsonl')]
bad = [r['response_id'] for r in rows if r['score'] is None]
print(f'{len(rows)} scored responses, {len(bad)} unscored')
sys.exit(5 if bad else 0)
EOF
}

if [ "$START_AT" -le 1 ]; then stamp "1 screening"; answer expand1000 --jobs "$DIR/screen_jobs.jsonl"; fi
if [ "$START_AT" -le 2 ]; then score expand1000; fi
if [ "$START_AT" -le 3 ]; then stamp "3 select"; $PY "$DIR/expand.py" select; fi
if [ "$START_AT" -le 4 ]; then stamp "4 completion"; answer expand1000 --ids "$DIR/complete_ids.txt"; fi
if [ "$START_AT" -le 5 ]; then score expand1000; fi
if [ "$START_AT" -le 6 ]; then stamp "6 retest jobs"; $PY "$DIR/expand.py" retest; fi
if [ "$START_AT" -le 7 ]; then stamp "7 retest"; answer expand1000_retest --jobs "$DIR/retest_jobs.jsonl"; fi
if [ "$START_AT" -le 8 ]; then score expand1000_retest; fi
if [ "$START_AT" -le 9 ]; then stamp "9 finalize"; $PY "$DIR/expand.py" finalize; fi
if [ "$START_AT" -le 10 ]; then stamp "10 report"; $PY reports/build_expansion_report.py; fi
stamp "PIPELINE DONE"
