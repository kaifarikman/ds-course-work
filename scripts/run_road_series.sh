#!/bin/zsh
# Run all 24 detector runs one after another; completed runs (metrics.json) are skipped.
# Optional argument: a PID to wait for before starting (a run already in progress).
cd "$(dirname "$0")/.."
if [[ -n "$1" ]]; then while kill -0 "$1" 2>/dev/null; do sleep 20; done; fi
for split in fold1 fold2 fold3 fold4 fold5 final; do
  for mode in base real synthetic combined; do
    [[ -f runs/road/$split/$mode/metrics.json ]] && continue
    PYTHONPATH=scripts .venv/bin/python scripts/train_road.py --split $split --mode $mode > runs/road/$split-$mode.log 2>&1 \
      || echo "FAILED $split $mode" >> runs/road/failures.log
  done
done
echo "series done"
