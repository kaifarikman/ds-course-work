#!/bin/zsh
# Side experiment: larger training budget (15 epochs, 960 px) on the final split, four modes. Resumable.
cd "$(dirname "$0")/.."
for mode in base real synthetic combined; do
  [[ -f runs/road_long/final/$mode/metrics.json ]] && continue
  PYTHONPATH=scripts .venv/bin/python scripts/train_road.py --split final --mode $mode --epochs 15 --imgsz 960 \
    > runs/road_long/final-$mode.log 2>&1 || echo "FAILED $mode" >> runs/road_long/failures.log
done
echo done
