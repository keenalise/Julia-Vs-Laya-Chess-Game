#!/usr/bin/env bash
# Stage 5 (Laya) then Stage 6 (Julia). Sequential: 4 GB cannot hold both.
set -uo pipefail
cd "$(dirname "$0")/.."
V=/home/keen-alise/.local/share/systemone/studio/app/.venv
S=/home/keen-alise/.local/share/systemone/studio/app
J=/home/keen-alise/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0
export PYTHONPATH="pipeline/pylibs:$S:$J"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=================== STAGE 5: Laya (Pipeline A) ==================="
date +%H:%M:%S
$V/bin/python pipeline/train_laya.py --epochs 2 --batch-size 8 --grad-accum 2 \
  --out runs/laya-chess-poc 2>&1 | grep -viE "warning|warn:|FutureWarning|CUDACaching"
if [ ! -f runs/laya-chess-poc/result.json ]; then
  echo "### Laya failed at batch 8 - retrying at batch 4"
  $V/bin/python pipeline/train_laya.py --epochs 2 --batch-size 4 --grad-accum 4 \
    --out runs/laya-chess-poc 2>&1 | grep -viE "warning|warn:|FutureWarning|CUDACaching"
fi
echo "### STAGE 5 DONE"; date +%H:%M:%S

echo; echo "=================== STAGE 6: Julia (Pipeline B) ==================="
$V/bin/python pipeline/train_julia.py --data-dir data/julia --epochs 2 \
  --batch-size 4 --grad-accum 4 --lr 3e-5 \
  --out runs/julia-chess-poc 2>&1 | grep -viE "warning|warn:|FutureWarning|CUDACaching"
echo "### STAGE 6 DONE"; date +%H:%M:%S

echo; echo "=================== SUMMARY ==================="
for r in runs/laya-chess-poc runs/julia-chess-poc; do
  if [ -f "$r/result.json" ]; then $V/bin/python -c "
import json;d=json.load(open('$r/result.json'))
b,f=d['base'],d['finetuned']
print(f\"{d['model']:6s} | top1 {b['top1']:.1%} -> {f['top1']:.1%} (chance {b['random_baseline']:.1%}, lift {b['lift_over_chance']:+.1%} -> {f['lift_over_chance']:+.1%}) | top1>=5opt {b['top1_ge5']:.1%} -> {f['top1_ge5']:.1%} (n={b['n_ge5']}) | medCPL {b['median_cpl']:.0f} -> {f['median_cpl']:.0f} | meanCPL {b['mean_cpl']:.0f} -> {f['mean_cpl']:.0f} | blunder {b['blunder_rate']:.1%} -> {f['blunder_rate']:.1%} | {d['rows_per_sec']:.1f} rows/s {d['peak_vram_gb']:.2f}GB {d['train_seconds']/60:.0f}min epoch={d['best_epoch']}\")"
  else echo "$r: NO RESULT (failed)"; fi
done
echo "### TRAINING COMPLETE"
