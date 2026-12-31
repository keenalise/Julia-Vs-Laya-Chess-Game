#!/usr/bin/env bash
# Stage 4 (datasets) -> Stage 5 (Laya, Pipeline A) -> Stage 6 (Julia, Pipeline B).
# Laya and Julia train SEQUENTIALLY in SEPARATE PROCESSES: 4 GB of VRAM cannot hold
# both, and §11.6 requires independent runs, optimisers and checkpoints.
# Gates abort before any training: never train on unvalidated data.
set -uo pipefail
cd "$(dirname "$0")/.."
V=/home/keen-alise/.local/share/systemone/studio/app/.venv
S=/home/keen-alise/.local/share/systemone/studio/app
J=/home/keen-alise/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0
export PYTHONPATH="pipeline/pylibs:$S:$J"
# 372 MB sat reserved-but-unallocated and OOMed the first training step; this fixes it
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TOTAL=10500

echo "### waiting for annotation ($(wc -l < data/evals.jsonl)/$TOTAL)"
# pgrep -x stockfish fails: the binary is stockfish-linux-x86-64-universal, so -x
# (exact name) never matched and the loop exited at once. Match the annotator
# itself, with the [a] bracket trick so the pattern cannot match this script.
until [ "$(wc -l < data/evals.jsonl)" -ge "$TOTAL" ] || ! pgrep -f "[a]nnotate.py" >/dev/null; do
  sleep 20
done
N=$(wc -l < data/evals.jsonl)
echo "### annotation stopped at $N/$TOTAL"
if [ "$N" -lt 2000 ]; then echo "### too few positions, aborting"; exit 1; fi

echo; echo "=================== STAGE 4: datasets ==================="
echo "--- Pipeline A rows (Laya):  G=10, bare SAN, no history"
$V/bin/python pipeline/build_rows.py --inp data/evals.jsonl --outdir data \
  --g 10 --temp-cp 100 --representation A --target-rows 20000 || exit 1
echo "--- Pipeline B rows (Julia): G=20, SAN+rule facts, 24-ply history"
mkdir -p data/julia
$V/bin/python pipeline/build_rows.py --inp data/evals.jsonl --outdir data/julia \
  --g 20 --temp-cp 100 --representation B --history data/positions_hist.jsonl \
  --target-rows 20000 || exit 1

echo; echo "--- validation suite (Pipeline A)"
$V/bin/python pipeline/validate_dataset.py 2>&1 | grep -viE "warning|warn:"
VAL_A=${PIPESTATUS[0]}
echo; echo "--- validation suite (Pipeline B)"
sed 's|^DATA = "data"|DATA = "data/julia"|' pipeline/validate_dataset.py > pipeline/_vb.py
$V/bin/python pipeline/_vb.py 2>&1 | grep -viE "warning|warn:"
VAL_B=${PIPESTATUS[0]}
echo; echo "--- token budget gate"
$V/bin/python pipeline/token_budget.py --limit 3000 2>&1 | grep -viE "warning|warn:"
GATE=${PIPESTATUS[0]}

if [ "$VAL_A" -ne 0 ] || [ "$VAL_B" -ne 0 ] || [ "$GATE" -ne 0 ]; then
  echo; echo "### GATES FAILED (A=$VAL_A B=$VAL_B gate=$GATE) - NOT training"; exit 1
fi
echo; echo "### STAGE 4 COMPLETE - all gates pass"

echo; echo "=================== STAGE 5: Laya (Pipeline A) ==================="
$V/bin/python pipeline/train_laya.py --epochs 2 --batch-size 8 --grad-accum 2 \
  --out runs/laya-chess-poc 2>&1 | grep -viE "warning|warn:|FutureWarning|CUDACaching"
if [ ! -f runs/laya-chess-poc/result.json ]; then
  echo "### Laya failed at batch 8 - retrying at batch 4"
  $V/bin/python pipeline/train_laya.py --epochs 2 --batch-size 4 --grad-accum 4 \
    --out runs/laya-chess-poc 2>&1 | grep -viE "warning|warn:|FutureWarning|CUDACaching"
fi
echo "### STAGE 5 DONE"

echo; echo "=================== STAGE 6: Julia (Pipeline B) ==================="
$V/bin/python pipeline/train_julia.py --data-dir data/julia --epochs 2 \
  --batch-size 4 --grad-accum 4 --lr 3e-5 \
  --out runs/julia-chess-poc 2>&1 | grep -viE "warning|warn:|FutureWarning|CUDACaching"
echo "### STAGE 6 DONE"

echo; echo "=================== SUMMARY ==================="
for r in runs/laya-chess-poc runs/julia-chess-poc; do
  if [ -f "$r/result.json" ]; then $V/bin/python -c "
import json;d=json.load(open('$r/result.json'))
b,f=d['base'],d['finetuned']
print(f\"{d['model']:6s} top1 {b['top1']:.1%} -> {f['top1']:.1%} | medCPL {b['median_cpl']:.0f} -> {f['median_cpl']:.0f} | blunder {b['blunder_rate']:.1%} -> {f['blunder_rate']:.1%} | {d['rows_per_sec']:.1f} rows/s {d['peak_vram_gb']:.2f}GB {d['train_seconds']/60:.0f}min epoch={d['best_epoch']}\")"
  else echo "$r: NO RESULT (failed)"; fi
done
echo "### ALL STAGES COMPLETE"
