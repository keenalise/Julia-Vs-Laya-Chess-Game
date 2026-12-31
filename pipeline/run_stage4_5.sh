#!/usr/bin/env bash
# Waits for annotation, then: build rows -> validate -> token gate -> train Laya.
# Aborts before training if any gate fails: never train on unvalidated data.
set -uo pipefail
cd "$(dirname "$0")/.."
V=/home/keen-alise/.local/share/systemone/studio/app/.venv
export PYTHONPATH=pipeline/pylibs
TOTAL=10500

echo "### waiting for annotation ($(wc -l < data/evals.jsonl)/$TOTAL)"
until [ "$(wc -l < data/evals.jsonl)" -ge "$TOTAL" ] || ! pgrep -f annotate.py >/dev/null; do
  sleep 20
done
N=$(wc -l < data/evals.jsonl)
echo "### annotation stopped at $N/$TOTAL"
if [ "$N" -lt 2000 ]; then echo "### too few positions, aborting"; exit 1; fi

echo; echo "### STAGE 4a: build rows"
$V/bin/python pipeline/build_rows.py --inp data/evals.jsonl --outdir data \
  --g 10 --temp-cp 100 --target-rows 20000 || exit 1

echo; echo "### STAGE 4b: validation suite"
$V/bin/python pipeline/validate_dataset.py 2>&1 | grep -viE "warning|warn:"
VAL=${PIPESTATUS[0]}

echo; echo "### STAGE 4c: token budget gate"
sed -i 's|data/_dry/{s}.jsonl|data/{s}.jsonl|' pipeline/token_budget.py
$V/bin/python pipeline/token_budget.py --limit 3000 2>&1 | grep -viE "warning|warn:"
GATE=${PIPESTATUS[0]}

if [ "$VAL" -ne 0 ] || [ "$GATE" -ne 0 ]; then
  echo; echo "### GATES FAILED (validate=$VAL gate=$GATE) - NOT training"; exit 1
fi
echo; echo "### STAGE 4 COMPLETE - all gates pass"

echo; echo "### STAGE 5: Laya proof-of-concept fine-tune"
$V/bin/python pipeline/train_laya.py --epochs 2 --batch-size 8 --grad-accum 2 \
  --out runs/laya-chess-poc 2>&1 | grep -viE "warning|warn:|FutureWarning"
echo; echo "### STAGE 5 DONE"
