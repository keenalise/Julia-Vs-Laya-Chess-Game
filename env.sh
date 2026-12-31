# Source this once per terminal:  source env.sh
# Sets the Python environment the pipeline needs. Nothing is installed or changed.
export CHESS_FT_DIR="/home/keen-alise/Downloads/chessgames/chess-finetuning"
export PY="/home/keen-alise/.local/share/systemone/studio/app/.venv/bin/python"
export PYTHONPATH="$CHESS_FT_DIR/pipeline/pylibs:/home/keen-alise/.local/share/systemone/studio/app:/home/keen-alise/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0"
# Without this, training OOMs on a 4 GB card from heap fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CHESS_FT_DIR" || return 1
echo "ready. python: $PY"
echo "GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"
