# Source this once per terminal:  source env.sh
# Finds the Python environment the pipeline needs. Nothing is installed or changed.
# Something not found, or in an unusual place?  python3 pipeline/paths.py
_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
if _found="$(python3 "$_here/pipeline/paths.py" --shell)"; then
  eval "$_found"
  unset _here _found
else
  unset _here _found
  return 1
fi
# Without this, training OOMs on a 4 GB card from heap fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CHESS_FT_DIR" || return 1
echo "ready. python: $PY"
echo "GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"
