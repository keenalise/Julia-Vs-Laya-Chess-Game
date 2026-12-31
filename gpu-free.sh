#!/usr/bin/env bash
# Free the GPU before training: the match GUI holds ~2.2 GB and a 4 GB card
# cannot run both. Kills by PID from nvidia-smi, never by name pattern.
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' '); do
  echo "killing $p: $(ps -o args= -p "$p" 2>/dev/null | cut -c1-90)"
  kill "$p" 2>/dev/null
done
sleep 2
echo "GPU now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
