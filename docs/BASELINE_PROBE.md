# Measurement scripts for CHESS_FINE_TUNING_RESEARCH.md

Reproduces the baseline numbers in §1.2 of `../../CHESS_FINE_TUNING_RESEARCH.md`.

## Run

```bash
V=~/.local/share/systemone/studio/app/.venv
JPKG=~/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0
pip install --target ./pylibs "chess>=1.11"      # isolated; does not touch your venvs

# needs a decompressed PGN sample in the working directory:
#   zstd -dc ~/Downloads/lichess_db_standard_rated_2026-11.pgn.zst | head -c 2000000000 > sample2gb.pgn

PYTHONPATH=./pylibs:$JPKG $V/bin/python baseline_probe.py 60
```

## Files

- `baseline_probe.py` — samples positions from games rated >=1800, gets Stockfish 19
  `multipv` ground truth at depth 12, then scores the same candidate lists with both
  Laya and Julia. Reports legal-move rate, top-1 agreement, mean/median centipawn
  loss, blunder rate and latency.
- `probe_positions.json` — the 60 positions with Stockfish candidates and evals.
- `probe_results.json` — the measured results.

## Important caveat

This probe builds candidate lists with Stockfish `multipv`. That is fine for a base-model
diagnostic but is NOT how the match harness may work — see §7.2 (prohibited Role 5) and
§13.2. For play-time measurements, candidates must be all legal moves via the knockout,
with no engine in the loop.
