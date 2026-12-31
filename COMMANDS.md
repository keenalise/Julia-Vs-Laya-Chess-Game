# Commands — run these in your own terminal

## Setup (once per terminal window)

```bash
cd /home/keen-alise/Downloads/chessgames/chess-finetuning
source env.sh
```

That sets `$PY`, `PYTHONPATH` and the CUDA allocator flag, and prints your free GPU memory.
It installs nothing and changes nothing.

> **Before any training, free the GPU.** The match GUI holds ~2.2 GB and your card has
> 4 GB, so they cannot both run. `./gpu-free.sh` kills whatever is holding it.

---

## Train to convergence (the recommended next step)

Patience is 2 epochs, so each stops on its own when validation stops improving.
Run them **one at a time** — 4 GB cannot hold both.

```bash
./gpu-free.sh
$PY pipeline/train_laya.py  --epochs 8 --out runs/laya-conv
$PY pipeline/train_julia.py --data-dir data/julia --batch-size 4 --grad-accum 4 \
                            --epochs 8 --out runs/julia-conv
```

Roughly 15 min per epoch each, less if early stopping triggers. Each prints a
base-vs-fine-tuned table at the end and writes `runs/<name>/model`.

## Watch them play (GUI)

```bash
./gpu-free.sh
$PY pipeline/serve_match.py
```

Open **http://127.0.0.1:8420** and press **Start match**. Ctrl-C to stop, and do stop it
before training, or you lose 2.2 GB of VRAM.

Both players look 9 plies ahead by default. The first run compiles the C++ search (needs g++).

| Flag | Default | Meaning |
|---|---|---|
| `--search N` | 9 | plies to look ahead; `0` = the models alone |
| `--laya-search N` / `--julia-search N` | same as `--search` | different depth per player |
| `--search-ms N` | 3000 | time limit per move; the deepest finished depth is used |
| `--search-margin N` | 10 | the model chooses among moves this close (centipawns) to the best; higher = more model, weaker play |
| `--no-mistake-book` | off | do not avoid or record known bad moves |
| `--max-plies N` | 240 | stop as a draw after this many plies |

## Run games headless (for results)

```bash
$PY pipeline/match.py --games 20 --start-fens data/openings.jsonl
```

Takes the same flags. Writes `matches/*.pgn` and `matches/*.json`. 100 games is the minimum
for a reportable result; below that you are reading noise.

## The mistake book

`data/mistakes.json` remembers moves that lost 150+ centipawns (`--mistake-cp`), per player and
position, and they are not played again there. It is updated during every match and GUI game.
Stockfish does the marking, so use `--no-mistake-book` for a match with no engine influence.
Delete the file to start fresh.

## Learn from played games (round 3)

One command. It reuses the 100 games in `matches/round2`, adds 40,000 new human positions from
the Lichess file, marks them with Stockfish and trains both models. About 3 hours. Stop the GUI
first. If it is interrupted, run it again: finished marking and finished models are kept, but a
model that was still training starts over.

```bash
$PY pipeline/learn_from_games.py --matches matches/round2 --round 3
```

`--only laya` or `--only julia` trains one model. Then test each new checkpoint against the old
one (Laya about 20 min, Julia about 6). If the script says a model did not improve, skip its gate.

```bash
$PY pipeline/gate.py --model laya --new runs/laya-round3/model --old runs/laya-conv/model
```

```bash
$PY pipeline/gate.py --model julia --new runs/julia-round3/model --old runs/julia-chess-poc/model
```

If a verdict says to use the new checkpoint, pass it to the GUI or match with
`--laya runs/laya-round3/model` or `--julia runs/julia-round3/model`.

For a later round, first play new games with the best checkpoints and `--search 0`, so the
models' own mistakes show up. Then use `--round 4` with `--laya-base` / `--julia-base`:

```bash
$PY pipeline/match.py --games 100 --search 0 --no-mistake-book --start-fens data/openings.jsonl --out matches/round4
```

## Rebuild the dataset

```bash
# rows only, from existing Stockfish evals — about 30 seconds
$PY pipeline/build_rows.py --inp data/evals.jsonl --outdir data \
    --g 10 --temp-cp 100 --representation A --target-rows 20000

# check it
$PY pipeline/validate_dataset.py
$PY pipeline/token_budget.py
```

`data/evals.jsonl` is the expensive artefact (49 min of Stockfish). Rebuilding rows from
it is cheap; delete it last if you ever need space.

## Scale the dataset (Stage 8, the slow one)

```bash
$PY pipeline/extract_positions.py --positions 100000 --out data/positions_big.jsonl \
                                  --splits-out data/splits_big.json
$PY pipeline/annotate.py --inp data/positions_big.jsonl --out data/evals_big.jsonl \
                         --depth 12 --workers 5
```

Annotation runs at ~3.2 positions/s with 5 workers, so 100k positions is about 9 hours.
It resumes if interrupted — rerun the same command and it skips what is done. Use
`--workers 10` to roughly halve that, at the cost of making the machine sluggish.

## Long runs

```bash
nohup setsid $PY pipeline/train_laya.py --epochs 8 --out runs/laya-conv \
    > data/laya-conv.log 2>&1 < /dev/null &
tail -f data/laya-conv.log
```

`setsid` keeps it alive if you close the terminal.
