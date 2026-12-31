# Laya vs Julia — how to run a match

> **Updated 2026-12-30:** both players now search 9 plies ahead by default, and a mistake book
> built from Stockfish's marks removes known bad moves (`--no-mistake-book` turns it off).
> Use `--search 0 --no-mistake-book` for the models alone, as the rest of this page describes.
> `COMMANDS.md` has the current flags and the learning steps.

## Option 1 — watch them play in a browser (GUI)

```bash
cd /home/keen-alise/Downloads/chessgames/chess-finetuning
export PYTHONPATH="pipeline/pylibs:/home/keen-alise/.local/share/systemone/studio/app:/home/keen-alise/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0"
/home/keen-alise/.local/share/systemone/studio/app/.venv/bin/python pipeline/serve_match.py
```

Then open **http://127.0.0.1:8420** and press **Start match**.

The page shows the board with the last move highlighted, a live "thinking" panel with
each model's option scores as it decides, and a move list with Stockfish's preferred move
and the centipawn loss of what was actually played. It binds to 127.0.0.1 only, loads no
external scripts or fonts, and renders the board as SVG through python-chess.

Useful flags: `--games N` (default 6), `--move-delay 0.45` (pause between moves so you can
follow), `--device cpu`, `--no-eval` (no Stockfish at all), `--port`.

## Option 2 — run games headless (for results)

Everything below is run from `/home/keen-alise/Downloads/chessgames/chess-finetuning`.

### Setup (once per terminal)

```bash
cd /home/keen-alise/Downloads/chessgames/chess-finetuning
export V=/home/keen-alise/.local/share/systemone/studio/app/.venv
export PYTHONPATH="pipeline/pylibs:/home/keen-alise/.local/share/systemone/studio/app:/home/keen-alise/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## Run a match

```bash
$V/bin/python pipeline/match.py --games 10 --start-fens data/openings.jsonl
```

Roughly 5–10 seconds per game. Output goes to `matches/laya-vs-julia-<timestamp>.pgn`
and `.json`.

**`--start-fens` matters.** Without it every game begins from the standard position and,
because the knockout bracket is seeded from the FEN, every game replays *identically*.
With it, games start from 50 held-out positions, each played twice with colours swapped.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--games N` | 2 | How many games. Use an even number so colours stay balanced |
| `--start-fens FILE` | none | Opening book. Use `data/openings.jsonl` |
| `--no-eval` | off | Run with no Stockfish process at all (slightly faster) |
| `--eval-depth N` | 10 | Stockfish observer depth. 8 is fine and faster |
| `--device cpu` | cuda | Run on CPU if the GPU is busy |
| `--max-plies N` | 240 | Adjudicate as a draw after this many plies |
| `--move-timeout S` | 60 | Abort a game if one move takes longer |
| `--laya PATH` / `--julia PATH` | `runs/*/model` | Use different checkpoints |

## A serious match (Stage 12)

```bash
$V/bin/python pipeline/match.py --games 100 --start-fens data/openings.jsonl --eval-depth 8
```

50 opening pairs, both colours — about 10–15 minutes. 100 games is the minimum for a
reportable result (±70–90 Elo); below that you are only reading noise.

## Rebuild the opening book

```bash
$V/bin/python pipeline/make_openings.py --n 50 --max-ply 20 --max-abs-cp 80
```

Draws only from the **test split**, so start positions were never trained on. Keeps
positions within ±80cp so neither side begins already winning.

## What gets recorded

`matches/*.pgn` — standard PGN, replayable in any chess program.

`matches/*.json` — per move: the FEN before, the move, how many legal moves there were,
every knockout round with **all option scores**, latency, and Stockfish's best move and
centipawn loss. That is enough to reconstruct each model's full preference ordering
without replaying anything.

## Stockfish never plays

Stockfish is created in `match.py`, used only to annotate the log, and is never passed to
a player. `Player.pick(board, moves)` has no parameter that could carry an engine, and
`player.py` imports no engine module — verified by stripping docstrings and searching the
executable code. The engine cannot choose a move even by accident.

python-chess is the sole arbiter: it generates the legal moves, validates every push and
decides termination. A model can only return a move from the list it was given, so an
illegal move is structurally impossible rather than merely checked for.

## Each model plays as it was trained

Read at load time from the `dataset_meta.json` that built its training rows:

| | Laya | Julia |
|---|---|---|
| options per question (G) | 10 | 20 |
| move text | `Nf3` | `Nf3 - knight g1-f3, captures` |
| move history | no | yes, 24 plies |
| context | 512 tokens | 1024 tokens |

Change how a model was trained and the match follows automatically — the settings are not
duplicated here.

## Do the models learn from playing?

**No.** The weights are frozen when a match runs. Both models load their checkpoint, score
moves, and nothing is written back — game 100 plays exactly like game 1. That is also why
the same start position replays the same game: the knockout bracket is seeded from the
FEN, so play is deterministic.

Learning from played games is **Stage 10 (on-policy relabelling)** and it is a separate,
deliberate, offline loop:

1. Play N games and keep every position the model actually reached.
2. Re-annotate those positions with Stockfish (the slow part, as in Stage 4).
3. Rebuild training rows from them, mixed with ~30% of the original Stage 1 rows so the
   model does not forget what it already knows.
4. Re-run the fine-tune, producing a NEW checkpoint.
5. Gate it: play the new checkpoint against the old one. Keep it only if it actually wins.

The point of that loop is not "more data" — it is that the model is trained on the
positions **its own weaknesses steer it into**, which pure offline training never sees.
It is also where things can get worse rather than better, which is why step 5 exists.
