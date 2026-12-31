# Laya vs Julia: teaching two small decision models to play chess

Two small pretrained decision models, **Laya** and **Julia**, are fine-tuned to choose chess
moves and then play full games against each other. Everything runs locally on one consumer GPU
(RTX 3050, 4 GB).

These are not chess engines and not chat models. A decision model reads a question and a list of
options and gives each option a score. Here the question is a chess position and the options are
the legal moves, so an illegal move is impossible.

## What it does

- Builds a training set from Lichess games, with every legal move scored by Stockfish.
- Fine-tunes both models, each with its own input format.
- Plays matches between them, in the terminal or in a browser.
- Adds an optional 9-ply look-ahead, written in C++ for this project.
- Learns from the models' own games, and tests each new checkpoint against the old one before
  it is used.

## How a move is chosen

```
legal moves
   │  drop moves this player already played here that were marked as bad   (mistake book)
   ▼
search 9 plies ahead, keep the moves within 10 centipawns of the best     (csearch.cpp)
   ▼
the model picks one of those                                              (Laya or Julia)
```

With `--search 0 --no-mistake-book` the model alone chooses among all legal moves. A model can
only compare a limited number of moves at once, so they compete in groups: the winner of each
group goes to a final round.

**Stockfish never suggests a move.** It scores moves after they are played and labels the
training data. Its one indirect effect on a game is the mistake book, which removes moves it
marked as bad in earlier games.

**What the look-ahead means for the results.** With search on, most of the playing strength
comes from the search; the model decides between moves the search considers about equal. To
measure the models themselves, use `--search 0`.

## The two models

| | Laya | Julia |
|---|---|---|
| Base model | [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) | [`SupersonicLabs/Julia-1`](https://huggingface.co/SupersonicLabs/Julia-1) |
| Parameters | 428.5M including LoRA layers | 144.3M |
| Fine-tuning | LoRA (rank 16) plus the decision head, 33.4M trainable | everything except the token embedding, 46.0M trainable |
| Moves compared at once | 10 | 20 |
| Move text | `Nf3` | `Nf3 - knight g1-f3, captures` |
| Sees earlier moves | no | yes, the last 24 plies |
| Context | 512 tokens | 1024 tokens |

## Results

### Fine-tuning on Lichess positions

The same held-out test questions before and after training. *Loss* is how many centipawns worse
the chosen move is than the best one offered; a *blunder* loses 300 or more.

| | Laya before | Laya after | Julia before | Julia after |
|---|---:|---:|---:|---:|
| Picks the best move | 19.1% | **34.0%** | 25.4% | **41.4%** |
| Random guessing | 19.2% | 19.2% | 25.1% | 25.1% |
| Mean loss (cp) | 307 | **258** | 345 | **253** |
| Blunders | 22.2% | **15.6%** | 25.3% | **15.5%** |

About 2,000 questions per model. The two columns are not a fair comparison between Laya and
Julia, because they see groups of different sizes.

### Matches

| Match | Games | Score (Laya - Julia) | Ended by repetition | Mean loss per move, Laya / Julia | Blunders, Laya / Julia |
|---|---:|---:|---:|---:|---:|
| Models alone (`--search 0`) | 100 | 49 - 51 | 92 | 162 / 160 cp | 17.0% / 16.3% |
| 9-ply look-ahead | 2 | 0 - 2 | 0 | 31 / 20 cp | 0.8% / 0.0% |

In this table the loss of a single move is capped at 1000 cp. The look-ahead match has only two
games, both checkmates: it shows cleaner play, not which model is better.

### Learning from their own games

| Round | What was tried | Outcome |
|---|---|---|
| 1 | Positions from their own games | No improvement; training kept the starting weights |
| 2 | 3,000 own-game positions plus replayed old questions | No real improvement. Laya kept its starting weights. Julia scored 51-49 over its old self with equal loss per move, and was slightly worse on the test set |
| 3 | About 9,200 own-game and 48,000 human positions, new questions every epoch, colours swapped, and repetition taught to Julia | Code ready, **not trained yet** |

## Limitations

- Without the look-ahead both models are weak, and most games end by threefold repetition.
- Laya cannot see earlier moves, so on its own it cannot know that it is repeating.
- The mistake book remembers exact positions only. It does not generalise; training is for that.
- The fine-tuned weights are not in this repository. You have to train them yourself.

## Setup

Developed on Linux with Python 3.12, PyTorch 2.14 (CUDA) and transformers 5.18.

You need:

1. An NVIDIA GPU with 4 GB or more for training. Matches can also run with `--device cpu`.
2. [SystemOne Studio / LayaStudio](https://github.com/biplovgautam/LayaStudio), whose training
   code and Python environment the scripts use, with both base models downloaded.
3. [Stockfish](https://stockfishchess.org/download/).
4. `g++`, for the look-ahead. It compiles itself on first use.
5. For training only: a monthly file from the [Lichess database](https://database.lichess.org/)
   (standard rated games, `.pgn.zst`). It does not need to be unpacked.

Install the two extra libraries into the project folder, from its root:

```bash
python3 -m pip install --target pipeline/pylibs chess==2.1.0 zstandard==0.26.0
```

Check that everything is found:

```bash
python3 pipeline/paths.py
```

It looks in the usual places: Studio and the base models where SystemOne installs them, Stockfish
on your `PATH` or in `~/tools/stockfish`, and the Lichess file in the project folder, the folder
above it, or `~/Downloads`. For anything reported as missing, set its variable. For example:

```bash
export CHESS_STOCKFISH=/path/to/stockfish
```

| Variable | Points to |
|---|---|
| `CHESS_STUDIO` | The Studio app folder (contains `layastudio/`) |
| `CHESS_PYTHON` | A Python with PyTorch; by default the one inside Studio. Its path must not contain spaces |
| `CHESS_JULIA`, `CHESS_LAYA` | The base model folders |
| `CHESS_STOCKFISH` | The Stockfish program |
| `CHESS_LICHESS` | The Lichess `.pgn.zst` file |

Then run this once in every new terminal, from the project folder:

```bash
source env.sh
```

## Train the models

Run from the project root, one step at a time. A 4 GB card cannot train both models at once, or
train while the browser match is open.

```bash
# 1. positions from Lichess games (both players rated 1800+)
$PY pipeline/extract_positions.py --positions 10500
cp data/positions.jsonl data/positions_hist.jsonl

# 2. Stockfish scores every legal move (the slow step)
$PY pipeline/annotate.py --depth 12 --workers 5

# 3. training questions, in each model's own format
$PY pipeline/build_rows.py --outdir data --g 10 --representation A
$PY pipeline/build_rows.py --outdir data/julia --g 20 --representation B \
    --history data/positions_hist.jsonl
$PY pipeline/validate_dataset.py

# 4. fine-tune
$PY pipeline/train_laya.py --epochs 8 --out runs/laya-conv
$PY pipeline/train_julia.py --data-dir data/julia --epochs 2 --batch-size 4 --grad-accum 4 \
    --out runs/julia-chess-poc
```

Training took about 15 minutes per epoch per model on the RTX 3050.

## Play

In a browser, at <http://127.0.0.1:8420>:

```bash
$PY pipeline/serve_match.py
```

In the terminal:

```bash
$PY pipeline/match.py --games 20 --search 9 --start-fens data/openings.jsonl
```

`data/openings.jsonl` holds 50 balanced positions kept out of training. Each is played twice with
colours swapped, so 100 games use the whole file. Games are saved in `matches/` as PGN and JSON.

| Option | Default | Meaning |
|---|---|---|
| `--search N` | 9 | Plies to look ahead; 0 = the model alone |
| `--search-margin N` | 10 | How close to the best (in centipawns) a move must be for the model to consider it |
| `--no-mistake-book` | off | Do not avoid or record moves marked as bad |
| `--laya PATH`, `--julia PATH` | see `--help` | Use other checkpoints |

## Learn from played games

```bash
# play without look-ahead, so the models' own mistakes show up
$PY pipeline/match.py --games 100 --search 0 --no-mistake-book \
    --start-fens data/openings.jsonl --out matches/round2

# add new human positions, score them, train both models (about 3 hours, estimated)
$PY pipeline/learn_from_games.py --matches matches/round2 --round 3

# is the new checkpoint really better than the old one?
$PY pipeline/gate.py --model laya --new runs/laya-round3/model --old runs/laya-conv/model
$PY pipeline/gate.py --model julia --new runs/julia-round3/model --old runs/julia-chess-poc/model
```

The gate plays 100 games of new against old. It accepts the new checkpoint only if its loss per
move is clearly lower (95% range) and its score is not worse.

## Project layout

| Path | Purpose |
|---|---|
| `pipeline/paths.py`, `env.sh` | Find Studio, the base models, Stockfish and the Lichess file |
| `pipeline/extract_positions.py`, `more_positions.py` | Take positions from the Lichess file |
| `pipeline/annotate.py` | Score every legal move with Stockfish |
| `pipeline/build_rows.py`, `knockout.py` | Turn scores into training questions; split moves into groups |
| `pipeline/validate_dataset.py`, `token_budget.py` | Check the dataset before training |
| `pipeline/train_laya.py`, `train_julia.py` | Fine-tuning |
| `pipeline/player.py` | How a player chooses its move |
| `pipeline/csearch.cpp`, `fast_search.py` | The look-ahead and its Python wrapper |
| `pipeline/mistakes.py` | The mistake book |
| `pipeline/match.py`, `serve_match.py` | Matches in the terminal and in the browser |
| `pipeline/learn_from_games.py`, `gate.py` | Learning rounds and the new-against-old test |
| `pipeline/search.py`, `eval_search.py`, `sweep_search.py` | Earlier look-ahead experiments |
| `runs/*/result.json` | Metrics of each training run (weights not included) |
| `docs/LABEL_DESIGN.md` | How Stockfish scores become training targets, and why |
| `docs/BASELINE_PROBE.md` | The first test of the untrained models (`baseline_probe.py`) |
| `COMMANDS.md`, `HOW_TO_RUN_MATCH.md` | Detailed command notes from development |

Code comments that mention "§" sections refer to a private design document that is not included.

## Credits

- Laya by Convai Innovations and Julia by Supersonic Labs, both listed as Apache-2.0.
- [LayaStudio](https://github.com/biplovgautam/LayaStudio) (Apache-2.0): training components.
- [Lichess open database](https://database.lichess.org/): games.
- [Stockfish](https://stockfishchess.org/): labels and move scoring.
- [python-chess](https://github.com/niklasf/python-chess): rules, legal moves and board drawing.
