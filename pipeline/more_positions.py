#!/usr/bin/env python3
"""Fresh training positions from the Lichess file, for learn_from_games.py.

Same filters as extract_positions.py, but only games whose id belongs to the TRAIN
split and that the original dataset did not use, so val and test stay unseen.
Headers are checked as plain text and only accepted games are parsed.
"""
import argparse, io, json, os, random, sys, time
import chess.pgn, zstandard

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_positions import (HISTORY_PLIES, MAX_PLIES, MIN_BASE_SECS, MIN_ELO, MIN_LEGAL,
                               MIN_PLIES, PLY_HI, PLY_LO, base_seconds, split_for)

ZST = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "../../lichess_db_standard_rated_2026-11.pgn.zst")


def games(stream):
    """(headers, movetext) per game, without parsing any chess."""
    head = {}
    for line in stream:
        if line.startswith("["):
            key, _, value = line[1:].partition(" ")
            head[key] = value.strip().rstrip("]").strip('"')
        elif line.strip():
            yield head, line
            head = {}


def wanted(h, used):
    try:
        if min(int(h["WhiteElo"]), int(h["BlackElo"])) < MIN_ELO:
            return None
    except (KeyError, ValueError):
        return None
    secs = base_seconds(h.get("TimeControl", ""))
    if secs is None or secs < MIN_BASE_SECS or h.get("Termination") != "Normal":
        return None
    gid = h.get("Site", "").rsplit("/", 1)[-1]
    return gid if gid and gid not in used and split_for(gid) == "train" else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=40000)
    ap.add_argument("--per-game", type=int, default=6)
    ap.add_argument("--zst", default=ZST)
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=31)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    used = set(json.load(open(a.splits))["games"])
    rows, fens, scanned, t0 = [], set(), 0, time.time()
    with open(a.zst, "rb") as fh:
        stream = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh),
                                  encoding="utf-8", errors="ignore")
        for head, text in games(stream):
            scanned += 1
            gid = wanted(head, used)
            if gid is None:
                continue
            used.add(gid)
            game = chess.pgn.read_game(io.StringIO(text))
            moves = list(game.mainline_moves()) if game and not game.errors else []
            hi = min(PLY_HI, len(moves) - 1)
            if not MIN_PLIES <= len(moves) <= MAX_PLIES or hi <= PLY_LO:
                continue
            picks = set(rng.sample(range(PLY_LO, hi), min(a.per_game, hi - PLY_LO)))
            board, history = game.board(), []
            for i, mv in enumerate(moves):
                if i in picks and board.legal_moves.count() >= MIN_LEGAL:
                    fen = board.fen()
                    if fen not in fens:
                        fens.add(fen)
                        rows.append(dict(game_id=gid, split="train", ply=i, fen=fen,
                                         history=" ".join(history[-HISTORY_PLIES:])))
                history.append(board.san(mv))
                board.push(mv)
            if len(rows) >= a.positions:
                break
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        for r in rows[:a.positions]:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, a.out)
    print(f"  {min(len(rows), a.positions)} new human positions from {scanned} scanned games "
          f"in {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
