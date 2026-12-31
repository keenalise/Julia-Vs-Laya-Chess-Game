#!/usr/bin/env python3
"""Stage A: stream the Lichess .zst, filter games, extract positions, assign splits.

Never decompresses to disk. Reads a bounded number of games and stops.
Split assignment is by GAME ID (the Site tag), computed here and written to
splits.json so every downstream pipeline reads the same split. A global
FEN-seen set guarantees a position appears in exactly one split.
"""
import argparse, hashlib, io, json, os, random, re, sys, time
import chess, chess.pgn, zstandard

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

# --- §9.2 filters -----------------------------------------------------------
MIN_ELO       = 1800     # both players
MIN_BASE_SECS = 180      # excludes 60+0 bullet
MIN_PLIES, MAX_PLIES = 10, 150
PLY_LO, PLY_HI       = 8, 120    # decision window
MIN_LEGAL            = 6         # need a real choice
HISTORY_PLIES        = 24        # trailing SAN plies kept for Julia's state (§11.2)

SPLITS = (("train", 0.80), ("val", 0.10), ("test", 0.10))


def split_for(game_id: str) -> str:
    """Deterministic 80/10/10 by game id. Same id -> same split, always."""
    h = int(hashlib.sha256(game_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if h < acc:
            return name
    return SPLITS[-1][0]


def base_seconds(tc: str):
    m = re.match(r"^(\d+)\+(\d+)$", tc or "")
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=12000)
    ap.add_argument("--per-game", type=int, default=2, help="positions sampled per game")
    ap.add_argument("--max-games", type=int, default=400000, help="scan limit")
    ap.add_argument("--out", default="data/positions.jsonl")
    ap.add_argument("--splits-out", default="data/splits.json")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    dctx = zstandard.ZstdDecompressor()
    fh = open(paths.lichess(), "rb")
    stream = io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8", errors="ignore")

    seen_games, seen_fens = set(), set()
    split_map, out_rows = {}, []
    stats = dict(scanned=0, parse_err=0, rej_elo=0, rej_tc=0, rej_term=0,
                 rej_plies=0, dup_game=0, kept_games=0, dup_fen=0)
    t0 = time.time()

    while len(out_rows) < a.positions and stats["scanned"] < a.max_games:
        try:
            game = chess.pgn.read_game(stream)
        except Exception:
            stats["parse_err"] += 1
            continue
        if game is None:
            break
        stats["scanned"] += 1
        if stats["scanned"] % 20000 == 0:
            print(f"  scanned={stats['scanned']} kept={stats['kept_games']} "
                  f"rows={len(out_rows)} {time.time()-t0:.0f}s", flush=True)

        h = game.headers
        try:
            we, be = int(h.get("WhiteElo", 0)), int(h.get("BlackElo", 0))
        except ValueError:
            stats["parse_err"] += 1; continue
        if we < MIN_ELO or be < MIN_ELO:
            stats["rej_elo"] += 1; continue
        bs = base_seconds(h.get("TimeControl", ""))
        if bs is None or bs < MIN_BASE_SECS:
            stats["rej_tc"] += 1; continue
        if h.get("Termination") != "Normal":
            stats["rej_term"] += 1; continue

        moves = list(game.mainline_moves())
        if not (MIN_PLIES <= len(moves) <= MAX_PLIES):
            stats["rej_plies"] += 1; continue

        sig = hashlib.sha256(" ".join(m.uci() for m in moves).encode()).hexdigest()
        if sig in seen_games:
            stats["dup_game"] += 1; continue
        seen_games.add(sig)
        stats["kept_games"] += 1

        site = h.get("Site", "")
        gid = site.rsplit("/", 1)[-1] or sig[:12]
        sp = split_for(gid)
        split_map[gid] = sp

        # candidate plies inside the decision window
        hi = min(PLY_HI, len(moves) - 1)
        if hi <= PLY_LO:
            continue
        picks = rng.sample(range(PLY_LO, hi), min(a.per_game, hi - PLY_LO))

        board = game.board()
        wanted = set(picks)
        history = []            # SAN of every move played so far
        for i, mv in enumerate(moves):
            if i in wanted and board.legal_moves.count() >= MIN_LEGAL:
                fen = board.fen()
                if fen in seen_fens:
                    stats["dup_fen"] += 1
                else:
                    seen_fens.add(fen)
                    out_rows.append(dict(
                        game_id=gid, split=sp, ply=i, fen=fen,
                        human_move=mv.uci(),
                        history=" ".join(history[-HISTORY_PLIES:]),
                        legal_count=board.legal_moves.count(),
                        white_elo=we, black_elo=be,
                        eco=h.get("ECO", ""), result=h.get("Result", "")))
            history.append(board.san(mv))
            board.push(mv)

    stream.close(); fh.close()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    json.dump(dict(seed=a.seed, scheme="sha256(game_id) 80/10/10",
                   games=split_map), open(a.splits_out, "w"))

    from collections import Counter
    c = Counter(r["split"] for r in out_rows)
    print(f"\n=== Stage A done in {time.time()-t0:.0f}s")
    for k, v in stats.items():
        print(f"  {k:12s} {v}")
    print(f"  positions    {len(out_rows)}  -> {dict(c)}")
    print(f"  pass rate    {100*stats['kept_games']/max(1,stats['scanned']):.2f}% of scanned games")
    print(f"  wrote {a.out} and {a.splits_out}")


if __name__ == "__main__":
    main()
