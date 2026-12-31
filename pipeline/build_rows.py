#!/usr/bin/env python3
"""Stage C: turn per-move Stockfish evals into validated training rows.

LABEL CONSTRUCTION — centipawn-space softmax
--------------------------------------------
    logit_i = (cp_i - max_j cp_j) / T        T in centipawns, default 100
    pi*_i   = softmax(logit)
    target  = argmax_i cp_i

teacher_logits are these logits, so softmax(teacher_logits) == pi* exactly.

Why centipawn space and not win-probability. Two schemes were measured against
four position types before choosing (see docs/LABEL_DESIGN.md):

  raw softmax(win_prob/beta)
      Win probability saturates. In a lost position (-714cp vs -2086cp, a
      1372cp difference) it produced a best:worst probability ratio of 1.4x --
      the label was effectively uniform and taught nothing about which move
      holds on.

  softmax(zscore(win_prob)/beta)
      Fixes the lost case (24x) but is scale-free, so it amplifies noise. On a
      near-equal group (+12cp .. -8cp, a 20cp spread that is inside engine
      noise at depth 12) it put 65.7% on the top move. That is false confidence
      between genuinely equivalent moves, and it would wreck calibration in a
      model trained with a proper scoring rule.

  centipawn space (chosen)
      Correct in every regime with one parameter and no degenerate case:
      lost -> 39.6% on the move that holds on; balanced -> a moderate 5x
      spread; near-equal -> nearly flat (1.2x); one blunder -> a sharp cliff at
      the blunder with the good moves left soft.

Centipawns are not linear in win probability far from equality, but for
RANKING INSIDE A GROUP that is second order, and CP_CLAMP bounds mate scores.

GROUPING — matches the play-time knockout
-----------------------------------------
Groups come from knockout.brackets() with a FEN-seeded shuffle, the same code
the match harness calls (§13.2), so training rows carry the same distribution
the model meets in a game: mostly brackets of ordinary and bad moves, not
Stockfish's top-K.

  round1  one bracket of all legal moves, dealt as choose_move() deals them
  final   the per-bracket winners compete. In Stage 1 the winner is Stockfish's
          best in each bracket (teacher forcing); at play time it is the
          model's own pick. Stage 2 on-policy relabelling closes that gap.

Options are bare SAN (representation A, §9.4), shuffled so the target index is
uniform and the model cannot learn a slot bias.
"""
import argparse, json, os, random, sys
from collections import Counter

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from knockout import fen_rng, brackets   # shared with the match harness

CP_CLAMP = 1500          # bounds mate scores; beyond this the game is decided
QUESTION = "Choose the strongest move for the side to move."

PIECE_NAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
              chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def describe(board, uci, san):
    """Representation B: SAN plus facts derived from THE RULES ONLY.

    No engine information of any kind may appear here. An option text carrying an
    evaluation would leak the label into the input at training time (the model
    would learn to read the number, not the board) and would be unavailable at
    play time anyway -- see research doc §9.4 and §7.2 role 5.
    """
    mv = chess.Move.from_uci(uci)
    piece = board.piece_at(mv.from_square)
    if piece is None:
        return san
    parts = [f"{PIECE_NAME[piece.piece_type]} "
             f"{chess.square_name(mv.from_square)}-{chess.square_name(mv.to_square)}"]
    if board.is_castling(mv):
        parts.append("castles kingside" if chess.square_file(mv.to_square) > 4
                     else "castles queenside")
    if board.is_capture(mv):
        parts.append("captures")
    if mv.promotion:
        parts.append(f"promotes to {PIECE_NAME[mv.promotion]}")
    board.push(mv)
    try:
        if board.is_checkmate():
            parts.append("mate")
        elif board.is_check():
            parts.append("check")
        if board.is_repetition(2):
            parts.append("repeats")
    finally:
        board.pop()
    return f"{san} - " + ", ".join(parts)


def make_row(fen, side, ply, ucis, sans, evals, temp_cp, kind, game_id, split, rng,
             representation="A", history=""):
    ucis = list(ucis)
    rng.shuffle(ucis)
    if not 2 <= len(ucis) <= 20:
        return None
    cps = [max(-CP_CLAMP, min(CP_CLAMP, evals[u])) for u in ucis]
    best = max(cps)
    logits = [(c - best) / temp_cp for c in cps]
    target = max(range(len(cps)), key=cps.__getitem__)
    if representation == "B":
        board = chess.Board(fen)
        texts = [describe(board, u, sans[u]) for u in ucis]
    else:
        texts = [sans[u] for u in ucis]
    # Board first, history last: Laya truncates the state from the END (§4.3),
    # so the history is the part that should be lost if anything is.
    state = f"FEN: {fen}\nSide to move: {side}\nMove {ply // 2 + 1}"
    if history:
        state += f"\nHistory: {history}"
    return dict(state=state, question=QUESTION, type="choice",
                options=texts,
                target=target,
                teacher_logits=[round(x, 4) for x in logits],
                split=split,
                meta=dict(fen=fen, game_id=game_id, ply=ply, kind=kind,
                          ucis=ucis, cp=[evals[u] for u in ucis],
                          spread_cp=max(cps) - min(cps)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/evals.jsonl")
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--g", type=int, default=10, help="max options per question")
    ap.add_argument("--temp-cp", type=float, default=100.0,
                    help="label temperature in centipawns")
    ap.add_argument("--min-spread-cp", type=int, default=0,
                    help="drop rows whose best-worst gap is under this")
    ap.add_argument("--target-rows", type=int, default=20000, help="0 = no cap")
    ap.add_argument("--representation", default="A", choices=["A", "B"],
                    help="A = bare SAN; B = SAN + rule-derived facts")
    ap.add_argument("--history", default="", help="positions file carrying SAN history")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    hist = {}
    if a.history:
        for line in open(a.history):
            r = json.loads(line)
            if r.get("history"):
                hist[r["fen"]] = r["history"]
        print(f"loaded history for {len(hist)} positions")

    rows_by_split = {"train": [], "val": [], "test": []}
    stats = Counter()
    spreads = []
    rng = random.Random(a.seed)

    for line in open(a.inp):
        r = json.loads(line)
        if "error" in r or "evals" not in r:
            stats["skipped_error"] += 1
            continue
        fen, evals, sans = r["fen"], r["evals"], r["sans"]
        split, gid, ply = r["split"], r["game_id"], r["ply"]
        side = "White" if fen.split()[1] == "w" else "Black"

        moves = list(evals)
        brng = fen_rng(fen)
        brng.shuffle(moves)
        bs = brackets(moves, a.g)

        emitted = []
        b1 = bs[rng.randrange(len(bs))]
        if len(b1) >= 2:
            row = make_row(fen, side, ply, b1, sans, evals, a.temp_cp,
                           "round1", gid, split, rng,
                           a.representation, hist.get(fen, ""))
            if row:
                emitted.append(row)
        if len(bs) > 1:
            winners = [max(b, key=lambda u: evals[u]) for b in bs]
            if len(winners) >= 2:
                row = make_row(fen, side, ply, winners, sans, evals, a.temp_cp,
                               "final", gid, split, rng,
                               a.representation, hist.get(fen, ""))
                if row:
                    emitted.append(row)

        for row in emitted:
            if row["meta"]["spread_cp"] < a.min_spread_cp:
                stats["dropped_narrow"] += 1
                continue
            rows_by_split[split].append(row)
            stats[row["meta"]["kind"]] += 1
            spreads.append(row["meta"]["spread_cp"])
        stats["positions"] += 1

    total = sum(len(v) for v in rows_by_split.values())
    if a.target_rows and total > a.target_rows:
        keep = a.target_rows / total
        for k in rows_by_split:
            rng.shuffle(rows_by_split[k])
            rows_by_split[k] = rows_by_split[k][: int(len(rows_by_split[k]) * keep)]

    os.makedirs(a.outdir, exist_ok=True)
    meta = dict(g=a.g, temp_cp=a.temp_cp, cp_clamp=CP_CLAMP, seed=a.seed,
                min_spread_cp=a.min_spread_cp, question=QUESTION,
                representation=a.representation,
                history=bool(a.history),
                label="softmax((cp - max_cp)/temp_cp), target=argmax cp")
    for split, rows in rows_by_split.items():
        p = os.path.join(a.outdir, f"{split}.jsonl")
        with open(p, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"  {split:5s} {len(rows):6d} rows -> {p}")
    json.dump(meta, open(os.path.join(a.outdir, "dataset_meta.json"), "w"), indent=2)

    if spreads:
        spreads.sort()
        q = lambda f: spreads[int(f * (len(spreads) - 1))]
        print(f"\ncp spread within a group: p10={q(.10)} p50={q(.50)} "
              f"p90={q(.90)} max={spreads[-1]}")
        print(f"  groups under 20cp (near-equivalent): "
              f"{100*sum(1 for s in spreads if s < 20)/len(spreads):.1f}%")
    print(f"positions used: {stats['positions']}   round1: {stats['round1']}   "
          f"final: {stats['final']}   dropped_narrow: {stats['dropped_narrow']}   "
          f"errors: {stats['skipped_error']}")
    print(f"total rows: {sum(len(v) for v in rows_by_split.values())}")


if __name__ == "__main__":
    main()
