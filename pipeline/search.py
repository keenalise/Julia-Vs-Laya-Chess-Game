#!/usr/bin/env python3
"""Python alpha-beta, kept for the eval_search.py / sweep_search.py ablations.

GAMES DO NOT USE THIS FILE: they use fast_search.py + csearch.cpp, which reaches
depth 9 in well under a second. See Player.decide().

WHY. The fine-tuned models make one forward pass and cannot look ahead, which
is exactly what the measurements show: the typical move loses only 24-40cp, but
about one move in six loses 300+. Those are moves that are refuted immediately
-- a piece hangs, a fork lands. One ply of lookahead removes most of them.

HOW THE MODEL AND THE SEARCH DIVIDE THE WORK. The models score options; they do
not score positions, so they cannot serve as a leaf evaluator. Instead:

  policy  -- the model ranks the legal moves at the root and keeps the top K.
             That is the model's contribution: deciding what is worth examining.
  value   -- a plain material + piece-square evaluation at the leaves.
  search  -- negamax with alpha-beta and a quiescence pass over captures, which
             is what actually catches the hanging pieces.

The model is called ONCE per move (plus knockout rounds), not per node: at
~11 ms a call, per-node inference would cost seconds per move.

HONESTY REQUIREMENT. A material alpha-beta with no model at all already plays
better than the raw models. So any claim that "the model plus search is better"
has to be measured against search alone, or we are just measuring the search --
the same error as letting Stockfish pick the candidates. Pass top_k=0 to
disable the model and get the pure-search baseline; `python pipeline/search.py`
runs that ablation.
"""
import chess

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
         chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

# Piece-square tables, White's point of view, a8..h1 (python-chess square 0 = a1,
# so these are mirrored on lookup). Standard simplified-evaluation values.
PST = {
chess.PAWN: [0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10,
             5,5,10,25,25,10,5,5, 0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5,
             5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0],
chess.KNIGHT:[-50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40,
             -30,0,10,15,15,10,0,-30, -30,5,15,20,20,15,5,-30,
             -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30,
             -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50],
chess.BISHOP:[-20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10,
             -10,0,5,10,10,5,0,-10, -10,5,5,10,10,5,5,-10,
             -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10,
             -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20],
chess.ROOK:  [0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5,
             -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5,
             -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0],
chess.QUEEN: [-20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10,
             -10,0,5,5,5,5,0,-10, -5,0,5,5,5,5,0,-5, 0,0,5,5,5,5,0,-5,
             -10,5,5,5,5,5,0,-10, -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20],
chess.KING:  [-30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
             -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
             -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10,
             20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20],
}
MATE = 1_000_000


def evaluate(board):
    """Material + piece-square, from the side to move's point of view."""
    if board.is_checkmate():
        return -MATE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    score = 0
    for sq, piece in board.piece_map().items():
        idx = sq ^ 56 if piece.color == chess.WHITE else sq          # mirror for White
        v = VALUE[piece.piece_type] + PST[piece.piece_type][idx]
        score += v if piece.color == chess.WHITE else -v
    return score if board.turn == chess.WHITE else -score


def _mvv_lva(board, mv):
    """Cheap ordering: try the most valuable captures first."""
    if board.is_capture(mv):
        victim = board.piece_at(mv.to_square)
        attacker = board.piece_at(mv.from_square)
        vv = VALUE[victim.piece_type] if victim else 100               # en passant
        return 10_000 + vv - VALUE[attacker.piece_type] // 10
    if mv.promotion:
        return 9_000
    if board.gives_check(mv):
        return 8_000
    return 0


def quiesce(board, alpha, beta, nodes, depth=0, max_depth=4):
    """Resolve pending captures so the leaf is not evaluated mid-exchange.

    Without this, a search that stops right after our capture counts the won
    material and never sees the recapture -- which is precisely the blunder
    class we are trying to remove.
    """
    nodes[0] += 1
    stand = evaluate(board)
    if depth >= max_depth:
        return stand
    if stand >= beta:
        return beta
    alpha = max(alpha, stand)
    caps = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
    caps.sort(key=lambda m: -_mvv_lva(board, m))
    for mv in caps:
        board.push(mv)
        score = -quiesce(board, -beta, -alpha, nodes, depth + 1, max_depth)
        board.pop()
        if score >= beta:
            return beta
        alpha = max(alpha, score)
    return alpha


def negamax(board, depth, alpha, beta, nodes):
    if board.is_checkmate():
        return -MATE - depth
    if board.is_stalemate() or board.is_insufficient_material() \
            or board.is_repetition(3) or board.can_claim_fifty_moves():
        return 0
    if depth <= 0:
        return quiesce(board, alpha, beta, nodes)
    nodes[0] += 1
    moves = sorted(board.legal_moves, key=lambda m: -_mvv_lva(board, m))
    best = -MATE * 2
    for mv in moves:
        board.push(mv)
        score = -negamax(board, depth - 1, -beta, -alpha, nodes)
        board.pop()
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def search_move(board, depth=3, candidates=None, nodes=None):
    """Pick the best of `candidates` (default: all legal moves) by alpha-beta.

    Returns (move, score, nodes). `candidates` is where the model plugs in: it
    supplies a short list, and the search decides among them.
    """
    nodes = nodes if nodes is not None else [0]
    moves = list(candidates) if candidates else list(board.legal_moves)
    if not moves:
        return None, 0, nodes[0]
    if len(moves) == 1:
        return moves[0], 0, nodes[0]
    moves.sort(key=lambda m: -_mvv_lva(board, m))
    best, best_score, alpha = moves[0], -MATE * 2, -MATE * 2
    for mv in moves:
        board.push(mv)
        score = -negamax(board, depth - 1, -MATE * 2, -alpha, nodes)
        board.pop()
        if score > best_score:
            best_score, best = score, mv
            alpha = max(alpha, score)
    return best, best_score, nodes[0]


if __name__ == "__main__":
    # Ablation: pure search, NO model, on exactly the rows the models are scored on.
    #
    # The candidate list must be the row's own option list. An earlier version let
    # the search choose from ALL legal moves while scoring it against the best of
    # the row's 10-move bracket -- so it could pick something better than the
    # bracket maximum, which clamps the loss to zero and reports ~0% blunders.
    # That measured nothing. Restricting to the row's options makes this directly
    # comparable to the model numbers.
    import json, time, chess
    rows = [json.loads(l) for l in open("data/test.jsonl")][:200]
    for d in (1, 2, 3, 4):
        agree = 0; cpl = []; t0 = time.time(); tot = 0
        for r in rows:
            b = chess.Board(r["meta"]["fen"])
            cand = [chess.Move.from_uci(u) for u in r["meta"]["ucis"]]
            cps = dict(zip(r["meta"]["ucis"], r["meta"]["cp"]))
            mv, _, n = search_move(b, depth=d, candidates=cand)
            tot += n
            best = max(cps.values())
            got = cps[mv.uci()]
            cpl.append(max(0, best - got))
            agree += (got == best)
        dt = time.time() - t0
        cpl.sort(); m = len(cpl)
        print(f"pure search d{d}: top1={agree/len(rows):6.1%}  "
              f"medCPL={cpl[m//2]:5.0f}  meanCPL={sum(cpl)/m:6.0f}  "
              f"blunders={100*sum(1 for x in cpl if x>=300)/m:4.1f}%  "
              f"{dt/len(rows)*1000:6.0f} ms/move  {tot//len(rows)} nodes")
