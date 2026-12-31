#!/usr/bin/env python3
"""The knockout bracket (§13.2) — SHARED by the row builder and the match harness.

Both must group moves identically, or training rows will not match the
distribution the model meets at play time. Importing one implementation is the
guard; two copies that drift by one line is the bug it prevents (cf. the
splits.json rule in §11.6).

No engine is used or importable here. choose_move() takes a scoring callback
that sees only the board and a list of legal moves.
"""
import hashlib, math, random


def fen_rng(fen: str, salt: str = "") -> random.Random:
    """Deterministic per-position RNG, so brackets replay exactly.

    `salt` varies the bracketing between games that start from the SAME position.
    Without it, two games from the standard start replay move for move, because
    the grouping -- and therefore every decision -- is identical. The row builder
    passes no salt, so training-row grouping is unchanged.
    """
    key = f"{fen}|{salt}" if salt else fen
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))


def brackets(moves, g):
    """Deal moves into ceil(n/g) near-equal brackets, each with >= 2 members
    whenever n >= 2. Dealt round-robin (moves[i::k]) rather than sliced, so
    sizes differ by at most one."""
    n = len(moves)
    if n <= g:
        return [list(moves)]
    k = math.ceil(n / g)
    return [moves[i::k] for i in range(k)]


def choose_move(board, pick, g=10, salt=""):
    """Run the knockout. `pick(board, moves) -> move` is the model.

    Returns (move, rounds) where rounds is a list of the groups asked, for
    logging. A position with one legal move is forced and costs zero decisions,
    because a choice question requires at least 2 options.
    """
    moves = list(board.legal_moves)
    if not moves:
        return None, []
    if len(moves) == 1:
        return moves[0], []
    rng = fen_rng(board.fen(), salt)
    rng.shuffle(moves)
    rounds = []
    while len(moves) > g:
        nxt = []
        for b in brackets(moves, g):
            if len(b) >= 2:
                rounds.append(list(b))
                nxt.append(pick(board, b))
            else:
                nxt.append(b[0])
        moves = nxt
    rounds.append(list(moves))
    return pick(board, moves), rounds


def decision_count(n, g=10):
    """How many model decisions a position with n legal moves costs."""
    if n <= 1:
        return 0
    c = 0
    while n > g:
        bs = brackets(list(range(n)), g)
        c += sum(1 for b in bs if len(b) >= 2)
        n = len(bs)
    return c + 1
