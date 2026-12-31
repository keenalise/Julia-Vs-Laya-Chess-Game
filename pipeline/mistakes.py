#!/usr/bin/env python3
"""Mistake book: a bad move, once marked, is not played again in the same position.

After a move is played, Stockfish (as an observer) says how much it lost. If that
is `threshold` centipawns or more, (player, position) -> move is stored on disk,
and Player.decide() leaves the move out next time that player meets the position,
in this game or any later one. At least one legal move always remains.

NOTE: this is the one path by which Stockfish's judgement reaches play. It only
ever removes a move already played and marked bad; it never proposes one. For a
match with no engine influence at all, use --no-mistake-book.
"""
import json, os
import chess

CLAMP = 1000      # +15 -> +11 is still winning, so do not call it a mistake


def loss(best_cp, played_cp):
    if best_cp is None or played_cp is None:
        return None
    c = lambda x: max(-CLAMP, min(CLAMP, x))
    return max(0, c(best_cp) - c(played_cp))


class MistakeBook:
    def __init__(self, path="data/mistakes.json", threshold=150):
        self.path, self.threshold = path, threshold
        self.data = {}
        if os.path.exists(path):
            self.data = json.load(open(path))

    @staticmethod
    def key(board):
        return board.epd()          # position without the move counters

    def banned(self, name, board):
        return set(self.data.get(name, {}).get(self.key(board), {}))

    def record(self, name, board, move, best_cp, played_cp):
        """`board` is the position BEFORE the move. Returns True if stored."""
        l = loss(best_cp, played_cp)
        if l is None or l < self.threshold:
            return False
        self.data.setdefault(name, {}).setdefault(self.key(board), {})[move.uci()] = l
        return True

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)

    def size(self, name=None):
        names = [name] if name else list(self.data)
        return sum(len(v) for n in names for v in self.data.get(n, {}).values())
