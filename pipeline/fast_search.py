#!/usr/bin/env python3
"""Python wrapper for csearch.cpp, the look-ahead used during games.

Compiles itself on first use (needs g++) and again whenever the .cpp changes.
Contains no Stockfish: the evaluation is material, piece-square tables, passed
pawns and simple endgame terms. A repeated position scores as a draw, so a side
that is ahead avoids repeating and a side that is behind heads for it.
"""
import ctypes, os, subprocess
import chess

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "csearch.cpp")
LIB = os.path.join(HERE, "build", "libcsearch.so")
_lib = None


def _load():
    global _lib
    if _lib is None:
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
            print("compiling the C++ search (first run only)...", flush=True)
            os.makedirs(os.path.dirname(LIB), exist_ok=True)
            tmp = f"{LIB}.{os.getpid()}"
            subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared",
                            "-fPIC", "-o", tmp, SRC], check=True)
            os.replace(tmp, LIB)
        _lib = ctypes.CDLL(LIB)
        _lib.cs_perft.restype = ctypes.c_uint64
        _lib.cs_perft.argtypes = [ctypes.c_char_p, ctypes.c_int]
        _lib.cs_search.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_int] * 3 \
            + [ctypes.c_char_p, ctypes.c_int]
    return _lib


def perft(fen, depth):
    return _load().cs_perft(fen.encode(), depth)


def search(board, depth=9, ms=3000, margin=10, candidates=None):
    """Return ([(move, score), ...] best first, depth reached, nodes).

    The list holds every candidate within `margin` centipawns of the best. The
    search stops at `depth` plies or after `ms` milliseconds, whichever is first.
    """
    moves = " ".join(m.uci() for m in board.move_stack)
    cands = " ".join(m.uci() for m in candidates) if candidates else ""
    buf = ctypes.create_string_buffer(8192)
    n = _load().cs_search(board.root().fen().encode(), moves.encode(), cands.encode(),
                          int(depth), int(ms), int(margin), buf, len(buf))
    if n <= 0:
        raise RuntimeError(f"search failed ({n}) for {board.fen()}")
    w = buf.value.decode().split()
    return ([(chess.Move.from_uci(w[i]), int(w[i + 1])) for i in range(2, len(w), 2)],
            int(w[0]), int(w[1]))
