#!/usr/bin/env python3
"""A fine-tuned decision model wrapped as a chess player.

STOCKFISH NEVER PROPOSES A MOVE. `decide()` receives a board and returns one of its
legal moves. There is no Stockfish import, engine handle, or parameter that could
carry one (research doc §13.1). The look-ahead is our own code (csearch.cpp). The
one indirect influence is the mistake book, which REMOVES moves this player already
played and Stockfish marked bad afterwards; --no-mistake-book switches that off.

Each player renders positions the way ITS OWN training data was rendered --
Laya: G=10, bare SAN, no history; Julia: G=20, SAN + rule facts, 24-ply history.
Those settings are read from the dataset_meta.json that produced the model's
training rows, so play-time input cannot silently drift from training input.
The option text itself comes from build_rows.describe(), the very function that
built the training rows.
"""
import json, math, os, sys, time
import chess, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
JULIA_PKG = os.path.expanduser(
    "~/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0")
if JULIA_PKG not in sys.path:
    sys.path.insert(0, JULIA_PKG)

from julia.model import JuliaDecisionModel
from julia.data import sequence
from transformers import AutoTokenizer
from build_rows import describe, QUESTION     # the exact training-time renderer
from fast_search import search
from knockout import brackets, fen_rng     # shared with the row builder
from mistakes import MistakeBook


class Player:
    def __init__(self, name, checkpoint, meta_path, device="cuda",
                 max_len=None, head_len=None, history_plies=24,
                 search_depth=0, search_topk=0, search_ms=3000,
                 search_margin=10, opening_plies=8, book=None):
        """search_depth 0 = the model alone. See decide() for how the search and
        the model divide the work."""
        self.search_ms = int(search_ms)
        self.search_margin = int(search_margin)
        self.opening_plies = int(opening_plies)
        self.book = book
        self.search_depth = int(search_depth)
        self.search_topk = int(search_topk)
        self.nodes = 0
        self.name = name
        meta = json.load(open(meta_path))
        self.g = int(meta["g"])
        self.representation = meta.get("representation", "A")
        self.use_history = bool(meta.get("history", False))
        self.question = meta.get("question", QUESTION)
        self.history_plies = history_plies
        self.device = torch.device(
            device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.tok = AutoTokenizer.from_pretrained(os.path.join(checkpoint, "tokenizer"))
        self.model = JuliaDecisionModel.from_pretrained(checkpoint).to(self.device).eval()
        enc = json.load(open(os.path.join(checkpoint, "encoder/config.json")))
        limit = enc["max_position_embeddings"]
        # Laya declares 512 in its config even though the encoder permits more.
        cfg_path = os.path.join(checkpoint, "rl_agent_config.json")
        if max_len is None:
            max_len = json.load(open(cfg_path)).get("max_len", 512) \
                if os.path.exists(cfg_path) else min(1024, limit)
        if head_len is None:
            head_len = json.load(open(cfg_path)).get("head_max_len", 192) \
                if os.path.exists(cfg_path) else 512
        self.max_len, self.head_len = int(max_len), int(head_len)
        self.calls = 0
        self.total_ms = 0.0

    # ---------------------------------------------------------------- state
    def render_state(self, board, history_san):
        side = "White" if board.turn else "Black"
        state = (f"FEN: {board.fen()}\n"
                 f"Side to move: {side}\n"
                 f"Move {board.fullmove_number}")
        if self.use_history and history_san:
            trail = " ".join(history_san[-self.history_plies:])
            state += f"\nHistory: {trail}"
        return state

    def render_options(self, board, moves):
        if self.representation == "B":
            return [describe(board, m.uci(), board.san(m)) for m in moves]
        return [board.san(m) for m in moves]

    # ---------------------------------------------------------------- scoring
    @torch.inference_mode()
    def score(self, board, moves, history_san=()):
        """Return a score per move, in the order given. No engine involved."""
        row = dict(state=self.render_state(board, history_san),
                   question=self.question, type="choice",
                   options=self.render_options(board, moves))
        enc = sequence(self.tok, row, self.max_len, self.head_len)
        ids = torch.tensor([enc["ids"]], device=self.device)
        att = torch.ones_like(ids)
        pos = torch.tensor([enc["markers"]], device=self.device)
        msk = torch.ones_like(pos, dtype=torch.bool)
        qt = torch.tensor([enc["qtype"]], device=self.device)
        t0 = time.perf_counter()
        logits = self.model(ids, att, pos, msk, qt).float()
        dt = (time.perf_counter() - t0) * 1000
        self.calls += 1
        self.total_ms += dt
        return logits[0, : len(moves)].tolist(), dt

    # ---------------------------------------------------------------- choosing
    def _knockout(self, board, moves, history, salt, on_round, sample=False):
        """The model picks one of `moves`, in brackets of at most G (§13.2)."""
        if len(moves) == 1:
            return moves[0]
        moves = list(moves)
        rng = fen_rng(board.fen(), salt)
        rng.shuffle(moves)
        rnd = 0
        while True:
            final = len(moves) <= self.g
            nxt = []
            for b in brackets(moves, self.g):
                if len(b) < 2:
                    nxt.append(b[0])
                    continue
                scores, ms = self.score(board, b, history)
                if final and sample:
                    top = max(scores)
                    pick = rng.choices(b, [math.exp(s - top) for s in scores])[0]
                else:
                    pick = b[max(range(len(b)), key=scores.__getitem__)]
                if on_round:
                    on_round(self.name, rnd, [board.san(m) for m in b], scores,
                             board.san(pick), ms, final)
                nxt.append(pick)
            if final:
                return nxt[0]
            moves = nxt
            rnd += 1

    def _shortlist(self, board, moves, history, salt, k):
        """The model's k favourite moves, taken evenly from each bracket (scores
        from different brackets are not directly comparable)."""
        moves = list(moves)
        fen_rng(board.fen(), salt).shuffle(moves)
        ranked = []
        for b in brackets(moves, self.g):
            sc = self.score(board, b, history)[0] if len(b) > 1 else [0.0]
            for rank, i in enumerate(sorted(range(len(b)), key=lambda i: -sc[i])):
                ranked.append((rank, -sc[i], len(ranked), b[i]))
        return [r[3] for r in sorted(ranked)[:k]]

    def decide(self, board, history_san=(), salt="", on_round=None):
        """Choose a move. BOTH match.py and serve_match.py call this and nothing
        else, so a search setting can no longer be accepted and then ignored.

          1  drop moves this player's mistake book marks as bad here
          2  search every remaining move `search_depth` plies ahead
          3  the model picks among the moves the search rates within
             `search_margin` centipawns of the best
        With search_depth 0 the model alone chooses among all legal moves.

        Returns (move, info).
        """
        moves = list(board.legal_moves)
        if not moves:
            return None, {}
        if len(moves) == 1:
            return moves[0], dict(forced=True)
        info = {}
        if self.book is not None:
            bad = self.book.banned(self.name, board)
            keep = [m for m in moves if m.uci() not in bad]
            if keep and len(keep) < len(moves):
                info["avoided"] = [board.san(m) for m in moves if m.uci() in bad]
                moves = keep
        if self.search_depth <= 0:
            return self._knockout(board, moves, history_san, salt, on_round), info

        if 0 < self.search_topk < len(moves):
            moves = self._shortlist(board, moves, history_san, salt, self.search_topk)
        best, depth, nodes = search(board, self.search_depth, self.search_ms,
                                    self.search_margin, moves)
        self.nodes += nodes
        info.update(search_depth=depth, search_nodes=nodes, search_cp=best[0][1],
                    equal=[board.san(m) for m, _ in best])
        near = [m for m, _ in best]
        if len(near) > 1 and best[0][1] >= 0:      # not worse: do not drift into a repeat
            fresh = [m for m in near if not self._repeats(board, m)]
            near = fresh or near
        sample = len(board.move_stack) < self.opening_plies
        return self._knockout(board, near, history_san, salt, on_round, sample), info

    @staticmethod
    def _repeats(board, move):
        board.push(move)
        r = board.is_repetition(2)
        board.pop()
        return r


def finished(board):
    """Why the game is over, or None.

    A draw by repetition needs the position to have ACTUALLY occurred three
    times. is_game_over(claim_draw=True) also stops when some legal move merely
    COULD repeat, which ended games the leading side was not going to repeat.
    """
    outcome = board.outcome()
    if outcome:
        return outcome.termination.name.lower()
    if board.is_repetition(3):
        return "threefold_repetition"
    if board.halfmove_clock >= 100:
        return "fifty_moves"
    return None


def final_result(board, reason):
    outcome = board.outcome()
    return outcome.result() if outcome else "1/2-1/2" if reason in (
        "threefold_repetition", "fifty_moves", "max_moves", "max_plies") else "*"


def add_play_args(ap):
    """Playing options shared by the headless match and the GUI."""
    ap.add_argument("--search", type=int, default=9,
                    help="plies both players look ahead (0 = model alone)")
    ap.add_argument("--laya-search", type=int, default=None, help="override for Laya")
    ap.add_argument("--julia-search", type=int, default=None, help="override for Julia")
    ap.add_argument("--search-ms", type=int, default=3000,
                    help="time limit per move; the deepest finished depth is used")
    ap.add_argument("--search-margin", type=int, default=10,
                    help="the model chooses among moves within this many centipawns "
                         "of the search's best; higher = more model, weaker play")
    ap.add_argument("--search-topk", type=int, default=0,
                    help="search only the model's K favourite moves; 0 = all (strongest)")
    ap.add_argument("--opening-plies", type=int, default=8,
                    help="for this many plies, vary the choice among near-equal moves "
                         "so games differ")
    ap.add_argument("--mistake-book", default="data/mistakes.json")
    ap.add_argument("--no-mistake-book", action="store_true",
                    help="do not avoid or record moves marked bad in earlier games")
    ap.add_argument("--mistake-cp", type=int, default=150,
                    help="centipawn loss at which a move goes in the mistake book")


def make_book(a):
    return None if a.no_mistake_book else MistakeBook(a.mistake_book, a.mistake_cp)


def play_kwargs(a, which, book):
    own = getattr(a, f"{which}_search")
    return dict(search_depth=a.search if own is None else own, search_ms=a.search_ms,
                search_margin=a.search_margin, search_topk=a.search_topk,
                opening_plies=a.opening_plies, book=book)
