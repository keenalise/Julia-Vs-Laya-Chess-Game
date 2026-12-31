#!/usr/bin/env python3
"""Stage B: Stockfish evaluation of EVERY legal move in each position.

Why every legal move and not multipv=10: at play time the knockout (§13.2) groups
*all* legal moves into random brackets, so most groups the model sees contain
ordinary and bad moves. Annotating only Stockfish's top 10 would train the model
on a distribution it never meets in a game. Evaluating all legal moves lets
Stage C build groups that match the serve-time distribution exactly.

paths.py finds the engine; the start of the log shows which one was used.
"""
import argparse, json, multiprocessing as mp, os, sys, time
import chess, chess.engine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

_eng = None
_depth = 12


def _init(depth, hash_mb):
    global _eng, _depth
    _depth = depth
    _eng = chess.engine.SimpleEngine.popen_uci(paths.stockfish())
    _eng.configure({"Threads": 1, "Hash": hash_mb})   # parallelise by process, not threads


def _annotate(row):
    """Return {uci: centipawns} for every legal move, from side-to-move's POV."""
    try:
        board = chess.Board(row["fen"])
        n = board.legal_moves.count()
        if n < 2:
            return None
        info = _eng.analyse(board, chess.engine.Limit(depth=_depth), multipv=n)
        evals, sans = {}, {}
        for entry in info:
            pv = entry.get("pv")
            if not pv:
                continue
            mv = pv[0]
            # .pov(board.turn) -> always relative to the side to move (§7.3).
            cp = entry["score"].pov(board.turn).score(mate_score=10000)
            if cp is None:
                continue
            evals[mv.uci()] = int(cp)
            sans[mv.uci()] = board.san(mv)
        if len(evals) < 2:
            return None
        out = dict(row)
        out["evals"] = evals
        out["sans"] = sans
        out["annotated"] = len(evals)
        return out
    except Exception as e:
        return {"fen": row.get("fen"), "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/positions.jsonl")
    ap.add_argument("--out", default="data/evals.jsonl")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--hash", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.inp)]
    if a.limit:
        rows = rows[: a.limit]

    # resume: skip FENs already annotated
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                done.add(json.loads(l).get("fen"))
            except Exception:
                pass
    todo = [r for r in rows if r["fen"] not in done]
    print(f"positions: {len(rows)} total, {len(done)} already done, {len(todo)} to do")
    print(f"engine: {paths.stockfish()}\ndepth={a.depth} workers={a.workers} hash={a.hash}MB", flush=True)

    t0 = time.time()
    ok = err = 0
    with open(a.out, "a") as f, mp.Pool(a.workers, _init, (a.depth, a.hash)) as pool:
        for i, res in enumerate(pool.imap_unordered(_annotate, todo, chunksize=4), 1):
            if res is None:
                continue
            if "error" in res:
                err += 1
            else:
                ok += 1
            f.write(json.dumps(res) + "\n")
            if i % 500 == 0:
                f.flush()
                el = time.time() - t0
                rate = i / el
                eta = (len(todo) - i) / rate / 60
                print(f"  {i}/{len(todo)}  {rate:.1f} pos/s  elapsed {el/60:.1f}m  ETA {eta:.1f}m",
                      flush=True)

    el = time.time() - t0
    print(f"\n=== Stage B done in {el/60:.1f} min | ok={ok} err={err} "
          f"| {ok/max(el,1):.1f} pos/s aggregate")


if __name__ == "__main__":
    main()
