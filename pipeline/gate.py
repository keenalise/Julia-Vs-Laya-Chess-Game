#!/usr/bin/env python3
"""Is the new checkpoint better than the old one? Play them against each other.

    python pipeline/gate.py --model laya --new runs/laya-round2/model --old runs/laya-conv/model

Both sides are the SAME kind of model, so both get that model's own input format.
Search and mistake book are off: this measures the model, not the look-ahead.
Openings come from the held-out book, each played twice with colours swapped.

Almost every game is a draw, so the score alone says little. The verdict uses the
average centipawn loss per opening, new minus old, and says "use the new one" only
if the whole 95% range of that difference is in the new model's favour and it did
not score less. Anything else means "keep the old one".
"""
import argparse, json, os, random, sys, time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chess.engine
import paths
from match import play_game
from player import Player

META = {"laya": "data/dataset_meta.json", "julia": "data/julia/dataset_meta.json"}


def loss_range(diffs, n=10000):
    """95% bootstrap range of the mean per-opening loss difference (new - old)."""
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n) - 1]


def verdict(score, diffs):
    """(use_new, low, high). diffs: one new-minus-old average loss per opening."""
    low, high = loss_range(diffs)
    return high < 0 and score["new"] >= score["old"], low, high


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(META))
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--games", type=int, default=100, help="max 100 = 50 openings x 2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-depth", type=int, default=8)
    a = ap.parse_args()

    fens = [json.loads(l)["fen"] for l in open("data/openings.jsonl") if l.strip()]
    games = min(a.games, 2 * len(fens)) // 2 * 2
    new = Player("new", a.new, META[a.model], a.device)
    old = Player("old", a.old, META[a.model], a.device)
    args = SimpleNamespace(max_moves=200, max_plies=200, salt="gate", move_timeout=60,
                           eval_depth=a.eval_depth)
    score, wins, cpl = {"new": 0.0, "old": 0.0}, {"new": 0, "old": 0}, {"new": [], "old": []}
    per_opening = [{"new": [], "old": []} for _ in range(games // 2)]
    t0 = time.time()
    with chess.engine.SimpleEngine.popen_uci(paths.stockfish()) as engine:
        for i in range(games):
            w, b = (new, old) if i % 2 == 0 else (old, new)
            g = play_game(w, b, engine, args, i // 2, fens[i // 2])
            if g["result"] == "*":
                sys.exit(f"game {i+1} did not finish: {g['termination']}")
            if g["result"] == "1/2-1/2":
                score["new"] += .5; score["old"] += .5
            else:
                n = w.name if g["result"] == "1-0" else b.name
                score[n] += 1; wins[n] += 1
            for m in g["moves"]:
                if m.get("cp_loss") is not None:
                    loss = min(1000, m["cp_loss"])
                    cpl[m["mover"]].append(loss)
                    per_opening[i // 2][m["mover"]].append(loss)
            print(f"  {i+1}/{games}  new {score['new']} - {score['old']} old  "
                  f"({time.time()-t0:.0f}s)", flush=True)
    avg = {k: sum(v) / max(1, len(v)) for k, v in cpl.items()}
    print(f"\nnew: {score['new']}/{games}, {wins['new']} wins, average loss {avg['new']:.0f} cp/move")
    print(f"old: {score['old']}/{games}, {wins['old']} wins, average loss {avg['old']:.0f} cp/move")
    diffs = [sum(o["new"]) / len(o["new"]) - sum(o["old"]) / len(o["old"])
             for o in per_opening if o["new"] and o["old"]]
    if not diffs:
        sys.exit("no opening has scored moves for both sides, so there is no verdict")
    use_new, low, high = verdict(score, diffs)
    print(f"loss difference per opening (new - old): between {low:+.0f} and {high:+.0f} cp "
          "(95% range; below zero favours new)")
    if games < 100:
        print("VERDICT: none, too few games. Use --games 100.")
    elif use_new:
        print("VERDICT: use the new checkpoint (it clearly loses less per move).")
    elif low > 0:
        print("VERDICT: keep the old checkpoint (the new one is clearly worse).")
    else:
        print("VERDICT: keep the old checkpoint (no clear improvement).")


if __name__ == "__main__":
    main()
