#!/usr/bin/env python3
"""Three-way ablation on identical test rows: model / search / model+search.

    python pipeline/eval_search.py --model laya --depth 2 --topk 6

Without the middle arm, "model + search is better" is not a claim about the
model at all -- a material alpha-beta with no model already outplays the raw
models. Only the gap between arm 2 and arm 3 says whether the fine-tuning is
contributing anything once search is present.

Every arm chooses from the SAME candidate list (the row's own options) and is
scored against the same Stockfish evaluations, so the three numbers are
directly comparable.
"""
import argparse, json, os, sys, time
import chess, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from player import Player
from search import search_move

CFG = {
    "laya":  ("runs/laya-conv/model",        "data/dataset_meta.json",       "data/test.jsonl"),
    "julia": ("runs/julia-chess-poc/model",  "data/julia/dataset_meta.json", "data/julia/test.jsonl"),
}


def report(tag, picks, rows, secs):
    cpl, agree = [], 0
    for mv, r in zip(picks, rows):
        cps = dict(zip(r["meta"]["ucis"], r["meta"]["cp"]))
        best = max(cps.values())
        got = cps[mv.uci()]
        cpl.append(max(0, best - got))
        agree += (got == best)
    cpl.sort(); n = len(cpl)
    print(f"  {tag:22s} top1={agree/n:6.1%}  medCPL={cpl[n//2]:5.0f}  "
          f"meanCPL={sum(cpl)/n:6.0f}  blunders={100*sum(1 for x in cpl if x>=300)/n:5.1f}%  "
          f"{secs/n*1000:6.0f} ms/move")
    return dict(top1=agree/n, median_cpl=cpl[n//2], mean_cpl=sum(cpl)/n,
                blunder_rate=sum(1 for x in cpl if x >= 300)/n, ms=secs/n*1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laya", choices=list(CFG))
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    ckpt, meta, test = CFG[a.model]
    rows = [json.loads(l) for l in open(test)][: a.n]
    print(f"{a.model.upper()}  {ckpt}  |  {len(rows)} test rows  |  "
          f"search depth {a.depth}, top-{a.topk}\n")

    p = Player(a.model.capitalize(), ckpt, meta, a.device)

    # 1. model alone
    t0 = time.time(); picks = []
    for r in rows:
        b = chess.Board(r["meta"]["fen"])
        mvs = [chess.Move.from_uci(u) for u in r["meta"]["ucis"]]
        sc, _ = p.score(b, mvs)
        picks.append(mvs[max(range(len(mvs)), key=sc.__getitem__)])
    m1 = report("1. model alone", picks, rows, time.time() - t0)

    # 2. search alone, no model
    t0 = time.time(); picks = []
    for r in rows:
        b = chess.Board(r["meta"]["fen"])
        mvs = [chess.Move.from_uci(u) for u in r["meta"]["ucis"]]
        mv, _, _ = search_move(b, depth=a.depth, candidates=mvs)
        picks.append(mv)
    m2 = report(f"2. search d{a.depth} alone", picks, rows, time.time() - t0)

    # 3. model shortlists, search decides
    t0 = time.time(); picks = []
    for r in rows:
        b = chess.Board(r["meta"]["fen"])
        mvs = [chess.Move.from_uci(u) for u in r["meta"]["ucis"]]
        sc, _ = p.score(b, mvs)
        order = sorted(range(len(mvs)), key=lambda i: -sc[i])
        short = [mvs[i] for i in order[: min(a.topk, len(mvs))]]
        mv, _, _ = search_move(b, depth=a.depth, candidates=short)
        picks.append(mv)
    m3 = report(f"3. model + search d{a.depth}", picks, rows, time.time() - t0)

    print(f"\n  model's contribution on top of search: "
          f"top1 {100*(m3['top1']-m2['top1']):+.1f} pts, "
          f"blunders {100*(m3['blunder_rate']-m2['blunder_rate']):+.1f} pts")
    print(f"  search's contribution on top of model: "
          f"top1 {100*(m3['top1']-m1['top1']):+.1f} pts, "
          f"blunders {100*(m3['blunder_rate']-m1['blunder_rate']):+.1f} pts")
    json.dump(dict(model=a.model, depth=a.depth, topk=a.topk, n=len(rows),
                   model_alone=m1, search_alone=m2, model_plus_search=m3),
              open(f"runs/ablation-{a.model}-d{a.depth}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
