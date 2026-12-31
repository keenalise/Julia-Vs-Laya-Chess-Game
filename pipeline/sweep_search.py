#!/usr/bin/env python3
"""Sweep how the model and the search are combined, for both models.

Arms per model, all on identical rows and identical candidate lists:
  model only            the model picks
  search only           alpha-beta picks, model switched off
  top-K shortlist       model keeps its K favourites, search picks among them
  tie-break             search picks; the model only breaks ties within EPS
                        centipawns, so it can never veto a clearly better move

top-K = 0 means no pruning, which is identical to search-only and serves as a
consistency check on the harness.
"""
import argparse, json, os, sys, time
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from player import Player
from search import search_move, negamax, MATE

CFG = {
    "laya":  ("runs/laya-conv/model",       "data/dataset_meta.json",       "data/test.jsonl"),
    "julia": ("runs/julia-chess-poc/model", "data/julia/dataset_meta.json", "data/julia/test.jsonl"),
}


def score_all(board, cands, depth):
    """Search value of every candidate, so arms differ only in how they choose."""
    out = []
    for mv in cands:
        board.push(mv)
        v = -negamax(board, depth - 1, -MATE * 2, MATE * 2, [0])
        board.pop()
        out.append(v)
    return out


def metrics(picks, rows):
    cpl, agree = [], 0
    for mv, r in zip(picks, rows):
        cps = dict(zip(r["meta"]["ucis"], r["meta"]["cp"]))
        best = max(cps.values()); got = cps[mv.uci()]
        cpl.append(max(0, best - got)); agree += (got == best)
    cpl.sort(); n = len(cpl)
    return dict(top1=agree/n, median_cpl=cpl[n//2], mean_cpl=sum(cpl)/n,
                blunder=sum(1 for x in cpl if x >= 300)/n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["laya", "julia"])
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--topks", nargs="*", type=int, default=[2, 4, 6, 8, 10, 0])
    ap.add_argument("--eps", type=int, default=30, help="tie-break window, centipawns")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    allres = {}
    for name in a.models:
        ckpt, meta, test = CFG[name]
        rows = [json.loads(l) for l in open(test)][: a.n]
        print(f"\n=== {name.upper()}  {ckpt}  |  {len(rows)} rows  |  depth {a.depth}")
        p = Player(name.capitalize(), ckpt, meta, a.device)

        # precompute once: model scores and search values for every candidate
        mscore, svalue, cands = [], [], []
        t0 = time.time()
        for r in rows:
            b = chess.Board(r["meta"]["fen"])
            mv = [chess.Move.from_uci(u) for u in r["meta"]["ucis"]]
            cands.append(mv)
            sc, _ = p.score(b, mv)
            mscore.append(sc)
        t_model = time.time() - t0
        t0 = time.time()
        for r, mv in zip(rows, cands):
            svalue.append(score_all(chess.Board(r["meta"]["fen"]), mv, a.depth))
        t_search = time.time() - t0
        print(f"  (model {1000*t_model/len(rows):.0f} ms/pos, "
              f"search {1000*t_search/len(rows):.0f} ms/pos)\n")

        res = {}
        pick = [c[max(range(len(c)), key=m.__getitem__)] for c, m in zip(cands, mscore)]
        res["model only"] = metrics(pick, rows)
        pick = [c[max(range(len(c)), key=s.__getitem__)] for c, s in zip(cands, svalue)]
        res["search only"] = metrics(pick, rows)

        for k in a.topks:
            pick = []
            for c, m, s in zip(cands, mscore, svalue):
                kk = len(c) if k <= 0 else min(k, len(c))
                keep = sorted(range(len(c)), key=lambda i: -m[i])[:kk]
                pick.append(c[max(keep, key=lambda i: s[i])])
            res[f"top-{k if k>0 else 'all'} + search"] = metrics(pick, rows)

        # tie-break: search decides; model only separates near-equal moves
        pick = []
        for c, m, s in zip(cands, mscore, svalue):
            best = max(s)
            near = [i for i in range(len(c)) if best - s[i] <= a.eps]
            pick.append(c[max(near, key=lambda i: m[i])])
        res[f"search + model tie-break (±{a.eps}cp)"] = metrics(pick, rows)

        base = res["search only"]
        for label, v in res.items():
            d = 100 * (v["top1"] - base["top1"])
            flag = "" if label == "search only" else f"  vs search-only: {d:+5.1f} pts"
            print(f"  {label:34s} top1={v['top1']:6.1%}  medCPL={v['median_cpl']:5.0f}  "
                  f"meanCPL={v['mean_cpl']:6.0f}  blunders={v['blunder']:5.1%}{flag}")
        allres[name] = res
        del p
        import torch; torch.cuda.empty_cache()

    json.dump(allres, open(f"runs/sweep-d{a.depth}.json", "w"), indent=2)
    print(f"\nwrote runs/sweep-d{a.depth}.json")


if __name__ == "__main__":
    main()
