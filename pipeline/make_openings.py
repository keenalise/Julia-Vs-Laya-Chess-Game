#!/usr/bin/env python3
"""Build a match opening book from TEST-split positions only.

Match start positions must never have been trained on, or the match measures
memorisation (§9.5, §14.3). The test split is disjoint from train by game id, so
drawing start positions from it guarantees that. Early plies are preferred so
games are long enough to be decided by play rather than by the starting edge.
"""
import argparse, json, random, chess

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="data/positions.jsonl")
ap.add_argument("--out", default="data/openings.jsonl")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--max-ply", type=int, default=20)
ap.add_argument("--max-abs-cp", type=int, default=80,
                help="keep roughly balanced positions so neither side starts won")
ap.add_argument("--evals", default="data/evals.jsonl")
ap.add_argument("--seed", type=int, default=13)
a = ap.parse_args()

best = {}
for line in open(a.evals):
    r = json.loads(line)
    if "evals" in r:
        best[r["fen"]] = max(r["evals"].values())

rows = [json.loads(l) for l in open(a.inp)]
pool = [r for r in rows
        if r["split"] == "test" and r["ply"] <= a.max_ply
        and abs(best.get(r["fen"], 10 ** 6)) <= a.max_abs_cp]
random.Random(a.seed).shuffle(pool)
pool = pool[: a.n]
with open(a.out, "w") as f:
    for r in pool:
        f.write(json.dumps(dict(fen=r["fen"], ply=r["ply"], eco=r.get("eco", ""),
                                game_id=r["game_id"], split=r["split"],
                                start_cp=best.get(r["fen"]))) + "\n")
print(f"{len(pool)} held-out openings -> {a.out}")
if pool:
    print(f"  ply range {min(r['ply'] for r in pool)}-{max(r['ply'] for r in pool)}, "
          f"all from the TEST split, |eval| <= {a.max_abs_cp}cp")
