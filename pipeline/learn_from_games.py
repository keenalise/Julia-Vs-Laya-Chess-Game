#!/usr/bin/env python3
"""Continue training both models on their own games plus many new human positions.

    python pipeline/learn_from_games.py --matches matches/round2 --round 3

Rounds 1 and 2 did not help. They used only a few thousand positions, asked at most
two questions about each, and repeated the same questions every epoch. Measured
before this rewrite: the models are far from the target even on positions they
trained on, and a small repeated set is memorised within two epochs. So now:

  1  every position from the recorded games is used, not a sample of 1500
  2  tens of thousands of new human positions are added (more_positions.py)
  3  marking is at depth 8, ten times faster than 12. Its best move is ~25 cp from
     depth 12's; the models lose 95-144 cp per question, so that is accurate enough
  4  every epoch gets NEW questions: other groups of moves, and half of them with
     the colours swapped (same chess, different text)
  5  in the deciding round the rivals are plausible group winners, not always the
     best of each group, because in a game the model's own picks meet there
  6  Julia learns what repeating means: its option text says "repeats", and in
     training a repeating move is now worth 0.00 (a draw). That is bad when ahead
     and good when behind. Laya's input has no history, so it cannot see this.

Play the games with --search 0, or the look-ahead hides the models' own mistakes.
15% of own games are held out for choosing the best epoch; the original test rows
stay untouched. Rerun the same command after an interruption: finished marking and
finished models are kept.

Nothing is adopted automatically. Run gate.py afterwards.
"""
import argparse, glob, hashlib, json, math, os, random, re, subprocess, sys, time
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rows import make_row
from knockout import brackets

TEMP_CP = 100.0


def held_out(game_id, frac=0.15):
    """Whole games go to validation, and the same ones on every rerun."""
    return int(hashlib.sha256(game_id.encode()).hexdigest()[:8], 16) / 2**32 < frac


def collect(match_dir):
    """Every position with a choice in the recorded games, with the repeating moves."""
    seen, out, ngames = set(), [], 0
    for f in sorted(glob.glob(os.path.join(match_dir, "*.json"))):
        try:
            games = json.load(open(f)).get("games", [])
        except (ValueError, AttributeError):
            continue                          # not a match file
        for g in games:
            moves = g.get("moves", [])
            if not moves:
                continue
            ngames += 1
            gid = f"match-{os.path.basename(f)}-{g.get('game_no')}"
            board, sans = chess.Board(moves[0]["fen_before"]), []
            for mv in moves:
                fen = board.fen()
                if fen not in seen and board.legal_moves.count() >= 2:
                    seen.add(fen)
                    repeats = []
                    for m in list(board.legal_moves):
                        board.push(m)
                        if board.is_repetition(2):
                            repeats.append(m.uci())
                        board.pop()
                    out.append(dict(fen=fen, split="val" if held_out(gid) else "train",
                                    ply=2 * board.fullmove_number - 2 + (not board.turn),
                                    game_id=gid, history=" ".join(sans[-24:]),
                                    repeats=repeats,
                                    mistake=(mv.get("cp_loss") or 0) >= 50))
                sans.append(mv["san"])
                board.push_uci(mv["uci"])
    return out, ngames


def read(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def write(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def flip_ranks(text):
    """The same moves seen from the other side of the board: e4 <-> e5."""
    return re.sub(r"[1-8]", lambda m: str(9 - int(m[0])), text)


def question(p, spec, rng, mirror):
    """One new question about an annotated position, or None if it teaches nothing."""
    fen, evals, sans = p["fen"], dict(p["evals"]), p["sans"]
    history = p.get("history", "") if spec["hist"] else ""
    repeats = [u for u in p.get("repeats", ()) if u in evals] if spec["rep"] == "B" else []
    for u in repeats:
        evals[u] = 0
    if mirror:
        fen = chess.Board(fen).mirror().fen()
        evals = {flip_ranks(u): c for u, c in evals.items()}
        sans = {flip_ranks(u): flip_ranks(s) for u, s in sans.items()}
        repeats = [flip_ranks(u) for u in repeats]
        history = flip_ranks(history)
    moves = list(evals)
    rng.shuffle(moves)
    groups, kind = brackets(moves, spec["g"]), "round1"
    if len(groups) > 1 and rng.random() < 0.5:
        kind, group = "final", []
        for g in groups:
            top = max(evals[u] for u in g)
            group += rng.choices(g, [math.exp((evals[u] - top) / TEMP_CP) for u in g])
    else:
        group = rng.choice(groups)
    side = "White" if fen.split()[1] == "w" else "Black"
    row = make_row(fen, side, p["ply"], group, sans, evals, TEMP_CP, kind,
                   p["game_id"], p["split"], rng, spec["rep"], history)
    if row is None or row["meta"]["spread_cp"] < 20:
        return None                           # all moves about equal
    for i, u in enumerate(row["meta"]["ucis"]):
        if u in repeats:
            row["options"][i] += ", repeats"  # exactly what describe() writes in a game
    return row


def questions(positions, n, spec, rng, weights=None, mirror=True):
    out, tries = [], 0
    while len(out) < n:
        tries += 1
        if tries > 40:
            sys.exit("too few usable positions")
        for p in rng.choices(positions, weights, k=n - len(out)):
            row = question(p, spec, rng, mirror and rng.random() < 0.5)
            if row:
                out.append(row)
    return out


def run(cmd, env):
    print("  $ " + " ".join(cmd[1:7]) + " ...", flush=True)
    return subprocess.call(cmd, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="matches/round2")
    ap.add_argument("--round", type=int, default=3)
    ap.add_argument("--human-positions", type=int, default=40000,
                    help="new positions to take from the Lichess file")
    ap.add_argument("--rows-per-epoch", type=int, default=24000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--own-frac", type=float, default=1 / 3,
                    help="share of each epoch that comes from the models' own games")
    ap.add_argument("--depth", type=int, default=8, help="Stockfish depth for new positions")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["laya", "julia"], help="train just one model")
    ap.add_argument("--laya-base", default="runs/laya-conv/model")
    ap.add_argument("--julia-base", default="runs/julia-chess-poc/model")
    ap.add_argument("--data-root", default="data", help="where the round folder is written")
    ap.add_argument("--runs-root", default="runs")
    a = ap.parse_args()

    env = dict(os.environ)
    home = os.path.expanduser("~")
    env["PYTHONPATH"] = ":".join([
        "pipeline/pylibs", home + "/.local/share/systemone/studio/app",
        home + "/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0"])
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    specs = {
        "laya": dict(data="data", g=10, rep="A", hist=False, base=a.laya_base,
                     args=["--lr", "2e-4"]),
        "julia": dict(data="data/julia", g=20, rep="B", hist=True, base=a.julia_base,
                      args=["--lr", "3e-5", "--batch-size", "4", "--grad-accum", "4"]),
    }
    todo = []
    for k in [a.only] if a.only else list(specs):
        out = f"{a.runs_root}/{k}-round{a.round}"
        if os.path.exists(f"{out}/result.json"):
            print(f"{k}: {out} is already finished, keeping it")
        else:
            todo.append(k)
    if not todo:
        sys.exit(f"nothing left to train; use --round {a.round + 1} for another round")
    rd = f"{a.data_root}/round{a.round}"
    os.makedirs(rd, exist_ok=True)

    # ---- 1 positions
    own, ngames = collect(a.matches)
    if len(own) < 500:
        sys.exit(f"only {len(own)} positions in {a.matches}; play more games first")
    human_file = f"{rd}/human_{a.human_positions}.jsonl"
    if not os.path.exists(human_file):
        if run([sys.executable, "pipeline/more_positions.py", "--positions",
                str(a.human_positions), "--out", human_file], env):
            sys.exit("could not read new human positions")
    # Positions used to choose or test a model must never be trained on.
    keep_out = {r["fen"] for r in own if r["split"] == "val"}
    for s in specs.values():
        for split in ("val", "test"):
            keep_out |= {r["meta"]["fen"] for r in read(f"{s['data']}/{split}.jsonl")}
    own = [r for r in own if r["split"] == "val" or r["fen"] not in keep_out]
    human = [r for r in read(human_file) if r["fen"] not in keep_out]
    print(f"{ngames} games: {len(own)} own positions "
          f"({sum(r['split'] == 'val' for r in own)} held out, "
          f"{sum(r['mistake'] for r in own)} mistakes, "
          f"{sum(bool(r['repeats']) for r in own)} with a repeating move)")

    # ---- 2 Stockfish marks; earlier marks are reused
    marks = {r["fen"]: r for old in glob.glob("data/evals.jsonl") + glob.glob("data/round*/evals.jsonl")
             for r in read(old) if "evals" in r}
    old_human = [dict(r, history="") for f in ["data/evals.jsonl"] for r in read(f)
                 if "evals" in r and r["split"] == "train" and r["fen"] not in keep_out]
    hist = {r["fen"]: r.get("history", "") for r in read("data/positions_hist.jsonl")}
    for r in old_human:
        r["history"] = hist.get(r["fen"], "")
    new = [r for r in own + human if r["fen"] not in marks]
    write(f"{rd}/positions.jsonl", new)
    evals = f"{rd}/evals.jsonl"
    print(f"marking {len(new)} positions at depth {a.depth} "
          f"(~{len(new) / 35 / 60:.0f} min; finished ones are skipped)", flush=True)
    if run([sys.executable, "pipeline/annotate.py", "--inp", f"{rd}/positions.jsonl",
            "--out", evals, "--depth", str(a.depth), "--workers", str(a.workers)], env):
        sys.exit("marking failed; rerun the same command to continue")
    marks.update((r["fen"], r) for r in read(evals) if "evals" in r)

    def marked(rows):
        return [dict(r, evals=marks[r["fen"]]["evals"], sans=marks[r["fen"]]["sans"])
                for r in rows if r["fen"] in marks]
    own, human = marked(own), marked(human) + old_human
    own_train = [r for r in own if r["split"] == "train"]
    own_val = [r for r in own if r["split"] == "val"]
    print(f"training positions: {len(own_train)} own, {len(human)} human")

    # ---- 3 questions and training
    failed, unchanged = [], []
    for k in todo:
        s = specs[k]
        rng = random.Random(f"{k}-{a.round}")
        d, out = f"{rd}/{k}", f"{a.runs_root}/{k}-round{a.round}"
        os.makedirs(d, exist_ok=True)
        n_own = int(a.rows_per_epoch * a.own_frac)
        train = []
        for _ in range(a.epochs):
            epoch = questions(own_train, n_own, s, rng,
                              [2 if p["mistake"] else 1 for p in own_train])
            epoch += questions(human, a.rows_per_epoch - n_own, s, rng)
            rng.shuffle(epoch)
            train += epoch
        human_val = read(f"{s['data']}/val.jsonl")
        human_val = rng.sample(human_val, min(1000, len(human_val)))
        val = questions(own_val, min(1000, 2 * len(own_val)), s, rng, mirror=False) + human_val
        write(f"{d}/train.jsonl", train)
        write(f"{d}/val.jsonl", val)
        write(f"{d}/test.jsonl", read(f"{s['data']}/test.jsonl"))
        print(f"\n--- {k}: {a.epochs} epochs x {a.rows_per_epoch} new questions, "
              f"about {len(train) / 19 / 60:.0f} min plus checks, from {s['base']}")
        del train
        rc = run([sys.executable, f"pipeline/train_{k}.py", "--data-dir", d, "--base", s["base"],
                  "--epochs", str(a.epochs), "--rows-per-epoch", str(a.rows_per_epoch),
                  "--out", out] + s["args"], env)
        if rc or not os.path.exists(f"{out}/model/model.safetensors"):
            failed.append(k)
            print(f"  {k}: TRAINING FAILED")
        elif json.load(open(f"{out}/result.json"))["best_epoch"] == 0:
            unchanged.append(k)

    print(f"\n=== round {a.round} finished" + (f", FAILED: {', '.join(failed)}" if failed else ""))
    print("Your existing checkpoints are unchanged.")
    for k in unchanged:
        print(f"{k}: no epoch beat the starting model, so the new checkpoint is the old one. "
              "Skip its gate.")
    if len(failed) + len(unchanged) < len(todo):
        print("Test the new ones:\n")
    for k in todo:
        if k not in failed + unchanged:
            print(f"  $PY pipeline/gate.py --model {k} --new {a.runs_root}/{k}-round{a.round}/model "
                  f"--old {specs[k]['base']}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
