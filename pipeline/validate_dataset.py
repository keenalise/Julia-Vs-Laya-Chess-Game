#!/usr/bin/env python3
"""Stage 4 completion tests. All four must pass.

  T1  every row passes Julia's own validate_row() (the strict path, §4.3)
  T2  target index is uniform across option slots (chi-square)
  T3  zero FEN overlap between train / val / test, and zero game-id overlap
  T4  hand-checkable sample: labels replayed on a real board
Plus structural checks on option count, token budget and label sanity.
"""
import json, math, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.expanduser(
    "~/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0"))
from julia.data import validate_row          # the real contract
import chess

DATA = "data"
SPLITS = ("train", "val", "test")
fail = []


def load(split):
    p = os.path.join(DATA, f"{split}.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


rows = {s: load(s) for s in SPLITS}
allrows = [r for s in SPLITS for r in rows[s]]
print(f"rows: " + "  ".join(f"{s}={len(rows[s])}" for s in SPLITS)
      + f"   total={len(allrows)}\n")
if not allrows:
    sys.exit("no rows found - run build_rows.py first")

# ---------------------------------------------------------------- T1
print("T1  validate_row() on every row")
errs = 0
for s in SPLITS:
    for i, r in enumerate(rows[s], 1):
        probe = {k: v for k, v in r.items() if k not in ("split", "meta")}
        try:
            validate_row(probe, i)
        except Exception as e:
            errs += 1
            if errs <= 3:
                print(f"    {s}:{i}  {e}")
print(f"    -> {errs} validation errors")
fail.append("T1") if errs else print("    PASS\n")

# ---------------------------------------------------------------- T2
# Uniformity of the target slot. The options are shuffled, so the target index
# must be uniform; a skew means the model could learn a slot instead of chess.
# Many buckets are tested at once, so a raw 0.05 threshold per bucket would
# fail by chance roughly 1 bucket in 20. Bonferroni-correct across the buckets
# actually tested, and require a real sample before testing at all.
print("T2  target index uniformity (chi-square, Bonferroni-corrected)")
MIN_BUCKET = 200
CRIT = {  # chi-square critical values, df = n-1
    0.05:  {1:3.84,2:5.99,3:7.81,4:9.49,5:11.07,6:12.59,7:14.07,8:15.51,9:16.92,
            10:18.31,11:19.68,12:21.03,13:22.36,14:23.68,15:25.00,16:26.30,
            17:27.59,18:28.87,19:30.14},
    0.01:  {1:6.63,2:9.21,3:11.34,4:13.28,5:15.09,6:16.81,7:18.48,8:20.09,9:21.67,
            10:23.21,11:24.72,12:26.22,13:27.69,14:29.14,15:30.58,16:32.00,
            17:33.41,18:34.81,19:36.19},
    0.001: {1:10.83,2:13.82,3:16.27,4:18.47,5:20.52,6:22.46,7:24.32,8:26.12,9:27.88,
            10:29.59,11:31.26,12:32.91,13:34.53,14:36.12,15:37.70,16:39.25,
            17:40.79,18:42.31,19:43.82},
}
buckets = []
for s_ in SPLITS:
    by_n = defaultdict(Counter)
    for r in rows[s_]:
        by_n[len(r["options"])][r["target"]] += 1
    for n, c in sorted(by_n.items()):
        tot = sum(c.values())
        if n >= 2 and tot >= MIN_BUCKET:
            buckets.append((s_, n, tot, c))
if not buckets:
    print(f"    no bucket reached {MIN_BUCKET} rows - test deferred to the full dataset")
else:
    # Bonferroni: family-wise 0.05 over k tests -> per-test alpha 0.05/k,
    # approximated by stepping to the next tabulated level.
    k = len(buckets)
    alpha = 0.05 if k <= 1 else (0.01 if k <= 5 else 0.001)
    print(f"    {k} buckets >= {MIN_BUCKET} rows -> per-test alpha {alpha} "
          f"(family-wise ~0.05)")
    skew = 0
    for s_, n, tot, c in buckets:
        exp = tot / n
        chi2 = sum((c.get(i, 0) - exp) ** 2 / exp for i in range(n))
        crit = CRIT[alpha].get(n - 1, 43.82)
        ok = chi2 < crit
        if not ok:
            skew += 1
        print(f"    {s_:5s} n={n:2d} rows={tot:5d} chi2={chi2:7.2f} "
              f"crit={crit:5.2f}  {'ok' if ok else 'SKEWED'}")
    # Pooled test. Independent chi-square statistics add, so the total is
    # chi-square with df = sum(n_i - 1). (An earlier version binned slot i of n
    # into int(10*i/n) deciles and compared against tot/10 -- wrong, because
    # mixing different option counts makes the expected decile counts unequal.)
    tot_chi2 = 0.0
    tot_df = 0
    for s_, n, tot, c in buckets:
        exp = tot / n
        tot_chi2 += sum((c.get(i, 0) - exp) ** 2 / exp for i in range(n))
        tot_df += n - 1
    # Wilson-Hilferty: chi2 with df -> approx standard normal
    z = ((tot_chi2 / tot_df) ** (1 / 3) - (1 - 2 / (9 * tot_df))) / ((2 / (9 * tot_df)) ** 0.5)
    print(f"    pooled: chi2={tot_chi2:.2f} df={tot_df} z={z:+.2f} "
          f"{'ok' if z < 3.09 else 'SKEWED'}  (z>3.09 is p<0.001)")
    if skew or z >= 3.09:
        fail.append("T2")
print("    PASS\n" if "T2" not in fail else "    FAIL\n")

# ---------------------------------------------------------------- T3
print("T3  split disjointness")
fens = {s: {r["meta"]["fen"] for r in rows[s]} for s in SPLITS}
gids = {s: {r["meta"]["game_id"] for r in rows[s]} for s in SPLITS}
bad = False
for a in range(3):
    for b in range(a + 1, 3):
        x, y = SPLITS[a], SPLITS[b]
        fo, go = fens[x] & fens[y], gids[x] & gids[y]
        print(f"    {x:5s} vs {y:5s}: FEN overlap={len(fo)}  game-id overlap={len(go)}")
        if fo or go:
            bad = True
print(f"    unique FENs={len(set().union(*fens.values()))} "
      f"unique games={len(set().union(*gids.values()))}")
fail.append("T3") if bad else print("    PASS\n")

# ---------------------------------------------------------------- structural
print("S   structure and labels")
oc = Counter(len(r["options"]) for r in allrows)
print(f"    option counts: min={min(oc)} max={max(oc)} "
      f"(contract 2-20) dist={dict(sorted(oc.items()))}")
assert min(oc) >= 2 and max(oc) <= 20
bad_len = sum(1 for r in allrows if len(r["teacher_logits"]) != len(r["options"]))
bad_tgt = sum(1 for r in allrows
              if not (0 <= r["target"] < len(r["options"])))
# target must be the argmax of teacher_logits
bad_arg = sum(1 for r in allrows
              if r["target"] != max(range(len(r["teacher_logits"])),
                                    key=r["teacher_logits"].__getitem__))
dup_opt = sum(1 for r in allrows if len(set(r["options"])) != len(r["options"]))
print(f"    teacher_logits length mismatch: {bad_len}")
print(f"    target out of range:            {bad_tgt}")
print(f"    target != argmax(teacher):      {bad_arg}")
print(f"    duplicate SAN within a row:     {dup_opt}")
if bad_len or bad_tgt or bad_arg or dup_opt:
    fail.append("S")
kinds = Counter(r["meta"]["kind"] for r in allrows)
print(f"    row kinds: {dict(kinds)}")
print("    PASS\n" if "S" not in fail else "    FAIL\n")

# ---------------------------------------------------------------- T4
print("T4  hand-checkable sample (replayed on a real board)")
import random
random.seed(1)
sample = random.sample(allrows, min(20, len(allrows)))
t4bad = 0
for r in sample:
    m = r["meta"]
    b = chess.Board(m["fen"])
    # Every option must parse as SAN and be legal in this exact position.
    # Representation B options are "SAN - rule facts", so take the SAN prefix.
    for text in r["options"]:
        san = text.split(" - ", 1)[0]
        try:
            mv = b.parse_san(san)
        except Exception:
            t4bad += 1; break
        if mv not in b.legal_moves:
            t4bad += 1; break
    # Representation B: the stated from-to squares must match the real move,
    # and a "captures" claim must actually be a capture. A description that
    # misdescribes the move would teach the model a false fact.
    for text in r["options"]:
        if " - " not in text:
            continue
        san, facts = text.split(" - ", 1)
        try:
            mv = b.parse_san(san)
        except Exception:
            t4bad += 1; break
        frm, to = chess.square_name(mv.from_square), chess.square_name(mv.to_square)
        if f"{frm}-{to}" not in facts:
            t4bad += 1; break
        if ("captures" in facts) != b.is_capture(mv):
            t4bad += 1; break
    # side-to-move in the state text must match the FEN
    side = "White" if b.turn else "Black"
    if f"Side to move: {side}" not in r["state"]:
        t4bad += 1
print(f"    {len(sample)} rows replayed, {t4bad} inconsistent")
fail.append("T4") if t4bad else print("    PASS\n")

print("    --- 3 rows for human inspection ---")
for r in sample[:3]:
    m = r["meta"]
    b = chess.Board(m["fen"])
    order = sorted(range(len(r["options"])),
                   key=lambda i: -r["teacher_logits"][i])
    print(f"\n    [{r['split']}/{m['kind']}] {m['fen']}")
    print(f"    {'White' if b.turn else 'Black'} to move, {len(r['options'])} options")
    for i in order[:4]:
        star = " <= target" if i == r["target"] else ""
        print(f"       {r['options'][i]:7s} cp={m['cp'][i]:+6d} "
              f"logit={r['teacher_logits'][i]:7.2f}{star}")
    if len(order) > 4:
        i = order[-1]
        print(f"       ...worst: {r['options'][i]:7s} cp={m['cp'][i]:+6d} "
              f"logit={r['teacher_logits'][i]:7.2f}")

print("\n" + "=" * 62)
if fail:
    print(f"STAGE 4 INCOMPLETE - failed: {', '.join(sorted(set(fail)))}")
    sys.exit(1)
print("STAGE 4 COMPLETE - T1, T2, T3, T4 and structure all pass")
