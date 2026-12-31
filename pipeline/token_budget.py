#!/usr/bin/env python3
"""Token-budget gate (G0): do the built rows actually fit each model?

Laya truncates the state SILENTLY from the end (§4.3), so an overflowing row
trains on mutilated input you never see. Julia refuses outright. This gate is
what turns that silent failure into a loud one, and it must be run on the real
tokenisers, not estimated.

Uses julia.data.sequence() -- the same encoder the Collator uses at train time.
"""
import argparse, json, os, sys
from collections import Counter

sys.path.insert(0, os.path.expanduser(
    "~/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0"))
from julia.data import sequence
from transformers import AutoTokenizer

MODELS = {
    # name:        (tokenizer dir,                      max_len, head_len)
    "LAYA":  (os.path.expanduser("~/.cache/systemone/models/convai-innovations--laya/snapshots/2026.09.25/tokenizer"), 512, 192),
    "JULIA": (os.path.expanduser("~/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0/tokenizer"),      1024, 512),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=3000)
    a = ap.parse_args()

    rows = []
    for s in a.splits:
        p = f"data/_dry/{s}.jsonl"
        if os.path.exists(p):
            rows += [json.loads(l) for l in open(p)]
    rows = rows[: a.limit]
    print(f"checking {len(rows)} rows\n")

    bad_total = 0
    for name, (tokdir, max_len, head_len) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(tokdir)
        trunc = strict_err = 0
        lens, opt_tok = [], []
        for r in rows:
            probe = {k: v for k, v in r.items() if k not in ("split", "meta")}
            try:
                enc = sequence(tok, probe, max_len, head_len, strict=True)
                lens.append(len(enc["ids"]))
                opt_tok.append(sum(enc.get("option_tokens", [])))
                if enc["truncated"]:
                    trunc += 1
            except ValueError as e:
                strict_err += 1
                if strict_err <= 2:
                    print(f"  {name} strict reject: {e}")
        n = max(1, len(lens))
        print(f"  {name:6s} max_len={max_len} head_len={head_len}")
        print(f"     sequence tokens : mean={sum(lens)/n:.0f} max={max(lens) if lens else 0} "
              f"(limit {max_len})")
        print(f"     option tokens   : mean={sum(opt_tok)/n:.0f} "
              f"max={max(opt_tok) if opt_tok else 0} (budget {head_len})")
        print(f"     truncated rows  : {trunc}")
        print(f"     strict rejects  : {strict_err}")
        status = "PASS" if (trunc == 0 and strict_err == 0) else "FAIL"
        print(f"     -> {status}\n")
        bad_total += trunc + strict_err

    if bad_total:
        sys.exit(f"TOKEN BUDGET GATE FAILED ({bad_total} problem rows)")
    print("TOKEN BUDGET GATE PASSED - rows fit both models losslessly")


if __name__ == "__main__":
    main()
