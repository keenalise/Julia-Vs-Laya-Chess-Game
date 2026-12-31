#!/usr/bin/env python3
"""Reproduces the table in LABEL_DESIGN.md."""
import math
def wp(cp, clamp=1500):
    cp = max(-clamp, min(clamp, cp)); return 1/(1+10**(-cp/400))
def sm(z):
    m = max(z); e = [math.exp(x-m) for x in z]; s = sum(e); return [x/s for x in e]
def raw(cps, beta=0.05):      return sm([wp(c)/beta for c in cps])
def zscore(cps, beta=0.5, floor=0.01):
    w = [wp(c) for c in cps]; m = sum(w)/len(w)
    sd = (sum((x-m)**2 for x in w)/len(w))**0.5
    return sm([((x-m)/max(sd, floor))/beta for x in w])
def cpspace(cps, T=100.0):
    mx = max(cps); return sm([(c-mx)/T for c in cps])

CASES = {
    "LOST       (-714 .. -2086)": [-714,-757,-789,-864,-900,-1100,-1400,-1800,-2086],
    "BALANCED   (+40 .. -120)":   [40,25,10,-5,-30,-120],
    "WINNING    (+730 .. +306)":  [730,700,650,579,480,306],
    "NEAR-EQUAL (+12 .. -8)":     [12,8,5,2,-3,-8],
    "ONE BLUNDER(+20 vs -400)":   [20,15,10,5,-400,-450],
}
for name, cps in CASES.items():
    print(f"\n{name}   spread={max(cps)-min(cps)}cp")
    for label, fn in (("raw     ", raw), ("z-score ", zscore), ("cp-space", cpspace)):
        p = fn(cps)
        print(f"  {label} " + " ".join(f"{x*100:5.1f}" for x in p)
              + f"   ratio={p[0]/p[-1]:12.1f}x  top={p[0]:.1%}")
