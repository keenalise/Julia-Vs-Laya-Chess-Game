# Label design: why centipawn-space softmax

Decided 2026-12-28, after measuring three schemes against four position types.
The measurement script is `docs/compare_label_schemes.py`.

## The schemes

| Scheme | Formula |
|---|---|
| raw | `softmax(w_i / beta)`, `w = 1/(1+10^(-cp/400))`, beta 0.05 |
| z-score | `softmax(((w_i - mean w)/max(std w, 0.01)) / beta)`, beta 0.5 |
| **cp-space (chosen)** | `softmax((cp_i - max cp) / T)`, T = 100 centipawns |

## Measured behaviour (best:worst probability ratio, and mass on the best move)

| Position type | spread | raw | z-score | cp-space | wanted |
|---|---:|---|---|---|---|
| Lost, −714 .. −2086 | 1372cp | 1.4x · 13.5% | 24x · 43.8% | **909k x · 39.6%** | clear preference |
| Balanced, +40 .. −120 | 160cp | 87x · 40.1% | 441x · 47.4% | **5x · 25.4%** | moderate |
| Winning, +730 .. +306 | 424cp | 14x · 25.3% | 310x · 31.7% | **69x · 39.9%** | clear preference |
| Near-equal, +12 .. −8 | 20cp | 1.8x · 21.4% | 316x · **65.7%** | **1.2x · 18.3%** | nearly flat |
| One blunder, +20 vs −400 | 470cp | cliff, soft top | cliff, soft top | cliff, soft top | cliff, soft top |

## Why the other two were rejected

**raw** — win probability saturates. At −714cp, `w = 0.016`; at −2086cp,
`w = 0.0002`. Both round to "lost", so the label went uniform (1.4x) across a
1372cp real difference and taught nothing about which move holds on. This was
observed in the first dry run, not predicted.

**z-score** — fixes the lost case by being scale-free, and that is exactly the
defect. A 20cp spread at depth 12 is inside engine noise, yet z-scoring put
**65.7%** on the top move. Training a proper-scoring-rule model on confident
labels over equivalent moves corrupts precisely the calibration these models
are built for. The `STD_FLOOR = 0.01` guard was not enough: the lost group's
own std was 0.0056, i.e. the floor was already active, and the near-equal group
still blew up.

The z-score formula does appear in the project brief, but for **Stage 2
on-policy advantage**, where the reward is a win-rate from played games and the
grouping is relative by construction. Carrying it into Stage 1 engine labels
was a mis-transfer: engine centipawns already have meaningful absolute units.

## Why cp-space works

Centipawn differences are already approximately "units of decision importance"
for ranking. One parameter, no floor, no degenerate case, correct in every
regime. `T = 100` means a move 100cp worse gets `e^-1 = 0.37x` the best move's
probability and a 300cp blunder gets `e^-3 = 0.05x`.

Known limitation: centipawns are not linear in win probability far from
equality, so a 100cp gap at +900 is over-weighted relative to one at 0. For
ranking *within a group* this is second order, and `CP_CLAMP = 1500` bounds
mate scores. `--temp-cp` is a hyperparameter to tune on validation.
