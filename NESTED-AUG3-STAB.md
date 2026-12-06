# E9 — Fully nested AUG3-stab-0.8 (honest adoption number)

Workdir: `lane1-ceiling/h85work/` — script `run_nestedstabaug.py`,
full log `nestedstabaug_out.txt` (8,101 B, total wall 467 s).
Run: 6 Dec 2026 ~14:00 WIB. Protocol: strict LOSO-9 dead-excluded;
dead/none NEVER in training. Recipe identical to `run_stabaug.py` /
`run_stab.py` / E6 (46 features = 43 H85 + 3 exc d1; L1 stability
seed 20261206; refit L2=1, cw=5, iters=6000, lr=0.05; H85 blend
0.4·P_cross + 0.5·logistic-z + 0.1·v23, HZ (0.99,0.25,0.1),
lengths (2,5,10)).

## Headline — NESTED (lam, pi) selected inside each fold

- **proxy 94, mean12 0.7395, mean9 0.6527, bars (9,9,6), q/n/v/d 36/12/36/10**
- per-case p01–p09: **0.6131 · 0.6131 · 0.7654 · 0.4852 · 0.5531 · 0.4996 · 0.7503 · 0.8701 · 0.7242**
- regressions vs v23: **none** ({}). vs H85: p03 −0.0, p04 −0.0235, p06 −0.1374, p08 −0.0636.
- p05 = 0.5531 (unchanged in every variant); p06 = 0.4996 (below the 0.6 bar);
  p04 = 0.4852 (below 0.6; H85 has 0.5087).

## Selected (lam, pi) per fold (inner LOO over the 8 training cases)

| fold | pick | inner-mean of pick | runner-up |
|------|------|-------------------|-----------|
| p01 | (0.02, 0.8) | 0.6972 | (0.02, 0.7) 0.6892 |
| p02 | (0.01, 0.7) | 0.6909 | (0.005, 0.8) 0.6781 |
| p03 | (0.01, 0.8) | 0.6708 | (0.02, 0.7) 0.6640 |
| p04 | (0.005, 0.7) | 0.7293 | (0.005, 0.8) 0.7199 |
| p05 | (0.005, 0.7) | 0.7023 | (0.005, 0.8) 0.6990 |
| p06 | (0.02, 0.8) | 0.6949 | (0.01, 0.8) 0.6881 |
| p07 | (0.005, 0.7) | 0.7140 | (0.01, 0.8) 0.6741 |
| p08 | (0.01, 0.9) | 0.6429 | (0.005, 0.9) 0.6404 |
| p09 | (0.005, 0.8) | 0.6762 | (0.005, 0.7) 0.6633 / (0.01, 0.7) 0.6762 |

Incumbent (0.01, 0.8) picked in only 1/9 folds (p03, genuine win,
not a tie). Picks scatter across 6 of 9 grid cells — the inner
selector is unstable; no single (lam, pi) dominates.
Kept counts (picked config): p01 11, p02 20, p03 18, p04 26, p05 26,
p06 9, p07 27, p08 14, p09 23. exc_cum/exc_l3 kept in all 9 folds
(pi 1.0); exc_z kept in 4/9 (p04, p05, p07, p09).

## Fixed-variant grid (outer B=50 table, all 9 configs)

| lam | pi | proxy | mean12 | bars | q/n/v/d |
|-----|----|-------|--------|------|---------|
| 0.005 | 0.7 | 94 | 0.7409 | (9,9,6) | 36/12/36/10 |
| 0.005 | 0.8 | 94 | 0.7418 | (9,9,6) | 36/12/36/10 |
| 0.005 | 0.9 | 96 | 0.7518 | (9,9,7) | 36/14/36/10 |
| 0.010 | 0.7 | 96 | 0.7501 | (9,9,7) | 36/14/36/10 |
| 0.010 | 0.8 | **98** | **0.7613** | **(9,9,8)** | **36/16/36/10** |
| 0.010 | 0.9 | 96 | 0.7518 | (9,9,7) | 36/14/36/10 |
| 0.020 | 0.7 | 96 | 0.7503 | (9,9,7) | 36/14/36/10 |
| 0.020 | 0.8 | 92 | 0.7256 | (9,9,6) | 32/14/36/10 |
| 0.020 | 0.9 | 92 | 0.7257 | (9,9,6) | 32/14/36/10 |

Fixed (0.01, 0.8) reproduces `run_stabaug.py` (b) EXACTLY:
mean9 0.6817, mean12 0.7613, proxy 98, per-case identical 9/9.
Every other fixed config is 92–96; the 98 sits on the single
(0.01, 0.8) cell, carried by p06 = 0.6370 (only config with p06
above the 0.6 bar) and p04 = 0.6164.

## Settings / deviations (none vs run_stabaug / run_stab / E6)

- Inner stability: B=25, iters=200 (mirrors run_stab.py and E6 inner
  settings); outer stability: B=50, iters=300 (mirrors run_stabaug (b)).
- Selection criterion: inner mean checker score over the 8 inner
  cases; tie-break: incumbent (0.01, 0.8).
- One `stab_table` call per (inner/outer) fold returns freq for all
  3 lams; the 9 configs share that table.
- Cross-check: each nested per-case value equals the picked config's
  fixed-grid per-case value in the same fold (verified 9/9).

## Comparison (numbers only)

- H85 gate: 88 (mean12 0.7362, bars 9/8/6).
- AUG3 (Yuri, fixed 46-feat): 94 (mean12 0.7783, bars 9/9/6).
- AUG3-stab-0.8 fixed (0.01, 0.8): 98 (mean12 0.7613, bars 9/9,8).
- AUG3-stab-0.8 NESTED: **94** (mean12 0.7395, bars 9/9/6).
- Stable-alone nested-lam (E6): 90 (mean12 0.7383, bars 9/8/7).
