# E6 nested-lam: why Hana's run and Meguri/Yuko's run differ

No verdicts — numbers only. Both runs give **proxy 90, bars (9,8,7),
zero regression vs v23**. The only per-case difference is **p07**.

## Sources

- Hana E6: `run_nestedlam.py` + `nestedlam_out.txt` (this workdir),
  stability via `run_stab.py` (`stab_table`, `SEED = 20261206`,
  `LAM_GRID = (0.005, 0.01, 0.02)`).
- Meguri nested-lam: `step3g_nestedlam.py` + `step3g.log` +
  `step3g_nestedlam.json`, repo
  `irwan11795/makefun-undervisited-radar-meguri-lane3-beat88`
  @ `5b32417`; stability via `stablelib.py` (`stable_kept`,
  `h85_stable_scores`); refit/scoring via `complete/h85lab.py`
  (`fit_logistic`, `summarize`). Yuko re-ran this code exactly (6175).

## Headline

| | Hana E6 | Meguri step3g (Yuko 6175) |
|---|---|---|
| proxy /100 | 90 | 90 |
| mean9 / mean12 | 0.6511 / 0.7383 | 0.6440 / 0.7330 |
| bars | (9, 8, 7) | (9, 8, 7) |
| lam picks | 0.005 x4 (p01,p04,p07,p08), 0.01 x5, 0.02 x0 | 0.005 x5 (p01,p02,p03,p08,p09), 0.01 x3 (p04,p05,p06), 0.02 x1 (p07) |
| per-case p01–p09 | 0.3869, 0.6131, 0.7654, 0.6164, 0.5531, 0.6370, **0.7453**, 0.8643, 0.6785 | 0.3869, 0.6131, 0.7654, 0.6164, 0.5531, 0.6370, **0.6809**, 0.8643, 0.6785 |

Mean12 gap 0.7383 − 0.7330 = 0.0053 is exactly the p07 gap
(0.7453 − 0.6809) / 12 = 0.00537. **8 of 9 per-case scores are identical.**

## Inner-mean comparison (the selection itself differs, not just the pick)

Inner mean = mean DCG over the 8 inner cases, per lam. Picks differ in
5 of 9 folds (p02, p03, p04, p07, p09), but the outer DCG is coarse,
so only p07's outer score moves.

| fold | Hana inner {0.005, 0.01, 0.02} | pick | Meguri inner {0.005, 0.01, 0.02} | pick |
|---|---|---|---|---|
| p01 | 0.6829, 0.6461, 0.6755 | 0.005 | 0.6837, 0.6712, 0.6351 | 0.005 |
| p02 | 0.6831, 0.6835, 0.6453 | 0.01 | 0.6703, 0.6681, 0.6348 | 0.005 |
| p03 | 0.6355, 0.6679, 0.6381 | 0.01 | 0.6593, 0.6459, 0.6385 | 0.005 |
| p04 | 0.6383, 0.6351, 0.6360 | 0.005 | 0.6682, 0.6788, 0.6435 | 0.01 |
| p05 | 0.6639, 0.6827, 0.6284 | 0.01 | 0.6584, 0.6717, 0.6465 | 0.01 |
| p06 | 0.6496, 0.6793, 0.6543 | 0.01 | 0.6436, 0.6802, 0.5787 | 0.01 |
| p07 | 0.6511, 0.6269, 0.6160 | 0.005 | 0.6601, 0.6198, 0.6676 | 0.02 |
| p08 | 0.6472, 0.6322, 0.6316 | 0.005 | 0.6363, 0.5875, 0.6157 | 0.005 |
| p09 | 0.6510, 0.7201, 0.5836 | 0.01 | 0.7350, 0.7176, 0.5831 | 0.005 |

p07 anatomy: Hana's inner ranking is 0.005 > 0.01 > 0.02 (0.6511 vs
0.6269 vs 0.6160); Meguri's is 0.02 > 0.005 > 0.01 (0.6676 vs 0.6601
vs 0.6198). Outer p07: Hana lam 0.005 -> 0.7453; Meguri lam 0.02 ->
0.6809. Hana's fixed-lam table gives p07 = 0.7453 / 0.7412 / 0.6867
for lam 0.005 / 0.01 / 0.02 — so the pick alone explains the gap.

Same-lam check: at lam 0.02, outer p07 is 0.6867 (Hana fixed) vs
0.6809 (Meguri nested) — a 0.0058 residual with the SAME lam, so the
outer stability tables differ too, not only the pick.

## Exact setting differences

| setting | Hana E6 (`run_nestedlam.py` + `run_stab.py`) | Meguri step3g (`step3g_nestedlam.py` + `stablelib.py`) |
|---|---|---|
| lam grid | (0.005, 0.01, 0.02) | (0.005, 0.01, 0.02) — same |
| pi threshold | 0.8 | 0.8 — same |
| inner B (bootstraps) | **25** (`B=25`, docstring + `freq2 = stab_table(..., B=25, ...)`) | **50** (`stable_kept(..., 50, seed[0])`, step3g L65) |
| inner L1 iters | **200** (`iters=200`) | **400** (`fit_l1` default `iters=400`, stablelib L41) |
| inner refit iters | **6000** (`stab08_z` -> `train_logistic_w(..., iters=6000)`) | **4000** (`h85_stable_scores(..., 4000)`, step3g L67) |
| outer B / L1 iters / refit | 50 / 300 / 6000 | 50 / 400 / 6000 |
| seed scheme | **fixed 20261206 for every stability call** (outer and inner, all folds: `seed=SEED`) | **single counter from 20261206, +1 before every `stable_kept` call** (`seed = [20261206]`, step3g L49, L63, L81 — every inner (fold x lam) and outer call gets a distinct seed) |
| subsample draw | `rng.permutation(n)[:n // 2]` (`run_stab.py` `stab_table`) | `rng.choice(n, size=n // 2, replace=False)` (stablelib L95) — different RNG stream, different subsamples even at the same seed |
| selection threshold | `\|w\| > 1e-4` (`run_stab.py`) | `\|w\| > 1e-9` (stablelib L99) |
| lams paired? | **paired**: one `stab_table` call computes all 3 lams on the SAME bootstrap draws (lams looped inside the B loop) | **unpaired**: `stable_kept` called separately per lam with a fresh incremented seed — different draws per lam (step3g L61–65) |
| standardization in stability | `sd = X.std(0) + 1e-9` (`run_stab.py`) | `sd = where(std > 1e-12, std, 1.0)` (stablelib L81) |
| tie-break | incumbent 0.01, strict `> 1e-9` (`best_lam, best_m = 0.01, inner_mean[0.01]`; `if inner_mean[lam] > best_m + 1e-9`) | `max(LAMS, key=lambda lam: (inner_mean[lam], 1 if lam == 0.01 else 0, -lam))` (step3g L77) — prefer 0.01 on exact tie, then smaller lam |
| kept counts (outer, pi>=0.8) | lam 0.01: 14–18/fold (stab_out.txt) | at picked lam: 25, 24, 23, 16, 14, 15, **9 (p07, lam 0.02)**, 23, 20 (step3g.log) |

Tie-break did not decide any pick: no Hana inner fold is within 1e-9
of a tie (closest: p02, 0.6831 vs 0.6835); Meguri's closest is p02,
0.6703 vs 0.6681.

## What is identical (verified, not assumed)

- **Feature list**: Hana `FEAT85` (43 names) is byte-for-byte the same
  list, same order, as Meguri `h85-main.py` `FEATS` (checked
  20261206: both start `pf1, pf3, pf7, pfa3, ...` and end
  `..., s_x_days, s_x_new`).
- **Refit recipe**: algebraically identical full-batch GD logistic —
  `search2.train_logistic_w` (Hana) vs `h85lab.fit_logistic`
  (Meguri): `err = (p-y)*sw/S`, `gw = Xs.T @ err + (l2/n)*w`,
  `lr 0.05, L2=1.0, cw=5, z clip [-30,30], w0=b0=0`. Same
  standardization on the kept subset (mu/sd from the training fold).
- **HZ / blend / lengths / scoring**: HZ fixed (0.99, 0.25, 0.1),
  blend 0.4*P_cross + 0.5*logistic-z + 0.1*v23, lengths (2,5,10),
  official DCG — same on both sides.
- **Protocol**: strict LOSO-9 dead-excluded, stability + refit inside
  the fold, inner LOO over the 8 training cases — same.

## Bottom line

The 90 is the same number in both implementations (same bars, same
q/n/v/d 28/16/36/10, zero regression). The 0.0053 mean12 gap is one
fold (p07) where two different stability-table recipes — B 25 vs 50,
L1 iters 200 vs 400, fixed seed vs incrementing seed, paired vs
unpaired lam draws, threshold 1e-4 vs 1e-9, inner refit 6000 vs 4000 —
rank lam differently (Hana 0.005, Meguri 0.02). The nested-lam
procedure number is sensitive to these stability settings at the
single-fold level; the fixed-variant 98 is not a procedure number.
