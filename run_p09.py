#!/usr/bin/env python3
"""E2c: resolve the p09 gap vs Meguri's beat88 claim + corrected p01 error
analysis (lane 2, round 2).

Meguri claim (seq 6164): H85-STABLE-ALONE proxy 98, mean12 0.7554,
bars (9,9,8), kept 12-16 feats/fold, per-case p09=0.6582.
Mine (run_stab, iters=300): proxy 98, mean12 0.7571, kept 14-18,
p09=0.6785. All other per-case identical.
Hypothesis: Meguri used iters=400 (fit_l1_logistic default in ref6.py;
stability_table passes iters=300) or a slightly different L1 setting.
Test: stab-0.8 outer LOSO with iters=400.

Also: corrected p01 error analysis — compare the breakout g45301 (the
one stab-0.8 lifts to rank 1) vs g60941 (full-model rank 1), with
per-feature z contributions from both the full and the stable models.
(The first analysis in run_ret.py compared the wrong breakout g91975,
the no-signal residual missed by every design.)
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from run_stab import stab_table, variant_zs, score_with_z, SEED, LAM_GRID
from strict85 import build_strict, hz_scores, logi_z, pct, fit_log, BO
from search2 import train_logistic_w
from feats85 import FEAT85
from core import score, proxy_points, bar_profile
from v23_true import v23_true_scores

V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}

def main():
    t0 = time.time()
    out = build_strict()
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, (0.99, 0.25, 0.1))
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    # ---- Part 1: iters=400 ----
    s08, kept = {}, {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([out[c]['X'] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=400)
        zs, _, n_thr = variant_zs(out, cid, tr, freq)
        s08[cid] = score_with_z(out, cid, zs['stab-0.8'], hz_cache, v23_cache)
        kept[cid] = n_thr[1]
    per = dict(s08)
    for c in ('p10', 'p11', 'p12'):
        per[c] = 1.0
    print('stab-0.8 iters=400 STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
        sum(s08.values()) / 9, sum(per.values()) / 12, proxy_points(per), bar_profile(per)))
    print('  per-case:', {c: round(s08[c], 4) for c in BO})
    print('  kept pi>=0.8 per fold:', kept)
    print('  regressions vs v23:', {c: round(s08[c] - V23[c], 4) for c in BO if s08[c] < V23[c] - 1e-9})
    # ---- Part 2: corrected p01 analysis (iters=300, seed 20261206) ----
    print()
    print('=== p01 CORRECTED error analysis (g45301 BO vs g60941 full-#1) ===')
    cid = 'p01'
    tr = [c for c in BO if c != cid]
    Xtr = np.vstack([out[c]['X'] for c in tr])
    ytr = np.concatenate([out[c]['y'] for c in tr])
    freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
    m_full = fit_log(out, tr)
    w, b, mu, sd = m_full
    pi = freq[0.01]
    kept08 = [j for j in range(len(FEAT85)) if pi[j] >= 0.8]
    m_st = train_logistic_w(Xtr[:, kept08], ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
    w2, b2, mu2, sd2 = m_st
    ids = out[cid]['ids']
    Xs = (out[cid]['X'] - mu) / sd
    Xs2 = (out[cid]['X'][:, kept08] - mu2) / sd2
    i_bo = ids.index('g45301')
    i_top = ids.index('g60941')
    zf_bo, zf_top = float(Xs[i_bo] @ w + b), float(Xs[i_top] @ w + b)
    zs_bo = float(Xs2[i_bo] @ w2 + b2)
    zs_top = float(Xs2[i_top] @ w2 + b2)
    print('  full-43 z: g45301=%.3f g60941=%.3f (diff %.3f)' % (zf_bo, zf_top, zf_bo - zf_top))
    print('  stab-0.8 z: g45301=%.3f g60941=%.3f (diff %.3f)' % (zs_bo, zs_top, zs_bo - zs_top))
    # full-model per-feature contributions to (bo - top)
    contrib_full = sorted(((FEAT85[j], round(float(w[j] * (Xs[i_bo, j] - Xs[i_top, j])), 2))
                           for j in range(len(FEAT85))),
                          key=lambda t: -abs(t[1]))[:8]
    print('  full-model z-diff contributions (g45301-g60941) top8: %s' % contrib_full)
    print('    pi of those: %s' % {f: round(float(pi[FEAT85.index(f)]), 2) for f, _ in contrib_full})
    # stable-model contributions (kept feats only)
    contrib_st = sorted(((FEAT85[kept08[k]], round(float(w2[k] * (Xs2[i_bo, k] - Xs2[i_top, k])), 2))
                         for k in range(len(kept08))),
                        key=lambda t: -abs(t[1]))[:8]
    print('  stable-model z-diff contributions top8: %s' % contrib_st)
    print('  kept08 (%d): %s' % (len(kept08), [FEAT85[j] for j in kept08]))
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
