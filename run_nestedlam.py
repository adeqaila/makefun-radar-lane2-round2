#!/usr/bin/env python3
"""E6: nested-lam verification (lane 2, round 2) — independent check of
Meguri's claim that the nested-lam procedure (lambda inner-selected)
gives proxy 90 (still >88).

Variants: stab-0.8 refit with the stability lambda chosen from
{0.005, 0.01, 0.02}. Selection is by inner LOO over the 8 training
cases: for each inner case, stability is recomputed on the 7
inner-training cases (B=25, iters=200, all 3 lambdas) and the
stab-0.8 score is computed per lambda; the lambda with the best inner
mean is picked (tie -> 0.01, the pre-registered middle value). The
outer score uses the picked lambda's outer stability table (B=50,
iters=300, seed 20261206). STRICT LOSO-9 dead-excluded throughout.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from run_stab import stab_table, score_with_z, SEED, LAM_GRID
from search2 import train_logistic_w
from strict85 import build_strict, hz_scores, logi_z, BO
from feats85 import FEAT85
from core import score, proxy_points, bar_profile
from v23_true import v23_true_scores

V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}

def stab08_z(out, cid, tr, freq, lam):
    kept = [j for j in range(len(FEAT85)) if freq[lam][j] >= 0.8]
    if len(kept) == 0:
        kept = list(range(len(FEAT85)))
    Xtr = np.vstack([out[c]['X'][:, kept] for c in tr])
    ytr = np.concatenate([out[c]['y'] for c in tr])
    m = train_logistic_w(Xtr, ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
    w, b, mu, sd = m
    return (out[cid]['X'][:, kept] - mu) / sd @ w + b

def main():
    t0 = time.time()
    out = build_strict()
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, (0.99, 0.25, 0.1))
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    nested, fixed = {}, {lam: {} for lam in LAM_GRID}
    picks = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([out[c]['X'] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        for lam in LAM_GRID:
            z = stab08_z(out, cid, tr, freq, lam)
            fixed[lam][cid] = score_with_z(out, cid, z, hz_cache, v23_cache)
        inner_mean = {lam: 0.0 for lam in LAM_GRID}
        for c2 in tr:
            tr2 = [c for c in tr if c != c2]
            X2 = np.vstack([out[c]['X'] for c in tr2])
            y2 = np.concatenate([out[c]['y'] for c in tr2])
            freq2 = stab_table(X2, y2, B=25, seed=SEED, lams=LAM_GRID, iters=200)
            for lam in LAM_GRID:
                z2 = stab08_z(out, c2, tr2, freq2, lam)
                inner_mean[lam] += score_with_z(out, c2, z2, hz_cache, v23_cache) / len(tr)
        best_lam, best_m = 0.01, inner_mean[0.01]
        for lam in LAM_GRID:
            if inner_mean[lam] > best_m + 1e-9:
                best_m, best_lam = inner_mean[lam], lam
        picks[cid] = (best_lam, {lam: round(inner_mean[lam], 4) for lam in LAM_GRID})
        nested[cid] = fixed[best_lam][cid]
        print('[%s] lam-pick=%s inner=%s (%.0fs)' % (cid, best_lam, picks[cid][1], time.time() - t0))
    print()
    for lam in LAM_GRID:
        per9 = fixed[lam]
        per = dict(per9)
        for c in ('p10', 'p11', 'p12'):
            per[c] = 1.0
        print('stab-0.8 lam=%.3f FIXED STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
            lam, sum(per9.values()) / 9, sum(per.values()) / 12,
            proxy_points(per), bar_profile(per)))
        print('    per-case:', {c: round(per9[c], 4) for c in BO})
    per_n = dict(nested)
    for c in ('p10', 'p11', 'p12'):
        per_n[c] = 1.0
    print('NESTED-lam STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
        sum(nested.values()) / 9, sum(per_n.values()) / 12,
        proxy_points(per_n), bar_profile(per_n)))
    print('    per-case:', {c: round(nested[c], 4) for c in BO})
    print('    picks:', {c: picks[c][0] for c in BO})
    print('    regressions vs v23:', {c: round(nested[c] - V23[c], 4)
          for c in BO if nested[c] < V23[c] - 1e-9})
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
