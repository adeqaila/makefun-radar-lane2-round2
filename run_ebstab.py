#!/usr/bin/env python3
"""E5: EB shrinkage ON the stable subset (lane 2, round 2).

Take the stab-0.8 kept set per fold (pi>=0.8, B=50, seed 20261206,
lam=0.01) and apply the ref6 type-II MLE lambda to the refit logistic
on the kept features only (Laplace marginal likelihood, grid
{0.3,1,3,10,30,100,300,1000} lam_sum; team l2=1 equiv lam_sum=S/n).
Variant 'stab0.8-type2' plugs into the H85 blend (HZ fixed,
w=(0.4,0.5,0.1), lengths (2,5,10)). STRICT LOSO-9 dead-excluded;
lambda picked INSIDE the training fold.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from run_stab import stab_table, score_with_z, SEED, LAM_GRID
from run_eb import type2_lambda, train_ridge_ms
from strict85 import build_strict, hz_scores, fit_log, BO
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
    s_t2, s_s8 = {}, {}
    lam_log = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([out[c]['X'] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        kept = [j for j in range(len(FEAT85)) if freq[0.01][j] >= 0.8]
        Xk = Xtr[:, kept]
        mu, sd = Xk.mean(0), Xk.std(0) + 1e-9
        sw = np.where(ytr == 1, 5.0, 1.0)
        lam_team = float(sw.sum() / len(ytr))
        lam_ml, ml_scores, _, _ = type2_lambda(Xk, ytr)
        w2, b2, _, _ = train_ridge_ms(Xk, ytr, mu, sd, lam_ml, iters=6000)
        z2 = (out[cid]['X'][:, kept] - mu) / sd @ w2 + b2
        s_t2[cid] = score_with_z(out, cid, z2, hz_cache, v23_cache)
        lam_log[cid] = {'kept': len(kept), 'lam_ML': lam_ml,
                        'lam_team_equiv': round(lam_team, 2),
                        'logML@1': ml_scores.get(1.0), 'logML@ML': ml_scores.get(lam_ml)}
        # control: stab-0.8 with team recipe (ridge l2=1 via fit_log on kept)
        from search2 import train_logistic_w
        m = train_logistic_w(Xk, ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
        w0, b0, mu0, sd0 = m
        z0 = (out[cid]['X'][:, kept] - mu0) / sd0 @ w0 + b0
        s_s8[cid] = score_with_z(out, cid, z0, hz_cache, v23_cache)
        print('[%s] lam_ML=%s kept=%d stab0.8-type2=%.4f stab-0.8=%.4f (%.0fs)' % (
            cid, lam_ml, len(kept), s_t2[cid], s_s8[cid], time.time() - t0))
    for tag, per9 in (('stab0.8-type2', s_t2), ('stab-0.8 control', s_s8)):
        per = dict(per9)
        for c in ('p10', 'p11', 'p12'):
            per[c] = 1.0
        print('%-16s STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
            tag, sum(per9.values()) / 9, sum(per.values()) / 12,
            proxy_points(per), bar_profile(per)))
        print('    per-case:', {c: round(per9[c], 4) for c in BO})
        print('    regressions vs v23:', {c: round(per9[c] - V23[c], 4)
              for c in BO if per9[c] < V23[c] - 1e-9})
    print('lam log:', lam_log)
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
