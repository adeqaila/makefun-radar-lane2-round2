#!/usr/bin/env python3
"""E9: FULLY NESTED AUG3-stab-0.8 (lane 2, round 2 extension).

Question: what is the HONEST adoption number of AUG3-stab-0.8 when the
selection itself is nested? The fixed-variant number (Hana, run_stabaug
(b)) is proxy 98, mean12 0.7613, bars (9,9,8) — lam=0.01, pi>=0.8,
pre-registered. Here (lam, pi) are selected INSIDE each outer strict
LOSO-9 training fold, so no selection information leaks from the
held-out case.

Protocol (strict LOSO-9 dead-excluded throughout; dead/none NEVER in
training; identical recipe to run_stabaug.py / run_stab.py / E6):
- 46 features: 43 H85 (FEAT85) + 3 exc d1 [exc_cum, exc_l3, exc_z]
  (ref6 bplus_exc_smap, same loader as run_stabaug.py).
- Stability selection: L1 logistic (proximal GD, cw=5, |w|>1e-4),
  seed 20261206, B=50 / iters=300 outer, B=25 / iters=200 inner,
  lam grid {0.005, 0.01, 0.02} — one stab_table call returns freq
  for all 3 lams.
- Grid: lam {0.005, 0.01, 0.02} x pi {0.7, 0.8, 0.9} = 9 configs.
- Inner selection: leave-one-case-out over the 8 training cases;
  stability recomputed on the 7 inner-training cases; config score =
  inner mean checker score; best config picked; tie -> incumbent
  (lam=0.01, pi=0.8), the pre-registered fixed config.
- Refit: train_logistic_w l2=1.0, cw=5.0, iters=6000, lr=0.05.
- Score: H85 blend 0.4*P_cross HZ(0.99,0.25,0.1) + 0.5*logistic-z
  + 0.1*v23, lengths (2,5,10) — via score_with_z (run_stab).
- Outer fixed grid: all 9 configs also scored from the outer B=50
  stability table, for the fixed-variant comparison table.
- Regressions reported vs v23 AND vs H85 (gate numbers).
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from run_stab import stab_table, score_with_z, SEED, LAM_GRID
from search2 import train_logistic_w
from strict85 import build_strict, hz_scores, BO
from core import proxy_points, bar_profile, regime
from v23_true import v23_true_scores

V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}
H85 = {'p01': 0.3869, 'p02': 0.6131, 'p03': 0.7654, 'p04': 0.5087,
       'p05': 0.5531, 'p06': 0.6370, 'p07': 0.7421, 'p08': 0.9337,
       'p09': 0.6938}
PI_GRID = (0.7, 0.8, 0.9)
INCUMBENT = (0.01, 0.8)

def load_exc():
    src = open('/home/hatch/workspace/makefun/radar-work/lab-lane4/ref6/ref6.py').read()
    cut = src.index('# ================================================================ RUN')
    g = {'__name__': 'aug_defs'}
    exec(compile(src[:cut], 'ref6_defs', 'exec'), g)
    return g['DS']

def refit_z(Xtr, ytr, X_case, kept):
    m = train_logistic_w(Xtr[:, kept], ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
    w, b, mu, sd = m
    return (X_case[:, kept] - mu) / sd @ w + b

def kept_for(freq, lam, pi):
    kept = [j for j in range(46) if freq[lam][j] >= pi]
    return kept if kept else list(range(46))

def summarize(tag, per9, t0):
    per = dict(per9)
    for c in ('p10', 'p11', 'p12'):
        per[c] = 1.0
    q, n, v, d = regime(per)
    reg_v23 = {c: round(per9[c] - V23[c], 4) for c in BO if per9[c] < V23[c] - 1e-9}
    reg_h85 = {c: round(per9[c] - H85[c], 4) for c in BO if per9[c] < H85[c] - 1e-9}
    print('%s STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s q/n/v/d=%d/%d/%d/%d' % (
        tag, sum(per9.values()) / 9, sum(per.values()) / 12,
        proxy_points(per), bar_profile(per), q, n, v, d))
    print('    per-case:', {c: round(per9[c], 4) for c in BO})
    print('    regressions vs v23: %s ; vs H85: %s' % (reg_v23, reg_h85))
    print('    p05=%.4f p06=%.4f (%.0fs)' % (per9['p05'], per9['p06'], time.time() - t0))
    return per

def main():
    t0 = time.time()
    out = build_strict()
    DS = load_exc()
    X46 = {}
    for cid in BO:
        assert list(DS[cid]['ids']) == list(out[cid]['ids']), 'id mismatch %s' % cid
        X46[cid] = np.hstack([out[cid]['X'], DS[cid]['exc_d1'][:, :3]])
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, (0.99, 0.25, 0.1))
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    print('46-feat stacks aligned OK (%.0fs)' % (time.time() - t0))

    nested, fixed = {}, {(lam, pi): {} for lam in LAM_GRID for pi in PI_GRID}
    picks, kept_log = {}, {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([X46[c] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        # outer fixed grid (all 9 configs from the same B=50 table)
        for lam in LAM_GRID:
            for pi in PI_GRID:
                kept = kept_for(freq, lam, pi)
                z = refit_z(Xtr, ytr, X46[cid], kept)
                fixed[(lam, pi)][cid] = score_with_z(out, cid, z, hz_cache, v23_cache)
        # inner selection: LOO over tr, stability on 7 inner cases
        inner_mean = {(lam, pi): 0.0 for lam in LAM_GRID for pi in PI_GRID}
        for c2 in tr:
            tr2 = [c for c in tr if c != c2]
            X2 = np.vstack([X46[c] for c in tr2])
            y2 = np.concatenate([out[c]['y'] for c in tr2])
            freq2 = stab_table(X2, y2, B=25, seed=SEED, lams=LAM_GRID, iters=200)
            for lam in LAM_GRID:
                for pi in PI_GRID:
                    kept2 = kept_for(freq2, lam, pi)
                    z2 = refit_z(X2, y2, X46[c2], kept2)
                    inner_mean[(lam, pi)] += score_with_z(out, c2, z2, hz_cache, v23_cache) / len(tr)
        best_cfg, best_m = INCUMBENT, inner_mean[INCUMBENT]
        for cfg in inner_mean:
            if inner_mean[cfg] > best_m + 1e-9:
                best_m, best_cfg = inner_mean[cfg], cfg
        picks[cid] = (best_cfg, {cfg: round(inner_mean[cfg], 4) for cfg in inner_mean})
        nested[cid] = fixed[best_cfg][cid]
        kept = kept_for(freq, best_cfg[0], best_cfg[1])
        kept_log[cid] = (len(kept), [j for j in kept if j >= 43],
                         [round(float(freq[best_cfg[0]][j]), 2) for j in (43, 44, 45)])
        print('[%s] pick=%s inner=%s kept=%d exc-kept=%s exc-pi=%s (%.0fs)' % (
            cid, best_cfg, picks[cid][1], kept_log[cid][0], kept_log[cid][1],
            kept_log[cid][2], time.time() - t0))
    print()
    print('=== FIXED-VARIANT GRID (outer B=50 table, all 9 configs) ===')
    for lam in LAM_GRID:
        for pi in PI_GRID:
            per9 = fixed[(lam, pi)]
            per = dict(per9)
            for c in ('p10', 'p11', 'p12'):
                per[c] = 1.0
            q, n, v, d = regime(per)
            print('  lam=%.3f pi=%.1f  mean9=%.4f mean12=%.4f proxy=%d bars=%s q/n/v/d=%d/%d/%d/%d' % (
                lam, pi, sum(per9.values()) / 9, sum(per.values()) / 12,
                proxy_points(per), bar_profile(per), q, n, v, d))
            print('      per-case:', {c: round(per9[c], 4) for c in BO})
    print('=== NESTED (lam,pi) SELECTED INSIDE EACH FOLD ===')
    summarize('NESTED AUG3-stab', nested, t0)
    print('    picks:', {c: picks[c][0] for c in BO})
    print('    inner means per fold:', {c: picks[c][1] for c in BO})
    print('    kept log (n-kept, exc-kept, exc-pi exc_cum/exc_l3/exc_z):', kept_log)
    print('=== FIXED-VARIANT (0.01, 0.8) FOR COMPARISON ===')
    summarize('FIXED AUG3-stab-0.8', fixed[(0.01, 0.8)], t0)
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
