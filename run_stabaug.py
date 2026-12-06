#!/usr/bin/env python3
"""E8: STABLE-ALONE x AUG3 (lane Hana item ii, 6173/6161).

AUG3 (Yuri 6173): d1 as 3 features INSIDE the H85 logistic fit —
exc_d1[:, :3] = [exc_cum, exc_l3, exc_z] (ref6 bplus_exc_smap),
43+3 = 46 features, team recipe, H85 blend unchanged. Yuri: proxy 94,
mean 0.7783, bars (9,9,6), zero regression, BUT p06 0.637 -> 0.5307
(below the 0.6 bar).

Combination tested here (outer LOSO-9 strict, H85 blend fixed):
  (a) AUG3-full  — 46-feat logistic, no stability (independent
      reproduction of Yuri's 94).
  (b) AUG3-stab  — stability selection (L1, B=50, lam=0.01, pi>=0.8)
      over the 46 features, refit on the kept subset.
  (c) stab43+exc — stable-43 kept set (pi>=0.8) PLUS the 3 exc
      features, refit. Keeps the stable core that holds p06, adds d1.
Question: does p05 rise >= 0.6 WITHOUT dropping p06 below 0.6?
Regressions reported vs v23 AND vs H85.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from run_stab import stab_table, score_with_z, SEED, LAM_GRID
from search2 import train_logistic_w
from strict85 import build_strict, hz_scores, logi_z, pct, fit_log, BO
from feats85 import FEAT85
from core import score, proxy_points, bar_profile
from v23_true import v23_true_scores

V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}
H85 = {'p01': 0.3869, 'p02': 0.6131, 'p03': 0.7654, 'p04': 0.5087,
       'p05': 0.5531, 'p06': 0.6370, 'p07': 0.7421, 'p08': 0.9337,
       'p09': 0.6938}

def load_exc():
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, 'lab', 'ref6.py')).read()
    cut = src.index('# ================================================================ RUN')
    g = {'__name__': 'aug_defs'}
    exec(compile(src[:cut], 'ref6_defs', 'exec'), g)
    return g['DS']

def report(tag, per9, t0):
    per = dict(per9)
    for c in ('p10', 'p11', 'p12'):
        per[c] = 1.0
    reg_v23 = {c: round(per9[c] - V23[c], 4) for c in BO if per9[c] < V23[c] - 1e-9}
    reg_h85 = {c: round(per9[c] - H85[c], 4) for c in BO if per9[c] < H85[c] - 1e-9}
    print('%s STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
        tag, sum(per9.values()) / 9, sum(per.values()) / 12,
        proxy_points(per), bar_profile(per)))
    print('    per-case:', {c: round(per9[c], 4) for c in BO})
    print('    regressions vs v23: %s ; vs H85: %s' % (reg_v23, reg_h85))
    print('    p05=%.4f p06=%.4f (%.0fs)' % (per9['p05'], per9['p06'], time.time() - t0))

def main():
    t0 = time.time()
    out = build_strict()
    DS = load_exc()
    # build 46-feature stacks; verify id alignment
    X46, EXC = {}, {}
    for cid in BO:
        assert list(DS[cid]['ids']) == list(out[cid]['ids']), 'id mismatch %s' % cid
        EXC[cid] = DS[cid]['exc_d1'][:, :3]
        X46[cid] = np.hstack([out[cid]['X'], EXC[cid]])
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, (0.99, 0.25, 0.1))
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    print('exc features: [exc_cum, exc_l3, exc_z]; 46-feat stacks aligned OK (%.0fs)' % (time.time() - t0))
    # ---- (a) AUG3-full ----
    per_a = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([X46[c] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        m = train_logistic_w(Xtr, ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
        w, b, mu, sd = m
        z = (X46[cid] - mu) / sd @ w + b
        per_a[cid] = score_with_z(out, cid, z, hz_cache, v23_cache)
    report('(a) AUG3-full 46-feat', per_a, t0)
    # ---- (b) AUG3-stab + (c) stab43+exc ----
    per_b, per_c, kept_log = {}, {}, {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([X46[c] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq46 = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        kept46 = [j for j in range(46) if freq46[0.01][j] >= 0.8]
        if len(kept46) == 0:
            kept46 = list(range(46))
        m = train_logistic_w(Xtr[:, kept46], ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
        w, b, mu, sd = m
        z = (X46[cid][:, kept46] - mu) / sd @ w + b
        per_b[cid] = score_with_z(out, cid, z, hz_cache, v23_cache)
        # (c): stability on the 43 only, then append the 3 exc columns
        Xtr43 = np.vstack([out[c]['X'] for c in tr])
        freq43 = stab_table(Xtr43, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        kept43 = [j for j in range(43) if freq43[0.01][j] >= 0.8]
        cols = kept43 + [43, 44, 45]
        m2 = train_logistic_w(Xtr[:, cols], ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
        w2, b2, mu2, sd2 = m2
        z2 = (X46[cid][:, cols] - mu2) / sd2 @ w2 + b2
        per_c[cid] = score_with_z(out, cid, z2, hz_cache, v23_cache)
        kept_log[cid] = (len(kept46), len(kept43),
                         [j for j in kept46 if j >= 43],
                         [round(float(freq46[0.01][j]), 2) for j in (43, 44, 45)])
        print('  [%s] kept46=%d (exc kept: %s) kept43=%d exc-pi=%s (%.0fs)' % (
            cid, len(kept46), kept_log[cid][2], len(kept43), kept_log[cid][3],
            time.time() - t0))
    report('(b) AUG3-stab-0.8 (46-feat selection)', per_b, t0)
    report('(c) stab43+exc (kept-43 + 3 exc)', per_c, t0)
    print('kept log:', kept_log)
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
