#!/usr/bin/env python3
"""E2: Stability selection on the H85 43-feature logistic (lane 2, round 2).

Replicates ref6's stability protocol EXACTLY (Meinshausen-Buehlmann):
- base selector = L1 logistic (proximal gradient, iters=300), lambda grid
  {0.005, 0.01, 0.02}, cw=5, selection |w|>1e-4
- B seeded half-subsamples (rng.permutation, first n//2) of the pooled
  eligible training games, seed 20261206
- freq[lambda][feature]; stable-B uses freq[0.01] >= pi_thr
Difference vs ref6: stability is computed on the H85 43-feature matrix
(FEAT85) and the kept/stable models plug into the H85 blend
(0.4*P_cross + 0.5*logistic-z + 0.1*v23, HZ fixed, lengths (2,5,10)).

Gate protocol (Yuko 6097/6107/6125):
- STRICT LOSO-9 dead-excluded: stability + refits use the 8 training
  breakout cases only. One stability computation per outer fold.
- NESTED: the variant choice (incl. pi threshold) is selected by
  leave-one-case-out over the 8 training cases, with stability recomputed
  on the 7 inner-training cases (B=25, lambda=0.01 only, iters=200).
  Tie -> incumbent H85-full.
- Variants: H85-full | stab-0.6 | stab-0.8 | mask-0.6 | soft-pi
  (mask = full-logistic weights with pi<0.6 zeroed, no refit;
   soft = full weights multiplied by pi)
- Top-3 |w| stability gate check (Yuko 6097): a candidate whose top-3
  features are all <0.6 stable cannot pass (C2 signature).
"""
import sys, os, json, math, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
import numpy as np
from strict85 import build_strict, hz_scores, logi_z, pct, fit_log, BO
from search2 import train_logistic_w
from feats85 import FEAT85
from core import score, proxy_points, bar_profile, KIND
from v23_true import v23_true_scores
from core import picks_from_scores

SEED = 20261206
LAM_GRID = (0.005, 0.01, 0.02)
PI_THR = (0.6, 0.8)
VARIANTS = ['H85-full', 'stab-0.6', 'stab-0.8', 'mask-0.6', 'soft-pi']
V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}
HZ = (0.99, 0.25, 0.1)
WBLEND = (0.4, 0.5, 0.1)
LENS = (2, 5, 10)

# ---- L1 selector, copied from ref6.py (verbatim logic) ----
def _lip_const(Xs, sw):
    S = sw.sum()
    A = (Xs * (sw / S)[:, None]).T @ Xs
    v = np.ones(Xs.shape[1])
    for _ in range(60):
        v = A @ v
        nrm = np.linalg.norm(v)
        if nrm == 0:
            return 1.0
        v = v / nrm
    return float(v @ (A @ v))

def fit_l1_logistic(X, y, mu, sd, lam, cw=5.0, iters=300):
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.where(y == 1, cw, 1.0)
    S = sw.sum()
    L = 0.25 * _lip_const(Xs, sw) + 1e-9
    step = 1.0 / L
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw / S
        gw = Xs.T @ err
        gb = float(err.sum())
        w = np.sign(w - step * gw) * np.maximum(np.abs(w - step * gw) - step * lam, 0.0)
        b = b - step * gb
    return w, b

def stab_table(X, y, B, seed, lams, iters=300):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    n = len(y)
    rng = np.random.default_rng(seed)
    freq = {lam: np.zeros(X.shape[1]) for lam in lams}
    for _ in range(B):
        idx = rng.permutation(n)[:n // 2]
        for lam in lams:
            w, _ = fit_l1_logistic(X[idx], y[idx], mu, sd, lam, iters=iters)
            freq[lam] += (np.abs(w) > 1e-4).astype(float)
    for lam in lams:
        freq[lam] /= B
    return freq

# ---- H85 blend scoring from parts ----
def score_with_z(out, cid, z, hz_cache, v23_cache):
    ids = out[cid]['ids']
    ph = pct([hz_cache[cid][i] for i in ids])
    pl = pct(z)
    pv = pct([v23_cache[cid].get(i, -1.0) for i in ids])
    s = WBLEND[0] * ph + WBLEND[1] * pl + WBLEND[2] * pv
    return score(picks_from_scores(ids, list(s), out[cid]['pf'], LENS), out[cid]['bo'])

def variant_zs(out, cid, tr, freq):
    """Return dict variant -> z array on cid, using training cases tr only.
    freq: stability table computed on tr (freq[0.01] used for kept sets)."""
    m_full = fit_log(out, tr)
    zs = {}
    zs['H85-full'] = logi_z(out, cid, m_full)
    w, b, mu, sd = m_full
    pi = freq[0.01]
    for thr in PI_THR:
        kept = [j for j in range(len(FEAT85)) if pi[j] >= thr]
        if len(kept) == 0:
            kept = list(range(len(FEAT85)))
        Xtr = np.vstack([out[c]['X'][:, kept] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        m2 = train_logistic_w(Xtr, ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
        w2, b2, mu2, sd2 = m2
        zs['stab-%.1f' % thr] = (out[cid]['X'][:, kept] - mu2) / sd2 @ w2 + b2
    kept06 = set(j for j in range(len(FEAT85)) if pi[j] >= 0.6)
    w_mask = np.array([w[j] if j in kept06 else 0.0 for j in range(len(FEAT85))])
    zs['mask-0.6'] = (out[cid]['X'] - mu) / sd @ w_mask + b
    zs['soft-pi'] = (out[cid]['X'] - mu) / sd @ (w * pi) + b
    return zs, len(kept06), [len([j for j in range(len(FEAT85)) if pi[j] >= t]) for t in PI_THR]

def main():
    t_start = time.time()
    out = build_strict()
    # precompute HZ + v23 per case (same across variants)
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, HZ)
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    # ---- timing probe: one L1 fit ----
    Xp = np.vstack([out[c]['X'] for c in BO[:8]])
    yp = np.concatenate([out[c]['y'] for c in BO[:8]])
    mup, sdp = Xp.mean(0), Xp.std(0) + 1e-9
    t0 = time.time()
    fit_l1_logistic(Xp[:800], yp[:800], mup, sdp, 0.01, iters=300)
    print('timing: one L1 fit (300 iters, 800 rows) = %.3fs' % (time.time() - t0))

    outer_scores = {v: {} for v in VARIANTS}
    nested_scores = {}
    nested_pick = {}
    fold_freq_mean = {lam: np.zeros(len(FEAT85)) for lam in LAM_GRID}
    top3_log = {}
    kept_log = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([out[c]['X'] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        for lam in LAM_GRID:
            fold_freq_mean[lam] += freq[lam] / 9
        zs, n06, n_thr = variant_zs(out, cid, tr, freq)
        kept_log[cid] = {'pi>=0.6': n_thr[0], 'pi>=0.8': n_thr[1]}
        for v in VARIANTS:
            outer_scores[v][cid] = score_with_z(out, cid, zs[v], hz_cache, v23_cache)
        # top-3 |w| gate check on the full fold model
        m_full = fit_log(out, tr)
        w_full = m_full[0]
        top3 = np.argsort(-np.abs(w_full))[:3]
        top3_log[cid] = [(FEAT85[j], round(float(w_full[j]), 3), round(float(freq[0.01][j]), 2)) for j in top3]
        # ---- nested selection: inner LOO over tr ----
        inner_mean = {v: 0.0 for v in VARIANTS}
        for c2 in tr:
            tr2 = [c for c in tr if c != c2]
            X2 = np.vstack([out[c]['X'] for c in tr2])
            y2 = np.concatenate([out[c]['y'] for c in tr2])
            freq2 = stab_table(X2, y2, B=25, seed=SEED, lams=(0.01,), iters=200)
            zs2, _, _ = variant_zs(out, c2, tr2, freq2)
            for v in VARIANTS:
                inner_mean[v] += score_with_z(out, c2, zs2[v], hz_cache, v23_cache) / len(tr)
        # pick best inner mean; tie -> incumbent H85-full
        best_v = 'H85-full'
        best_m = inner_mean['H85-full']
        for v in VARIANTS[1:]:
            if inner_mean[v] > best_m + 1e-9:
                best_m, best_v = inner_mean[v], v
        nested_pick[cid] = (best_v, {v: round(inner_mean[v], 4) for v in VARIANTS})
        nested_scores[cid] = outer_scores[best_v][cid]
        print('[%s] outer done (%.0fs) inner-pick=%s inner-mean=%s kept=%s' % (
            cid, time.time() - t_start, best_v, nested_pick[cid][1], kept_log[cid]))

    print()
    print('=== STABILITY TABLE (mean over 9 outer folds, lambda=0.01) ===')
    order = np.argsort(-fold_freq_mean[0.01])
    for j in order:
        print('  %-14s pi=%.2f (lam .005=%.2f .02=%.2f)' % (
            FEAT85[j], fold_freq_mean[0.01][j], fold_freq_mean[0.005][j], fold_freq_mean[0.02][j]))
    print('=== TOP-3 |w| GATE CHECK (per fold: name, w, pi) ===')
    for cid in BO:
        print('  %s: %s  all<0.6? %s' % (cid, top3_log[cid],
              all(pi < 0.6 for _, _, pi in top3_log[cid])))
    print('=== KEPT COUNTS per fold ===')
    print(' ', kept_log)
    print()
    for v in VARIANTS:
        per = dict(outer_scores[v])
        for c in ('p10', 'p11', 'p12'):
            per[c] = 1.0
        print('%-10s STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
            v, sum(outer_scores[v].values()) / 9,
            sum(per.values()) / 12, proxy_points(per), bar_profile(per)))
        print('    per-case:', {c: round(outer_scores[v][c], 4) for c in BO})
        print('    regressions vs v23:', {c: round(outer_scores[v][c] - V23[c], 4)
              for c in BO if outer_scores[v][c] < V23[c] - 1e-9})
    per_n = dict(nested_scores)
    for c in ('p10', 'p11', 'p12'):
        per_n[c] = 1.0
    print('NESTED-selected STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
        sum(nested_scores.values()) / 9, sum(per_n.values()) / 12,
        proxy_points(per_n), bar_profile(per_n)))
    print('    per-case:', {c: round(nested_scores[c], 4) for c in BO})
    print('    picks:', {c: nested_pick[c][0] for c in BO})
    print('    regressions vs v23:', {c: round(nested_scores[c] - V23[c], 4)
          for c in BO if nested_scores[c] < V23[c] - 1e-9})
    print('total wall: %.0fs' % (time.time() - t_start))

if __name__ == '__main__':
    main()
