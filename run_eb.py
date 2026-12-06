#!/usr/bin/env python3
"""E3: Empirical-Bayes shrinkage on the H85 43-feature logistic + per-regime
blend weights (lane 2, round 2).

Replicates ref6's shrinkage protocol (b) on X43 (FEAT85):
- (b-ii) type-II MLE lambda for the ridge logistic via Laplace marginal
  likelihood, grid {0.3,1,3,10,30,100,300,1000} (lam_sum scale);
  team l2=1 equivalent lam_sum = S/n. Lambda picked INSIDE the training
  fold. Variant 'type2'.
- (b-i) per-regime logistic weights shrunk to pooled with
  DerSimonian-Laird per-coefficient B; Efron limited-translation guard
  caps each coefficient's pull at 2 SE of the raw regime estimate
  (bound stated upfront). Variant 'regime-shrink'.
- Global alpha shrinkage of the fold logistic z, alpha in
  {0.5, 0.7, 0.85, 1.0}, selected by inner LOO over the 8 training
  cases. Limited-translation bound stated upfront: alpha >= 0.5 (never
  shrink more than half). Variant 'alpha-nested' (+ fixed-alpha table).
- Per-regime blend weights: w in {(0.4,0.5,0.1),(0.6,0.4,0.0),
  (0.2,0.7,0.1),(0.5,0.5,0.0),(0.3,0.6,0.1)} selected per regime by
  inner LOO over the 8 training cases. Variant 'regime-blend'.

Gate protocol: STRICT LOSO-9 dead-excluded; all selection (lambda,
alpha, per-regime w) inside the training fold; labels separated.
"""
import sys, os, json, math, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
import numpy as np
from strict85 import build_strict, hz_scores, logi_z, pct, fit_log, BO
from feats85 import FEAT85
from core import score, proxy_points, bar_profile, KIND, picks_from_scores
from v23_true import v23_true_scores

LAM2_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
ALPHA_GRID = (0.5, 0.7, 0.85, 1.0)
W_GRID = [(0.4, 0.5, 0.1), (0.6, 0.4, 0.0), (0.2, 0.7, 0.1),
          (0.5, 0.5, 0.0), (0.3, 0.6, 0.1)]
V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}
HZ = (0.99, 0.25, 0.1)
LENS = (2, 5, 10)

# ---- ridge + Laplace ML, copied from ref6.py (verbatim logic) ----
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

def train_ridge_ms(X, y, mu, sd, lam_sum, cw=5.0, iters=6000):
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.where(y == 1, cw, 1.0)
    S = sw.sum()
    Lg = 0.25 * _lip_const(Xs, sw) * S + lam_sum
    step = 1.0 / Lg
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw
        gw = Xs.T @ err + lam_sum * w
        gb = float(err.sum())
        w = w - step * gw
        b = b - step * gb
    z = np.clip(Xs @ w + b, -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    ll = float(np.sum(sw * (y * np.log(np.maximum(p, 1e-12)) +
                            (1 - y) * np.log(np.maximum(1 - p, 1e-12)))))
    H = (Xs * (sw * p * (1 - p))[:, None]).T @ Xs + lam_sum * np.eye(d)
    return w, b, H, ll

def laplace_logml(X, y, mu, sd, lam_sum, cw=5.0, iters=2000):
    w, b, H, ll = train_ridge_ms(X, y, mu, sd, lam_sum, cw, iters)
    d = X.shape[1]
    sign, logdet = np.linalg.slogdet(H)
    if sign <= 0:
        return -np.inf, w, b
    return ll - 0.5 * lam_sum * float(w @ w) + 0.5 * d * math.log(lam_sum) - 0.5 * logdet, w, b

def type2_lambda(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    best, best_lam = -np.inf, None
    scores = {}
    for lam in LAM2_GRID:
        ml, _, _ = laplace_logml(X, y, mu, sd, lam, iters=2000)
        scores[lam] = round(ml, 1)
        if ml > best:
            best, best_lam = ml, lam
    return best_lam, scores, mu, sd

def regime_shrunk(out, train_cases):
    """Per-regime ridge weights shrunk to pooled (DL B), 2-SE guard."""
    Xall = np.vstack([out[c]['X'] for c in train_cases])
    yall = np.concatenate([out[c]['y'] for c in train_cases])
    mu, sd = Xall.mean(0), Xall.std(0) + 1e-9
    sw_all = np.where(yall == 1, 5.0, 1.0)
    S_all, n_all = sw_all.sum(), len(yall)
    lam_pool = 1.0 * S_all / n_all
    w_pool, b_pool, _, _ = train_ridge_ms(Xall, yall, mu, sd, lam_pool, iters=6000)
    regs = {}
    for reg in ('quiet', 'normal', 'viral'):
        tc = [c for c in train_cases if KIND[c] == reg]
        Xr = np.vstack([out[c]['X'] for c in tc])
        yr = np.concatenate([out[c]['y'] for c in tc])
        swr = np.where(yr == 1, 5.0, 1.0)
        lam_r = 1.0 * swr.sum() / len(yr)
        w_r, b_r, H_r, _ = train_ridge_ms(Xr, yr, mu, sd, lam_r, iters=6000)
        regs[reg] = (w_r, b_r, H_r, tc)
    R = 3
    tau2 = np.zeros(Xall.shape[1])
    ses = {}
    for reg, (w_r, b_r, H_r, tc) in regs.items():
        try:
            cov = np.linalg.inv(H_r)
            ses[reg] = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except np.linalg.LinAlgError:
            ses[reg] = np.full(Xall.shape[1], 1.0)
    for j in range(Xall.shape[1]):
        ws = np.array([regs[r][0][j] for r in ('quiet', 'normal', 'viral')])
        v = np.array([ses[r][j] ** 2 for r in ('quiet', 'normal', 'viral')])
        wts = 1.0 / np.maximum(v, 1e-12)
        wbar = float(np.sum(wts * ws) / np.sum(wts))
        Q = float(np.sum(wts * (ws - wbar) ** 2))
        C = float(np.sum(wts) - np.sum(wts ** 2) / np.sum(wts))
        tau2[j] = max(0.0, (Q - (R - 1)) / C) if C > 0 else 0.0
    outd = {}
    for reg, (w_r, b_r, H_r, tc) in regs.items():
        se = ses[reg]
        B = se ** 2 / (se ** 2 + tau2 + 1e-12)
        B = np.clip(B, 0.0, 1.0)
        w_used = (1 - B) * w_r + B * w_pool
        pull = w_used - w_r
        cap = 2.0 * se
        w_used = w_r + np.clip(pull, -cap, cap)
        bind = float(np.mean(np.abs(pull) > cap + 1e-12))
        outd[reg] = (w_used, b_r, float(np.mean(B)), bind)
    return outd, mu, sd, tau2

# ---- scoring helpers ----
def score_blend(out, cid, z, w, hz_cache, v23_cache):
    ids = out[cid]['ids']
    ph = pct([hz_cache[cid][i] for i in ids])
    pl = pct(z)
    pv = pct([v23_cache[cid].get(i, -1.0) for i in ids])
    s = w[0] * ph + w[1] * pl + w[2] * pv
    return score(picks_from_scores(ids, list(s), out[cid]['pf'], LENS), out[cid]['bo'])

def main():
    t_start = time.time()
    out = build_strict()
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, HZ)
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    res = {k: {} for k in ['H85-full', 'type2', 'regime-shrink', 'alpha-nested',
                           'regime-blend'] + ['alpha-%.2f' % a for a in ALPHA_GRID]}
    lam_log, alpha_pick, wreg_pick, bmean_log = {}, {}, {}, {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([out[c]['X'] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        sw = np.where(ytr == 1, 5.0, 1.0)
        lam_team = float(sw.sum() / len(ytr))  # team l2=1 equivalent lam_sum
        # --- baseline full logistic ---
        m_full = fit_log(out, tr)
        z_full = logi_z(out, cid, m_full)
        res['H85-full'][cid] = score_blend(out, cid, z_full, (0.4, 0.5, 0.1), hz_cache, v23_cache)
        # --- type-II lambda ---
        lam_ml, ml_scores, _, _ = type2_lambda(Xtr, ytr)
        w2, b2, _, _ = train_ridge_ms(Xtr, ytr, mu, sd, lam_ml, iters=6000)
        z2 = (out[cid]['X'] - mu) / sd @ w2 + b2
        res['type2'][cid] = score_blend(out, cid, z2, (0.4, 0.5, 0.1), hz_cache, v23_cache)
        lam_log[cid] = {'lam_ML': lam_ml, 'lam_team_equiv': round(lam_team, 2),
                        'logML': ml_scores}
        # --- regime-shrunk ---
        regs, mu_r, sd_r, tau2 = regime_shrunk(out, tr)
        reg = KIND[cid]
        w_r, b_r, bmean, bind = regs[reg]
        z_r = (out[cid]['X'] - mu_r) / sd_r @ w_r + b_r
        res['regime-shrink'][cid] = score_blend(out, cid, z_r, (0.4, 0.5, 0.1), hz_cache, v23_cache)
        bmean_log[cid] = {'regime': reg, 'B_mean': round(bmean, 3), 'guard_bind_frac': round(bind, 3),
                          'tau2_median': round(float(np.median(tau2)), 4)}
        # --- inner LOO over tr: alpha + per-regime blend weights ---
        # precompute inner models once, reuse for both selections
        inner = {}  # c2 -> (z on c2 from model fit on tr2)
        for c2 in tr:
            tr2 = [c for c in tr if c != c2]
            m2 = fit_log(out, tr2)
            inner[c2] = logi_z(out, c2, m2)
        # alpha selection (global, on inner mean over all 8 inner cases)
        alpha_mean = {a: 0.0 for a in ALPHA_GRID}
        for c2 in tr:
            for a in ALPHA_GRID:
                alpha_mean[a] += score_blend(out, c2, a * inner[c2], (0.4, 0.5, 0.1),
                                             hz_cache, v23_cache) / len(tr)
        best_a, best_am = 1.0, alpha_mean[1.0]
        for a in ALPHA_GRID:
            if alpha_mean[a] > best_am + 1e-9:
                best_am, best_a = alpha_mean[a], a
        alpha_pick[cid] = (best_a, {a: round(alpha_mean[a], 4) for a in ALPHA_GRID})
        res['alpha-nested'][cid] = score_blend(out, cid, best_a * z_full, (0.4, 0.5, 0.1),
                                                hz_cache, v23_cache)
        for a in ALPHA_GRID:
            res['alpha-%.2f' % a][cid] = score_blend(out, cid, a * z_full, (0.4, 0.5, 0.1),
                                                     hz_cache, v23_cache)
        # per-regime blend weights (selected per regime on inner cases of that regime)
        wreg = {}
        for reg2 in ('quiet', 'normal', 'viral'):
            tc = [c for c in tr if KIND[c] == reg2]
            wmean = {w: 0.0 for w in W_GRID}
            for c2 in tc:
                for w in W_GRID:
                    wmean[w] += score_blend(out, c2, inner[c2], w, hz_cache, v23_cache) / len(tc)
            bw, bm = (0.4, 0.5, 0.1), wmean[(0.4, 0.5, 0.1)]
            for w in W_GRID:
                if wmean[w] > bm + 1e-9:
                    bm, bw = wmean[w], w
            wreg[reg2] = bw
        wreg_pick[cid] = {r: wreg[r] for r in ('quiet', 'normal', 'viral')}
        res['regime-blend'][cid] = score_blend(out, cid, z_full, wreg[KIND[cid]], hz_cache, v23_cache)
        print('[%s] done (%.0fs) lam_ML=%s alpha=%s wreg=%s' % (
            cid, time.time() - t_start, lam_ml, best_a, wreg))
    print()
    print('=== TYPE-II LAMBDA per fold (team l2=1 equiv lam_sum) ===')
    for cid in BO:
        print('  %s: %s' % (cid, lam_log[cid]))
    print('=== REGIME-SHRINK per fold (B_mean, guard bind, tau2 median) ===')
    for cid in BO:
        print('  %s: %s' % (cid, bmean_log[cid]))
    print('=== ALPHA picks / WREG picks ===')
    for cid in BO:
        print('  %s: alpha=%s wreg=%s' % (cid, alpha_pick[cid], wreg_pick[cid]))
    print()
    for k, per9 in res.items():
        per = dict(per9)
        for c in ('p10', 'p11', 'p12'):
            per[c] = 1.0
        print('%-14s STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
            k, sum(per9.values()) / 9, sum(per.values()) / 12,
            proxy_points(per), bar_profile(per)))
        print('    per-case:', {c: round(per9[c], 4) for c in BO})
        print('    regressions vs v23:', {c: round(per9[c] - V23[c], 4)
              for c in BO if per9[c] < V23[c] - 1e-9})
    print('total wall: %.0fs' % (time.time() - t_start))

if __name__ == '__main__':
    main()
