#!/usr/bin/env python3
"""E7: MISSION 100 — push p05 >= 0.6 (lane 2, round 2).

p05 (normal, 4 breakouts, H85 lengths k=5): score 0.5531 in EVERY
variant so far (H85, stab-0.8, d1-nested, type2, regime-shrink, D1).
0.5531 = 2 breakouts at ranks 1-2 (num 1.6309 / den 2.9485). To reach
0.6 need a THIRD breakout in ranks 3-5 (num >= 1.7691). Longer lists
dilute (E1: k=6 -> 0.4935, no 3rd breakout at rank 6). So this is a
RANKING problem, not a length problem.

1. ERROR ANALYSIS: ranks of all 4 p05 breakouts under H85-full and
   stab-0.8; feature profile of the missed breakouts vs the picks.
2. PI x LAM GRID (outer LOSO only): does ANY (lam, pi) push p05 >=0.6
   while keeping every other case >=0.6? (Selection is priced by the
   nested-lam run E6 — this grid is diagnostic, NOT a claim.)
3. L-BFGS-B refit: the audit-84 clue — the audit's B refit (sum-loss
   L-BFGS-B, converged corr ~0.99 vs Yuri's GD 0.79-0.90) reached p05
   0.6013 in partial LOSO. Test the H85 43-feature logistic refit with
   scipy L-BFGS-B (same objective as the team GD recipe, lam_sum =
   l2*S/n) in the H85 blend.
STRICT LOSO-9 dead-excluded throughout.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.optimize import minimize
from run_stab import stab_table, score_with_z, SEED, LAM_GRID
from search2 import train_logistic_w
from strict85 import build_strict, hz_scores, logi_z, pct, fit_log, BO
from feats85 import FEAT85
from core import score, proxy_points, bar_profile, picks_from_scores
from v23_true import v23_true_scores

V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}
HZ = (0.99, 0.25, 0.1)
LENS = (2, 5, 10)

def blend_score(out, cid, z, hz_cache, v23_cache, w=(0.4, 0.5, 0.1)):
    ids = out[cid]['ids']
    ph = pct([hz_cache[cid][i] for i in ids])
    pl = pct(z)
    pv = pct([v23_cache[cid].get(i, -1.0) for i in ids])
    s = w[0] * ph + w[1] * pl + w[2] * pv
    return s

def ranks_of(out, cid, s):
    ids = out[cid]['ids']
    order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
    rank = {ids[i]: r + 1 for r, i in enumerate(order)}
    return rank, [ids[i] for i in order[:10]]

def lbfgs_logistic(X, y, lam_sum, cw=5.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    sw = np.where(y == 1, cw, 1.0)
    d = X.shape[1]
    def f(theta):
        w, b = theta[:d], theta[d]
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        pc = np.clip(p, 1e-12, 1 - 1e-12)
        nll = -np.sum(sw * (y * np.log(pc) + (1 - y) * np.log(1 - pc)))
        pen = 0.5 * lam_sum * float(w @ w)
        err = (p - y) * sw
        gw = Xs.T @ err + lam_sum * w
        gb = float(err.sum())
        return nll + pen, np.concatenate([gw, [gb]])
    r = minimize(f, np.zeros(d + 1), jac=True, method='L-BFGS-B',
                 options={'maxiter': 500})
    return r.x[:d], r.x[d], mu, sd, r

def main():
    t0 = time.time()
    out = build_strict()
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, HZ)
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    # ---------- 1. p05 error analysis ----------
    print('=== 1. p05 ERROR ANALYSIS ===')
    cid = 'p05'
    tr = [c for c in BO if c != cid]
    Xtr = np.vstack([out[c]['X'] for c in tr])
    ytr = np.concatenate([out[c]['y'] for c in tr])
    freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
    m_full = fit_log(out, tr)
    z_full = logi_z(out, cid, m_full)
    kept = [j for j in range(len(FEAT85)) if freq[0.01][j] >= 0.8]
    m_st = train_logistic_w(Xtr[:, kept], ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
    w2, b2, mu2, sd2 = m_st
    z_st = (out[cid]['X'][:, kept] - mu2) / sd2 @ w2 + b2
    bo = list(out[cid]['bo'])
    ids = out[cid]['ids']
    print('  p05 breakouts:', bo)
    for tag, z in (('H85-full', z_full), ('stab-0.8', z_st)):
        s = blend_score(out, cid, z, hz_cache, v23_cache)
        rank, top10 = ranks_of(out, cid, s)
        print('  %s top10: %s' % (tag, [(g, 'BO' if g in set(bo) else '  ') for g in top10]))
        print('  %s breakout ranks: %s score=%.4f' % (
            tag, {g: rank[g] for g in bo},
            score(top10[:5], set(bo))))
        # logistic-z percentile of each breakout (is the logistic the problem,
        # or the HZ/v23 components?)
        pl = pct(z)
        print('    logistic pct of breakouts: %s' % (
            {g: round(float(pl[ids.index(g)]), 3) for g in bo}))
        ph = pct([hz_cache[cid][i] for i in ids])
        pv = pct([v23_cache[cid].get(i, -1.0) for i in ids])
        print('    HZ pct of breakouts: %s' % (
            {g: round(float(ph[ids.index(g)]), 3) for g in bo}))
        print('    v23 pct of breakouts: %s' % (
            {g: round(float(pv[ids.index(g)]), 3) for g in bo}))
    # feature profile: missed breakouts (rank>5) vs picked ones
    s = blend_score(out, cid, z_full, hz_cache, v23_cache)
    rank, _ = ranks_of(out, cid, s)
    missed = [g for g in bo if rank[g] > 5]
    picked = [g for g in bo if rank[g] <= 5]
    print('  missed breakouts (rank>5): %s ; picked: %s' % (missed, picked))
    if missed and picked:
        w, b, mu, sd = m_full
        Xs = (out[cid]['X'] - mu) / sd
        for g in missed:
            i = ids.index(g)
            top_feats = sorted(((FEAT85[j], round(float(Xs[i, j]), 2)) for j in range(len(FEAT85))),
                               key=lambda t: -abs(t[1]))[:5]
            print('    %s (rank %d) top |standardised| feats: %s ; raw visits=%d fav=%d sess=%.1f days=%s' % (
                g, rank[g], top_feats, out[cid]['games'][i]['visits'],
                out[cid]['games'][i]['favorites'],
                out[cid]['games'][i].get('avg_session_min') or 0,
                out[cid]['games'][i].get('days_since_release')))
        for g in picked:
            i = ids.index(g)
            print('    %s (rank %d) visits=%d fav=%d sess=%.1f' % (
                g, rank[g], out[cid]['games'][i]['visits'],
                out[cid]['games'][i]['favorites'],
                out[cid]['games'][i].get('avg_session_min') or 0))
    # ---------- 2. pi x lam grid (outer LOSO) ----------
    print()
    print('=== 2. PI x LAM GRID (outer LOSO, diagnostic — selection priced by E6) ===')
    # stability table once per fold (all 3 lambdas), then refit per (lam, pi)
    fold_freq = {}
    for cid2 in BO:
        tr2 = [c for c in BO if c != cid2]
        X2 = np.vstack([out[c]['X'] for c in tr2])
        y2 = np.concatenate([out[c]['y'] for c in tr2])
        fold_freq[cid2] = stab_table(X2, y2, B=50, seed=SEED, lams=LAM_GRID, iters=300)
    print('  stability tables done (%.0fs)' % (time.time() - t0))
    for lam in LAM_GRID:
        for pi_thr in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
            per9 = {}
            for cid2 in BO:
                tr2 = [c for c in BO if c != cid2]
                X2 = np.vstack([out[c]['X'] for c in tr2])
                y2 = np.concatenate([out[c]['y'] for c in tr2])
                kept2 = [j for j in range(len(FEAT85)) if fold_freq[cid2][lam][j] >= pi_thr]
                if len(kept2) == 0:
                    kept2 = list(range(len(FEAT85)))
                m2 = train_logistic_w(X2[:, kept2], y2, l2=1.0, cw=5.0, iters=6000, lr=0.05)
                w2b, b2b, mu2b, sd2b = m2
                z2 = (out[cid2]['X'][:, kept2] - mu2b) / sd2b @ w2b + b2b
                per9[cid2] = score_with_z(out, cid2, z2, hz_cache, v23_cache)
            per = dict(per9)
            for c in ('p10', 'p11', 'p12'):
                per[c] = 1.0
            print('  lam=%.3f pi>=%.2f: p05=%.4f proxy=%d bars=%s min_other=%.4f mean9=%.4f (%.0fs)' % (
                lam, pi_thr, per9['p05'], proxy_points(per), bar_profile(per),
                min(v for k, v in per9.items() if k != 'p05'),
                sum(per9.values()) / 9, time.time() - t0))
    # ---------- 3. L-BFGS-B refit ----------
    print()
    print('=== 3. L-BFGS-B refit (same objective as team GD recipe) ===')
    per_lbfgs, corr_log = {}, {}
    for cid2 in BO:
        tr2 = [c for c in BO if c != cid2]
        X2 = np.vstack([out[c]['X'] for c in tr2])
        y2 = np.concatenate([out[c]['y'] for c in tr2])
        sw2 = np.where(y2 == 1, 5.0, 1.0)
        lam_sum = 1.0 * sw2.sum() / len(y2)
        wl, bl, mul, sdl, res = lbfgs_logistic(X2, y2, lam_sum)
        zl = (out[cid2]['X'] - mul) / sdl @ wl + bl
        per_lbfgs[cid2] = score_with_z(out, cid2, zl, hz_cache, v23_cache)
        m_gd = fit_log(out, tr2)
        z_gd = logi_z(out, cid2, m_gd)
        corr_log[cid2] = round(float(np.corrcoef(zl, z_gd)[0, 1]), 4)
    per = dict(per_lbfgs)
    for c in ('p10', 'p11', 'p12'):
        per[c] = 1.0
    print('LBFGS-B STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
        sum(per_lbfgs.values()) / 9, sum(per.values()) / 12,
        proxy_points(per), bar_profile(per)))
    print('    per-case:', {c: round(per_lbfgs[c], 4) for c in BO})
    print('    regressions vs v23:', {c: round(per_lbfgs[c] - V23[c], 4)
          for c in BO if per_lbfgs[c] < V23[c] - 1e-9})
    print('    corr(LBFGS z, GD-6000 z) per fold:', corr_log)
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
