#!/usr/bin/env python3
"""E7b: MISSION 100 follow-up.

Fixes the games[]/ids[] misalignment in run_p05 (prep_case filters
visits>=25000, so games[i] != the game of ids[i]). True id->game
profiles for p05's 4 breakouts + top-5 picks.

Then: BLEND-WEIGHT SWEEP. run_p05 showed for p05 the logistic alone
rates the missed breakout g75490 at pct 0.965 (near top-5) while HZ
0.767 / v23 0.5 drag it to rank 16. Sweep the logistic weight
w_log in the H85 blend (HZ/v23 scaled proportionally) on both the
full-43 and the stab-0.8 logistic, outer LOSO, per-case tables.
Diagnostic: any weight that lifts p05 >=0.6 while keeping every other
case >=0.6 is the 100 path; selection would then need nesting.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from run_stab import stab_table, score_with_z, SEED, LAM_GRID, LENS
from search2 import train_logistic_w
from strict85 import build_strict, hz_scores, logi_z, pct, fit_log, BO
from feats85 import FEAT85
from core import score, proxy_points, bar_profile, picks_from_scores
from v23_true import v23_true_scores

HZ = (0.99, 0.25, 0.1)

def blend(out, cid, z, hz_cache, v23_cache, w):
    ids = out[cid]['ids']
    ph = pct([hz_cache[cid][i] for i in ids])
    pl = pct(z)
    pv = pct([v23_cache[cid].get(i, -1.0) for i in ids])
    return w[0] * ph + w[1] * pl + w[2] * pv

def main():
    t0 = time.time()
    out = build_strict()
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, HZ)
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    cid = 'p05'
    ids = out[cid]['ids']
    gmap = {g['id']: g for g in out[cid]['games']}
    bo = list(out[cid]['bo'])
    tr = [c for c in BO if c != cid]
    Xtr = np.vstack([out[c]['X'] for c in tr])
    ytr = np.concatenate([out[c]['y'] for c in tr])
    freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
    kept = [j for j in range(len(FEAT85)) if freq[0.01][j] >= 0.8]
    m_st = train_logistic_w(Xtr[:, kept], ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
    w2, b2, mu2, sd2 = m_st
    z_st = (out[cid]['X'][:, kept] - mu2) / sd2 @ w2 + b2
    s = blend(out, cid, z_st, hz_cache, v23_cache, (0.4, 0.5, 0.1))
    order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
    print('=== TRUE p05 PROFILES (id->game) ===')
    print('  top-5 picks:')
    for r in range(5):
        i = order[r]
        g = gmap[ids[i]]
        dv = g['daily_visits']
        print('    rank %d %s BO=%s visits=%d fav=%d sess=%s days=%s last7=%s' % (
            r + 1, ids[i], ids[i] in set(bo), g['visits'], g['favorites'],
            g.get('avg_session_min'), g.get('days_since_release'), dv[-7:]))
    print('  breakouts:')
    for g_id in bo:
        i = ids.index(g_id)
        g = gmap[g_id]
        dv = g['daily_visits']
        print('    %s rank=%d visits=%d fav=%d sess=%s days=%s last7=%s outcome30=%s' % (
            g_id, order.index(i) + 1, g['visits'], g['favorites'],
            g.get('avg_session_min'), g.get('days_since_release'), dv[-7:],
            g.get('_bo30') if '_bo30' in g else g.get('outcome30d', '?')))
    # standardised feature profile of the two missed breakouts (X aligned with ids)
    m_full = fit_log(out, tr)
    wf, bf, muf, sdf = m_full
    Xsf = (out[cid]['X'] - muf) / sdf
    for g_id in bo:
        i = ids.index(g_id)
        contrib = sorted(((FEAT85[j], round(float(Xsf[i, j] * wf[j]), 2)) for j in range(len(FEAT85))),
                         key=lambda t: -abs(t[1]))[:6]
        print('    %s (rank %d) top |w*x| contributions (full model): %s' % (
            g_id, order.index(i) + 1, contrib))
    # ---------- blend-weight sweep ----------
    print()
    print('=== BLEND-WEIGHT SWEEP (outer LOSO; w = (0.5*(1-wl)/0.5 scaled)) ===')
    print('  w = (hz, logi, v23) with hz:v23 kept at 4:1, logistic weight wl')
    z_full, z_stab = {}, {}
    for cid2 in BO:
        tr2 = [c for c in BO if c != cid2]
        X2 = np.vstack([out[c]['X'] for c in tr2])
        y2 = np.concatenate([out[c]['y'] for c in tr2])
        z_full[cid2] = logi_z(out, cid2, fit_log(out, tr2))
        freq2 = stab_table(X2, y2, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        kept2 = [j for j in range(len(FEAT85)) if freq2[0.01][j] >= 0.8]
        m2 = train_logistic_w(X2[:, kept2], y2, l2=1.0, cw=5.0, iters=6000, lr=0.05)
        w2b, b2b, mu2b, sd2b = m2
        z_stab[cid2] = (out[cid2]['X'][:, kept2] - mu2b) / sd2b @ w2b + b2b
    for tag, zd in (('full-43', z_full), ('stab-0.8', z_stab)):
        for wl in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            wh = 0.4 * (1 - wl) / 0.5 if wl < 1.0 else 0.0
            wv = 0.1 * (1 - wl) / 0.5 if wl < 1.0 else 0.0
            w = (wh, wl, wv)
            per9 = {}
            for cid2 in BO:
                s2 = blend(out, cid2, zd[cid2], hz_cache, v23_cache, w)
                per9[cid2] = score(
                    picks_from_scores(out[cid2]['ids'], list(s2), out[cid2]['pf'], LENS),
                    set(out[cid2]['bo']))
            per = dict(per9)
            for c in ('p10', 'p11', 'p12'):
                per[c] = 1.0
            print('  %s wl=%.1f w=(%.2f,%.1f,%.2f): p05=%.4f proxy=%d bars=%s min_other=%.4f mean9=%.4f' % (
                tag, wl, wh, wl, wv, per9['p05'], proxy_points(per),
                bar_profile(per), min(v for k, v in per9.items() if k != 'p05'),
                sum(per9.values()) / 9))
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
