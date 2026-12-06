#!/usr/bin/env python3
"""E4: Roblox return-behavior features (Yuko 6162 #9) on the H85 logistic
+ quiet error analysis p01/p02 (6161 §2).

New features (raw units, standardised by the fold fit as usual):
- sess_cap: min(avg_session_min, 60) / 10  (session capped at 60, same
  /10 scale as the existing 'session' feature)
- fav_sess_cap: (favorites/visits) * min(avg_session_min, 60)
  (favorites x capped-session interaction)
- active7: fraction of the last 7 days with daily_visits > 0
  (active-day consistency; complements the existing trailing 'streak')

Variants (strict LOSO-9 dead-excluded, HZ fixed (0.99,0.25,0.1),
blend w=(0.4,0.5,0.1), lengths (2,5,10)):
- D0: H85-full on 43 feats (baseline, known 88)
- D1: logistic on 46 feats (43 + 3 return-behavior) in the H85 blend
- D2: logistic on 46 feats + stability selection pi>=0.8 (B=50,
  seed 20261206, L1 selector, lambda grid) in the H85 blend
Also reports the stability pi of the 3 new features (mean over folds).

Quiet error analysis: for the p01 and p02 folds, compare the full-43
vs stab-0.8 rankings: which game wrongly outranks the breakout in the
full model, and which dropped/kept features drive the flip.
Lab files untouched: rich_features/FEAT85 are monkeypatched in
strict85's namespace before build_strict().
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import strict85
import feats85
from run_stab import stab_table, variant_zs, score_with_z, SEED, LAM_GRID
from strict85 import hz_scores, logi_z, pct, fit_log, BO
from feats85 import FEAT85
from core import score, proxy_points, bar_profile
from v23_true import v23_true_scores
from core import picks_from_scores

FEAT46 = FEAT85 + ['sess_cap', 'fav_sess_cap', 'active7']
V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}
HZ = (0.99, 0.25, 0.1)

_orig_rich = feats85.rich_features

def rich_features_ret(games, pf):
    out = _orig_rich(games, pf)
    for g in games:
        if g['visits'] >= 25000:
            continue
        sess = g.get('avg_session_min') or 0.0
        sess_cap = min(sess, 60.0)
        fav_raw = (g['favorites'] / g['visits']) if g['visits'] > 0 else 0.0
        dv = g['daily_visits']
        act7 = sum(1 for x in dv[-7:] if x > 0) / 7.0
        out[g['id']].update({
            'sess_cap': sess_cap / 10.0,
            'fav_sess_cap': fav_raw * sess_cap,
            'active7': act7,
        })
    return out

def summarize(tag, per9):
    per = dict(per9)
    for c in ('p10', 'p11', 'p12'):
        per[c] = 1.0
    print('%-18s STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
        tag, sum(per9.values()) / 9, sum(per.values()) / 12,
        proxy_points(per), bar_profile(per)))
    print('    per-case:', {c: round(per9[c], 4) for c in BO})
    print('    regressions vs v23:', {c: round(per9[c] - V23[c], 4)
          for c in BO if per9[c] < V23[c] - 1e-9})

def main():
    t0 = time.time()
    strict85.rich_features = rich_features_ret
    strict85.FEAT85 = FEAT46
    out = strict85.build_strict()
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, HZ)
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    # variant_zs/score_with_z from run_stab use FEAT85 from THEIR module
    # namespace (43 feats) -- patch there too so kept sets use 46.
    import run_stab
    run_stab.FEAT85 = FEAT46
    d1, d2 = {}, {}
    pi_new = {f: [] for f in ('sess_cap', 'fav_sess_cap', 'active7')}
    kept46 = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        m = fit_log(out, tr)
        z1 = logi_z(out, cid, m)
        d1[cid] = score_with_z(out, cid, z1, hz_cache, v23_cache)
        Xtr = np.vstack([out[c]['X'] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        for f in pi_new:
            pi_new[f].append(freq[0.01][FEAT46.index(f)])
        zs, _, n_thr = variant_zs(out, cid, tr, freq)
        d2[cid] = score_with_z(out, cid, zs['stab-0.8'], hz_cache, v23_cache)
        kept46[cid] = n_thr[1]
        print('[%s] D1=%.4f D2(stab46-0.8)=%.4f kept46-0.8=%d (%.0fs)' % (
            cid, d1[cid], d2[cid], kept46[cid], time.time() - t0))
    print()
    print('=== new-feature stability pi (lambda=0.01, mean over 9 folds) ===')
    for f, vals in pi_new.items():
        print('  %-14s pi_mean=%.2f per-fold=%s' % (f, float(np.mean(vals)),
              [round(v, 2) for v in vals]))
    print('kept46 pi>=0.8 per fold:', kept46)
    summarize('D1 46feat', d1)
    summarize('D2 46feat+stab0.8', d2)
    # ---- quiet error analysis p01/p02 (43-feat models, seed 20261206) ----
    print()
    print('=== QUIET ERROR ANALYSIS p01/p02 (43 feats, full vs stab-0.8) ===')
    # rebuild the 43-feat stack for the analysis
    strict85.rich_features = _orig_rich
    strict85.FEAT85 = FEAT85
    run_stab.FEAT85 = FEAT85
    out43 = strict85.build_strict()
    hz43, v2343 = {}, {}
    for cid in BO:
        hz43[cid] = hz_scores(out43, cid, HZ)
        v2343[cid] = v23_true_scores(out43[cid]['games'])
    for cid in ('p01', 'p02'):
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([out43[c]['X'] for c in tr])
        ytr = np.concatenate([out43[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        zs, _, _ = variant_zs(out43, cid, tr, freq)
        ids = out43[cid]['ids']
        bo = set(out43[cid]['bo'])
        for tag, z in (('full-43', zs['H85-full']), ('stab-0.8', zs['stab-0.8'])):
            ph = pct([hz43[cid][i] for i in ids])
            pl = pct(z)
            pv = pct([v2343[cid].get(i, -1.0) for i in ids])
            s = 0.4 * ph + 0.5 * pl + 0.1 * pv
            order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
            top = [(ids[i], 'BO' if ids[i] in bo else '  ') for i in order[:5]]
            print('  %s %s top5: %s  score=%.4f' % (cid, tag, top,
                  score([ids[i] for i in order[:2]], bo)))
        # decisive features: contribution of top-|w| full-model features
        # to the breakout game vs the game that outranks it in full model
        m_full = fit_log(out43, tr)
        w, b, mu, sd = m_full
        zf = zs['H85-full']
        ph = pct([hz43[cid][i] for i in ids])
        pl = pct(zf)
        pv = pct([v2343[cid].get(i, -1.0) for i in ids])
        s = 0.4 * ph + 0.5 * pl + 0.1 * pv
        order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
        bo_id = next(iter(bo))
        # game ranked #1 in full model
        top_id = ids[order[0]]
        Xs = (out43[cid]['X'] - mu) / sd
        idx_bo = ids.index(bo_id)
        idx_top = ids.index(top_id)
        contrib = sorted(((FEAT85[j], round(float(w[j] * (Xs[idx_bo, j] - Xs[idx_top, j])), 2))
                          for j in range(len(FEAT85))),
                         key=lambda t: -abs(t[1]))[:6]
        print('  %s breakout %s vs full-#1 %s: z-diff contributions (bo-top) top6: %s' % (
            cid, bo_id, top_id, contrib))
        print('     pi of those feats: %s' % (
            {f: round(float(freq[0.01][FEAT85.index(f)]), 2) for f, _ in contrib}))
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
