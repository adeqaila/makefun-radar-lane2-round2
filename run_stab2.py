#!/usr/bin/env python3
"""E2b: robustness checks for stab-0.8's LOSO-98 claim (lane 2, round 2).

Part A — SEED SENSITIVITY: recompute stab-0.8 outer LOSO with two fresh
  stability seeds (20261207, 20261208), same B=50/iters=300. If 98
  collapses across seeds, it is Monte-Carlo noise in the kept set.
Part B — MATCHED-INNER NESTED: repeat the nested variant selection with
  inner stability at the SAME settings as outer (B=50, iters=300,
  lambda=0.01), to test whether the first nested run's inner noise
  (B=25/iters=200) biased selection toward H85-full.

Both parts use the strict LOSO-9 dead-excluded protocol; stability +
refits use training cases only.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from run_stab import (stab_table, variant_zs, score_with_z, build_strict,
                      hz_scores, BO, SEED, LAM_GRID, VARIANTS)
from strict85 import fit_log
from feats85 import FEAT85
from core import score, proxy_points, bar_profile
from v23_true import v23_true_scores

V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108,
       'p05': 0.2574, 'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333,
       'p09': 0.5520}

def summarize(tag, per9):
    per = dict(per9)
    for c in ('p10', 'p11', 'p12'):
        per[c] = 1.0
    print('%-22s STRICT LOSO-9 mean9=%.4f mean12=%.4f proxy=%d bars=%s' % (
        tag, sum(per9.values()) / 9, sum(per.values()) / 12,
        proxy_points(per), bar_profile(per)))
    print('    per-case:', {c: round(per9[c], 4) for c in BO})
    print('    regressions vs v23:', {c: round(per9[c] - V23[c], 4)
          for c in BO if per9[c] < V23[c] - 1e-9})

def main():
    t0 = time.time()
    out = build_strict()
    hz_cache, v23_cache = {}, {}
    for cid in BO:
        hz_cache[cid] = hz_scores(out, cid, (0.99, 0.25, 0.1))
        v23_cache[cid] = v23_true_scores(out[cid]['games'])
    # ---- Part A: seed sensitivity (outer only) ----
    for seed in (20261207, 20261208):
        s08, sfull = {}, {}
        kept = {}
        for cid in BO:
            tr = [c for c in BO if c != cid]
            Xtr = np.vstack([out[c]['X'] for c in tr])
            ytr = np.concatenate([out[c]['y'] for c in tr])
            freq = stab_table(Xtr, ytr, B=50, seed=seed, lams=LAM_GRID, iters=300)
            zs, n06, n_thr = variant_zs(out, cid, tr, freq)
            s08[cid] = score_with_z(out, cid, zs['stab-0.8'], hz_cache, v23_cache)
            sfull[cid] = score_with_z(out, cid, zs['H85-full'], hz_cache, v23_cache)
            kept[cid] = n_thr[1]
        print('--- Part A seed=%d kept(pi>=0.8) per fold: %s (%.0fs) ---' % (seed, kept, time.time() - t0))
        summarize('stab-0.8 seed=%d' % seed, s08)
        summarize('H85-full seed=%d' % seed, sfull)
    # ---- Part B: matched-inner nested ----
    outer_scores = {v: {} for v in VARIANTS}
    nested_scores = {}
    nested_pick = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        Xtr = np.vstack([out[c]['X'] for c in tr])
        ytr = np.concatenate([out[c]['y'] for c in tr])
        freq = stab_table(Xtr, ytr, B=50, seed=SEED, lams=LAM_GRID, iters=300)
        zs, _, _ = variant_zs(out, cid, tr, freq)
        for v in VARIANTS:
            outer_scores[v][cid] = score_with_z(out, cid, zs[v], hz_cache, v23_cache)
        inner_mean = {v: 0.0 for v in VARIANTS}
        for c2 in tr:
            tr2 = [c for c in tr if c != c2]
            X2 = np.vstack([out[c]['X'] for c in tr2])
            y2 = np.concatenate([out[c]['y'] for c in tr2])
            freq2 = stab_table(X2, y2, B=50, seed=SEED, lams=(0.01,), iters=300)
            zs2, _, _ = variant_zs(out, c2, tr2, freq2)
            for v in VARIANTS:
                inner_mean[v] += score_with_z(out, c2, zs2[v], hz_cache, v23_cache) / len(tr)
        best_v, best_m = 'H85-full', inner_mean['H85-full']
        for v in VARIANTS[1:]:
            if inner_mean[v] > best_m + 1e-9:
                best_m, best_v = inner_mean[v], v
        nested_pick[cid] = (best_v, {v: round(inner_mean[v], 4) for v in VARIANTS})
        nested_scores[cid] = outer_scores[best_v][cid]
        print('[B %s] inner-pick=%s inner-mean=%s (%.0fs)' % (cid, best_v, nested_pick[cid][1], time.time() - t0))
    print()
    print('--- Part B: matched-inner (B=50/iters=300) nested ---')
    summarize('NESTED-matched', nested_scores)
    print('    picks:', {c: nested_pick[c][0] for c in BO})
    print('total wall: %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
