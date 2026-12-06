"""Lane 4 — REFERENSI #6 harvest (Muse, Tincan diskusi-bounty seq 6096-6105;
full text 6098-6105; Yuko's approved order seq 6107 §1).

Mechanisms, all fittable + stdlib(numpy) + deterministic:
  (c) STABILITY SELECTION (Meinshausen-Buehlmann 2010) — FIRST, with (b).
      Base selector = L1-penalised logistic (team's logistic family, fixed
      lambda grid {0.005, 0.01, 0.02}); B=50 seeded half-subsamples of the
      pooled eligible training games; pi_thr in {0.6, 0.7, 0.8, 0.9}.
      Stability is computed on TRAINING folds only. Full table reported,
      not just the kept set. Also run through the same table: the 43 rich
      features (C4 family) and the Brief-#5 mechanism features
      (PINTO/Bass/Kleinberg/STEP).
  (b) SHRINKAGE EMPIRICAL-BAYES (James-Stein / partial pooling) — FIRST.
      (b-i) per-regime logistic coefficients shrunk to pooled values,
            B per coefficient by DerSimonian-Laird, with Efron
            limited-translation guard (pull capped at 2 SE of the raw
            regime estimate); (b-ii) 21 logistic weights shrunk to 0 with
            lambda chosen by marginal likelihood (type-II MLE, Laplace)
            INSIDE the training fold; (b-iii) per-fold LOSO estimates
            themselves shrunk when comparing candidates (reporting
            adjustment, not a ranker).
  (a) RANKING UPSIDE / UCB — SECOND (upside bet). OLS log-multiplier on
      the same 21 features; pooled residual SD sigma; score =
      mean + k * sigma * sqrt(1 + leverage) — the standard upper
      prediction bound. HONEST NOTE: a single pooled sigma with NO
      per-game term cannot change any ranking (constant shift), so the
      operative per-game term is the leverage sqrt(1+h_i); true quantile
      regression needs an LP solver, NOT stdlib. k chosen ONLY in inner
      fold / nested CV; k=0 ranking always reported alongside.
      Percentile-80 proxy = mean + 0.84*sigma*sqrt(1+h). Per-regime
      sigma sensitivity run as the brief's noise check.
  (d) EXCESS GROWTH RELATIVE TO PLATFORM — SECOND (upside bet). Per-day
      excess = game daily growth - platform drift that day; drift =
      median ratio of established games (visits >= 25000, plentiful:
      90-125/case). Features: 14-day cumulative excess; last-3-day
      excess; excess z-score using cross-sectional SD of established
      games. TWO drift definitions, labelled: (d1) in-snapshot drift
      (test snapshot's own established games' daily visits — inputs,
      same standing as the team's own g3/g77 platform features);
      (d2) training-only drift reference (median over training cases
      by day index) — the strict reading of Yuko's gate. The verdict
      uses (d2); (d1) is a sensitivity.

PROTOCOL (Yuko seq 6097 §3 + 6107 §1, MUST obey): canonical dead-excluded
9-fold LOSO (train stack = other 8 breakout cases only, dead weeks NEVER
in training; dead cases score 1.0 via the fixed dead-week gate only);
sigma/k UCB, shrinkage hyperparameters, stability scheme+seed+threshold,
and excess-growth definitions all locked or chosen in inner fold before
evaluation; label fit / strict-LOSO / nested separately; no regression vs
v23 per case (fit AND LOSO); viral/none must not regress materially;
raw+sha for Yuko's re-run before any rising claim.

Comparators (gate numbers): v23 = 52, C4 = 54, H50-literal = 54
(gate-locked); H50-true variant = 58 (component variant, labelled as
such, never as the gate). H85 (88 claim, parallel lane) is NOT this task.

Fixed team rules: dead gate (g3<1.08 AND g77<0.07 -> empty list),
list lengths 6/9/10 by platform g3 (H50 lengths), eligible pool
visits < 25,000. H50 = 0.5*pct(B logistic 21 feats, l2=1 cw=5 6000 iters)
+ 0.5*pct(v23_true, faded-spike sentinel -1.0).

Variant counting: EVERY LOSO-evaluated design is appended to VARIANTS
with its fit/LOSO/nested numbers; the count is reported at the end.
"""
import sys, math, json, time
# [vendored] absolute sys.path insert removed: imports resolve from lab/ on sys.path
# [vendored] absolute sys.path insert removed: imports resolve from lab/ on sys.path
# [vendored] absolute sys.path insert removed: imports resolve from lab/ on sys.path
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND, median
from features2 import game_features2, FEAT2, v23_scores as _v23_replica
from v23_true import v23_true_scores
from search2 import train_logistic_w
from feats85 import rich_features, FEAT85

T0 = time.time()
SEED = 20261206
V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108, 'p05': 0.2574,
       'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333, 'p09': 0.5520,
       'p10': 1.0, 'p11': 1.0, 'p12': 1.0}
BO = ['p01', 'p02', 'p03', 'p04', 'p05', 'p06', 'p07', 'p08', 'p09']
DEAD = ['p10', 'p11', 'p12']
# [vendored] original line: KIT = '/home/hatch/workspace/makefun/radar-work/kit-new'
# re-pointed to lab/common.py KIT (the single kit path; edit lab/common.py line 4).
# kit-new and kit-fresh have identical training inputs (bundle_sha256 11dcf3e3...),
# so DS is numerically identical.
from common import KIT
VARIANTS = []  # (name, fit_proxy, loso_proxy, nested_proxy, loso_mean, bars, worst_regr)

def log(*a):
    print(*a, flush=True)

def pct_rank(vals):
    v = np.asarray(vals, float)
    n = len(v)
    if n <= 1:
        return np.full(n, 0.5)
    order = np.argsort(v, kind='stable')
    r = np.empty(n)
    r[order] = np.arange(n) / (n - 1)
    return r

def k_for(pf, lengths=(6, 9, 10)):
    g3 = pf['g3']
    return lengths[0] if g3 < 1.28 else (lengths[1] if g3 < 1.48 else lengths[2])

def dead_gate(pf):
    return pf['g3'] < 1.08 and pf['g77'] < 0.07

def picks_from_smap(ids, smap, pf, lengths=(6, 9, 10)):
    if dead_gate(pf):
        return []
    order = sorted(ids, key=lambda i: (-smap[i], i))
    return order[:k_for(pf, lengths)]

def regime_str(per):
    def pr(kind, bar):
        cs = [c for c in CASES if KIND[c] == kind]
        return sum(1 for c in cs if per[c] >= bar) / len(cs)
    q = 12 * sum(pr('quiet', b) for b in (0.2, 0.4, 0.6))
    n = 6 * sum(pr('normal', b) for b in (0.2, 0.4, 0.6))
    v = 12 * sum(pr('viral', b) for b in (0.2, 0.4, 0.6))
    d = 10.0 * sum(1 for c in DEAD if per[c] >= 1.0) / len(DEAD)
    return '%d/%d/%d/%d' % (q, n, v, d)

def summarize(name, per, extra='', register=True, fit_proxy=None, nested_proxy=None):
    mean12 = sum(per[c] for c in CASES) / 12
    log('%-38s mean=%.4f proxy=%d bars=%s q/n/v/d=%s %s' % (
        name, mean12, proxy_points(per), bar_profile(per),
        regime_str(per), extra))
    log('     per-case:', {c: round(per[c], 4) for c in CASES})
    regr = {c: round(per[c] - V23[c], 4) for c in CASES if per[c] < V23[c] - 1e-9}
    if regr:
        log('     REGRESSIONS vs v23:', regr)
    else:
        log('     regressions vs v23: none')
    if register:
        VARIANTS.append((name, fit_proxy, proxy_points(per), nested_proxy,
                         round(mean12, 4), str(bar_profile(per)),
                         min([round(per[c] - V23[c], 4) for c in BO]) if regr else 0.0))
    return per

def loso_smap(score_fn):
    """score_fn(cid, train_cases) -> id->score map. Strict LOSO-9."""
    per = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        per[cid] = score(picks_from_smap(DS[cid]['ids'], score_fn(cid, tr), DS[cid]['pf']),
                         DS[cid]['bo'])
    for c in DEAD:
        per[c] = 1.0
    return per

def eval_smap(smap_fn, lengths=(6, 9, 10)):
    per = {}
    for cid in CASES:
        per[cid] = score(picks_from_smap(DS[cid]['ids'], smap_fn(cid), DS[cid]['pf'], lengths),
                         DS[cid]['bo'])
    return per

def auc(labels, vals):
    pos = [v for l, v in zip(labels, vals) if l == 1]
    neg = [v for l, v in zip(labels, vals) if l == 0]
    if not pos or not neg:
        return float('nan')
    s = sorted(pos + neg)
    rank = {}
    i = 0
    while i < len(s):
        k = i
        while k + 1 < len(s) and s[k + 1] == s[i]:
            k += 1
        rank[s[i]] = 0.5 * (i + k) + 1
        i = k + 1
    rp = sum(rank[v] for v in pos)
    n1, n0 = len(pos), len(neg)
    return (rp - n1 * (n1 + 1) / 2) / (n1 * n0)

def kind_of(pf):
    g3 = pf['g3']
    return 'quiet' if g3 < 1.28 else ('normal' if g3 < 1.48 else 'viral')

# ================================================================ data
data = load_all()
ex1_in = json.load(open(f'{KIT}/examples/input/ex1.in'))

# --- Brief-#5 mechanism features (copied compactly from ref5.py; read-only ref) ---
P_GRID = np.array([0.005, 0.01, 0.02, 0.04, 0.08, 0.16])
Q_GRID = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6])

def _bass_G(p, q, t):
    s = p + q
    return (1 - np.exp(-s * t)) / (1 + (q / p) * np.exp(-s * t))

def fit_bass(dv):
    dv = np.asarray(dv, float)
    n = len(dv)
    C = np.cumsum(dv)
    tot = C[-1]
    if tot <= 0:
        return dict(p=0.01, q=0.1, m=0.0, tstar=99.0, proj30=0.0, tot=0.0)
    t = np.arange(1, n + 1, dtype=float)
    best = None
    for _p in P_GRID:
        for _q in Q_GRID:
            G = _bass_G(_p, _q, t)
            m = float(C @ G / (G @ G))
            if m < tot:
                m = tot
            sse = float(np.sum((C - m * G) ** 2))
            if best is None or sse < best[0]:
                best = (sse, _p, _q, m)
    sse, p, q, m = best
    tstar = math.log(q / p) / (p + q) if q > p else 0.0
    proj30 = m * (_bass_G(p, q, np.array([float(n + 30)]))[0] - _bass_G(p, q, t)[-1])
    return dict(p=p, q=q, m=m, tstar=tstar, proj30=max(proj30, 0.0), tot=tot)

def kleinberg_features(dv, gamma=2.0, max_state=3):
    dv = [float(x) for x in dv]
    lam0 = max(sum(dv[:7]) / 7.0, 0.5)
    lam = [lam0 * (2.0 ** s) for s in range(max_state + 1)]
    n = len(dv)
    S = max_state + 1
    ll = [[dv[t] * math.log(lam[s]) - lam[s] for s in range(S)] for t in range(n)]
    NEG = -1e18
    dp = [ll[0][s] for s in range(S)]
    back = []
    for t in range(1, n):
        ndp = [NEG] * S
        nb = [0] * S
        for s in range(S):
            best, bj = NEG, 0
            for prev in range(S):
                cost = gamma * (s - prev) if s > prev else 0.0
                v = dp[prev] - cost
                if v > best:
                    best, bj = v, prev
            ndp[s] = best + ll[t][s]
            nb[s] = bj
        dp = ndp
        back.append(nb)
    s = max(range(S), key=lambda i: dp[i])
    seq = [0] * n
    seq[-1] = s
    for t in range(n - 1, 0, -1):
        s = back[t - 1][s]
        seq[t - 1] = s
    end = seq[-1]
    rising = 1.0 if end > seq[-4] else 0.0
    if end >= 1:
        start = n - 1
        while start > 0 and seq[start - 1] >= 1:
            start -= 1
        onset = (n - 1) - start
    else:
        onset = float(n)
    return dict(end=float(end), onset=float(onset), rising=rising,
                score=2.0 * end + 1.0 * rising - 0.1 * onset)

def step_features(dv):
    dv = [float(x) for x in dv]
    best = None
    for s in range(3, max(4, len(dv) - 2)):
        pre, post = dv[:s], dv[s:]
        pm = sum(pre) / len(pre)
        qm = sum(post) / len(post)
        ratio = (qm / pm) if pm > 0 else (float('inf') if qm > 0 else 1.0)
        if best is None or ratio > best[0]:
            best = (ratio, s, pm, qm)
    ratio, s, pm, qm = best
    post = dv[s:]
    persist = sum(1 for x in post if x >= pm) / len(post) if pm > 0 else 0.0
    return dict(ratio=ratio, step_day=s, since=float(len(dv) - 1 - s), persist=persist,
                post_level=qm, pre_mean=pm,
                score_a=math.log(min(ratio, 50.0)),
                score_b=math.log1p(qm) + math.log(min(ratio, 50.0)))

def pinto_design(games):
    X, y = [], []
    for g in games:
        if g['visits'] >= 25000:
            continue
        X.append([math.log1p(x) for x in g['daily_visits']])
        y.append(math.log1p(g['_out']))
    return np.array(X, float), np.array(y, float)

def fit_pinto(train_cases, lam_r, lam_s):
    X = np.vstack([DS[c]['Xp'] for c in train_cases])
    y = np.concatenate([DS[c]['yp'] for c in train_cases])
    n, d = X.shape
    Xd = np.hstack([X, np.ones((n, 1))])
    D = np.zeros((d - 2, d + 1))
    for i in range(d - 2):
        D[i, i] = 1.0; D[i, i + 1] = -2.0; D[i, i + 2] = 1.0
    P = lam_r * np.eye(d + 1)
    P[-1, -1] = 0.0
    P = P + lam_s * (D.T @ D)
    A = Xd.T @ Xd + P
    return np.linalg.solve(A, Xd.T @ y)

def pinto_pred(w, cid):
    Xd = np.hstack([DS[cid]['Xp'], np.ones((len(DS[cid]['Xp']), 1))])
    return Xd @ w

# --- (d) excess growth: drift from ESTABLISHED games (visits >= 25000) ---
def drift_series(games):
    """Per-day t=1..13: median ratio + cross-sectional SD over established
    games in THIS snapshot. Returns (drift[13], sd[13]). Ratios use
    dv[t]/max(dv[t-1],1); a transition counts only if dv[t-1] > 0."""
    est = [g for g in games if g['visits'] >= 25000]
    drift, sd = [], []
    for t in range(1, 14):
        rs = [g['daily_visits'][t] / g['daily_visits'][t - 1]
              for g in est if g['daily_visits'][t - 1] > 0]
        drift.append(float(np.median(rs)) if rs else 1.0)
        sd.append(float(np.std(rs)) if len(rs) > 1 else 0.5)
    return np.array(drift), np.array(sd)

def excess_feats(g, drift, sd):
    """(exc_cum, exc_l3, exc_z, exc_cum_mean, exc_l3_mean).
    Transitions with dv[t-1]==0 are skipped (new-track games)."""
    dv = g['daily_visits']
    e_all, e_l3 = [], []
    for t in range(1, 14):
        if dv[t - 1] <= 0:
            continue
        e = dv[t] / dv[t - 1] - drift[t - 1]
        e_all.append(e)
        if t >= 11:
            e_l3.append(e)
    n3 = len(e_l3)
    sd_l3 = float(np.mean(sd[10:13])) if len(sd) >= 13 else 0.5
    exc_l3 = float(np.sum(e_l3))
    exc_z = exc_l3 / max(sd_l3 * math.sqrt(max(n3, 1)), 1e-9)
    return (float(np.sum(e_all)), exc_l3, exc_z,
            float(np.mean(e_all)) if e_all else 0.0,
            float(np.mean(e_l3)) if e_l3 else 0.0)

DS = {}
for cid in CASES:
    d = data[cid]
    games = [g for g in d['games'] if g['visits'] < 25000]
    ids = [g['id'] for g in games]
    X21 = np.array([[game_features2(g)[k] for k in FEAT2] for g in games], float)
    rf = rich_features(d['games'], d['pf'])
    X43 = np.array([[rf[i][k] for k in FEAT85] for i in ids], float)
    y = np.array([1.0 if g['_bo'] else 0.0 for g in games])
    ym = np.array([math.log(max(g['_out'], 1) / max(g['visits'], 1)) for g in games], float)
    Xp, yp = pinto_design(d['games'])
    bass = [fit_bass(g['daily_visits']) for g in games]
    klein = [kleinberg_features(g['daily_visits'], 2.0) for g in games]
    step = [step_features(g['daily_visits']) for g in games]
    drift, sd = drift_series(d['games'])
    exc = np.array([excess_feats(g, drift, sd) for g in games], float)  # d1, in-snapshot
    DS[cid] = dict(ids=ids, games=games, X21=X21, X43=X43, y=y, ym=ym, pf=d['pf'],
                   bo=d['breakouts'], Xp=Xp, yp=yp, bass=bass, klein=klein, step=step,
                   drift=drift, sd=sd, exc_d1=exc)
# d2 drift reference is computed per training fold (see excess section).

# ex1 (7-day window; smoke check only)
ex1_games = [g for g in ex1_in['games'] if g['visits'] < 25000]
ex1_ids = [g['id'] for g in ex1_games]
ex1_pf = {'g3': 999.0, 'g77': 999.0}
ex1_X21 = np.array([[game_features2(g)[k] for k in FEAT2] for g in ex1_games], float)
ex1_Xp = np.array([[math.log1p(x) for x in ([0] * (14 - len(g['daily_visits'])) + g['daily_visits'])]
                    for g in ex1_games], float)

# --- H50 comparators (copied from ref5.py; read-only ref) ---
_BMODEL = {}
def b_model(train_cases, iters=6000):
    key = (tuple(sorted(train_cases)), iters)
    if key not in _BMODEL:
        X = np.vstack([DS[c]['X21'] for c in train_cases])
        y = np.concatenate([DS[c]['y'] for c in train_cases])
        _BMODEL[key] = train_logistic_w(X, y, l2=1.0, cw=5.0, iters=iters, lr=0.05)
    return _BMODEL[key]

def h50_smap(cid, train_cases, iters=6000):
    d = DS[cid]
    m = b_model(train_cases, iters)
    w, b, mu, sd = m
    z = (d['X21'] - mu) / sd @ w + b
    pB = pct_rank(z)
    vs = v23_true_scores(d['games'])
    pv = pct_rank([vs.get(i, -1.0) for i in d['ids']])
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}

V23REP = {}
for _cid in CASES:
    _vs = _v23_replica(data[_cid]['games'], data[_cid]['pf'])
    _v = np.array([_vs.get(i, -1.0) for i in DS[_cid]['ids']], float)
    V23REP[_cid] = pct_rank(_v)

def h50lit_smap(cid, train_cases):
    d = DS[cid]
    m = b_model(train_cases, iters=1500)
    w, b, mu, sd = m
    z = (d['X21'] - mu) / sd @ w + b
    pB = pct_rank(z)
    pv = V23REP[cid]
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}

def blend_smap(m1, m2, w):
    ids = list(m1.keys())
    pm = pct_rank([m1[i] for i in ids])
    ph = pct_rank([m2[i] for i in ids])
    return {i: w * a + (1 - w) * b for i, a, b in zip(ids, pm, ph)}

# ================================================================ (c) stability selection
def _lip_const(Xs, sw):
    """Largest eigenvalue of Xs^T diag(sw) Xs / S (power iteration)."""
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

def fit_l1_logistic(X, y, mu, sd, lam, cw=5.0, iters=400):
    """Proximal-gradient L1 logistic. X raw (standardised inside with the
    fold's mu/sd, fixed). Returns w (d,) + intercept. Deterministic."""
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.where(y == 1, cw, 1.0)
    S = sw.sum()
    L = 0.25 * _lip_const(Xs, sw) + 1e-9
    step = 1.0 / L
    w = np.zeros(d)
    b = 0.0
    ypm = np.where(y == 1, 1.0, -1.0)
    for _ in range(iters):
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw / S
        gw = Xs.T @ err
        gb = float(err.sum())
        w = np.sign(w - step * gw) * np.maximum(np.abs(w - step * gw) - step * lam, 0.0)
        b = b - step * gb
    return w, b

LAM_GRID = (0.005, 0.01, 0.02)
PI_THR = (0.6, 0.7, 0.8, 0.9)
B_SUB = 50

def stability_table(train_cases, Xkey, names, B=B_SUB, seed=SEED):
    """Meinshausen-Buehlmann stability: B seeded half-subsamples of the
    pooled eligible training games; base selector = L1 logistic at each
    lambda in LAM_GRID. Returns freq[lambda][feature] in [0,1]."""
    X = np.vstack([DS[c][Xkey] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    n = len(y)
    rng = np.random.default_rng(seed)
    freq = {lam: np.zeros(len(names)) for lam in LAM_GRID}
    for _ in range(B):
        idx = rng.permutation(n)[:n // 2]
        for lam in LAM_GRID:
            w, _ = fit_l1_logistic(X[idx], y[idx], mu, sd, lam, iters=300)
            freq[lam] += (np.abs(w) > 1e-4).astype(float)
    for lam in LAM_GRID:
        freq[lam] /= B
    return freq, mu, sd

def mech_feat_matrix(cid, pinto_w=None):
    """Brief-#5 mechanism features per game (for the stability table):
    PINTO pred (needs a fit), Bass log-proj, Bass q, Bass t*, Klein end,
    Klein onset, Klein rising, Klein score, STEP ratio, STEP post-level,
    STEP persist, STEP score_a, STEP score_b. PINTO uses pinto_w if given
    (fit-on-9 diagnostic) else zeros (not used per-fold)."""
    d = DS[cid]
    if pinto_w is not None:
        pp = pinto_pred(pinto_w, cid)
    else:
        pp = np.zeros(len(d['ids']))
    cols = [
        pp,
        np.array([math.log1p(g['visits'] + b['proj30']) for g, b in zip(d['games'], d['bass'])]),
        np.array([b['q'] for b in d['bass']]),
        np.array([min(b['tstar'], 44.0) / 44.0 for b in d['bass']]),
        np.array([k['end'] for k in d['klein']]),
        np.array([k['onset'] / 14.0 for k in d['klein']]),
        np.array([k['rising'] for k in d['klein']]),
        np.array([k['score'] for k in d['klein']]),
        np.array([math.log(min(s['ratio'], 50.0)) for s in d['step']]),
        np.array([math.log1p(s['post_level']) for s in d['step']]),
        np.array([s['persist'] for s in d['step']]),
        np.array([s['score_a'] for s in d['step']]),
        np.array([s['score_b'] for s in d['step']]),
    ]
    return np.column_stack(cols)

MECH_NAMES = ['pinto_pred', 'bass_logproj', 'bass_q', 'bass_tstar', 'klein_end',
              'klein_onset', 'klein_rising', 'klein_score', 'step_logratio',
              'step_postlevel', 'step_persist', 'step_score_a', 'step_score_b']
# attach mechanism matrix to DS (PINTO pred filled later for diagnostics)
for _cid in CASES:
    DS[_cid]['XMECH0'] = mech_feat_matrix(_cid)

# ================================================================ (b) shrinkage
def train_ridge_ms(X, y, mu, sd, lam_sum, cw=5.0, iters=6000):
    """Ridge logistic, sum-scale penalty (lam_sum/2)||w||^2, explicit mu/sd.
    Team l2=1 equivalent: lam_sum = 1.0 * S/n. Returns (w, b, H, loglik)."""
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.where(y == 1, cw, 1.0)
    S = sw.sum()
    # Lipschitz: 0.25*lambda_max(Xs'diag(sw)Xs) + lam_sum; _lip_const
    # returns lambda_max(Xs'diag(sw/S)Xs), hence the *S.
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

LAM2_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

def type2_lambda(train_cases, Xkey='X21'):
    """Pick lambda by Laplace marginal likelihood INSIDE the training fold."""
    X = np.vstack([DS[c][Xkey] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    best, best_lam = -np.inf, None
    scores = {}
    for lam in LAM2_GRID:
        ml, _, _ = laplace_logml(X, y, mu, sd, lam, iters=2000)
        scores[lam] = round(ml, 1)
        if ml > best:
            best, best_lam = ml, lam
    return best_lam, scores, mu, sd

def regime_shrunk_weights(train_cases, guard=True):
    """(b-i): per-regime logistic weights shrunk to pooled with
    DerSimonian-Laird per-coefficient B; Efron limited-translation guard
    caps each coefficient's pull at 2 SE of the raw regime estimate.
    Returns dict regime -> (w_used, B_mean, guard_bind_frac)."""
    Xall = np.vstack([DS[c]['X21'] for c in train_cases])
    yall = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = Xall.mean(0), Xall.std(0) + 1e-9
    sw_all = np.where(yall == 1, 5.0, 1.0)
    S_all, n_all = sw_all.sum(), len(yall)
    lam_pool = 1.0 * S_all / n_all
    w_pool, b_pool, _, _ = train_ridge_ms(Xall, yall, mu, sd, lam_pool, iters=6000)
    regs = {}
    for reg in ('quiet', 'normal', 'viral'):
        tc = [c for c in train_cases if kind_of(DS[c]['pf']) == reg]
        Xr = np.vstack([DS[c]['X21'] for c in tc])
        yr = np.concatenate([DS[c]['y'] for c in tc])
        swr = np.where(yr == 1, 5.0, 1.0)
        lam_r = 1.0 * swr.sum() / len(yr)
        w_r, b_r, H_r, _ = train_ridge_ms(Xr, yr, mu, sd, lam_r, iters=6000)
        regs[reg] = (w_r, b_r, H_r, tc)
    # per-coefficient DL tau^2 across the 3 regimes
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
    out = {}
    for reg, (w_r, b_r, H_r, tc) in regs.items():
        se = ses[reg]
        B = se ** 2 / (se ** 2 + tau2 + 1e-12)
        B = np.clip(B, 0.0, 1.0)
        w_used = (1 - B) * w_r + B * w_pool
        if guard:
            pull = w_used - w_r
            cap = 2.0 * se
            w_used = w_r + np.clip(pull, -cap, cap)
            bind = float(np.mean(np.abs(pull) > cap + 1e-12))
        else:
            bind = 0.0
        out[reg] = (w_used, b_r, float(np.mean(B)), bind)
    return out, mu, sd, tau2

# ================================================================ (a) UCB / OLS log-multiplier
def ols_fit(train_cases):
    """OLS log-multiplier on standardised X21. Returns (beta, mu, sd,
    sigma_pooled, XtX_inv, sigma_by_regime)."""
    X = np.vstack([DS[c]['X21'] for c in train_cases])
    y = np.concatenate([DS[c]['ym'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    Xd = np.hstack([Xs, np.ones((len(Xs), 1))])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    n, d = Xd.shape
    sigma = float(np.sqrt(np.sum(resid ** 2) / max(n - d, 1)))
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    # per-regime residual SD (sensitivity check; brief's noise warning)
    sig_reg = {}
    off = 0
    for c in train_cases:
        nc = len(DS[c]['y'])
        r = resid[off:off + nc]
        reg = kind_of(DS[c]['pf'])
        sig_reg.setdefault(reg, []).append(r)
        off += nc
    sigma_reg = {r: float(np.sqrt(np.sum(np.concatenate(v) ** 2) /
                                   max(sum(len(x) for x in v) - 1, 1)))
                 for r, v in sig_reg.items()}
    return beta, mu, sd, sigma, XtX_inv, sigma_reg

def ucb_scores(cid, train_cases, k, sigma_mode='pooled'):
    """score = mean + k * sigma * sqrt(1 + leverage). sigma_mode:
    'pooled' (one sigma for all games) or 'regime' (sigma of the test
    case's regime, from training residuals). k=0 -> pure OLS-mean rank."""
    beta, mu, sd, sigma, XtX_inv, sigma_reg = ols_fit(train_cases)
    d = DS[cid]
    Xs = (d['X21'] - mu) / sd
    Xd = np.hstack([Xs, np.ones((len(Xs), 1))])
    mean = Xd @ beta
    lev = np.einsum('ij,jk,ik->i', Xd, XtX_inv, Xd)
    lev = np.maximum(lev, 0.0)
    sig = sigma if sigma_mode == 'pooled' else sigma_reg.get(kind_of(d['pf']), sigma)
    s = mean + k * sig * np.sqrt(1.0 + lev)
    return {i: float(v) for i, v in zip(d['ids'], s)}, sigma, sigma_reg

# ================================================================ (d) excess growth (d2 reference)
def d2_drift_ref(train_cases):
    """Training-only drift reference by day index: median over training
    cases of that case's in-snapshot drift[t] and sd[t]."""
    dr = np.median([DS[c]['drift'] for c in train_cases], axis=0)
    sdr = np.median([DS[c]['sd'] for c in train_cases], axis=0)
    return dr, sdr

def excess_d2(cid, train_cases):
    dr, sdr = d2_drift_ref(train_cases)
    d = DS[cid]
    return np.array([excess_feats(g, dr, sdr) for g in d['games']], float)

EXC_NAMES = ['exc_cum', 'exc_l3', 'exc_z', 'exc_cum_mean', 'exc_l3_mean']

def exc_smap(cid, train_cases, feat_idx, mode):
    """id -> excess feature value. mode 'd1' (in-snapshot drift) or
    'd2' (training-only drift reference)."""
    d = DS[cid]
    if mode == 'd1':
        vals = d['exc_d1'][:, feat_idx]
    else:
        vals = excess_d2(cid, train_cases)[:, feat_idx]
    return {i: float(v) for i, v in zip(d['ids'], vals)}

# ================================================================ RUN
