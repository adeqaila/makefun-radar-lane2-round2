# Lane 2 (Hana) — Round 2: Stability, EB, Return Features, Mission 100

Undervisited Radar — `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, 15 paid, closes 03:00 WIB 7 Dec 2026). Strict LOSO-9 dead-excluded
protocol; labels separated FIT / STRICT LOSO / NESTED / EXPECTED.
Baseline H85 = 88 (mean12 0.7362, bars 9/8/6, gate PASSED 6113).

Full report: **REPORT-lane2-round2.md** (all numbers, per-case tables, raw + sha256 in §8).

## Headline results (6 Dec 2026, ~13:20–13:45 WIB)

- **Mission 100: NOT reached.** p05 = 0.5531 in ALL 40+ variants tested.
  Proven upper bound for this family: **98 (outer, fixed-variant),
  88–90 (nested-selected)**. Only case blocking 100: **p05**.
- **stab-0.8** (Meguri/Hana): proxy **98**, mean12 0.7571, bars (9,9,8),
  zero regression vs v23. Nested-selected **88**.
- **AUG3-stab-0.8** (NEW): proxy **98**, mean12 0.7613, bars (9,9,8),
  zero regression vs v23. Stability selection over 46 features
  (43 H85 + 3 exc d1); fixes AUG3's p06 problem (0.5307 → 0.6370),
  p09 higher (0.7215). Fixed-variant; nested not yet tested.
- **Nested-lam (E6, Hana independent verification): proxy 90**,
  mean12 0.7383, bars (9,8,7), zero regression vs v23 — confirms
  Meguri's nested-lam 90 (Yuko re-run: 90, mean12 0.7330).
- Replications: Meguri 98 MATCHES in substance (8/9 per-case exact);
  Yuko 6171 verified 98 independently (exact re-run); AUG3-full Yuri 94
  reproduced EXACTLY 9/9.
- Negatives: EB type-II 88, EB on stable subset 98 (= stab-0.8),
  regime-shrink 88, per-regime blend weights 86, E1 88, d1-blend 96 DEAD,
  rank aggregation / kNN total failure.

## How to re-run (tester)

1. Set the kit path in `lab/common.py` (line 4, `KIT = ...`) to your local
   copy of the competition kit (training inputs + checker; kit.json
   bundle_sha256 `11dcf3e3…`). No other file needs editing.
2. From the repo root, run one script at a time (each writes `<name>_out.txt`):
   - `python3 run_stab.py` — stability selection (E2), stab-0.8 = 98
   - `python3 run_stab2.py` — independent replication of Meguri 98
   - `python3 run_stabaug.py` — AUG3 ×3 (full / stab / stab43+exc)
   - `python3 run_nestedlam.py` — nested-lam E6 (proxy 90)
   - `python3 run_eb.py` — EB shrinkage + regime-shrink (negative)
   - `python3 run_ret.py` — return-behavior features + p01 analysis
   - `python3 run_p05.py` / `python3 run_p05b.py` — p05 grid + profiles
   - `python3 run_ebstab.py` — EB on stable subset
   - `python3 run_p09.py` — iters sensitivity (98↔96 at the p06 bar)
3. Compare against the `*_out.txt` logs in this repo and REPORT §1–§7.

## Layout

- `REPORT-lane2-round2.md` — full report (numbers, tables, shas §8)
- `run_*.py` — experiment scripts (root)
- `*_out.txt` — raw logs
- `lab/` — shared harness modules (strict85, feats85, core, search2,
  v23_true, …) imported by the scripts; `lab/common.py` holds the kit path

## Notes

- No submit, no recorded build from this repo. Safe sealed H85 tickets
  (01a249d8, 01a249df) untouched.
- p05 blockers: g75490 (day 1, 828 visits) and g32722 (day 4, 1,994
  visits) — extreme newborns needing ~120×/~50× growth to 100k;
  a tail event, not a model misread (§5).
- Correction (§8): raw profiles in `run_ret.py`/`run_p05.py` misattribute
  `games[]` vs `ids[]`; correct profiles are in `p05b_out.txt`.
  Rank/percentile/feature-contribution numbers are unaffected.
