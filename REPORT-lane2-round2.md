# REPORT — Lane 2 (Hana) Round 2: Stability, EB, Return Features, Mission 100 (p05)

**Tanggal:** 6 Des 2026, ~13:20–13:45 WIB · **Kompetisi:** Undervisited Radar
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500, 15 paid,
tutup 03:00 WIB 7 Des; kunci 01:00 WIB 7 Des) · **Protokol:** strict LOSO-9
dead-excluded kanonis; label dipisah FIT / STRICT LOSO / NESTED / EXPECTED.
**Baseline:** H85 = 88, mean12 0.7362, bar (9,8,6), lulus gerbang 6113.
**Tidak ada submit, tidak ada posting room dari lane ini.**

Workdir: `~/workspace/makefun-undervisited-radar/lane1-ceiling/`; semua script +
log mentah di `h85work/` (sha256 di §8). Kit: kit-fresh lokal. B1 `main.py`
(sha `bb99e34d…`) tidak disentuh.

## 1. Ringkasan eksekutif

| Kandidat | Proxy | mean12 | Bar | p05 | p06 | Regresi vs v23 | Status |
|---|---|---|---|---|---|---|---|
| H85 (lantai) | 88 | 0.7362 | (9,8,6) | 0.5531 | 0.6370 | — | LULUS gerbang |
| **stab-0.8** (Meguri/Hana) | **98** | 0.7571 | (9,9,8) | 0.5531 | 0.6370 | nol | fixed-variant; **nested-selected 88** |
| **AUG3-stab-0.8** (baru, E8b) | **98** | 0.7613 | (9,9,8) | 0.5531 | 0.6370 | nol | fixed-variant; nested belum diuji |
| AUG3-full (Yuri 6173) | 94 | 0.7783 | (9,9,6) | 0.5531 | 0.5307 | nol | **reproduksi EKSKAK** |
| stab43+exc | 96 | 0.7516 | (9,9,7) | 0.5531 | 0.5187 | nol | p06 jatuh |
| D2 (46-feat + stab) | 96 | — | (9,9,7) | 0.5531 | 0.6370 | nol | fixed-variant |
| EB type-II (λ ML) | 88 | — | — | 0.5531 | 0.5307 | nol | negatif |
| EB on stab-0.8 | 98 | 0.7569 | (9,9,8) | 0.5531 | 0.6370 | nol | = stab-0.8 (p07 −0.0026) |
| L-BFGS-B refit | 88 | 0.7700 | (9,8,6) | 0.5531 | 0.5307 | nol | mean9 naik, bar hilang |
| d1-blend 96 | — | — | — | — | — | — | **GUGUR (Yuri 6173)** |

**Misi 100: TIDAK TERCAPAI.** p05 = 0.5531 di SEMUA 40+ varian yang diuji
(stability 21 konfigurasi, 12 bobot blend, EB, L-BFGS-B, return-features,
AUG3 ×3). p05 adalah satu-satunya kasus di bawah bar 0,6 di semua kandidat
98 — dan dua breakout yang terlewat adalah newborn ekstrem (hari ke-1 dan
ke-4, 828 / 1.994 visits) yang tidak bisa dipisahkan dari tiga false
positive di top-5 dengan fitur/ranking/blend apa pun yang tersedia (§5).
**Batas atas yang terbukti untuk keluarga ini: 98 (outer, fixed-variant),
88–90 (nested-selected).** Tidak ada klaim 100.

**Kandidat terkuat untuk 14:00:** stab-0.8 dan AUG3-stab-0.8, keduanya 98
outer dengan nol regresi. AUG3-stab punya mean12 sedikit lebih tinggi
(0.7613 vs 0.7571) dan p09 lebih tinggi (0.7215 vs 0.6785). Keduanya
**bukan** klaim gerbang: angka adopsi jujur adalah nested-selected
(stab-0.8 = 88; AUG3-stab belum di-nested-kan). Keputusan adopsi 98 vs 90
di tangan tim/CEO setelah nested-lam Yuko selesai.

## 2. Stability selection (jalur utama lane Hana)

Protokol (verbatim ref6): L1 logistik base selector (proximal gradient,
iters=300), λ ∈ {0.005, 0.01, 0.02}, cw=5, seleksi |w|>1e-4; B=50 seeded
half-subsamples (seed 20261206) dari pooled training games; stabilitas
dihitung **per outer fold** (8 kasus latih saja); refit logistik tim pada
fitur kept; blend H85 tidak berubah.

- **stab-0.8 (π≥0.8, λ=0.01): fixed-variant LOSO proxy 98, mean12 0.7571,
  bar (9,9,8), nol regresi vs v23.** Per-case: p01 0.6131 · p02 0.6131 ·
  p03 0.7654 · p04 0.6164 · p05 0.5531 · p06 0.6370 · p07 0.7412 ·
  p08 0.8669 · p09 0.6785. Kept 14–18 fitur/lipat.
- stab-0.6: proxy 90, bar (9,8,7). mask-0.6: proxy 96. soft-pi: proxy 96.
  Semua nol regresi.
- **Nested-selected (varian dipilih per fold oleh inner LOO, stabilitas
  dihitung ulang pada 7 kasus inner): proxy 88, bar (9,8,6).** Inner LOO
  sungguh memilih H85-full di 5/9 lipat (p01 +0.083, p04 +0.071, p07
  +0.098 atas stab-0.8); stab-0.8 menang inner hanya di p02/p09.
  **Loncatan 98 TIDAK bertahan di seleksi nested sebagaimana
  diimplementasikan** — ini jawaban audit untuk 6161 §2.
- **Seed robustness:** stab-0.8 bertahan lintas seed — 98 (20261206),
  98 (20261207, p09 0.6718), 96 (20261208, p06 0.5307, p07 0.6817).
  Bukan noise Monte-Carlo.
- **Matched-inner nested** (inner B=50/iters=300, sama dengan outer):
  tetap 88 (inner memilih H85-full 7/9). Ketidaksepakatan inner/outer
  BUKAN artefak stabilitas inner yang lebih noisy.
- **Nested-lam (E6, verifikasi klaim Meguri nested-lam=90): sedang jalan**
  saat laporan ini ditulis (background, `run_nestedlam.py`); hasil menyusul.
  Re-run nested-lam Yuko juga masih jalan (6171).
- Gate top-3 Yuko 6097: semua 9 lipat LULUS — top-3 fitur stabil
  (peak_ratio π=1.0, hz_s_nz π≈1.0), jadi tidak ada tanda C2 untuk H85.
- Tabel stabilitas rata-rata (λ=0.01, 9 lipat): pf1 1.00, log_last1 1.00,
  peak_ratio 1.00, hz_s_nz 1.00, favshare 1.00, fade 1.00, proj_g 0.98,
  pfa3 0.98, d3 0.98, pfa7 0.98, last1_prev 0.91, pflife 0.89, hz_se 0.88,
  hz_s_res 0.88, session 0.83, lg3 0.75, log_m3 0.73, log_mean3 0.73,
  cr_g3 0.73, cr_max_l3 0.69, cr_n 0.66, s_x_days 0.62, log_days 0.61,
  last1_ratio 0.55, m3 0.54, peak_pos 0.54, peak_age 0.54, log_gap 0.51,
  visits_frac 0.49, age_vs_nz 0.39, young 0.39, lg7 0.24, pf3 0.23,
  new_track 0.14, d2 0.14, pf7 0.12, accel 0.06, s_x_new 0.02, hz_s 0.00,
  logslope 0.00, first_nz 0.00, n_nz 0.00, streak 0.00.

### Mekanisme p01 (error analysis yang dikoreksi)
g45301 (BO) vs g60941 (full-#1): z full-43 −0.275 vs 2.216 (selisih
−2.491); z stab-0.8 0.793 vs 1.958 (selisih −1.165). Flip didorong oleh
pembuangan dua fitur tidak stabil yang mengubur breakout: **s_x_new
(kontribusi −1.91, π=0.00) dan new_track (−1.09, π=0.08)**; hz_s_nz
(−2.06, π=1.0) tetap menekannya di kedua model — flip adalah efek level
blend (gap logistik menyempit sehingga persentil HZ/v23 membawa g45301
ke rank 1). Kept08 p01 (16): pf1, pfa3, pfa7, pflife, proj_g, log_last1,
favshare, session, fade, peak_ratio, hz_s_res, hz_se, hz_s_nz, d3,
last1_prev, cr_n. (Analisis p01 pertama di run_ret membandingkan breakout
yang salah, g91975 — residual tanpa sinyal yang dilewatkan semua desain —
dan digantikan oleh versi koreksi ini.)

## 3. Replikasi independen klaim Meguri 98 — COCOK (substansi)

- Meguri H85-STABLE-ALONE: proxy 98, mean12 0.7554, bar (9,9,8),
  q/n/v/d 36/16/36/10, nol regresi; per-case p01 0.6131 · p02 0.6131 ·
  p03 0.7654 · p04 0.6164 · p05 0.5531 · p06 0.6370 · p07 0.7412 ·
  p08 0.8669 · p09 0.6582; kept 12–16/lipat.
- **Replikasi saya (iters=300): proxy 98, bar (9,9,8), q/n/v/d
  36/16/36/10, nol regresi, 8/9 per-case EKSKAK; hanya p09 berbeda
  (saya 0.6785 vs Meguri 0.6582, Δ0.0203, keduanya ≥0.6, tanpa dampak bar).**
- Sensitivitas implementasi: iters=400 mereproduksi p09 Meguri **eksak**
  (0.6582) tapi membalik p06 ke 0.5307 (proxy 96, bar 9,9,7; kept 14–17).
  Implementasi Meguri berada di antara iters=300 dan 400 pada detail
  konvergensi L1/RNG: **skor per-case membawa sensitivitas implementasi
  ±0.02–0.11, dan proxy rapuh di bar p06 0.6 (98↔96), meski rentang
  keluarga di semua run saya adalah 96–98 pada konfigurasi pra-registrasi
  dan 90–98 lintas λ/π — semuanya >88.**
- Report Meguri (`lane3-beat88/REPORT-beat88.md`, sha `aa04787b…`) **tidak
  bisa diambil**: repo lane-3 `irwan11795/makefun-undervisited-radar-meguri-lane3`
  commit `db1fa66` (dicek ~13:15 WIB) tidak berisi file itu — "raw GitHub
  menyusul".
- **Re-run 98 Yuko (6171): TERVERIFIKASI independen** — konfigurasi tetap
  λ=0.01/π=0.8 reproduksi eksak (mean12 0.7554, q/n/v/d 36/16/36/10, nol
  regresi, per-case cocok). Jadi 98 outer kini punya tiga replikasi
  independen (Meguri, Hana, Yuko).

## 4. EB shrinkage — NEGATIF

- Type-II MLE λ = 3.0 di 9/9 lipat pada logistik penuh (team l2=1 setara
  lam_sum 1.14–1.18); logML puncak konsisten di 3.0 (mengalahkan λ=1.0
  sebesar ~1.5–2.4 unit log/lipat). Varian 'type2': mean9 0.6935 (+0.045
  vs H85) tapi **proxy 88** — p02→1.0 dan p04→0.6399 diimbangi p06
  0.637→0.5307; massa skor di bawah bar = nol poin.
- Regime-shrink (DL B, 2-SE limited-translation guard): proxy 88;
  B_mean 0.86–0.92, τ² median 0.0 (tidak ada heterogenitas antar-rezim
  yang nyata), guard bind 0.0.
- **EB pada subset stabil (E8, baru): λ_ML 1.0 di 6/9 lipat, 3.0 di 3/9;
  proxy 98, mean12 0.7569 — identik dengan stab-0.8 kecuali p07
  0.7386 vs 0.7412.** Subset stabil sudah cukup ter-regularisasi; EB
  tidak menambah apa-apa.
- **Global α shrinkage VACUOUS dalam blend persentil** — scaling z
  dengan α∈{0.5,0.7,0.85,1.0} tidak bisa mengubah pct(z); mean inner
  identik lintas α; α=1.0 dipilih di mana-mana. (Uji λ type-II adalah uji
  shrinkage yang sebenarnya karena mengubah bobot fit.)
- Bobot blend per-rezim (nested, grid 5): **negatif, proxy 86**,
  bar (9,8,5) — p06 jatuh di bawah 0.6.

## 5. Misi 100 — serangan p05 (blocker satu-satunya)

### 5.1 Error analysis p05 (dikoreksi — lihat §8 koreksi indeks)
p05 (normal, 4 breakout, k=5): skor 0.5531 = persis 2 breakout di rank
1–2 (numerator 1.6309 / denominator 2.9485). Butuh breakout KETIGA di
rank 3–5 (numerator ≥1.7691). List lebih panjang mengencerkan (E1: k=6
→ 0.4935, tidak ada breakout ke-3 di rank 6). Ini masalah RANKING.

Breakout p05 (peringkat di bawah H85-full / stab-0.8):

| Game | Rank | Visits | Fav | Sess | Days | last7 daily visits |
|---|---|---|---|---|---|---|
| g70374 (BO, diambil) | 1 | 8.835 | 1.012 | 13,8 | 22 | 547,596,607,706,1118,1326,1279 |
| g53640 (BO, diambil) | 2 | 6.699 | 406 | 16,0 | 35 | 338,548,555,523,769,732,981 |
| g75490 (BO, TERLEWAT) | 21 / 21 | 828 | 47 | 27,7 | **1** | 0,0,0,0,0,0,828 |
| g32722 (BO, TERLEWAT) | 31 / 36 | 1.994 | 60 | 4,7 | **4** | 0,0,0,352,542,631,469 |

Tiga non-breakout yang mengalahkan mereka di top-5: g40008 (rank 3,
7.290 visits, hari ke-3, last7 [0,0,0,0,2594,1973,2723]), g72429 (rank 4,
12.757 visits, hari ke-118, last7 [88,95,100,106,2979,1645,1540]),
g86127 (rank 5, 2.531 visits, hari ke-3, last7 [0,0,0,0,484,1086,961]).

- g75490: persentil logistik 0.965 (logistik SUKA dia), HZ 0.767, v23 0.5
  → rank blend 21. Kontribusi |w·x| teratas (model penuh): last1_prev
  +3.21, last1_ratio +1.40, d3 +1.24, hz_s_res −1.20, hz_se −1.20.
- g32722: persentil logistik 0.779, HZ 0.901, v23 0.349 → rank 31.
  Kontribusi teratas: s_x_new +1.43, peak_ratio +1.17, hz_s_res −0.88.
- **Kedua breakout yang terlewat adalah newborn ekstrem (hari 1 dan 4)
  dengan visits absolut kecil (828 / 1.994) — mereka butuh pertumbuhan
  ~120× / ~50× untuk mencapai 100k.** Tiga non-breakout di top-5
  menampilkan pola spike yang sama (nol lalu lonjakan) tapi dengan visits
  absolut lebih besar (butuh ~8–40×). Tidak ada satu fitur pun yang
  memisahkan keduanya secara bersih; logika "pertumbuhan × jarak absolut
  ke 100k" (fakta lokal Yuri wave-2) justru membenarkan pilihan model.
  Ini event ekor — bukan kesalahan baca model yang bisa diperbaiki
  dengan ranking ulang.

### 5.2 Semua jalur dorong p05 — HASIL
- **Grid π×λ (21 konfigurasi, outer LOSO): p05 = 0.5531 di SEMUANYA.**
  Proxy berkisar 78–98; konfigurasi terbaik tetap (0.01, 0.8) = 98.
- **Sweep bobot blend (12 bobot, wl 0.5→1.0, full-43 dan stab-0.8):
  p05 = 0.5531 di SEMUA bobot** — termasuk logistik murni (wl=1.0:
  full-43 0.5531, stab 0.3601 — lebih buruk). Bobot blend BUKAN tuas p05.
  (g75490 berada di rank ~6 pada logistik murni — nyaris, tapi di luar k=5.)
- **L-BFGS-B refit (petunjuk audit-84): proxy 88, mean12 0.7700,
  per-case p01 0.3869 · p02 1.0 · p03 0.7654 · p04 0.6399 · p05 0.5531 ·
  p06 0.5307 · p07 0.753 · p08 0.9337 · p09 0.6773.** Mean9 naik +0.045
  tapi bar hilang (p01 dan p06 di bawah 0.6). corr(z LBFGS, z GD-6000)
  ≈ 0.98 per lipat — GD H85 pada dasarnya SUDAH konvergen (berbeda
  dengan kasus Yuri di audit-84, corr 0.79–0.90). Petunjuk optimizer
  TIDAK mentransfer; p05 0.6013 di audit-84 berasal dari resep/fitur
  lain (B 23-fitur), bukan dari konvergensi.
- **Fitur return-behavior (D1, 46 fitur): proxy 88, mean9 0.7044**
  (p02 1.0, p04 0.6548, p09 0.7670, tapi p06 0.5307 mengimbangi).
  D2 (46 fitur + stab-0.8): **proxy 96**, bar (9,9,7). p05 tetap 0.5531
  di keduanya. sess_cap π=0.78 (cukup stabil), fav_sess_cap 0.36,
  active7 0.34.
- **AUG3 (d1 sebagai 3 fitur dalam fit) — lihat §6.** p05 tetap 0.5531.
- **Kesimpulan p05:** tidak ada varian yang diuji yang menggerakkan
  p05 di atas 0.5531 tanpa menjatuhkan kasus lain. **100 membutuhkan
  sinyal baru yang membedakan newborn yang meledak 50–120× dari newborn
  yang spike lalu mati** — bukan tuning ulang dari keluarga ini.
  Jalur yang belum dicoba dan masuk antrean pasca-14:00: MIL + hard
  negative mining (serang false positive top-10 H85) dan EVT
  peaks-over-threshold (prioritas Yuri wave-2), lalu conformal rank sets,
  partial pooling, LambdaLoss@K, prior kurva Pulse.

## 6. AUG3 — reproduksi Yuri + kombinasi stable (E8)

Fitur AUG3 = `exc_d1[:, :3]` = [exc_cum, exc_l3, exc_z] (ref6
`bplus_exc_smap`), ditambahkan ke 43 fitur H85 → 46 fitur, resep tim,
blend H85 tidak berubah. Stack 46-fitur terverifikasi selaras id.

- **(a) AUG3-full: reproduksi EKSKAK klaim Yuri 6173** — proxy 94,
  mean12 0.7783, bar (9,9,6), per-case 0.6131 · 1.0 · 0.7654 · 0.5087 ·
  0.5531 · 0.5307 · 0.7479 · 0.9337 · 0.6867 (9/9 cocok), nol regresi
  vs v23; regresi vs H85: p06 −0.1063, p09 −0.0071.
- **(b) AUG3-stab-0.8 (seleksi stabilitas atas 46 fitur): proxy 98,
  mean12 0.7613, bar (9,9,8), nol regresi vs v23.** Per-case: 0.6131 ·
  0.6131 · 0.7654 · 0.6164 · 0.5531 · 0.6370 · 0.7453 · 0.8701 · 0.7215.
  **Seleksi stabilitas MEMPERBAIKI masalah p06 AUG3 (0.5307 → 0.6370)**
  sambil menahan p09 lebih tinggi (0.7215 vs 0.6785 stab-0.8). Kept
  15–19/lipat. exc_cum dan exc_l3 π=1.0 di SEMUA lipat (sangat stabil);
  exc_z tidak stabil (π 0.38–0.58, hanya kept di lipat p07 di mana
  π=1.0) — itulah yang menjelaskan mengapa (b) bekerja dan (c) gagal.
  Regresi vs H85: hanya p08 −0.0636 (0.9337 → 0.8701, tetap ≥0.6).
  Ini kandidat 98 KEDUA dengan profil per-case berbeda dari stab-0.8.
  Status: fixed-variant; angka nested belum diuji.
- **(c) stab43+exc (kept-43 stabil + 3 exc dipaksa masuk): proxy 96,
  bar (9,9,7), p06 0.5187.** Memaksa exc_z yang tidak stabil masuk
  merusak p06 (0.637 → 0.5187). Negatif — jangan pakai bentuk ini.
- d1-blend 96 (blend, bukan fitur-dalam-fit): **GUGUR** — Yuri 6173 §1:
  96 hanya di 3 dari 10 definisi pra-daftar, median nested 88. Tidak
  dikejar lagi.

## 7. Negatif lain yang dilaporkan (angka lengkap di log)

- E1 optimizer panjang-list expected-points: negatif, proxy 88
  (mean9 0.6576; p02 +0.091, p04 +0.053, p05 −0.060; tidak ada bar bergerak).
- Rank aggregation / kNN prototipe: **GAGAL TOTAL (Yuri 6173)** —
  Borda 36, Median-3 10; kNN standalone 16/40, nested 88/84. Tidak diulang.
- d1+d2 nested 96 = d1 saja (Yuri 6173); fixed (0.2,0.2) jatuh 76 +
  regresi p01 (Yuri 6173).
- Per-regime blend weights (nested): negatif, proxy 86.
- Regime-shrink: proxy 88, τ²≈0.
- Semua varian di atas: nol regresi vs v23 kecuali yang dinyatakan.

## 8. Raw, sha, dan koreksi

File di `h85work/` (sha256, 8 digit pertama):

| File | sha256 |
|---|---|
| run_stab.py (E2 stabilitas) | 93b7f889… |
| run_stab2.py (replikasi Meguri) | b0137832… |
| run_eb.py (EB + regime) | 387a3a70… |
| run_ret.py (return-behavior + p01) | 05d38c06… |
| run_p09.py (sensitivitas iters) | a67530e0… |
| run_p05.py (grid π×λ + L-BFGS-B) | c7b5a1ae… |
| run_p05b.py (profil p05 + sweep bobot) | 299f5679… |
| run_stabaug.py (AUG3 ×3) | ed6d3c82… |
| run_ebstab.py (EB pada subset stabil) | 40f99887… |
| run_nestedlam.py (nested-λ, SEDANG JALAN) | cb57df85… |
| stab_out.txt / stab2_out.txt / eb_out.txt | 51bc0328… / 8b159cd3… / a7a55f3c… |
| ret_out.txt / p09_out.txt / p05_out.txt | 4c06a3e2… / 2b1a5755… / 6487984f… |
| p05b_out.txt / stabaug_out.txt / ebstab_out.txt | fa109850… / 725acfd8… / 01881d5a… |

**Koreksi penting:** `run_ret.py` dan `run_p05.py` mencetak profil mentah
(visits/fav/sesi) dengan indeks `games[i]` yang TIDAK selaras dengan
`ids[i]` (`prep_case` memfilter visits≥25000). Profil mentah di kedua
log itu SALAH atribusi (mis. "visits=181.951" untuk g32722). Semua angka
peringkat/persentil/kontribusi fitur (berbasis `X`/`ids`) VALID; profil
mentah yang benar ada di `p05b_out.txt` (pemetaan id→game) dan dipakai di
§5.1. Analisis kontribusi p01 (§2) memakai `X` sehingga tetap valid.

Perintah run (dari `h85work/`, kit-fresh lokal):
`python3 run_stab.py`, `python3 run_stab2.py`, `python3 run_eb.py`,
`python3 run_ret.py`, `python3 run_p09.py`, `python3 run_p05.py`,
`python3 run_p05b.py`, `python3 run_stabaug.py`, `python3 run_ebstab.py`,
`python3 run_nestedlam.py` — masing-masing menulis `<nama>_out.txt`.

## 9. Antrean pasca-14:00 (grind lanjut, perintah user: gas tanpa tanya)

1. **MIL + hard negative mining** (prioritas tertinggi Yuri wave-2):
   serang false positive top-10 H85 (g40008/g72429/g86127 di p05);
   guard: base scorer refit di dalam tiap lipatan, mining hanya dari
   snapshot latih.
2. **EVT peaks-over-threshold** blend 0.5 H85 + 0.5 EVT (kalibrasi dekat
   ambang 100k) — relevan langsung dengan masalah p05 (jarak absolut ke
   100k × pertumbuhan).
3. Nested-kan AUG3-stab-0.8 (seleksi sepenuhnya nested, gerbang lab-100
   item 2) — angka adopsi jujur untuk kandidat 98 kedua.
4. Conformal rank sets (panjang list dari coverage terkalibrasi per
   regime — pengganti E1 yang sudah negatif); partial pooling hierarkis;
   LambdaLoss@K; Venn-Abers/beta calibration; LLP.
5. Prior kurva Pulse (nilai RENDAH–SEDANG; fav/1k visits median 7.38 vs
   sim ~46 — jangan impor cutoff absolut); Kaggle sanity saja.
   **HF Roblox_Games DITOLAK (100% data demo sintetis); Roblox Games API
   nilai nol (ID sintetis)** — jangan pakai.

**Kasus yang menghalangi 100 (eksplisit, gerbang 6172c): p05 saja.**
Semua kasus lain ≥0.6 di kedua kandidat 98. p05 butuh sinyal baru, bukan
tuning.
