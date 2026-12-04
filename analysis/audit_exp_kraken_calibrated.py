# -*- coding: utf-8 -*-
"""audit_exp_kraken_calibrated.py — scores the row "KRAKEN, calibrated water depth" from the OFFICIAL track files
of h_E1_kraken_baseline_exp.py (folder experimental/test_results_exp/exp_KRAKEN_*<tag>*), with the test names of the manuscript:
  T1 = the whole receding leg of S5 (column T1 of h_leg_eval_exp.py); T2 = event S59 (column T3 of h_leg_eval_exp.py).
Uses exactly the functions of experimental/h_leg_eval_exp.py (source range src25, 30-snapshot windows, leg guard, B1/B2,
block bootstrap of 120 windows). Networks: the 12 n504 folders (three seeds) in experimental/test_results_exp. numpy only.
  python -X utf8 -u analysis/audit_exp_kraken_calibrated.py [tag = adiaD204s0-0p02_src25appn504]
Output: analysis/result_exp_kraken_calibrated[_<tag if not the default>].txt
"""
import os, sys
import numpy as np

AUD = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(AUD); NEW = os.path.join(ROOT, "experimental")
DEF = "adiaD204s0-0p02_src25appn504"
TAG = sys.argv[1] if len(sys.argv) > 1 else DEF
sys.argv = sys.argv[:1]
sys.path.insert(0, NEW)
import h_leg_eval_exp as H   # noqa: E402
OUT = []


def P(s=""):
    OUT.append(s)
    try: print(s, flush=True)
    except UnicodeEncodeError: print(s.encode("ascii", "replace").decode(), flush=True)


def ci(x, B=120, nb=4000, seed=2026):
    return H.block_ci(np.asarray(x, float), B, nb, np.random.default_rng(seed))


E = {ev: H.load_event(ev, "src25") for ev in ("s5", "s59")}
DS = os.path.join(NEW, "dataset_Swellex-96_exp_train", "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_dr110m_vla21of21_src25_max_abs_n504.npz")
D = np.load(DS, allow_pickle=True); lib_idx = D["idx_train_snap"].astype(int); lab = np.unique(np.asarray(D["vla_subset"], dtype=int))
vla = np.load(os.path.join(H.STFT, "stft_raw_s5.npz"), allow_pickle=True)["vla_depths_m"].astype(float)
lib = H.baselines(E["s5"], {"vla": vla}, lib_idx, lab)
H.RES = os.path.join(NEW, "test_results_exp"); KG = H.kraken_groups([TAG])
H.RES = os.path.join(NEW, "test_results_exp"); PG = [g for g in H.pinn_groups([["n504", "approach_src25"]]) if not g["ep"]]
TESTS = (("T1", "s5", "retreat", 900.0, 3500.0), ("T2", "s59", "all", 900.0, 3500.0))
ELS, ATAG = np.arange(21), "21vla"
NICE = {"WNI#λ1e8": "WNI-PINN", "SIREN": "SIREN-PINN", "OceanPINN": "OceanPINN", "WNI#λ0": "WNI-PINN, λ = 0"}

P(f"KRAKEN, CALIBRATED WATER DEPTH — scored from the official track files; folder tag: {TAG}")
P(f"  T1 = the whole receding leg of S5 ({int(H.test_mask(E['s5'], 'retreat', 900.0, 3500.0).sum())} windows); T2 = S59 ({int(H.test_mask(E['s59'], 'all', 900.0, 3500.0).sum())} windows); 21-element array")
P(f"  labels: {len(lib_idx)} snapshots × {len(lab)} elements ({os.path.basename(DS)})")
for g in KG: P(f"  {g['label']}: {len(g['dirs'])} folders")
for g in PG: P(f"  {g['label']} [{g['short']}]: {len(g['dirs'])} folders, seeds {', '.join(g['seeds'])}")
if not KG:
    P("  NO KRAKEN folder matches the tag — the run has not been made or the tag differs."); sys.exit(1)

for dmode, dtag in H.DEPTHS:
    crit = "known z_s: |ΔR| ≤ 55 m" if dmode == "fixed" else "z_s search: P_exp (|ΔR| ≤ 55 m and |Δz_s| ≤ 5 m)"
    P(f"\n=== {crit} ===")
    ests = {ev: (H.baseline_estimates(E[ev], lib, ELS) if dmode == "fixed" else {}) for ev in ("s5", "s59")}
    cell, info = {}, {}
    meth = []
    for g in KG + PG:
        per = {}
        for ev in ("s5", "s59"):
            R, Z = H.collect(g, E[ev], ev, dtag, ATAG)
            if R is not None: per[ev] = (H.success(E[ev], R, Z, dmode), R, Z)
        if per: meth.append((NICE.get(g["short"], g["short"]), per))
    for name in ("B1", "B2"):
        per = {}
        for ev in ("s5", "s59"):
            if name in ests[ev]:
                R = ests[ev][name][None, :]; per[ev] = (H.success(E[ev], R, np.full_like(R, H.ZS_TRUE), dmode), R, np.full_like(R, H.ZS_TRUE))
        if per: meth.append((name, per))
    P(f"  {'method':24s}" + "".join(f"{tn + ' % [95 % CI]':>30s}{'median ΔR (m)':>18s}" for tn, *_ in TESTS))
    for name, per in meth:
        s = f"  {name:24s}"
        for tn, ev, leg, lo, hi in TESTS:
            if ev not in per: s += f"{'—':>30s}{'':>18s}"; continue
            (ok, dR), R, Z = per[ev]; m = H.test_mask(E[ev], leg, lo, hi)
            rates = 100 * np.nanmean(ok[:, m], axis=1); pw = np.nanmean(ok[:, m], axis=0); c = ci(pw[np.isfinite(pw)])
            cell[(name, tn)] = pw
            txt = f"{rates.mean():.1f}" + (f" ± {rates.std(ddof=1):.1f}" if len(rates) > 1 else "") + f" [{100 * c[0]:.0f}; {100 * c[1]:.0f}]"
            s += f"{txt:>30s}{np.nanmedian((R - E[ev]['r_true'][None, :])[:, m]):>+18.0f}"
            if name.startswith("KRAKEN") and dmode == "scan":
                info[(name, tn)] = (100 * np.nanmean(np.abs(Z[:, m] - H.ZS_TRUE) > H.TOL_Z + 1e-6), float(np.nanmean(np.abs(Z[:, m] - H.ZS_TRUE))))
        P(s)
    for (name, tn), (zb, mz) in info.items(): P(f"    {name}, {tn}: depth estimate off by more than 5 m in {zb:.1f} % of the windows; mean |Δz_s| = {mz:.1f} m")
    P("  Paired differences, % points [95 % block-bootstrap CI]: (replica) − (calibrated KRAKEN)")
    for kn in [n for n, _ in meth if n.startswith("KRAKEN")]:
        for name, _ in meth:
            if name.startswith("KRAKEN"): continue
            s = f"    {name + ' − ' + kn:42s}"
            for tn, *_ in TESTS:
                if (name, tn) in cell and (kn, tn) in cell:
                    d = cell[(name, tn)] - cell[(kn, tn)]; d = d[np.isfinite(d)]; c = ci(d)
                    s += f"{tn}: {100 * d.mean():+.1f} [{100 * c[0]:+.0f}; {100 * c[1]:+.0f}]".rjust(30)
            P(s)
    if dmode == "fixed":
        P("  KRAKEN per range band on T1 (% / median ΔR, m):")
        ev = "s5"; m1 = H.test_mask(E[ev], "retreat", 900.0, 3500.0); rt = E[ev]["r_true"]
        for name, per in meth:
            if not name.startswith("KRAKEN") or ev not in per: continue
            (ok, dR), R, Z = per[ev]; s = f"    {name:18s}"
            for a, b in ((900, 1300), (1300, 1700), (1700, 2100), (2100, 2600)):
                mb = m1 & (rt >= a) & (rt < b); s += f"{a}–{b}: {100 * np.nanmean(ok[:, mb]):.1f} / {np.nanmedian((R - rt[None, :])[:, mb]):+.0f};  "
            P(s)
suffix = "" if TAG == DEF else "_" + TAG.replace("/", "_")
open(os.path.join(AUD, f"result_exp_kraken_calibrated{suffix}.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
