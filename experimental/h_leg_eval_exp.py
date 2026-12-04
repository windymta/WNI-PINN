# -*- coding: utf-8 -*-
"""
h_leg_eval_exp.py — SCORING OF THE LEG-WISE TESTS (source range)
=========================================================================================
Does not rerun MF-MUSIC for PINN/KRAKEN: reads the *_track.txt files written by h_mf_subspace_pinn_test_exp.py and
h_E1_kraken_baseline_exp.py (columns t_min, r_est, zs_est), then replaces the "true range" (ship range in the original file)
with the SOURCE range of the variant stft_raw_{s5,s59}_<variant>.npz (x_source_range_correction.py).
The measured-vector references B1/B2 are computed here on exactly the same windows (30-snapshot windows, stride 1, MUSIC K = 1);
library = the labeled snapshots of the training data set (idx_train_snap), unlabeled elements interpolated in depth.
  B1: the labeled vectors themselves, placed at their source range.   B2: linear interpolation in range (10 m grid) after phase alignment.

Tests (by SOURCE range at the window centre; CPA = minimum of the source range):
  T1a  S5 receding leg, 0.9–2.1 km    out of sample, environment similar on both sides
  T1b  S5 receding leg, 2.1–3.5 km    out of sample, environment different on both sides
  T1   T1a ∪ T1b
  T2   S5 approach leg, 0.9–3.5 km    in sample (training leg) — reference only
  T3   S59 before the ship turns, 0.9–3.5 km, cross-event
  Receding-leg windows must lie entirely after the CPA (no snapshot of the approach leg); disable with --no_guard.
Criteria: fixed z_s = 9 m → |ΔR| ≤ 55 m; z_s search → 𝒫exp: |ΔR| ≤ 55 m and |Δz_s| ≤ 5 m.
Statistics: each model configuration — mean ± SD over seeds; 95 % block-bootstrap CI (default 120 consecutive windows)
for the mean level (seed-averaged per window) and for the paired difference on the same windows.

Reads test_results_exp/, pinn_models_exp/ and dataset_Swellex-96_exp_train/
of THIS folder; models with the tag _ep<N>k (iterations other than 200k, or intermediate models from --save_every) form separate groups,
their labels get ", <N>k iterations" and their short names the suffix "@<N>k"; paired differences only between models with the same number of iterations.
--res_dir / --models_dir score a separately stored result set:
  python h_leg_eval_exp.py --res_dir test_results_exp_old --models_dir pinn_models_exp_old --variant src25 --models approach_src25 n264 --dataset <n264 set>.npz
Usage (in the experimental/ folder; numpy only):
  python h_leg_eval_exp.py --variant src25 --models approach_src25
  python h_leg_eval_exp.py --variant src25 --models approach_src25 --kraken nominal_cH1600_fix
  python h_leg_eval_exp.py --variant src25 --models n957_winner_s01p5_s10p20_lam1e6_w5 both_tr5pct   # older model (both legs)
  --models / --kraken: the substrings must ALL occur in the result folder name (AND); repeat --models to add groups.
Output: test_results_exp/leg_eval_<variant>_<timestamp>.txt, .csv and _points.npz (per-window errors, for CDFs).
"""
import os
import re
import csv
import glob
import json
import time
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STFT = os.path.join(HERE, "dataset_Swellex-96_exp_train", "stft_data")
DSDIR = os.path.join(HERE, "dataset_Swellex-96_exp_train")
RES = os.path.join(HERE, "test_results_exp")
MODELS = os.path.join(HERE, "pinn_models_exp")
K = 30
TOL_R, TOL_Z, ZS_TRUE = 55.0, 5.0, 9.0
LAB, UNL = np.arange(0, 21, 2), np.arange(1, 21, 2)
ARRAYS = (("21", np.arange(21), "21vla"), ("11on", LAB, "11vla_on"), ("10off", UNL, "10vla_off"))
DEPTHS = (("fixed", "zsfixed9m"), ("scan", "zsscan5to215m"))
TESTS = (("T1a", "s5", "retreat", 900.0, 2100.0), ("T1b", "s5", "retreat", 2100.0, 3500.0),
         ("T1", "s5", "retreat", 900.0, 3500.0), ("T2", "s5", "approach", 900.0, 3500.0),
         ("T3", "s59", "all", 900.0, 3500.0))
DEFAULT_DS = "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_ns87_vla11of21_src25_max_abs_n957.npz"


# ───────────────────────── data and windows (as in h_mf_subspace_pinn_test_exp.load_stft_data) ─────────────────────────
def load_event(ev, variant, guard=True):
    d0 = np.load(os.path.join(STFT, f"stft_raw_{ev}.npz"), allow_pickle=True)
    dv = np.load(os.path.join(STFT, f"stft_raw_{ev}_{variant}.npz"), allow_pickle=True)
    t = d0["t_snaps_min"].astype(np.float64)
    if not np.allclose(dv["t_snaps_min"].astype(np.float64), t):
        raise RuntimeError(f"{ev}: t_snaps_min of variant {variant} does not match the original file")
    r_ship = d0["r_gps_km"].astype(np.float64) * 1000.0
    r_src = dv["r_gps_km"].astype(np.float64) * 1000.0
    snr = d0["snr1_109hz"].astype(np.float64)
    keep = np.isfinite(snr) & (snr >= -500.0)                      # as in the test script (SNR_MIN_DB = −500)
    if ev == "s59":                                                # drop the segment after the ship turns — by the range of the original file
        c = int(np.argmin(r_ship))
        keep[c + int(np.argmax(r_ship[c:])) + 1:] = False
    idx = np.where(keep)[0]
    nw = len(idx) - K + 1
    w0 = idx[np.arange(nw)]                                        # first snapshot of the window (index in the original array)
    w1 = idx[np.arange(nw) + K - 1]
    mid = idx[np.arange(nw) + K // 2]
    c_src = int(np.argmin(r_src))
    leg = np.where(mid <= c_src, "approach", "retreat")
    if guard:                                                      # receding windows must lie entirely after the CPA, approach windows entirely before it
        leg = np.where((leg == "retreat") & (w0 <= c_src), "mixed", leg)
        leg = np.where((leg == "approach") & (w1 > c_src), "mixed", leg)
    return dict(ev=ev, S=d0["snaps_109hz"].astype(np.complex128), idx=idx, mid=mid, t_mid=t[mid],
                r_true=r_src[mid], r_ship_mid=r_ship[mid], leg=leg, r_src=r_src, c_src=c_src)


def test_mask(E, leg, lo, hi):
    m = (E["r_true"] >= lo) & (E["r_true"] <= hi)
    if leg != "all":
        m &= (E["leg"] == leg)
    return m


# ───────────────────────── track reading ─────────────────────────
def read_track(path):
    rows, started = [], False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) == 7 and p[0] == "t_min":
                started = True
                continue
            if started and len(p) == 7:
                try:
                    rows.append((float(p[0]), float(p[2]), float(p[3])))
                except ValueError:
                    pass
    return np.array(rows, dtype=np.float64).reshape(-1, 3)


def align(E, rows):
    """Assigns each track line to a window by t_min (2 decimals); returns r_est (m), zs_est (m) per window."""
    r = np.full(len(E["t_mid"]), np.nan)
    z = np.full(len(E["t_mid"]), np.nan)
    if len(rows) == 0:
        return r, z
    j = np.clip(np.searchsorted(E["t_mid"], rows[:, 0]), 1, len(E["t_mid"]) - 1)
    j = np.where(np.abs(E["t_mid"][j - 1] - rows[:, 0]) < np.abs(E["t_mid"][j] - rows[:, 0]), j - 1, j)
    ok = np.abs(E["t_mid"][j] - rows[:, 0]) <= 0.006
    if ok.sum() < 0.98 * len(rows):
        raise RuntimeError(f"only {ok.sum()}/{len(rows)} track lines could be matched to windows")
    r[j[ok]] = rows[ok, 1] * 1000.0
    z[j[ok]] = rows[ok, 2]
    return r, z


# ───────────────────────── method groups ─────────────────────────
def pinn_groups(substr_sets):
    dirs = sorted(d for d in glob.glob(os.path.join(RES, "exp_*")) if os.path.isdir(d) and "exp_KRAKEN" not in d)
    groups = {}
    for subs in substr_sets:
        for d in dirs:
            b = os.path.basename(d)
            if not all(s in b for s in subs):
                continue
            key = re.sub(r"_\d{8}_\d{6}$", "", b)
            key = re.sub(r"_seed\d+", "", key)
            groups.setdefault(key, []).append(d)
    out = []
    for key, ds in groups.items():
        b = os.path.basename(ds[0])
        if "_baseline_orig_" in b:
            lab = "OceanPINN"
        elif "_winner_s00p0_s10p00" in b:
            lab = "SIREN"
        else:
            m = re.search(r"_winner_s0(\d+p\d+)_s1(\d+p\d+)", b)
            lab = f"WNI ({m.group(1).replace('p', ',')}; {m.group(2).replace('p', ',')})" if m else "PINN"
        w = re.search(r"_w(\d+(?:p\d+)?)_", b + "_")
        lab += f", ω0 = {w.group(1).replace('p', ',')}" if w and "_winner_" in b else (", ω0 = 10" if "_winner_" in b else "")
        lm = re.search(r"_lam([0-9e.p-]+?)(?:_|$)", b)
        lab += f", λ = {lm.group(1)}" if lm else ""
        ep = re.search(r"_ep(\d+k?)(?:_|$)", b)                             # iterations other than 200k (tag _ep<N>k) → separate group
        lab += f", {ep.group(1)} iterations" if ep else ""
        direction, variant = "?", ""
        cfg = os.path.join(MODELS, b + "_config.json")
        if os.path.isfile(cfg):
            c = json.load(open(cfg, encoding="utf-8"))
            direction, variant = c.get("direction", "?"), c.get("stft_variant", "")
        seeds = [re.search(r"_seed(\d+)", os.path.basename(x)).group(1) if re.search(r"_seed(\d+)", os.path.basename(x)) else "?" for x in ds]
        short = lab.split(" (")[0].split(",")[0]
        out.append(dict(label=lab, short=short, key=key, dirs=ds, seeds=seeds, direction=direction, variant=variant, kind="pinn",
                        ep=("@" + ep.group(1)) if ep else ""))
    fams = {}
    for g in out:                                                     # duplicated short names (e.g. WNI λ = 1e6 and λ = 0) → add the λ tag
        fams.setdefault((g["short"], g["ep"]), []).append(g)          # compare names only within the same number of iterations
    for (short, _ep), gs in fams.items():
        if len(gs) > 1:
            for i, g in enumerate(gs):
                lm = re.search(r"_lam([0-9e.p-]+?)(?:_|$)", os.path.basename(g["dirs"][0]))
                g["short"] = f"{short}#λ{lm.group(1)}" if lm else f"{short}#{i + 1}"
            tags = [g["short"] for g in gs]
            for i, g in enumerate(gs):                                # same λ (different s0, s1) → add a number
                if tags.count(g["short"]) > 1:
                    g["short"] += f".{i + 1}"
    for g in out:                                                     # short names carry the number of iterations, e.g. "WNI#λ1e6@50k" (200k: no suffix)
        g["short"] += g["ep"]
    return out


def kraken_groups(subs):
    if not subs:
        return []
    dirs = sorted(d for d in glob.glob(os.path.join(RES, "exp_KRAKEN_*")) if os.path.isdir(d) and all(s in os.path.basename(d) for s in subs))
    out = {}
    for d in dirs:
        b = os.path.basename(d)
        proc = next((p for p in ("bartlett", "mvdr", "music") if b.endswith(p)), "?")
        out.setdefault(proc, []).append(d)
    return [dict(label=f"KRAKEN {p} ({' '.join(subs)})", short=f"KRAKEN-{p}", key=p, dirs=ds, seeds=["—"], direction="—", variant="", kind="kraken")
            for p, ds in out.items()]


def collect(group, E, ev, dtag, atag):
    """Array (n_seed, n_window) of r_est, zs_est for a group; KRAKEN merges all folders into one 'seed'."""
    files = []
    for d in group["dirs"]:
        files += glob.glob(os.path.join(d, f"*_{ev}_exp_all_{dtag}_{atag}_track.txt"))
    if not files:
        return None, None
    if group["kind"] == "kraken":
        files = files[:1]
    R, Z = [], []
    for f in sorted(files):
        r, z = align(E, read_track(f))
        R.append(r)
        Z.append(z)
    return np.array(R), np.array(Z)


# ───────────────────────── B1/B2 references ─────────────────────────
def principal_vectors(S, idx, els):
    X = np.conj(S[np.ix_(els, idx)])                                         # (ne, n_snap trong test)
    W = np.lib.stride_tricks.sliding_window_view(X, K, axis=1)              # (ne, nw, K)
    W = np.transpose(W, (1, 0, 2))
    R = np.einsum("wik,wjk->wij", W, W.conj()) / K
    return np.linalg.eigh(R)[1][:, :, -1]                                    # (nw, ne)


def baselines(E5, Ds, lib_idx, lab=LAB):
    """B1/B2 library from the labeled S5 snapshots (indices in the original array), placed at the source range.
    lab = indices of the LABELED elements of the data set (default the 11 even elements); unlabeled elements are interpolated in depth from the two
    neighbouring elements; 21-element data set (lab = all 21) → the 21 measured vectors are used as they are, no interpolation."""
    S5 = E5["S"]
    z = None
    J = lib_idx[np.argsort(E5["r_src"][lib_idx])]
    rg = E5["r_src"][J]
    V = np.conj(S5[:, J])
    L = np.zeros_like(V)
    L[lab] = V[lab]
    vla = Ds["vla"]
    for e in np.setdiff1d(np.arange(L.shape[0]), lab):
        w = (vla[e] - vla[e - 1]) / (vla[e + 1] - vla[e - 1])
        L[e] = (1 - w) * V[e - 1] + w * V[e + 1]
    grid = np.arange(900.0, 3500.0 + 1e-6, 10.0)
    L2 = np.zeros((21, len(grid)), complex)
    for i, x in enumerate(grid):
        k = int(np.clip(np.searchsorted(rg, x) - 1, 0, len(rg) - 2))
        a, b = L[:, k], L[:, k + 1]
        ph = np.angle(np.vdot(a[lab], b[lab]))
        w = float(np.clip((x - rg[k]) / (rg[k + 1] - rg[k]), 0, 1))
        L2[:, i] = (1 - w) * a / np.linalg.norm(a[lab]) + w * b * np.exp(-1j * ph) / np.linalg.norm(b[lab])
    return {"B1": (rg, L), "B2": (grid, L2)}


def baseline_estimates(E, lib, els):
    e1 = principal_vectors(E["S"], E["idx"], els)                           # (nw, ne)
    out = {}
    for name, (rg, L) in lib.items():
        Wn = L[els] / (np.linalg.norm(L[els], axis=0, keepdims=True) + 1e-30)
        p = np.abs(Wn.conj().T @ e1.T) ** 2                                  # (n_lib, nw)
        out[name] = rg[np.argmax(p, axis=0)]
    return out


# ───────────────────────── statistics ─────────────────────────
def block_ci(x, B, nb, rng):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 10:
        return (np.nan, np.nan)
    B = int(min(B, max(5, n // 4)))
    nblk = int(np.ceil(n / B))
    st = rng.integers(0, n - B + 1, (nb, nblk))
    ii = (st[:, :, None] + np.arange(B)[None, None, :]).reshape(nb, -1)[:, :n]
    return tuple(np.percentile(x[ii].mean(1), [2.5, 97.5]))


def success(E, R, Z, dmode):
    dR = np.abs(R - E["r_true"][None, :])
    ok = dR <= TOL_R + 1e-6
    if dmode == "scan":
        ok &= np.abs(Z - ZS_TRUE) <= TOL_Z + 1e-6
    ok = np.where(np.isnan(R), np.nan, ok.astype(float))
    return ok, dR


def main():
    ap = argparse.ArgumentParser(description="Leg-wise test scoring with the source range")
    ap.add_argument("--variant", default="src25")
    ap.add_argument("--models", nargs="+", action="append", default=[], help="substrings of the PINN result folder name (AND); repeat the flag to add groups")
    ap.add_argument("--kraken", nargs="*", default=None, help="substrings of the exp_KRAKEN_* folder name (AND), e.g. nominal_cH1600_fix")
    ap.add_argument("--dataset", default=DEFAULT_DS, help="training data set used for the B1/B2 library")
    ap.add_argument("--block", type=int, default=120)
    ap.add_argument("--nboot", type=int, default=4000)
    ap.add_argument("--no_guard", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--res_dir", default="", help="test result folder instead of test_results_exp (name in this folder or absolute path), e.g. test_results_exp_old")
    ap.add_argument("--models_dir", default="", help="model folder (reads *_config.json) instead of pinn_models_exp, e.g. pinn_models_exp_old")
    a = ap.parse_args()
    global RES, MODELS
    if a.res_dir:
        RES = a.res_dir if os.path.isabs(a.res_dir) else os.path.join(HERE, a.res_dir)
    if a.models_dir:
        MODELS = a.models_dir if os.path.isabs(a.models_dir) else os.path.join(HERE, a.models_dir)
    if not os.path.isdir(RES):
        raise SystemExit(f"Test result folder not found: {RES}")
    rng = np.random.default_rng(2026)

    E = {ev: load_event(ev, a.variant, guard=not a.no_guard) for ev in ("s5", "s59")}
    dpath = a.dataset if os.path.isfile(a.dataset) else os.path.join(DSDIR, os.path.basename(a.dataset))
    D = np.load(dpath, allow_pickle=True)
    if "idx_train_snap" in D.files and len(D["idx_train_snap"]):
        lib_idx = D["idx_train_snap"].astype(int)
    else:                                                                    # older data set: match the label ranges with the ship range of the original file
        d0 = np.load(os.path.join(STFT, "stft_raw_s5.npz"), allow_pickle=True)
        rs = np.unique(np.round(D["X_train"][:, 0], 3))
        lib_idx = np.unique([int(np.argmin(np.abs(d0["r_gps_km"].astype(float) * 1000 - x))) for x in rs])
    vla = np.load(os.path.join(STFT, "stft_raw_s5.npz"), allow_pickle=True)["vla_depths_m"].astype(float)
    # Labeled elements are taken from the data set (vla_subset). 21-element data set: B1/B2 use all 21 measured vectors; also B1i/B2i =
    # the same snapshots using only the 11 even elements, the 10 odd elements interpolated in depth (reference of the 11-element set) for comparison.
    lab = np.unique(np.asarray(D["vla_subset"], dtype=int)) if "vla_subset" in D.files and len(D["vla_subset"]) else LAB
    lib = baselines(E["s5"], {"vla": vla}, lib_idx, lab)
    if len(lab) == 21:
        _li = baselines(E["s5"], {"vla": vla}, lib_idx, LAB)
        lib["B1i"], lib["B2i"] = _li["B1"], _li["B2"]

    groups = pinn_groups(a.models) + kraken_groups(a.kraken)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = a.out or os.path.join(RES, f"leg_eval_{a.variant}_{stamp}")
    lines, rows, points, prow = [], [], {}, []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"LEG-WISE SCORING — source-range variant {a.variant} — {time.strftime('%d/%m/%Y %H:%M')}")
    for ev in ("s5", "s59"):
        e = E[ev]
        extra = f"; windows spanning both legs (excluded from T1, T2): {int((e['leg'] == 'mixed').sum())}" if ev == "s5" else ""
        say(f"  {ev.upper()}: {len(e['mid'])} windows; source CPA at snapshot {e['c_src']} ({e['r_src'][e['c_src']]:.0f} m){extra}")
    say(f"  Labeled elements: {len(lab)}" + (" — B1/B2 use all 21 measured vectors; B1i/B2i: 10 odd elements interpolated in depth" if len(lab) == 21 else " — the other elements interpolated in depth"))
    say(f"  B1/B2 library: {len(lib_idx)} labeled snapshots of {os.path.basename(dpath)} "
        f"(r = {E['s5']['r_src'][lib_idx].min():.0f}–{E['s5']['r_src'][lib_idx].max():.0f} m)")
    say("  Model groups:")
    for g in groups:
        warn = "" if g["kind"] == "kraken" or g["direction"] == "approach" else "  ⚠ not trained on the approach leg only → T1 is not out of sample"
        warn += "" if g["kind"] == "kraken" or g["variant"] == a.variant else f"  ⚠ labels from '{g['variant'] or 'ship range'}'"
        say(f"    {g['label']}: {len(g['dirs'])} folders, seeds {', '.join(g['seeds'])}{warn}")

    for dmode, dtag in DEPTHS:
        for aname, els, atag in ARRAYS:
            crit = "|ΔR| ≤ 55 m" if dmode == "fixed" else "𝒫exp (|ΔR| ≤ 55 m and |Δz_s| ≤ 5 m)"
            say()
            say(f"=== z_s {'fixed 9 m' if dmode == 'fixed' else 'search 5–215 m'}, array {aname} — {crit}, % ===")
            ests = {ev: (baseline_estimates(E[ev], lib, els) if dmode == "fixed" else {}) for ev in ("s5", "s59")}
            cell = {}                                                        # (method, test) → (per-window ok mean, seed rates)
            methods = []
            for g in groups:
                per_ev = {}
                for ev in ("s5", "s59"):
                    R, Z = collect(g, E[ev], ev, dtag, atag)
                    if R is not None:
                        per_ev[ev] = success(E[ev], R, Z, dmode)
                if per_ev:
                    methods.append((g["label"], g["short"], per_ev))
            for name in [n_ for n_ in ("B1", "B2", "B1i", "B2i") if n_ in lib]:
                per_ev = {}
                for ev in ("s5", "s59"):
                    if name in ests[ev]:
                        R = ests[ev][name][None, :]
                        per_ev[ev] = success(E[ev], R, np.full_like(R, ZS_TRUE), dmode)
                if per_ev:
                    methods.append((f"{name} measured vectors{' (range-interpolated)' if name.startswith('B2') else ''}{', odd elements interpolated' if name.endswith('i') else ''}", name, per_ev))
            hdr = f"{'Method':44s}" + "".join(f"{t[0] + ' (n=' + str(int(test_mask(E[t[1]], t[2], t[3], t[4]).sum())) + ')':>27s}" for t in TESTS)
            say(hdr)
            for label, short, per_ev in methods:
                txt = f"{label:44s}"
                for tn, ev, leg, lo, hi in TESTS:
                    if ev not in per_ev:
                        txt += f"{'—':>27s}"
                        continue
                    ok, dR = per_ev[ev]
                    m = test_mask(E[ev], leg, lo, hi)
                    okm = ok[:, m]
                    rates = 100 * np.nanmean(okm, axis=1)
                    pw = np.nanmean(okm, axis=0)
                    ci = block_ci(pw[np.isfinite(pw)], a.block, a.nboot, rng)
                    cell[(short, tn)] = pw
                    s = f"{rates.mean():.1f}" + (f" ± {rates.std(ddof=1):.1f}" if len(rates) > 1 else "") + f" [{100 * ci[0]:.0f}; {100 * ci[1]:.0f}]"
                    txt += f"{s:>27s}"
                    rows.append(dict(depth=dmode, array=aname, test=tn, method=label, n_windows=int(m.sum()), n_seeds=len(rates),
                                     mean=round(float(rates.mean()), 4), sd=round(float(rates.std(ddof=1)), 4) if len(rates) > 1 else "",   # 4 decimals so that the LaTeX table is not rounded twice
                                     ci_lo=round(100 * ci[0], 1), ci_hi=round(100 * ci[1], 1),
                                     median_dR_m=round(float(np.nanmedian(dR[:, m])), 1)))
                    points[f"{dmode}|{aname}|{tn}|{label}|dR"] = dR[:, m]
                say(txt)
            shorts = [m[1] for m in methods]
            epo = lambda x: x.split("@")[1] if "@" in x else ""          # 20/11: "WNI# "WNI#λ1e6@50k" → "50k"; 200k models and B1/B2 → ""
            fam = lambda x: x.split("@")[0].split("#")[0]

            def lam(x):                                                   # "WNI# "WNI#λ1e6" → 1e6; no λ tag → None
                x = x.split("@")[0]
                t = x.split("#λ")[1].split(".")[0] if "#λ" in x else None
                try:
                    return float(t.replace("p", ".")) if t is not None else None
                except ValueError:
                    return None
            want = {("WNI", "SIREN"), ("WNI", "OceanPINN"), ("SIREN", "OceanPINN"), ("WNI", "B2"), ("SIREN", "B2"),
                    ("OceanPINN", "B2"), ("WNI", "B1")}
            pairs = [(x, y) for x in shorts for y in shorts if x != y and
                     (epo(x) == epo(y) or y in ("B1", "B2")) and                     # pair only models with the same number of iterations (or with B1/B2)
                     ((fam(x), fam(y)) in want or (x.startswith("KRAKEN") and y == "B2")
                      or (fam(x) == fam(y) and lam(x) is not None and lam(y) is not None and lam(x) > lam(y)))]  # same network: larger λ − smaller λ
            if pairs:
                say("  Paired differences, % points [95 % block-bootstrap CI]:")
                for x, y in pairs:
                    txt = f"    {x + ' − ' + y:40s}"
                    for tn, *_ in TESTS:
                        if (x, tn) in cell and (y, tn) in cell:
                            d = cell[(x, tn)] - cell[(y, tn)]
                            d = d[np.isfinite(d)]
                            ci = block_ci(d, a.block, a.nboot, rng)
                            txt += f"{f'{100 * d.mean():+.1f} [{100 * ci[0]:+.0f}; {100 * ci[1]:+.0f}]':>27s}"
                            prow.append(dict(depth=dmode, array=aname, test=tn, pair=f"{x} − {y}", n_windows=len(d),
                                             diff=round(100 * float(d.mean()), 2), ci_lo=round(100 * ci[0], 1), ci_hi=round(100 * ci[1], 1)))
                        else:
                            txt += f"{'—':>27s}"
                    say(txt)

    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if rows:
        with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if prow:
        with open(base + "_pairs.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(prow[0].keys()))
            w.writeheader()
            w.writerows(prow)
    np.savez_compressed(base + "_points.npz", **{k: v for k, v in points.items()})
    print(f"\n[*] {base}.txt / .csv / _pairs.csv / _points.npz")


if __name__ == "__main__":
    main()
