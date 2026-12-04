"""
==============================================================================
  E1 — KRAKEN BASELINE ON THE SWELLEX-96 MEASURED DATA
  Revision items: R2.3, R2-H (non-PINN baseline), R2.6 (SSP used for S59, seabed mismatch),
           R3.5 (ambiguity surfaces on the same grid), R3.6 (reference for reading the S59 results)
==============================================================================
Idea: keep EXACTLY the pipeline of h_mf_subspace_pinn_test_exp.py (real STFT, SCM window of
K snapshots sliding by 1, conj(STFT) as the measured vector, 2 events × 2 z_s modes × 3 arrays,
same search grid, same *_track.txt format) and only replace the PINN replica generator with a
KRAKEN library computed from the published environment (a_environment_S5.py / a_environment_S59.py,
CTD of each event). Three processors: Bartlett, MVDR (diagonal loading), MF-MUSIC — using exactly
the functions in d_mf_subspace_lib.py (same peak search as the PINN test).

Since the KRAKEN replica ≈ P_KRAKEN and the PINN replica = ψ·H₀¹·γ ≈ P_KRAKEN, while measured = conj(STFT)
(see note ① in h_mf_subspace_pinn_test_exp.py), the KRAKEN library is used directly,
without any extra factor (all processors normalize the replica vectors).

Usage (run in the experimental/ folder, in an environment with pyat + KRAKEN):
  python h_E1_kraken_baseline_exp.py                                   # event-matched CTD, nominal seabed, 3 processors, 12 configurations
  python h_E1_kraken_baseline_exp.py --ctd S5                          # force the S5 CTD for S59 too (as in PINN training on S5)
  python h_E1_kraken_baseline_exp.py --seabed slow                     # mismatched seabed: c_sed −40 m/s, ρ −0.10
  python h_E1_kraken_baseline_exp.py --seabed fast                     # mismatched seabed: c_sed +40 m/s, ρ +0.10
  python h_E1_kraken_baseline_exp.py --seabed custom --dc_sed1 -60 --dc_sed2 -60 --drho_sed -0.15
  python h_E1_kraken_baseline_exp.py --processors music --vla 21 --depth scan --events S5   # quick run of a single configuration
  python h_E1_kraken_baseline_exp.py --spec_windows 300,900,1500       # save the ambiguity surfaces (E6) of the chosen windows, 21-element configuration + z_s search
  python h_E1_kraken_baseline_exp.py --r_offset_app 425 --r_offset_ret 350              # (b) range-offset correction only (chosen on the 87 training snapshots)
  python h_E1_kraken_baseline_exp.py --focal _kraken_tmp_E1/E1b_best.json              # (c) focalized environment (h_E1b_focalize_kraken.py)

Outputs:
  test_results_exp/exp_KRAKEN_ctd<matched|S5|S59>_<seabed>_<proc>/<name>_<s5|s59>_exp_all_<zsfixed9m|zsscan5to215m>_<21vla|11vla_on|10vla_off>_track.txt (+ .jpg)
  test_results_exp/E1_summary_ctd<...>_<seabed>.csv  — 𝒫exp (|ΔR| ≤ 55 m & |Δz_s| ≤ 5 m, region r ∈ [CPA, r_max]) for every configuration × processor
  _kraken_tmp_E1/  — KRAKEN .env/.flp/.mod/.prt/.shd files (can be deleted)
==============================================================================
"""
import os
import sys
import csv
import time
import shutil
import platform
import argparse
import importlib
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")                      # no figure windows in batch runs
import matplotlib.pyplot as plt

import h_mf_subspace_pinn_test_exp as ht   # reused: load_stft_data, evaluate_and_save, EVENT_CONFIGS, VLA_CONFIGS, RECEIVE_ARRAY
from d_mf_subspace_lib import mf_music_2D, mf_bartlett_2D, mf_mvdr_2D

sys.path.insert(0, "pyat/")
from pyat.readwrite import SSPraw, SSP, write_env, write_fieldflp, read_shd   # noqa: E402
from pyat.env import Source, Dom, Pos                                           # noqa: E402

TMP_DIR = "_kraken_tmp_E1"

# ─────────────────────────────────────────────────────────────────────────────
# 1. KRAKEN ENVIRONMENT PER EVENT + SEABED VARIANTS
# ─────────────────────────────────────────────────────────────────────────────
SEABED_PRESETS = {
    # name     : (Δc of sediment layer 1 [m/s], Δc of sediment layer 2 [m/s], Δρ of the sediment [g/cm³])
    "nominal": (0.0,   0.0,   0.00),
    "slow":    (-40.0, -40.0, -0.10),
    "fast":    (+40.0, +40.0, +0.10),
}


def load_env(event_name):
    """Imports a_environment_<event>.py (CTD of the event) — the module adds the KRAKEN binaries to PATH."""
    return importlib.import_module(f"a_environment_{event_name}")


def make_ssp(env, dc_sed1=0.0, dc_sed2=0.0, drho_sed=0.0, water_depth=None):
    """Rebuilds the 3-layer SSP of the environment module, optionally with perturbed sediment (seabed) parameters and an
    effective water depth D (E1b focalization: shifts the whole sediment column with D, cuts/extends the water SSP to D)."""
    D = float(env.z1_bottom) if water_depth is None else float(water_depth)
    if dc_sed1 == 0.0 and dc_sed2 == 0.0 and drho_sed == 0.0 and abs(D - float(env.z1_bottom)) < 1e-6:
        return env.ssp, "nominal"
    for attr in ("ssp_water", "z_sed1", "c_sed1", "beta_sed1", "rho_sed1", "alphaI_sed1", "betaI_sed1",
                 "z_sed2", "c_sed2", "beta_sed2", "rho_sed2", "alphaI_sed2", "betaI_sed2", "depth_interfaces"):
        if not hasattr(env, attr):
            raise AttributeError(f"The environment module lacks '{attr}' — cannot build the mismatched-seabed variant")
    zw, cw = np.asarray(env.z_water, float), np.asarray(env.c_water, float)
    if abs(D - zw[-1]) < 1e-6:
        water = env.ssp_water; z2 = zw
    elif D < zw[-1]:
        m = zw < D; z2 = np.append(zw[m], D); c2 = np.append(cw[m], np.interp(D, zw, cw))
        water = SSPraw(z2, c2, np.zeros_like(z2), np.ones_like(z2), np.zeros_like(z2), np.zeros_like(z2))
    else:
        z2 = np.append(zw, D); c2 = np.append(cw, cw[-1])
        water = SSPraw(z2, c2, np.zeros_like(z2), np.ones_like(z2), np.zeros_like(z2), np.zeros_like(z2))
    t1 = float(env.z2_bottom) - float(env.z1_bottom); t2 = float(env.z3_bottom) - float(env.z2_bottom)
    sed1 = SSPraw(np.array([D, D + t1]), np.asarray(env.c_sed1, float) + dc_sed1, np.zeros(2),
                  np.asarray(env.rho_sed1, float) + drho_sed, np.asarray(env.alphaI_sed1, float), np.zeros(2))
    sed2 = SSPraw(np.array([D + t1, D + t1 + t2]), np.asarray(env.c_sed2, float) + dc_sed2, np.zeros(2),
                  np.asarray(env.rho_sed2, float) + drho_sed, np.asarray(env.alphaI_sed2, float), np.zeros(2))
    ssp_obj = SSP(raw=[water, sed1, sed2],
                  depth=[0.0, D, D + t1, D + t1 + t2],
                  NMedia=3,
                  Opt=getattr(env, "Opt", "SVW"),
                  N=[len(z2), 2, 2],
                  sigma=None)
    tag = f"D{D:g}_dc1{dc_sed1:+.0f}_dc2{dc_sed2:+.0f}_drho{drho_sed:+.2f}".replace(".", "p")
    return ssp_obj, tag


def _short_base(name, maxlen=72):
    """The Acoustics Toolbox limits FileRoot to 80 characters (including the folder) — shortens the name when needed (8-character hash)."""
    import hashlib
    base = os.path.join(TMP_DIR, name)
    if len(base) <= maxlen:
        return base
    h = hashlib.md5(name.encode("utf-8")).hexdigest()[:8]
    return os.path.join(TMP_DIR, name[:maxlen - len(TMP_DIR) - 10] + "_" + h)


def kraken_library(env, ssp_obj, range_grid_km, depth_grid_m, zr_m, name, conj=True, self_check=True):
    """
    KRAKEN replica library P(z_s, z_r, r) on the search grid — one KRAKENC + FIELD run.
    Returns a complex array (n_zs, n_zr, n_r) with the replica_matrix layout of d_mf_subspace_lib.

    SIGN CONVENTION: FIELD of the Acoustics Toolbox (version 2026_2_2) writes the field with
    e^{-ikr} (= the conjugate of the mode sum (i/4)Σφφ H0^(1)(k r)); whereas the measured vector of the pipeline is
    conj(STFT) ∝ e^{+ikr} (h_mf_subspace_pinn_test_exp). The replica must therefore be conj(P_field).
    Without this step, the maximum Bartlett power is only ≈0.38 instead of ≈0.75.
    conj=False only reproduces the old (wrong) results. self_check: compares the replica with the analytic mode sum read from the .mod file.
    """
    os.makedirs(TMP_DIR, exist_ok=True)
    base = _short_base(name)
    pos = Pos(Source([float(z) for z in depth_grid_m]),
              Dom(np.asarray(range_grid_km, float), np.asarray(zr_m, float)))
    write_env(f"{base}.env", "KRAKEN", "E1 KRAKEN baseline SWellEx-96", env.frequency,
              ssp_obj, env.bdy, pos, [], env.cint, float(range_grid_km[-1]) + 0.5)
    write_fieldflp(base, "R", pos)
    t0 = time.time()
    exe = getattr(env, "EXE_EXT", ".exe" if platform.system() == "Windows" else "")
    subprocess.run([f"krakenc{exe}", base], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([f"field{exe}", base], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for prt in ("field.prt", "krakenc.prt"):          # FIELD/KRAKENC sometimes write .prt to the cwd
        try:
            if os.path.exists(prt):
                shutil.move(prt, f"{base}_{prt}")
        except OSError:                                    # parallel runs: another process has already removed the .prt file
            pass
    [_, _, _, _, _, pressure] = read_shd(f"{base}.shd")   # (Nfreq, Nsd, Nrd, Nrr)
    P = np.array(pressure[0], dtype=np.complex128)          # (n_zs, n_zr, n_r)
    dt = time.time() - t0
    exp_shape = (len(depth_grid_m), len(zr_m), len(range_grid_km))
    if P.shape != exp_shape:
        raise RuntimeError(f"KRAKEN library has shape {P.shape}, expected {exp_shape}")
    if not np.all(np.isfinite(P)):
        raise RuntimeError("KRAKEN library contains NaN/Inf — check the .prt files in " + TMP_DIR)
    if conj:
        P = np.conj(P)                                      # e^{-ikr} (FIELD) → e^{+ikr} (= conj(STFT))
    print(f"    KRAKEN library {P.shape} (n_zs, n_zr, n_r) in {dt:.2f} s   [conj={conj}]")
    if self_check:
        try:
            b = _check_against_mode_sum(f"{base}.mod", P, range_grid_km, depth_grid_m, zr_m)
            flag = "OK" if b > 0.95 else "!!! CONVENTION MISMATCH / .shd READ ERROR"
            print(f"    Self-check: Bartlett(replica, mode sum (i/4)Σφφ H0^(1)) = {b:.3f}  → {flag}")
        except Exception as e:                                # pragma: no cover
            print(f"    [WARN] self-check against the .mod file failed: {e}")
    return P


def _check_against_mode_sum(mod_path, P, range_grid_km, depth_grid_m, zr_m, n_r=6):
    """Mean Bartlett power between the replica P[0] (first source depth) and the analytic mode sum
    (i/4) Σ_m φ_m(z_s) φ_m(z_r) H0^(1)(k_m r) from the .mod file — must be ≈ 1 if the e^{+ikr} convention is correct."""
    from pyat.readwrite import read_modes
    from scipy.special import hankel1
    md = read_modes(fname=mod_path, freq=0)
    # .mod stores k, φ with the e^{-ikr} convention of FIELD (Im k < 0 ⇒ attenuation). For the e^{+ikr} convention: conjugate both k and φ
    # (using k as stored in .mod makes the mode amplitude GROW with range: mode 11 off by 1.66× at 3.5 km).
    k = np.conj(np.asarray(md.k).ravel()); phi = np.conj(np.asarray(md.phi)); z = np.asarray(md.z).real
    zs = float(depth_grid_m[0]); zr = np.asarray(zr_m, float)
    phi_r = np.array([np.interp(zr, z, phi[:, m].real) + 1j * np.interp(zr, z, phi[:, m].imag) for m in range(len(k))]).T
    phi_s = np.array([np.interp([zs], z, phi[:, m].real)[0] + 1j * np.interp([zs], z, phi[:, m].imag)[0] for m in range(len(k))])
    idx = np.linspace(0, len(range_grid_km) - 1, n_r).astype(int); vals = []
    for j in idx:
        r_m = float(range_grid_km[j]) * 1000.0
        pa = (1j / 4) * np.sum(phi_r * phi_s[None, :] * hankel1(0, k[None, :] * r_m), axis=1)
        pb = P[0, :, j]
        vals.append(abs(np.vdot(pa, pb)) ** 2 / (np.vdot(pa, pa).real * np.vdot(pb, pb).real))
    return float(np.mean(vals))


def adiabatic_library(env, make_ssp_fn, range_grid_km, depth_grid_m, zr_m, name, D1, s0_km, s1_km,
                      dc_sed1=0.0, dc_sed2=0.0, drho_sed=0.0, ds_km=0.005):
    """
    ADIABATIC replica (adiabatic normal modes) for a range-dependent seabed — the mirage effect
    (D'Spain et al. 1999) of S5: the array is at D0 = z1_bottom (216.5 m) but most of the source track lies
    over shallower water (180–220 m, SWellEx-96 readme). Profile D(s): D0 for s ≤ s0, linear
    to D1 at s1, = D1 for s ≥ s1 (s = distance from the array, km).
        P(z_s, z_r, r) = Σ_m φ_m(z_r; D0) · φ_m(z_s; D(r)) · exp(i ∫_0^r k_m(D(s)) ds) / sqrt(k_m(D(r)))
    (modes matched by index; modes cut off in the shallower region are dropped). e^{+ikr} convention as conj(FIELD).
    Use with --chigh ≈ 1600 (water modes only) so that matching modes by index is physically meaningful.
    """
    from pyat.readwrite import read_modes
    os.makedirs(TMP_DIR, exist_ok=True)
    D0 = float(env.z1_bottom)
    Dset = sorted({D0, float(D1)} | {D for D in (210.0, 205.0, 200.0, 195.0, 190.0, 185.0, 180.0, 175.0, 170.0)
                                     if min(D0, D1) - 1e-6 <= D <= max(D0, D1) + 1e-6})
    exe = getattr(env, "EXE_EXT", ".exe" if platform.system() == "Windows" else "")
    zs_arr = np.asarray(depth_grid_m, float); zr = np.asarray(zr_m, float)
    tab = {}
    t0 = time.time()
    for D in Dset:
        ssp_D, _ = make_ssp_fn(env, dc_sed1, dc_sed2, drho_sed, water_depth=D)
        base = _short_base(f"{name}_adiaD{D:g}".replace(".", "p"))
        pos = Pos(Source([float(z) for z in zs_arr]), Dom(np.asarray(range_grid_km, float), zr))
        write_env(f"{base}.env", "KRAKEN", "E1 adiabatic", env.frequency, ssp_D, env.bdy, pos, [], env.cint,
                  float(range_grid_km[-1]) + 0.5)
        subprocess.run([f"krakenc{exe}", base], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        md = read_modes(fname=f"{base}.mod", freq=0)
        # .mod uses the e^{-ikr} convention (Im k < 0). Use k*, φ* so that exp(+i∫k ds) ATTENUATES correctly with range
        # (otherwise the mode amplitude grows with r: mode 11 amplified 1.66× at 3.5 km).
        k = np.conj(np.asarray(md.k).ravel()); phi = np.conj(np.asarray(md.phi)); z = np.asarray(md.z).real
        phi_r = np.array([np.interp(zr, z, phi[:, m].real) + 1j * np.interp(zr, z, phi[:, m].imag) for m in range(len(k))]).T
        phi_s = np.array([np.interp(zs_arr, z, phi[:, m].real) + 1j * np.interp(zs_arr, z, phi[:, m].imag) for m in range(len(k))]).T
        tab[D] = dict(k=k, phi_r=phi_r, phi_s=phi_s)
        print(f"    adiabatic: D={D:6.1f} m → {len(k)} mode  (Re k₁={k[0].real:.5f})")
    Dtab = np.array(Dset)

    def interp_D(key, D):
        D = float(np.clip(D, Dtab.min(), Dtab.max()))
        hit = np.where(np.abs(Dtab - D) < 1e-9)[0]
        if hit.size:                                       # exact grid node → full mode set of the node (taking the min with the neighbouring node would lose mode 11 at D = 200)
            return tab[Dtab[hit[0]]][key]
        j = int(np.clip(np.searchsorted(Dtab, D), 1, len(Dtab) - 1))
        Da, Db = Dtab[j - 1], Dtab[j]; w = (D - Da) / (Db - Da)
        a, b = tab[Da][key], tab[Db][key]; M = min(a.shape[-1], b.shape[-1])
        return (1 - w) * a[..., :M] + w * b[..., :M]

    def profile(s):
        if s <= s0_km: return D0
        if s >= s1_km: return float(D1)
        return D0 + (float(D1) - D0) * (s - s0_km) / (s1_km - s0_km)

    rg = np.asarray(range_grid_km, float)
    s_grid = np.arange(0.0, rg[-1] + ds_km, ds_km)
    Mmax = len(tab[D0]["k"]); Phi = np.full((len(s_grid), Mmax), np.nan, complex); Phi[0] = 0.0
    for i in range(1, len(s_grid)):
        km = interp_D("k", profile(s_grid[i] - ds_km / 2)); M = len(km)
        Phi[i, :M] = Phi[i - 1, :M] + km * ds_km * 1000.0          # ∫k ds (k: rad/m, ds: m)
    P = np.zeros((len(zs_arr), len(zr), len(rg)), complex); phi_arr = tab[D0]["phi_r"]
    for l, r in enumerate(rg):
        ph = Phi[int(round(r / ds_km))]; M = int(np.sum(np.isfinite(ph)))
        ks = interp_D("k", profile(r)); ps = interp_D("phi_s", profile(r)); M = min(M, len(ks), ps.shape[-1])
        amp = ps[:, :M] * (np.exp(1j * ph[:M]) / np.sqrt(ks[:M]))[None, :]            # (n_zs, M)
        P[:, :, l] = amp @ phi_arr[:, :M].T                                            # (n_zs, n_zr)
    print(f"    Adiabatic library {P.shape} (n_zs, n_zr, n_r), D0={D0:g}→D1={D1:g} m (s0={s0_km:g}, s1={s1_km:g} km) in {time.time() - t0:.2f} s")
    return P


# ─────────────────────────────────────────────────────────────────────────────
# 2. PROCESSORS — same functions as the PINN pipeline (d_mf_subspace_lib)
# ─────────────────────────────────────────────────────────────────────────────
def make_processors(mvdr_eps):
    return {
        "bartlett": lambda inc, rg, dg, rep: mf_bartlett_2D(inc, rg, dg, rep, num_sources=1),
        "mvdr":     lambda inc, rg, dg, rep: mf_mvdr_2D(inc, rg, dg, rep, num_sources=1, epsilon=mvdr_eps),
        "music":    lambda inc, rg, dg, rep: mf_music_2D(inc, rg, dg, rep, sources=1),
    }


def normalize_replica(rep):
    """Normalizes each replica vector (along the element axis) — the processors also do this, but it is done beforehand
    to avoid the library overwriting an array shared between processors."""
    out = np.array(rep, dtype=np.complex128, copy=True)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    np.divide(out, norms, out=out, where=norms > 1e-12)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. SLIDING WINDOW — copy of ht.run_mfmusic_track, with a processor parameter
# ─────────────────────────────────────────────────────────────────────────────
def run_track(proc_name, proc_fn, snaps_test, r_gps_test, t_min_test, snr_test,
              replica, depth_grid_m, range_grid_km, K, zs_true, spec_windows=None):
    N = snaps_test.shape[1]
    n_windows = max(1, N - K + 1)
    results, spectra = [], {}
    n_err = 0
    t0 = time.time()
    print(f"\n[*] {proc_name.upper()} sliding window: N_snap={N}, K={K}, n_windows={n_windows}, "
          f"replica={replica.shape}")
    for w in range(n_windows):
        sl = slice(w, w + K)
        mid = w + K // 2
        r_true = float(r_gps_test[mid])
        t_center = float(t_min_test[mid])
        snr_mid = float(snr_test[mid])
        measured = np.conj(snaps_test[:, sl].astype(np.complex128))     # ⚠ conj as in the PINN pipeline
        try:
            _, est_r, est_z, spec_db = proc_fn(measured, range_grid_km, depth_grid_m, replica)
            if len(est_r) > 0:
                r_est, zs_est = float(est_r[0]), float(est_z[0])
                dR = abs(r_true - r_est) * 1000.0
                dZ = abs(zs_est - zs_true)
            else:
                r_est = zs_est = dR = dZ = np.nan
            if spec_windows and w in spec_windows:
                spectra[w] = dict(t_min=t_center, r_gps_km=r_true, r_est_km=r_est, zs_est_m=zs_est,
                                  spectrum_db=np.asarray(spec_db, dtype=np.float32))
        except Exception as e:                       # noqa: BLE001
            n_err += 1
            if n_err <= 3:
                print(f"  ⚠️  Error at window {w} (t={t_center:.1f} min): {e}")
            r_est = zs_est = dR = dZ = np.nan
        results.append({"window": w, "t_min": t_center, "r_gps_km": r_true, "r_est_km": r_est,
                        "zs_est_m": zs_est, "dR_m": dR, "dZ_m": dZ, "snr_dB": snr_mid})
        if w % 200 == 0 or w == n_windows - 1:
            eta = (time.time() - t0) / max(1, w + 1) * (n_windows - w - 1)
            print(f"  [{w+1:4d}/{n_windows}] t={t_center:5.1f}min r_GPS={r_true:.3f}km "
                  f"r̂={r_est:.3f}km ẑs={zs_est:.0f}m ΔR={dR:.0f}m  ETA={eta:.0f}s")
    if n_err:
        print(f"  ⚠️  {n_err}/{n_windows} windows failed (written as N/A)")
    return results, spectra


def p_exp(results, r_min_km, r_max_km, zs_true, thr_r=55.0, thr_z=5.0):
    """𝒫exp as in s_build_comparison_exp.py: |ΔR| ≤ 55 m and |Δz_s| ≤ 5 m, training region r ∈ [CPA, r_max]."""
    rows = [r for r in results if r_min_km <= r["r_gps_km"] <= r_max_km]
    if not rows:
        return float("nan"), float("nan"), float("nan"), 0
    dR = np.array([r["dR_m"] for r in rows], float)
    dZ = np.array([abs(r["zs_est_m"] - zs_true) if np.isfinite(r["zs_est_m"]) else np.nan for r in rows], float)
    ok = (dR <= thr_r + 1e-9) & (dZ <= thr_z + 1e-9)          # NaN → False (errors count as failures)
    med = float(np.nanmedian(dR)) if np.isfinite(dR).any() else float("nan")
    mdz = float(np.nanmean(dZ)) if np.isfinite(dZ).any() else float("nan")
    return 100.0 * ok.mean(), med, mdz, len(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="E1 — KRAKEN + Bartlett/MVDR/MF-MUSIC on the SWellEx-96 measured data")
    ap.add_argument("--events", default="S5,S59", help="S5,S59")
    ap.add_argument("--ctd", default="matched", choices=["matched", "S5", "S59"],
                    help="matched: CTD of each event; S5/S59: force one CTD for both events")
    ap.add_argument("--seabed", default="nominal", choices=list(SEABED_PRESETS) + ["custom"])
    ap.add_argument("--dc_sed1", type=float, default=0.0, help="custom: Δc of sediment layer 1 (m/s)")
    ap.add_argument("--dc_sed2", type=float, default=0.0, help="custom: Δc of sediment layer 2 (m/s)")
    ap.add_argument("--drho_sed", type=float, default=0.0, help="custom: Δρ of the sediment (g/cm³)")
    ap.add_argument("--processors", default="bartlett,mvdr,music")
    ap.add_argument("--depth", default="fixed,scan", help="fixed (z_s = z_true), scan (5–215 m, 1 m step)")
    ap.add_argument("--vla", default="21,11on,10off")
    ap.add_argument("--freq", type=float, default=109.0)
    ap.add_argument("--r_max_km", type=float, default=3.5, help="upper bound of the search grid = r_max of the PINN model (3.5 km)")
    ap.add_argument("--K", type=int, default=ht.SNAPS_PER_POINT, help="snapshots per SCM (30)")
    ap.add_argument("--snr", type=float, default=ht.SNR_MIN_DB)
    ap.add_argument("--segment", default="all", choices=["approach", "retreat", "all"])
    ap.add_argument("--mvdr_eps", type=float, default=1e-2,
                    help="MVDR diagonal loading, proportional to trace(R)/N (library default 1e-4; 1e-2 is more stable with K=30, N=21)")
    ap.add_argument("--spec_windows", default="", help="indices of the windows whose ambiguity surfaces (E6) are saved, e.g. 300,900,1500 — 21-element configuration + z_s search only")
    ap.add_argument("--tag", default="", help="suffix added to the result folder name")
    ap.add_argument("--chigh", type=float, default=None,
                    help="upper limit of the modal phase speed (CInt.High, m/s). Default = environment module (5200: "
                         "94 modes including sediment/mudstone modes). 1600 ≈ water modes only (11 modes @109 Hz) — better fit to the data")
    ap.add_argument("--no_conj", action="store_true",
                    help="do NOT conjugate the FIELD output (reproduces the old WRONG E1 results; FIELD writes e^{-ikr}, measured = conj(STFT) ∝ e^{+ikr})")
    ap.add_argument("--adiabatic", default="",
                    help="adiabatic replica with a range-dependent seabed: 'D1,s0,s1' (m, km, km), e.g. '195,0,1' — "
                         "array at z1_bottom, water shoaling to D1 at s1 km. Use together with --chigh 1600")
    # ── E1b (focalization on the 87 training snapshots; see h_E1b_focalize_kraken.py) ──
    ap.add_argument("--focal", default="", help="JSON file from h_E1b_focalize_kraken.py (water_depth, dc_sed1, zs_replica, r_offset_app_m, r_offset_ret_m)")
    ap.add_argument("--water_depth", type=float, default=None, help="effective water depth D (m); default = z1_bottom of the module")
    ap.add_argument("--zs_replica", type=float, default=None, help="source depth of the replica in the fixed-z_s mode (default = true z_s)")
    ap.add_argument("--r_offset_app", type=float, default=0.0, help="range offset (m) subtracted from the estimates on the approach leg: r_acoustic = r_GPS + Δ")
    ap.add_argument("--r_offset_ret", type=float, default=0.0, help="range offset (m) subtracted from the estimates on the receding leg")
    args = ap.parse_args()
    if args.focal:
        import json
        fj = json.load(open(args.focal, encoding="utf-8"))
        args.water_depth = fj.get("water_depth", args.water_depth)
        args.zs_replica = fj.get("zs_replica", args.zs_replica)
        args.r_offset_app = float(fj.get("r_offset_app_m", args.r_offset_app))
        args.r_offset_ret = float(fj.get("r_offset_ret_m", args.r_offset_ret))
        if "dc_sed1" in fj and args.seabed == "nominal":
            args.seabed = "custom"; args.dc_sed1 = float(fj["dc_sed1"]); args.dc_sed2 = 0.0; args.drho_sed = 0.0
        print(f"[focal] {args.focal}: D={args.water_depth} zs_replica={args.zs_replica} dc_sed1={args.dc_sed1} Δ_app={args.r_offset_app} Δ_ret={args.r_offset_ret}")

    # Common configuration (keeps the PINN pipeline unchanged)
    events = [e.strip().upper() for e in args.events.split(",") if e.strip()]
    procs_sel = [p.strip().lower() for p in args.processors.split(",") if p.strip()]
    depth_sel = [d.strip().lower() for d in args.depth.split(",") if d.strip()]
    vla_sel = [v.strip().lower() for v in args.vla.split(",") if v.strip()]
    spec_windows = set(int(x) for x in args.spec_windows.split(",") if x.strip())

    zs_true = ht._FREQ_TO_ZS.get(args.freq, 9.0)
    cpa_min = min(cpa for _, _, cpa in ht.EVENT_CONFIGS)
    range_grid_km = np.arange(cpa_min, args.r_max_km + 0.005, 0.01)          # as in the PINN test: [0.90, r_max], 10 m step
    depth_cfgs = []
    zs_rep = zs_true if args.zs_replica is None else float(args.zs_replica)
    if "fixed" in depth_sel:
        depth_cfgs.append((np.array([zs_rep]), f"_zsfixed{int(zs_true)}m"))   # replica at zs_rep, metrics measured against zs_true
    if "scan" in depth_sel:
        depth_cfgs.append((np.arange(5.0, 216.0, 1.0), "_zsscan5to215m"))
    vla_map = {"21": ht.VLA_CONFIGS[0], "11on": ht.VLA_CONFIGS[1], "10off": ht.VLA_CONFIGS[2]}
    vla_cfgs = [vla_map[v] for v in vla_sel]
    zr_all = np.asarray(ht.RECEIVE_ARRAY, float)                                 # 21 element depths

    if args.seabed == "custom":
        dc1, dc2, drho = args.dc_sed1, args.dc_sed2, args.drho_sed
    else:
        dc1, dc2, drho = SEABED_PRESETS[args.seabed]
    seabed_tag = args.seabed if args.seabed != "custom" else f"custom{dc1:+.0f}_{dc2:+.0f}_{drho:+.2f}".replace("+", "p").replace("-", "m").replace(".", "p")
    ctd_tag = f"ctd{args.ctd}"
    focal_tag = ""
    if args.water_depth is not None or args.zs_replica is not None or args.r_offset_app or args.r_offset_ret:
        focal_tag = (f"_focalD{args.water_depth if args.water_depth is not None else 'nom'}_zs{zs_rep:g}"
                     f"_off{args.r_offset_app:+.0f}_{args.r_offset_ret:+.0f}").replace(".", "p")
    adia = None
    if args.adiabatic:
        D1, s0, s1 = (float(v) for v in args.adiabatic.split(","))
        adia = (D1, s0, s1)
    model_tag = ""
    if args.chigh is not None: model_tag += f"_cH{args.chigh:g}"
    if adia is not None:       model_tag += f"_adiaD{adia[0]:g}s{adia[1]:g}-{adia[2]:g}".replace(".", "p")
    if args.no_conj:           model_tag += "_noconj"
    run_tag = f"{ctd_tag}_{seabed_tag}{focal_tag}{model_tag}" + (f"_{args.tag}" if args.tag else "")

    # Synchronize the global variables used by ht.evaluate_and_save
    ht.FREQ_HZ = args.freq
    ht.k_0 = 2 * np.pi * args.freq / ht.c_0
    ht.ZS_TRUE_M = zs_true
    ht.RANGE_GRID_KM = range_grid_km
    ht.DATA_R_MAX_KM = args.r_max_km
    ht.METRIC_R_MAX_KM = args.r_max_km

    print("=" * 70)
    print(" E1 — KRAKEN BASELINE ON THE MEASURED DATA")
    print("=" * 70)
    print(f" Events     : {events}   CTD: {args.ctd}   Seabed: {seabed_tag} (Δc1={dc1:+.0f}, Δc2={dc2:+.0f}, Δρ={drho:+.2f})")
    print(f" Processors : {procs_sel}   MVDR eps={args.mvdr_eps:g}")
    print(f" Depth modes: {[t for _, t in depth_cfgs]}   VLA: {[c[0] for c in vla_cfgs]}")
    print(f" Grid       : r=[{range_grid_km[0]:.2f},{range_grid_km[-1]:.2f}] km step 0.01   K={args.K}   zs_true={zs_true} m   f={args.freq} Hz")
    print()

    processors = make_processors(args.mvdr_eps)
    summary_rows = []

    for event_name, stft_path, cpa_r_km in ht.EVENT_CONFIGS:
        if event_name not in events:
            continue
        if not os.path.isfile(stft_path):
            print(f"[SKIP] STFT not found: {stft_path}")
            continue
        env_name = event_name if args.ctd == "matched" else args.ctd
        env = load_env(env_name)
        if abs(float(env.frequency) - args.freq) > 0.5:
            print(f"[WARN] a_environment_{env_name}.frequency = {env.frequency} ≠ {args.freq}; KRAKEN runs at {args.freq} Hz")
            env.frequency = args.freq
        if args.chigh is not None:
            env.cint = type(env.cint)(Low=env.cint.Low, High=float(args.chigh))
        print(f" Mode set   : CInt.High = {env.cint.High:g} m/s   conj(FIELD) = {not args.no_conj}" +
              (f"   adiabatic D1={adia[0]:g} m, s0={adia[1]:g} km, s1={adia[2]:g} km" if adia else ""))
        ssp_obj, _ = make_ssp(env, dc1, dc2, drho, water_depth=args.water_depth)
        ht.METRIC_R_MIN_KM = cpa_r_km

        for depth_grid_m, depth_tag in depth_cfgs:
            print(f"\n{'='*70}\n EVENT {event_name} | CTD {env_name} | seabed {seabed_tag} | depth mode {depth_tag}\n{'='*70}")
            lib_name = f"E1_{event_name}_ctd{env_name}_{seabed_tag}{model_tag}{depth_tag}" + (f"_{args.tag}" if args.tag else "")
            if adia is not None:
                replica21 = adiabatic_library(env, make_ssp, range_grid_km, depth_grid_m, zr_all, lib_name,
                                              adia[0], adia[1], adia[2], dc1, dc2, drho)
            else:
                replica21 = kraken_library(env, ssp_obj, range_grid_km, depth_grid_m, zr_all, lib_name,
                                           conj=not args.no_conj)

            for vla_tag, vla_idx, vla_suffix in vla_cfgs:
                combined_tag = depth_tag + vla_suffix
                replica = normalize_replica(replica21[:, vla_idx, :])
                snaps, r_gps, t_min, snr, meta = ht.load_stft_data(
                    stft_path, args.freq, args.snr, args.segment, vla_indices=vla_idx)
                print(f"\n  [VLA {vla_tag}] {len(vla_idx)} elements | STFT {meta['n_test']} snaps, "
                      f"r=[{r_gps.min():.3f},{r_gps.max():.3f}] km")

                for proc in procs_sel:
                    basename = f"exp_KRAKEN_{run_tag}_{proc}"
                    ht.RESULTS_DIR = os.path.join("test_results_exp", basename)
                    os.makedirs(ht.RESULTS_DIR, exist_ok=True)
                    want_spec = spec_windows if (vla_tag == "21vla" and depth_tag.startswith("_zsscan")) else None
                    results, spectra = run_track(proc, processors[proc], snaps, r_gps, t_min, snr,
                                                 replica, depth_grid_m, range_grid_km, args.K, zs_true,
                                                 spec_windows=want_spec)
                    if args.r_offset_app or args.r_offset_ret:          # E1b: r_acoustic = r_GPS + Δ (per leg)
                        cpa_i = int(np.argmin(r_gps))
                        for rr in results:
                            if not np.isfinite(rr["r_est_km"]): continue
                            mid = rr["window"] + args.K // 2
                            off = args.r_offset_app if mid <= cpa_i else args.r_offset_ret
                            rr["r_est_km"] = rr["r_est_km"] - off / 1000.0
                            rr["dR_m"] = abs(rr["r_gps_km"] - rr["r_est_km"]) * 1000.0
                    ht.evaluate_and_save(results, meta, basename, args.segment, depth_tag=combined_tag)
                    plt.close("all")
                    if spectra:
                        npz = os.path.join(ht.RESULTS_DIR,
                                           f"{basename}_{event_name.lower()}_exp_{args.segment}{combined_tag}_spectra.npz")
                        np.savez_compressed(npz, range_grid_km=range_grid_km, depth_grid_m=depth_grid_m,
                                            windows=np.array(sorted(spectra)),
                                            **{f"w{w}_{k}": v for w, d in spectra.items() for k, v in d.items()})
                        print(f"[*] Spectra (E6): {npz}")
                    P, med, mdz, n = p_exp(results, cpa_r_km, args.r_max_km, zs_true)
                    dR_all = np.array([rr["dR_m"] for rr in results if np.isfinite(rr.get("r_est_km", np.nan))
                                       and cpa_r_km <= rr["r_gps_km"] <= args.r_max_km], float)
                    summary_rows.append(dict(event=event_name, ctd=env_name, seabed=seabed_tag, depth=depth_tag.strip("_"),
                                             vla=vla_tag, processor=proc, n_windows=n, P_exp_pct=round(P, 1),
                                             median_dR_m=round(med, 1), mean_abs_dz_m=round(mdz, 2),
                                             RMSE_dR_m=round(float(np.sqrt(np.mean(dR_all ** 2))), 1) if dR_all.size else float("nan"),
                                             MAE_dR_m=round(float(np.mean(dR_all)), 1) if dR_all.size else float("nan"),
                                             P100_pct=round(100.0 * float(np.mean(dR_all <= 100.0)), 1) if dR_all.size else float("nan"),
                                             chigh=env.cint.High, conj=not args.no_conj,
                                             adiabatic=(f"{adia[0]:g},{adia[1]:g},{adia[2]:g}" if adia else "")))
                    print(f"  >>> {event_name} {depth_tag.strip('_')} {vla_tag} {proc:8s}: "
                          f"P_exp={P:5.1f}%  median ΔR={med:.0f} m  mean|Δz|={mdz:.1f} m  (n={n})")

    # ── Summary table ───────────────────────────────────────────────────────
    if summary_rows:
        csv_path = os.path.join("test_results_exp", f"E1_summary_{run_tag}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\n{'='*70}\n 𝒫exp SUMMARY (|ΔR| ≤ 55 m & |Δz_s| ≤ 5 m, region r ∈ [CPA, {args.r_max_km} km]) — {run_tag}\n{'='*70}")
        print(f"{'event':6s} {'depth':14s} {'vla':10s} " + " ".join(f"{p:>10s}" for p in procs_sel))
        keys = sorted({(r['event'], r['depth'], r['vla']) for r in summary_rows},
                      key=lambda k: (events.index(k[0]), k[1], vla_sel.index({'21vla': '21', '11vla_on': '11on', '10vla_off': '10off'}[k[2]])))
        for ev, dp, vl in keys:
            cells = []
            for p in procs_sel:
                hit = [r for r in summary_rows if (r['event'], r['depth'], r['vla'], r['processor']) == (ev, dp, vl, p)]
                cells.append(f"{hit[0]['P_exp_pct']:10.1f}" if hit else f"{'—':>10s}")
            print(f"{ev:6s} {dp:14s} {vl:10s} " + " ".join(cells))
        print(f"\n→ {csv_path}")
    print("\n[*] Done.")


if __name__ == "__main__":
    main()
