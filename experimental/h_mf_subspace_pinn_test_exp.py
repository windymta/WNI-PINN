"""
==============================================================================
  MF-MUSIC TEST — SWELLEX-96 EXPERIMENTAL DATA — SINGLE SOURCE
==============================================================================
Adapter of h_mf_subspace_pinn_test_general.py for real data.

Unchanged: generate_3d_replica, mf_music_2D, load_model_from_checkpoint.

Differences from the simulation test:
  ① Target signal = real STFT from stft_raw_{event}.npz (no KRAKEN)
     → measured vector = conj(snaps[:, t])   [← MUST be conjugated!]
     Reason: replica = ψ×H₀¹ ≈ P_KRAKEN, measured ≈ P_KRAKEN* = conj(snaps)
  ② Ground truth = GPS track (r_gps_km) + known zs (9m cho 109Hz C-109-9S)
  ③ Test mode: sliding in time over all snapshots (or a subset)
  ④ No synthetic noise injection — the real noise is already in the STFT
  ⑤ Metrics: range RMSE and |ẑs - zs_true| versus time

Single-source test scenarios:
  A. RETREAT (not trained): tests generalization in time
  B. OFF-GRID range (interleaved with training): tests range interpolation
  C. OFF-GRID depth (VLA elements not used in training): tests depth interpolation

Usage:
  python h_mf_subspace_pinn_test_exp.py
  python h_mf_subspace_pinn_test_exp.py --model pinn_models_exp/exp_S5_...pth
  python h_mf_subspace_pinn_test_exp.py --segment retreat --snaps_per_point 30
==============================================================================
"""

import os
import sys
import platform
# Models, STFT data and results are relative to the script folder
# (<this folder>/pinn_models_exp, …/dataset_Swellex-96_exp_train/stft_data, …/test_results_exp),
# so that results of short training runs / intermediate models (tag _ep) are kept apart.
HERE = os.path.dirname(os.path.abspath(__file__))
import time
import argparse
import numpy as np
import scipy.special as sp
import matplotlib
import matplotlib.pyplot as plt
import torch
import json

matplotlib.rcParams['font.family']     = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Tahoma','Segoe UI','Arial','DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

import importlib
ENV_MODULE = 'S5'
_env = importlib.import_module(f'a_environment_{ENV_MODULE}')
frequency = _env.frequency
z1_bottom = _env.z1_bottom

from b_geomatry import field_ranges_km, vla_depths_swellex96
from d_mf_subspace_lib import mf_music_2D
from d_oceanpinn_model import load_model_from_checkpoint

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAME = os.path.join(
    HERE, "pinn_models_exp",
    "exp_baseline_orig_S5_109hz_r0p0to3p5km_both_tr60pct_vla11of21_n11539_plainsine256_20260731_230310.pth"
)

# ── EVENTS TEST ──────────────────────────────────────────────────────────
# The program automatically tests BOTH events in one run:
#   S5  — self-test    : model trained on S5, tested on S5
#   S59 — cross-test   : model trained on S5, tested on S59 (different day/SSP)
#
# S5  : CPA r=0.903km @ t=59min, r=[0.9,8.6km], t=[0,75min]
# S59 : CPA r=0.961km @ t=20min, r=[0.96,4.1km], t=[0,65min]
#         → the whole of S59 lies within [0.9, 4.1 km], nothing out of range
#
_STFT_DIR = os.path.join(HERE, "dataset_Swellex-96_exp_train", "stft_data")
EVENT_CONFIGS = [
    # (event_name, stft_file,                                    cpa_r_km)
    ('S5',  os.path.join(_STFT_DIR, 'stft_raw_s5.npz'),  0.90),
    ('S59', os.path.join(_STFT_DIR, 'stft_raw_s59.npz'), 0.96),
]

# STFT_FILE / TEST_EVENT kept for compatibility with the CLI --stft
TEST_EVENT = 'S5'   # no longer used directly, for reference only
STFT_FILE  = EVENT_CONFIGS[0][1]   # default = S5

# FREQ_HZ and ZS_TRUE_M are overridden automatically from the model config JSON.
# The values below are only a fallback when the config has no 'frequency' field.
FREQ_HZ      = 109.0    # Hz — default C-109-9S; overridden from the model config
ZS_TRUE_M    = 9.0      # m  — default C-109-9S; overridden from the model config

# Lookup: CW frequency → true source depth (SWellEx-96, calibrated)
_FREQ_TO_ZS = {
    49.0: 54.0,   # T-49-13
    109.0:  9.0,  # C-109-9S
    112.0: 54.0,  # T-49-13
    127.0:  9.0,  # C-109-9S
    130.0: 54.0,  # T-49-13
    145.0:  9.0,  # C-109-9S
    163.0:  9.0,  # C-109-9S
}

# Test segment: 'retreat' (not used in training), 'approach' (on-grid),
#               'offgrid' (interleaved with training, not used in training)
TEST_SEGMENT = 'all'  # 'retreat' | 'approach' | 'all'

# Number of snapshots per SCM (sliding window)
SNAPS_PER_POINT = 30    # ~41 s per estimate (1.365 s/snap × 30)

# Minimum SNR filter
SNR_MIN_DB = -500.0        # dB — removes snapshots with too much noise

# Replica range grid (km)
# Must start at the CPA (~0.9 km) to cover the whole training zone [0.9, 3 km]
# 1.0 is not used because it would miss [0.9, 1.0 km] of the training zone
RANGE_GRID_KM = np.arange(0.9, 4.21, 0.01)   # [0.9, 4.2] km, 10 m step
# 4.2 km covers the S59 retreat maximum of 4.111 km (S5 max = 8.6 km but only up to 4 km is needed)

# Replica depth grid (m) — the configuration of each mode is defined in DEPTH_CONFIGS
# main() automatically runs BOTH modes in one execution.
DEPTH_CONFIGS = [
    # (depth_grid_m,                            depth_tag)
    (np.array([ZS_TRUE_M]),                     f"_zsfixed{int(ZS_TRUE_M)}m"),
    (np.arange(5.0, 216.0, 1.0),               "_zsscan5to215m"),
]

# Global variable kept for compatibility with generate_3d_replica
DEPTH_GRID_M = DEPTH_CONFIGS[0][0]
_DEPTH_TAG   = DEPTH_CONFIGS[0][1]

# ── METRIC DOMAIN ────────────────────────────────────────────────────────
# METRIC_R_MIN_KM is set per event in main() from EVENT_CONFIGS[cpa_r_km]
# The default value below is only used when evaluate_and_save is called outside main()
METRIC_R_MIN_KM = 0.90    # overridden per-event trong main()
DATA_R_MAX_KM   = 3.0     # R_MAX_KM dataset training
METRIC_R_MAX_KM = float(RANGE_GRID_KM[-1])   # 4.0km

RESULTS_DIR = os.path.join(HERE, "test_results_exp")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
c_0 = 1500.0
k_0 = 2 * np.pi * FREQ_HZ / c_0
RECEIVE_ARRAY = vla_depths_swellex96   # 21 VLA elements, 94.125-212.25 m

# ── VLA test configurations ───────────────────────────────────────────────
# 3 scenarios: all 21 | 11 on-train (even) | 10 off-train (odd)
VLA_IDX_21  = np.arange(0, 21)       # all 21
VLA_IDX_11  = np.arange(0, 21, 2)    # 11 even elements — used in training
VLA_IDX_10  = np.arange(1, 21, 2)    # 10 odd elements — not used in training
VLA_CONFIGS = [
    # (tag,          indices,     suffix)
    ('21vla',        VLA_IDX_21,  '_21vla'),
    ('11vla_on',     VLA_IDX_11,  '_11vla_on'),
    ('10vla_off',    VLA_IDX_10,  '_10vla_off'),
]


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 1: PINN REPLICA GENERATION (unchanged from h_mf_subspace_pinn_test_general)
# ─────────────────────────────────────────────────────────────────────────────
def generate_3d_replica(model, device, gamma, range_grid_km=None,
                         depth_grid_m=None, receive_array=None):
    """
    Query PINN → replica matrix P(zs_cand, z_receiver, r).

    ψ_net × H₀¹ = P_replica ≈ P_KRAKEN  [H₀¹ convention, e^{-jωt}]
    → compared with conj(snaps) ≈ P_KRAKEN (see the test pipeline)

    receive_array: VLA depth array used for the replica (None → RECEIVE_ARRAY, 21 elements)
    """
    print("[*] Generating the PINN replica...")
    if range_grid_km is None:
        range_grid_km = field_ranges_km
    if depth_grid_m is None:
        depth_grid_m = DEPTH_GRID_M
    if receive_array is None:
        receive_array = RECEIVE_ARRAY

    ranges_m = range_grid_km * 1000.0
    print(f"    r: {ranges_m[0]/1000:.2f}–{ranges_m[-1]/1000:.2f} km "
          f"({len(ranges_m)} pts)")
    print(f"    zs: {depth_grid_m[0]:.0f}–{depth_grid_m[-1]:.0f} m "
          f"({len(depth_grid_m)} pts)")
    print(f"    z_receiver: {receive_array[0]:.1f}–{receive_array[-1]:.1f} m "
          f"({len(receive_array)} elements)")

    Zs_grid, Zr_grid, R_grid = np.meshgrid(
        depth_grid_m, receive_array, ranges_m, indexing='ij'
    )
    X_query = np.vstack((
        R_grid.flatten(),
        Zr_grid.flatten(),
        Zs_grid.flatten()
    )).T

    n_total = len(X_query)
    print(f"    Total query points: {n_total:,}")

    model.eval()
    batch_sz = 50_000
    P_re, P_im = [], []
    with torch.no_grad():
        for i in range(0, n_total, batch_sz):
            bX = torch.tensor(X_query[i:i+batch_sz],
                               dtype=torch.float32).to(device)
            pred = model(bX)
            P_re.append(pred[:, 0].cpu().numpy())
            P_im.append(pred[:, 1].cpu().numpy())

    Env = (np.concatenate(P_re) + 1j * np.concatenate(P_im)) * gamma
    H1  = sp.hankel1(0, k_0 * R_grid.flatten())
    P   = Env * H1   # P_replica = ψ_net × H₀¹ ≈ P_KRAKEN

    replica = P.reshape(len(depth_grid_m), len(receive_array), len(range_grid_km))
    print(f"    Replica shape: {replica.shape}  (n_zs, n_zr, n_r)")
    return replica, depth_grid_m, range_grid_km


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 2: LOADING THE EXPERIMENTAL STFT DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_stft_data(stft_file, freq_hz, snr_min_db, segment='all', vla_indices=None):
    """
    Loads stft_raw_{event}.npz and splits it by segment.

    Returns:
        snaps_test : (21, N_test) complex64  — STFT at freq_hz
        r_gps_test : (N_test,) float32       — GPS range (km)
        t_min_test : (N_test,) float32       — time (min)
        snr_test   : (N_test,) float32       — SNR₁
        meta       : dict
    """
    d    = np.load(stft_file, allow_pickle=True)
    f_key  = f'{int(freq_hz)}hz'
    snaps  = d[f'snaps_{f_key}']        # (21, N_snap) complex64
    r_gps  = d['r_gps_km']              # (N_snap,)
    t_min  = d['t_snaps_min']           # (N_snap,)
    snr    = d[f'snr1_{f_key}']         # (N_snap,)
    cpa_t  = float(d['cpa_t_min'])
    cpa_r  = float(d['cpa_r_km'])
    zs_file = float(d[f'zs_{f_key}'])
    src_name = str(d[f'src_{f_key}'][0])

    # Split approach / retreat at the CPA
    cpa_idx = int(np.argmin(r_gps))
    mask_approach = np.zeros(len(r_gps), dtype=bool)
    mask_retreat  = np.zeros(len(r_gps), dtype=bool)
    mask_approach[:cpa_idx + 1] = True
    mask_retreat[cpa_idx:]      = True

    if segment == 'approach':
        mask_seg = mask_approach
    elif segment == 'retreat':
        mask_seg = mask_retreat
    else:
        mask_seg = np.ones(len(r_gps), dtype=bool)

    # SNR + segment filter
    mask_snr = np.isfinite(snr) & (snr >= snr_min_db)
    mask     = mask_seg & mask_snr

    # S59: drop the turning segment (the vessel turns back after receding)
    _is_s59 = 's59' in os.path.basename(stft_file).lower()
    if _is_s59:
        # After the CPA, find the farthest point (retreat_max_idx) — that is the turning point
        r_after_cpa      = r_gps[cpa_idx:]
        retreat_max_local = int(np.argmax(r_after_cpa))
        retreat_max_idx   = cpa_idx + retreat_max_local
        mask_before_turn  = np.zeros(len(r_gps), dtype=bool)
        mask_before_turn[:retreat_max_idx + 1] = True
        n_before = int(mask.sum())
        mask = mask & mask_before_turn
        n_after = int(mask.sum())
        print(f"[S59] Cutting the turning segment: keeping up to idx={retreat_max_idx} "
              f"(r={r_gps[retreat_max_idx]:.3f}km, t={t_min[retreat_max_idx]:.1f}min); "
              f"snaps: {n_before}→{n_after}")

    # Event name from the file name (stft_raw_s5.npz → 'S5')
    event_name = os.path.basename(stft_file).replace('stft_raw_','').replace('.npz','').upper()
    meta = {
        'n_total':   len(r_gps),
        'n_test':    int(mask.sum()),
        'cpa_r_km':  cpa_r,
        'cpa_t_min': cpa_t,
        'zs_m':      zs_file,
        'src_name':  src_name,
        'segment':   segment,
        'event':     event_name,   # 'S5' or 'S59'
    }
    snaps_out = snaps[:, mask].astype(np.complex64)
    if vla_indices is not None:
        snaps_out = snaps_out[vla_indices, :]
    return (snaps_out, r_gps[mask], t_min[mask], snr[mask], meta)


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 3: MF-MUSIC SLIDING WINDOW
# ─────────────────────────────────────────────────────────────────────────────
def run_mfmusic_track(snaps_test, r_gps_test, t_min_test, snr_test,
                       replica, depth_grid_m, range_grid_km,
                       snaps_per_point, model_basename, segment):
    """
    Slides a K-snapshot window and estimates (r̂, ẑs) at each time.

    ⚠ KEY: measured = conj(snaps[:, window])
       Since replica ≈ P_KRAKEN and measured (raw STFT) ≈ P_KRAKEN*
       → conjugation is needed so that replica ≈ measured ✓

    Returns:
        results: list[dict] — one result dict per window
    """
    N    = snaps_test.shape[1]
    K    = snaps_per_point
    n_windows = max(1, N - K + 1)   # sliding (stride=1)

    print(f"\n[*] Sliding window MF-MUSIC:")
    print(f"    N_snap={N}, K={K}, n_windows={n_windows}")
    print(f"    Replica: {replica.shape}")
    print()

    results = []
    t0 = time.time()

    for w in range(n_windows):
        sl = slice(w, w + K)

        # Centre snapshot of the window
        mid      = w + K // 2
        r_true   = float(r_gps_test[mid])
        t_center = float(t_min_test[mid])
        snr_mid  = float(snr_test[mid])

        # ── Measured vector: conj(snaps) ← MUST be conjugated! ──────────────
        measured_raw = snaps_test[:, sl].astype(np.complex128)   # (21, K)
        measured     = np.conj(measured_raw)                       # ← conj!
        # Because: STFT ≈ P_KRAKEN*, replica ≈ P_KRAKEN
        # → conj(STFT) ≈ P_KRAKEN ≈ replica  → MF-MUSIC is correct ✓

        # ── MF-MUSIC ─────────────────────────────────────────────────────
        try:
            _, est_ranges, est_depths, spectrum_db = mf_music_2D(
                incident     = measured,
                range_grid   = range_grid_km,
                depth_grid   = depth_grid_m,
                replica_matrix = replica,
                sources      = 1,
            )
            if len(est_ranges) > 0:
                r_est  = float(est_ranges[0])
                zs_est = float(est_depths[0])
                dR     = abs(r_true - r_est) * 1000.0   # m
                dZ     = abs(zs_est - ZS_TRUE_M)
            else:
                r_est = zs_est = dR = dZ = np.nan

        except Exception as e:
            r_est = zs_est = dR = dZ = np.nan

        results.append({
            'window'  : w,
            't_min'   : t_center,
            'r_gps_km': r_true,
            'r_est_km': r_est,
            'zs_est_m': zs_est,
            'dR_m'    : dR,
            'dZ_m'    : dZ,
            'snr_dB'  : snr_mid,
        })

        if w % 50 == 0 or w == n_windows - 1:
            eta = (time.time() - t0) / max(1, w+1) * (n_windows - w - 1)
            print(f"  [{w+1:4d}/{n_windows}] t={t_center:.1f}min "
                  f"r_GPS={r_true:.3f}km r̂={r_est:.3f}km "
                  f"ẑs={zs_est:.0f}m "
                  f"ΔR={dR:.0f}m ΔZ={dZ:.0f}m "
                  f"SNR={snr_mid:.1f}dB ETA={eta:.0f}s")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 4: EVALUATION AND SAVING OF THE RESULTS
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_and_save(results, meta, model_basename, segment, depth_tag=''):
    """Computes the metrics and plots with 2 separate regions:
      - Training zone  [METRIC_R_MIN, DATA_R_MAX]  : real data + PDE
      - Extrapolation  [DATA_R_MAX,   METRIC_R_MAX] : PDE only, no data
    The RMSE metric is reported separately for each region.
    The file name gets depth_tag so that the fixed-zs and zs-search modes do not overwrite each other.
    """
    valid = [r for r in results if not np.isnan(r['dR_m'])]
    N_valid = len(valid)
    if N_valid == 0:
        print("[WARN] No valid results.")
        return

    dR_arr = np.array([r['dR_m']     for r in valid])
    r_gps  = np.array([r['r_gps_km'] for r in valid])
    r_est  = np.array([r['r_est_km'] for r in valid])
    t_arr  = np.array([r['t_min']    for r in valid])

    # ── Masks of the 3 regions ──────────────────────────────────────────────────────
    # Training zone: r ∈ [METRIC_R_MIN, DATA_R_MAX]
    mask_train = (r_gps >= METRIC_R_MIN_KM) & (r_gps <= DATA_R_MAX_KM)
    # Extrapolation zone: r ∈ (DATA_R_MAX, METRIC_R_MAX]
    mask_extrap = (r_gps > DATA_R_MAX_KM) & (r_gps <= METRIC_R_MAX_KM)
    # Total in-domain (both)
    mask_all_dom = (r_gps >= METRIC_R_MIN_KM) & (r_gps <= METRIC_R_MAX_KM)

    def _metrics(mask):
        if mask.sum() == 0:
            return None, None, 0
        d = dR_arr[mask]
        return float(np.sqrt(np.mean(d**2))), float(np.median(d)), int(mask.sum())

    rmse_tr,  med_tr,  N_tr  = _metrics(mask_train)
    rmse_ext, med_ext, N_ext = _metrics(mask_extrap)
    rmse_all, med_all, N_all = _metrics(mask_all_dom)

    # ── Build the summary lines (used for both print and the txt file) ─────────────────
    sep    = '=' * 70
    lines_summary = [
        sep,
        f" TEST RESULTS — {model_basename}{depth_tag}",
        f" Segment: {segment}  |  N_total={N_valid}",
        sep,
    ]
    if rmse_tr is not None:
        d_tr   = dR_arr[mask_train]
        pct100 = 100*(d_tr <= 100).mean()
        pct50  = 100*(d_tr <=  50).mean()
        pct20  = 100*(d_tr <=  20).mean()
        lines_summary.append(
            f" Training zone  r=[{METRIC_R_MIN_KM:.1f},{DATA_R_MAX_KM:.1f}]km"
            f"  N={N_tr:4d}:  RMSE={rmse_tr:.0f}m  Median={med_tr:.0f}m")
        lines_summary.append(f"   ΔR≤100m: {pct100:5.1f}%")
        lines_summary.append(f"   ΔR≤50m : {pct50:5.1f}%")
        lines_summary.append(f"   ΔR≤20m : {pct20:5.1f}%")
    if rmse_ext is not None:
        lines_summary.append(
            f" Extrapolation  r=[{DATA_R_MAX_KM:.1f},{METRIC_R_MAX_KM:.1f}]km"
            f"  N={N_ext:4d}:  RMSE={rmse_ext:.0f}m  Median={med_ext:.0f}m"
            f"  (PDE-only, no data)")
    if rmse_all is not None:
        lines_summary.append(
            f" Combined [{METRIC_R_MIN_KM:.1f}-{METRIC_R_MAX_KM:.1f}km]"
            f"                N={N_all:4d}:  RMSE={rmse_all:.0f}m")
    lines_summary.append(sep)
    for l in lines_summary:
        print(l)

    # ── File name: add event + depth_tag ─────────────────────────────────
    event_name = meta.get('event', 'S5')
    run_name = f"{model_basename}_{event_name.lower()}_exp_{segment}{depth_tag}"

    # ── Save text — summary + all window data ───────────────────
    txt_path = os.path.join(RESULTS_DIR, f"{run_name}_track.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        # Model information header
        f.write(f"Model: {model_basename}\n")
        f.write(f"Event: {meta.get('src_name','?')}  zs_true={ZS_TRUE_M}m\n")
        f.write(f"DepthMode: {depth_tag}\n")
        f.write(f"RANGE_GRID: [{RANGE_GRID_KM[0]:.2f}, {RANGE_GRID_KM[-1]:.2f}]km"
                f"  step={RANGE_GRID_KM[1]-RANGE_GRID_KM[0]:.3f}km\n")
        f.write("\n")
        # Summary metrics — identical to the screen log
        for l in lines_summary:
            f.write(l + "\n")
        f.write("\n")
        # Window-by-window data
        f.write(f"{'t_min':>8} {'r_GPS':>8} {'r_est':>8} {'zs_est':>8} "
                f"{'dR_m':>8} {'zone':>6} {'SNR':>6}\n")
        for r in results:
            rg = r['r_gps_km']
            if METRIC_R_MIN_KM <= rg <= DATA_R_MAX_KM:
                zone = 'train'
            elif DATA_R_MAX_KM < rg <= METRIC_R_MAX_KM:
                zone = 'extrap'
            else:
                zone = 'out'
            f.write(f"{r['t_min']:8.2f} {rg:8.3f} "
                    f"{r.get('r_est_km',np.nan):8.3f} "
                    f"{r.get('zs_est_m',np.nan):8.1f} "
                    f"{r.get('dR_m',np.nan):8.1f} "
                    f"{zone:>6} "
                    f"{r.get('snr_dB',np.nan):6.1f}\n")
    print(f"\n[*] Text: {txt_path}")

    # ── Plot (2 panels) — 2 separately coloured regions ─────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    # Limit the x axis to the region with valid snapshots (within the metric domain)
    # → skips the "tail" when r >> 4 km (S5 approaches from 8.6 km)
    t_dom_all = t_arr[mask_all_dom]
    if len(t_dom_all):
        _t_margin = 3.0   # 3-min margin on each side
        _xlim = (max(0, t_dom_all.min() - _t_margin),
                 t_dom_all.max() + _t_margin)
    else:
        _xlim = (t_arr.min(), t_arr.max())

    title_line1 = f"MF-MUSIC Test ({event_name}) — {model_basename}{depth_tag}"
    title_parts = [f"Segment={segment}"]
    if rmse_tr  is not None: title_parts.append(
        f"Train RMSE={rmse_tr:.0f}m(Med={med_tr:.0f}m)")
    if rmse_ext is not None: title_parts.append(
        f"Extrap RMSE={rmse_ext:.0f}m")
    fig.suptitle(f"{title_line1}\n{'  |  '.join(title_parts)}",
                 fontsize=10, fontweight='bold')

    # Time interval of each region
    t_train  = t_arr[mask_train]
    t_extrap = t_arr[mask_extrap]

    for ax in axes:
        # Training zone — green
        if len(t_train):
            ax.axvspan(t_train.min(), t_train.max(),
                       alpha=0.08, color='green', zorder=0,
                       label=f'Training data [{METRIC_R_MIN_KM:.1f}–{DATA_R_MAX_KM:.1f}km]')
        # Extrapolation zone — light orange
        if len(t_extrap):
            ax.axvspan(t_extrap.min(), t_extrap.max(),
                       alpha=0.10, color='orange', zorder=0,
                       label=f'Extrapolation [{DATA_R_MAX_KM:.1f}–{METRIC_R_MAX_KM:.1f}km]')

    # Panel 1: Range track
    axes[0].plot(t_arr, r_gps, 'k-', lw=1.5, label='GPS (ground truth)', zorder=5)
    # Training zone estimates
    if mask_train.any():
        lbl_tr = f'MF-MUSIC training zone'
        if rmse_tr: lbl_tr += f' (RMSE={rmse_tr:.0f}m)'
        axes[0].scatter(t_arr[mask_train], r_est[mask_train], s=8,
                        c='steelblue', alpha=0.80, label=lbl_tr, zorder=4)
    # Extrapolation zone estimates
    if mask_extrap.any():
        lbl_ex = f'MF-MUSIC extrap zone'
        if rmse_ext: lbl_ex += f' (RMSE={rmse_ext:.0f}m)'
        axes[0].scatter(t_arr[mask_extrap], r_est[mask_extrap], s=8,
                        c='darkorange', alpha=0.70, label=lbl_ex, zorder=4)
    # Out-of-range estimates
    mask_oob = ~mask_all_dom
    if mask_oob.any():
        axes[0].scatter(t_arr[mask_oob], r_est[mask_oob], s=4,
                        c='lightgray', alpha=0.4, label='out-of-range', zorder=3)
    axes[0].axhline(METRIC_R_MIN_KM, color='green',  ls=':', lw=0.8, alpha=0.5)
    axes[0].axhline(DATA_R_MAX_KM,   color='orange', ls='--', lw=1.0, alpha=0.7,
                    label=f'Data boundary ({DATA_R_MAX_KM:.0f}km)')
    axes[0].axhline(METRIC_R_MAX_KM, color='red',    ls=':', lw=0.8, alpha=0.4)
    axes[0].set_ylabel('Range (km)', fontsize=10)
    axes[0].set_title(f'Source range estimate versus time — Event {event_name}')
    axes[0].legend(fontsize=8, loc='upper right', ncol=2)
    axes[0].grid(alpha=0.3)
    axes[0].set_ylim(bottom=0)
    axes[0].set_xlim(_xlim)

    # Panel 2: ΔR — 2 regions in different colours
    if mask_train.any():
        dR_tr = dR_arr[mask_train]
        axes[1].plot(t_arr[mask_train], dR_tr, color='steelblue', lw=0.9,
                     alpha=0.85, label='ΔR training zone')
        if med_tr: axes[1].axhline(med_tr, color='steelblue', ls='--', lw=1.2,
                                    label=f'Median(train)={med_tr:.0f}m')
        if rmse_tr: axes[1].axhline(rmse_tr, color='navy', ls=':', lw=1.2,
                                     label=f'RMSE(train)={rmse_tr:.0f}m')
    if mask_extrap.any():
        dR_ex = dR_arr[mask_extrap]
        axes[1].plot(t_arr[mask_extrap], dR_ex, color='darkorange', lw=0.9,
                     alpha=0.85, label='ΔR extrapolation zone')
        if med_ext: axes[1].axhline(med_ext, color='darkorange', ls='--', lw=1.2,
                                     label=f'Median(extrap)={med_ext:.0f}m')
    axes[1].set_ylabel('ΔR (m)', fontsize=10)
    axes[1].set_xlabel('Time (min from the start of the event)', fontsize=10)
    axes[1].set_title('Range estimation error by region')
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim(bottom=0)

    plt.tight_layout()
    jpg_path = os.path.join(RESULTS_DIR, f"{run_name}_track.jpg")
    plt.savefig(jpg_path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"[*] Plot: {jpg_path}")

    return {
        'rmse_train': rmse_tr, 'med_train': med_tr,
        'rmse_extrap': rmse_ext, 'med_extrap': med_ext,
        'n_valid': N_valid,
    }



# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main(args=None):
    # Global declaration before any line using the variables — required by Python
    global FREQ_HZ, k_0, ZS_TRUE_M, DEPTH_CONFIGS, DEPTH_GRID_M, _DEPTH_TAG
    global METRIC_R_MIN_KM, RANGE_GRID_KM, DATA_R_MAX_KM, METRIC_R_MAX_KM, RESULTS_DIR

    parser = argparse.ArgumentParser(
        description='MF-MUSIC test with experimental data (single source)'
    )
    parser.add_argument('--model',    default=MODEL_NAME)
    parser.add_argument('--stft',     default=STFT_FILE)
    parser.add_argument('--freq',     type=float, default=FREQ_HZ)
    parser.add_argument('--segment',  default=TEST_SEGMENT,
                        choices=['approach', 'retreat', 'all'])
    parser.add_argument('--snr',      type=float, default=SNR_MIN_DB)
    parser.add_argument('--snaps_per_point', type=int, default=SNAPS_PER_POINT)
    cfg = parser.parse_args(args)

    model_basename = os.path.splitext(os.path.basename(cfg.model))[0]

    # Separate subfolder for this model in test_results_exp/
    RESULTS_DIR = os.path.join(HERE, 'test_results_exp', model_basename)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"[*] Results dir: {RESULTS_DIR}")

    print("=" * 70)
    print(f" MF-MUSIC TEST — EXPERIMENTAL")
    print("=" * 70)
    print(f" Model   : {cfg.model}")
    print(f" Events  : {[e for e,_,_ in EVENT_CONFIGS]}  (both tested automatically)")
    print(f" Depths  : {[tag for _,tag in DEPTH_CONFIGS]}  (both modes automatically)")
    print(f" VLA     : {[tag for tag,_,_ in VLA_CONFIGS]}  (3 VLA scenarios)")
    print(f" Freq    : (auto-detected from the model config)")
    print(f" Segment : {cfg.segment}  |  K = {cfg.snaps_per_point} snaps/point")
    print(f" SNR min : {cfg.snr} dB")
    print(f" Total runs: {len(EVENT_CONFIGS)} events × {len(DEPTH_CONFIGS)} depths"
          f" × {len(VLA_CONFIGS)} VLA = {len(EVENT_CONFIGS)*len(DEPTH_CONFIGS)*len(VLA_CONFIGS)} results")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    # 1. Load the model — once for all events and depths
    if not os.path.isfile(cfg.model):
        print(f"[ERROR] Model not found: {cfg.model}"); return
    model, ckpt = load_model_from_checkpoint(cfg.model, device)
    gamma = float(ckpt.get('gamma', 1.0))
    print(f"[*] Loaded model  gamma={gamma:.4e}")
    print(f"    X_min={ckpt['X_min']}  X_max={ckpt['X_max']}")

    # ── Auto-detect FREQ_HZ and ZS_TRUE_M from the model config JSON ────────────────
    # Avoids confusing 109 Hz (C-109-9S) and 112 Hz (T-49-13)
    cfg_json = cfg.model.replace('.pth', '_config.json')
    if os.path.isfile(cfg_json):
        import json as _json
        _mcfg = _json.load(open(cfg_json, encoding='utf-8'))
        _freq_cfg = _mcfg.get('frequency', None)
        if _freq_cfg is not None and abs(float(_freq_cfg) - FREQ_HZ) > 0.5:
            FREQ_HZ   = float(_freq_cfg)
            k_0       = 2 * np.pi * FREQ_HZ / c_0
            ZS_TRUE_M = _FREQ_TO_ZS.get(FREQ_HZ, ZS_TRUE_M)
            DEPTH_CONFIGS = [
                (np.array([ZS_TRUE_M]),   f"_zsfixed{int(ZS_TRUE_M)}m"),
                (np.arange(5.0, 216.0, 1.0), "_zsscan5to215m"),
            ]
            DEPTH_GRID_M = DEPTH_CONFIGS[0][0]
            _DEPTH_TAG   = DEPTH_CONFIGS[0][1]
            print(f"[AUTO] Config → FREQ={FREQ_HZ:.1f}Hz  "
                  f"k0={k_0:.5f}rad/m  ZS_TRUE={ZS_TRUE_M:.1f}m")
        else:
            print(f"[AUTO] Config → FREQ={FREQ_HZ:.1f}Hz (unchanged)  "
                  f"ZS_TRUE={ZS_TRUE_M:.1f}m")
    else:
        print(f"[WARN] {os.path.basename(cfg_json)} not found "
              f"→ using FREQ={FREQ_HZ:.1f}Hz, ZS_TRUE={ZS_TRUE_M:.1f}m")
    # Update RANGE_GRID from r_max_km of the model config (removes the extrapolation region)
    if os.path.isfile(cfg_json):
        _r_max_km_cfg = None
        try:
            import json as _json2
            _mcfg2 = _json2.load(open(cfg_json, encoding='utf-8'))
            _r_max_km_cfg = float(_mcfg2.get('r_max_km', 0.0))
        except Exception:
            pass
        if _r_max_km_cfg and _r_max_km_cfg > 0:
            _cpa_min = min(cpa for _, _, cpa in EVENT_CONFIGS)
            RANGE_GRID_KM   = np.arange(_cpa_min, _r_max_km_cfg + 0.005, 0.01)
            DATA_R_MAX_KM   = _r_max_km_cfg
            METRIC_R_MAX_KM = _r_max_km_cfg
            print(f"[CONFIG] r_max_km={_r_max_km_cfg:.3f}km (from the model config) "
                  f"→ RANGE_GRID=[{RANGE_GRID_KM[0]:.3f},{RANGE_GRID_KM[-1]:.3f}]km "
                  f"(no extrapolation, no extrapolation zone)")
        else:
            print(f"[CONFIG] r_max_km not found in the config → keeping the default RANGE_GRID")

    print(f"[*] Config test: FREQ={FREQ_HZ:.1f}Hz  k0={k_0:.5f}rad/m  "
          f"ZS_TRUE={ZS_TRUE_M:.1f}m  snaps=snaps_{int(FREQ_HZ)}hz")

    # Vong ngoai: DEPTH × VLA
    for depth_grid_m, depth_tag in DEPTH_CONFIGS:
        n_d = len(depth_grid_m)
        print(f"\n{'='*70}")
        print(f" DEPTH MODE: {depth_tag}  ({n_d} depth(s): {depth_grid_m[0]:.0f}-{depth_grid_m[-1]:.0f}m)")
        print(f"{'='*70}")

        for vla_tag, vla_indices, vla_suffix in VLA_CONFIGS:
            vla_array = RECEIVE_ARRAY[vla_indices]
            print(f"\n  [VLA] {vla_tag}: {len(vla_array)} elements "
                  f"zr=[{vla_array[0]:.1f},{vla_array[-1]:.1f}]m")

            replica, depth_grid, range_grid = generate_3d_replica(
                model, device, gamma,
                range_grid_km=RANGE_GRID_KM,
                depth_grid_m=depth_grid_m,
                receive_array=vla_array,
            )
            combined_tag = depth_tag + vla_suffix

            for event_name, stft_path, cpa_r_km in EVENT_CONFIGS:
                _sep2 = '-' * 70
                label = 'self-test' if event_name == 'S5' else 'cross-test'
                print(f"\n{_sep2}")
                print(f" EVENT: {event_name}  ({label})  |  CPA ~{cpa_r_km:.2f}km  |  VLA: {vla_tag}")
                print(_sep2)

                METRIC_R_MIN_KM = cpa_r_km

                if not os.path.isfile(stft_path):
                    print(f"[SKIP] Khong tim thay STFT: {stft_path}"); continue
                snaps_test, r_gps_test, t_min_test, snr_test, meta = load_stft_data(
                    stft_path, FREQ_HZ, cfg.snr, cfg.segment,
                    vla_indices=vla_indices,
                )
                print(f"[*] STFT: {meta['n_test']} snaps  "
                      f"CPA={meta['cpa_r_km']:.3f}km  "
                      f"r=[{r_gps_test.min():.3f},{r_gps_test.max():.3f}]km  "
                      f"snaps.shape={snaps_test.shape}")

                results = run_mfmusic_track(
                    snaps_test, r_gps_test, t_min_test, snr_test,
                    replica, depth_grid, range_grid,
                    snaps_per_point=cfg.snaps_per_point,
                    model_basename=model_basename,
                    segment=cfg.segment,
                )

                evaluate_and_save(results, meta, model_basename, cfg.segment,
                                  depth_tag=combined_tag)

    n_runs = len(EVENT_CONFIGS) * len(DEPTH_CONFIGS)
    print(f"[*] Done: {n_runs} runs. Results in: {RESULTS_DIR}/")



if __name__ == '__main__':
    main()