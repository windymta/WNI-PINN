"""
e_pinn_dataset_real.py
======================
Builds the PINN training data set from the SWellEx-96 measured data
(stft_raw_{event}.npz), replacing / complementing the simulated KRAKEN data.

OUTPUT FORMAT: identical to the simulation data set (e_pinn_dataset_3D.py):
  X_train  : (N, 3) float64  — (r_m, z_receiver_m, zs_m)
  Y_train  : (N, 2) float64  — (Re(ψ_norm), Im(ψ_norm))
  gamma    : float           — normalization constant
  z_profile: (M,)  float64   — dense SSP depth grid (0.1 m step)
  c_profile: (M,)  float64   — sound speed at z_profile
  norm_method: str
  n_zs, n_zr, n_r: int       — size metadata

ENVELOPE EXTRACTION PRINCIPLE (H₀¹ convention — consistent with the KRAKEN simulation):
  scipy STFT: X[k] = Σ x[n] e^{-j2πkn/N} → STFT(f>0) ≈ P_kraken* / 2
  Hence: snaps ≈ P_kraken* = ψ_kraken* × H₀²(k₀r)
  Fix: ψ_exp = conj(snaps) / H₀¹  ≈ ψ_kraken  ← smooth, consistent with the simulation

SAMPLING STRATEGY (interleaved on-grid / off-grid):
  1. Split into APPROACH (r decreasing) / RETREAT (r increasing) at the CPA
  2. Sort by range → take every K-th snapshot (K = 100/TRAIN_RANGE_PCT)
     - Training (on-grid r): snap[0, K, 2K, ...]
     - Off-grid r:           the remaining snapshots (between the training ones)
  3. VLA_SUBSET: 11 interleaved elements → off-grid depth = the 10 elements in between
  → 4 splits: train | offgrid_r | offgrid_z | offgrid_rz

USAGE:
  python e_pinn_dataset_real.py
  python e_pinn_dataset_real.py --train_pct 50 --events S5 --r_max 3.0
  python e_pinn_dataset_real.py --train_pct 33 --direction approach
  # source range (x_source_range_correction.py), approach leg only, exactly 87 labeled snapshots
  python e_pinn_dataset_real.py --direction approach --stft_variant src25 --n_snap_train 87 --smooth_gps 0 --train_pct 5
  # labels equally spaced by 110 m in range, like the simulation grid (g110)
  python e_pinn_dataset_real.py --events S5 --direction approach --stft_variant src25 --range_step_m 110 --smooth_gps 0 --r_min 0 --r_max 3.5 --snr -999 --norm max_abs
  # labels on ALL 21 elements (no withheld element → offgrid_z, offgrid_rz empty; tag _vla21of21) — data set of the revised manuscript
  python e_pinn_dataset_real.py --events S5 --direction approach --stft_variant src25 --range_step_m 110 --smooth_gps 0 --r_min 0 --r_max 3.5 --snr -999 --norm max_abs --vla 21
"""

import os
import sys
import time
import numpy as np
import scipy.special as sp
from scipy.interpolate import CubicSpline

# Diagnostic plotting functions — kept in a separate file for easy editing
from e_pinn_dataset_real_plot import run_all_plots

# ==============================================================================
# CONFIG — CHANGE THESE PARAMETERS
# ==============================================================================

# CW frequency (Hz). Supported: 49, 109, 112, 130 (available); 127, 145, 163 (need preprocessing)
FREQ_HZ = 109.0

# ── FM MASK — removes the snapshots with FM chirp transmissions ──────────────────────────────
# Applies only to the T-49-13 source (zs = 54 m): 49, 112, 130 Hz,...
# C-109-9S (zs = 9 m): 109, 127, 145, 163 Hz — continuous CW, NO mask needed.
# Reference: e_pinn_dataset_real_fm_analysis.py (detect_fm_periods)
USE_FM_MASK = False   # True = remove the FM periods from the training + eval data

# Event: 'S5', 'S59', or ['S5', 'S59']
EVENTS = ['S5']

# Range interval (km)
# Note: the far-field approximation H₀¹(k₀r) is valid for k₀r >> 1.
#   At the S5 CPA (r = 0.903 km, f = 109 Hz): k₀r = 2π×109/1500 × 903 ≈ 412 >> 1 → OK
#   No need to cut r < 1 km as before. R_MIN_KM = 0.0 keeps everything, including the CPA.
R_MIN_KM = 0.0
R_MAX_KM = 3.5

# Minimum SNR₁ threshold (dB).
# C-109-9S (zs = 9 m): no FM transmissions, hence no abrupt SNR drops.
# SNR₁₀₉ over r = [0.9, 3] km: median ≈ 11 dB, about 15.6 dB even at the CPA → keep everything.
SNR_MIN_DB = -999.0

# Normalization method: 'max_abs' | 'percentile99' | 'none'
#
# ASSESSMENT ACCORDING TO THE PAPERS:
#   Tang et al. 2025 (PreT-OceanPINN): gamma = max_i |ψ(r_mi, z_im)| → 'max_abs'
#   Huang et al. 2025 (Envelope Smoothing): "normalized by respective maximum values"
#   → Both papers use 'max_abs', ensuring |Y_norm| ≤ 1 (best for SIREN [-1,1])
#
# Comparison on the new data set (r ≤ 3 km, both):
#   max_abs    : gamma=1.627e-3, |Y|∈[0,0.96], no point > 1  ← CHOSEN
#   percentile99: gamma=1.135e-3, 0.2% of the points clipped > 1, departs from the paper convention
#   rms         : |Y| up to 2.9 → too wide, not good for SIREN
NORM_METHOD = 'max_abs'

# ── DIRECTION: APPROACH / RETREAT ─────────────────────────────────────────────
# S5/S59: the source approaches and then recedes → each range appears twice (approach + retreat)
# 'both': take both phases → more N_snap, and each range has 2 observations independent
#         in time (checks the consistency of the acoustic field, more robust)
DIRECTION = 'both'   # 'approach' | 'retreat' | 'both'

# ── SPARSE RANGE: INTERLEAVED SAMPLING (on-grid / off-grid) ────────────────────────
# TRAIN_RANGE_PCT = 100 → K = 1: ALL snapshots go into training, no off-grid split.
# Suitable when the goal is the maximum amount of training data (no separate eval set needed).
# eval.npz then has empty arrays — this is the intended behaviour.
TRAIN_RANGE_PCT = 2   # % of the snapshots used for training [10–100]

# ── SMOOTH GPS: SMOOTHING OF THE RANGE LABELS (label-noise causality experiment) ─────────
# 0 = off (original labels). W (ODD number >= 5, e.g. 7) = smooth the 1-min GPS series
# with a 2nd-order fit over a W-min window (equivalent to Savitzky–Golay) BEFORE interpolating
# the labels to each snapshot. Removes the GPS jitter σ ≈ 10–20 m correlated in 1-min
# blocks. The output data set gets the
# tag _sgpsW and the metadata 'gps_smooth_window'. The CLI option --smooth_gps overrides it.
SMOOTH_GPS = 7        # 0 = off | 7 = 7-min window

# ── SPARSE VLA (on-grid / off-grid theo depth) ────────────────────────────────
# Indices (0-based) of the VLA elements used for training.
# The others → off-grid depth test (the PINN must extrapolate in depth).
#
# None = all 21 elements (no off-grid depth test)
#
# 11 interleaved (even) elements: [0,2,4,6,8,10,12,14,16,18,20]
#   Training z : 94.1, 105.4, 116.6, 127.9, 139.1, 150.4, 161.6, 172.9, 184.1, 195.4, 206.6 m
#   Off-grid z : 99.8, 111.0, 122.3, 133.5, 144.8, 156.0, 167.3, 178.5, 189.8, 201.0 m
#                (between the training depths → tests interpolation in depth)
# 11 interleaved (even) elements — DATA CONSTRAINT only at these 11 positions
# the other 10 (odd) elements → no measured data, the PINN must infer them through the PDE
# Scientific scenario: the PDE enforces the physics over the WHOLE zr = [0, 216.5] m
#   → the 11 measured VLA elements = anchor constraint
#   → the other 10 VLA elements = test of interpolation in depth (VLA interpolation)
#   → every intermediate depth between VLA elements = test of PDE-driven depth generalization
VLA_SUBSET = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]   # 11 measured elements (the CLI option --vla 21 uses all 21 elements)
# all 21 elements (no off-grid depth test)

# Random seed
SEED = 42

# ==============================================================================
# SWELLEX-96 FREQUENCY METADATA
# Source: S5/S59 source frequencies.txt
# ==============================================================================
FREQ_META = {
     49.0: {'source': 'T-49-13',  'zs_m': 54.0},
     64.0: {'source': 'T-49-13',  'zs_m': 54.0},
     79.0: {'source': 'T-49-13',  'zs_m': 54.0},
     94.0: {'source': 'T-49-13',  'zs_m': 54.0},
    109.0: {'source': 'C-109-9S', 'zs_m':  9.0},
    112.0: {'source': 'T-49-13',  'zs_m': 54.0},
    127.0: {'source': 'C-109-9S', 'zs_m':  9.0},
    130.0: {'source': 'T-49-13',  'zs_m': 54.0},
    145.0: {'source': 'C-109-9S', 'zs_m':  9.0},
    148.0: {'source': 'T-49-13',  'zs_m': 54.0},
    163.0: {'source': 'C-109-9S', 'zs_m':  9.0},
    166.0: {'source': 'T-49-13',  'zs_m': 54.0},
    198.0: {'source': 'C-109-9S', 'zs_m':  9.0},
    232.0: {'source': 'C-109-9S', 'zs_m':  9.0},
}

# ==============================================================================
# PHYSICAL PARAMETERS OF THE ENVIRONMENT
# ==============================================================================
C_0      = 1500.0   # reference sound speed (m/s)
Z1_BOTTOM = 216.5   # bottom of the water column (m) — used for the PINN domain

# ==============================================================================
# MAP EVENT → ENVIRONMENT MODULE
# Each event has its own SSP from the measured CTD.
# S5 and S59 are ~3 days apart → their SSPs differ by up to 3.5 m/s at z = 9 m.
# ==============================================================================
_ENV_MODULE = {
    'S5':  'a_environment_S5',
    'S59': 'a_environment_S59',
}

# ==============================================================================
# PATHS
# ==============================================================================
_BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR     = os.path.join(_BASE_DIR, 'dataset_Swellex-96_exp_train')
_STFT_DIR    = os.path.join(_OUT_DIR, 'stft_data')   # single source of the data
_FIGURES_DIR = os.path.join(_OUT_DIR, 'figures')

os.makedirs(_OUT_DIR, exist_ok=True)
os.makedirs(_FIGURES_DIR, exist_ok=True)


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def load_fm_mask(d_stft, freq_hz):
    """
    Computes the FM mask from the STFT data — applies only to the T-49-13 source (zs = 54 m).

    Calls detect_fm_periods() from e_pinn_dataset_real_fm_analysis.py to reuse
    the same validated logic and parameters (FM_THRESHOLD_DB, DELTA_SNAP, ...).

    Parameters
    ----------
    d_stft   : dict  — result of np.load(stft_raw_{event}.npz)
    freq_hz  : float — CW frequency being processed

    Returns
    -------
    mask : (N_snap,) bool  — True during the FM periods (to be removed)
           None if the source is C-109-9S (no mask needed)
    """
    src = FREQ_META.get(freq_hz, {}).get('source', '')
    if src != 'T-49-13':
        return None   # C-109-9S transmits CW continuously, no FM mask needed

    try:
        from e_pinn_dataset_real_fm_analysis import detect_fm_periods
    except ImportError as e:
        print(f"  [WARN] Could not import e_pinn_dataset_real_fm_analysis: {e}")
        print(f"  [WARN] FM mask skipped — continuing without FM filtering.")
        return None

    fm_periods = detect_fm_periods(d_stft)
    n_snap = int(d_stft['n_snap_total'])
    mask   = np.zeros(n_snap, dtype=bool)
    for ss, se, *_ in fm_periods:
        mask[ss:se + 1] = True

    n_fm = int(mask.sum())
    pct  = 100.0 * n_fm / n_snap
    print(f"    FM mask ({src}): {len(fm_periods)} periods, "
          f"{n_fm}/{n_snap} snaps removed ({pct:.1f}%)")
    return mask


def build_ssp_profile(event='S5'):
    """
    Builds a dense z_profile / c_profile (0.1 m step) with a CubicSpline from the CTD data.

    Imports directly from a_environment_{event}.py — each event uses its own SSP.
    S5 and S59 differ by up to 3.5 m/s at z = 9 m (CTD casts on different days).

    Parameters
    ----------
    event : 'S5' | 'S59'
    """
    import importlib

    mod_name = _ENV_MODULE.get(event.upper())
    if mod_name is None:
        raise ValueError(f"Event '{event}' is not in _ENV_MODULE. "
                         f"Supported: {list(_ENV_MODULE.keys())}")
    try:
        env = importlib.import_module(mod_name)
    except ImportError as e:
        raise ImportError(
            f"Could not import {mod_name}: {e}\n"
            f"Make sure that pyat is installed and the project folder is in sys.path."
        ) from e

    z_w  = env.z_water
    c_w  = env.c_water
    z_s1 = env.z_sed1;  c_s1 = env.c_sed1
    z_s2 = env.z_sed2;  c_s2 = env.c_sed2
    z1b  = env.z1_bottom

    z_full  = np.concatenate([z_w, z_s1[1:], z_s2[1:]])
    c_full  = np.concatenate([c_w, c_s1[1:], c_s2[1:]])
    z_dense = np.arange(0.0, z1b + 0.1, 0.1)
    c_dense = CubicSpline(z_full, c_full)(z_dense)

    print(f"    SSP: {mod_name}  "
          f"({len(z_w)} CTD pts, "
          f"c(9m)={float(CubicSpline(z_w, c_w)(9)):.3f} m/s, "
          f"c(54m)={float(CubicSpline(z_w, c_w)(54)):.3f} m/s)")
    return z_dense.astype(np.float64), c_dense.astype(np.float64)


def _smooth_gps_series(t_gps_min, r_gps_raw_km, window=7):
    """
    Smooths the 1-min GPS series with a 2nd-order polynomial fit over a sliding window
    (equivalent to a 2nd-order Savitzky–Golay filter, pure NumPy — no scipy.signal needed).

    Purpose (causality experiment on label noise):
    removes the minute-to-minute GPS jitter (σ ≈ 10–20 m, correlated in 1-min blocks)
    from the range labels BEFORE interpolating them to each snapshot; if "dense data
    fitting the label noise" caused the 31 m median floor at tr60%, the smoothed
    labels should pull the median down to ~18–22 m.

    Edges: the first/last half-windows use the fit of the nearest full window,
    evaluated at the actual point positions (the fit order is not reduced).
    """
    r = np.asarray(r_gps_raw_km, dtype=np.float64)
    n = len(r)
    if window < 5 or window % 2 == 0 or n < window:
        raise ValueError('smooth_gps: the window must be odd, >= 5 and <= the number of GPS points')
    half = window // 2
    out = np.empty_like(r)
    w = np.arange(-half, half + 1, dtype=np.float64)
    for i in range(n):
        j = min(max(i, half), n - 1 - half)      # nearest valid window centre
        c = np.polyfit(w, r[j - half:j + half + 1], 2)
        out[i] = np.polyval(c, float(i - j))
    return out


def load_stft_event(event_name, freq_hz, smooth_gps=0, stft_variant=''):
    """
    Reads stft_raw_{event}.npz and returns the required arrays.

    smooth_gps : int — 0 = keep the original labels; W (odd, >= 5) = smooth the 1-min
                 GPS series with a W-min window, then re-interpolate the r_gps labels
                 to each snapshot (label-noise causality experiment).

    Returns:
        snaps   : (21, N_snap) complex64  — STFT at frequency f
        r_gps   : (N_snap,) float32       — range GPS (km)
        snr1    : (N_snap,) float32       — SNR₁ Miao 2025
        vla_z   : (21,) float32           — VLA depths (m)
        zs      : float                   — source depth (m)
        meta    : dict                    — metadata STFT
    """
    # stft_variant (e.g. 'src25') → stft_raw_<ev>_<tag>.npz, r_gps_km = source range (x_source_range_correction.py)
    if stft_variant and smooth_gps:
        raise ValueError('--stft_variant and --smooth_gps cannot be used together: t_gps_min/r_gps_raw are ship ranges')
    _vsuf = f'_{stft_variant}' if stft_variant else ''
    fpath = os.path.join(_STFT_DIR, f'stft_raw_{event_name.lower()}{_vsuf}.npz')
    if not os.path.isfile(fpath):
        raise FileNotFoundError(
            f"Not found: {fpath}\n"
            f"Run the SWellEx-96 preprocessing (STFT) first."
        )

    d = np.load(fpath, allow_pickle=True)

    f_key = f'{int(freq_hz)}hz'

    # Check that the frequency is present in the file
    freqs_available = [int(float(f)) for f in d['frequencies_hz']]
    if int(freq_hz) not in freqs_available:
        raise KeyError(
            f"Frequency {freq_hz} Hz is not in {os.path.basename(fpath)}.\n"
            f"Available frequencies: {freqs_available}\n"
            f"Rerun the SWellEx-96 preprocessing with --freqs {int(freq_hz)}"
        )

    snaps  = d[f'snaps_{f_key}']          # (21, N_snap) complex64
    r_gps  = d['r_gps_km']                # (N_snap,) float32
    if smooth_gps:
        t_gps   = np.asarray(d['t_gps_min'], dtype=np.float64)
        r_raw   = np.asarray(d['r_gps_raw'], dtype=np.float64)
        t_snaps = np.asarray(d['t_snaps_min'], dtype=np.float64)
        r_sm    = _smooth_gps_series(t_gps, r_raw, window=int(smooth_gps))
        r_new   = np.interp(t_snaps, t_gps, r_sm,
                            left=r_sm[0], right=r_sm[-1]).astype(np.float32)
        dstd = float(np.std((r_new - r_gps) * 1000.0))
        dmax = float(np.max(np.abs(r_new - r_gps) * 1000.0))
        print(f"    [SMOOTH_GPS] window {int(smooth_gps)} min: labels changed by "
              f"std={dstd:.1f} m, max={dmax:.1f} m relative to the original labels")
        r_gps = r_new
    snr1   = d[f'snr1_{f_key}']           # (N_snap,) float32
    vla_z  = d['vla_depths_m']            # (21,) float32
    zs     = float(d[f'zs_{f_key}'])      # scalar

    meta = {
        'event':       str(d['event'][0]),
        'n_snap':      int(d['n_snap_total']),
        'n_fft':       int(d['n_fft']),
        'hop':         int(d['hop']),
        'fs':          float(d['fs']),
        'df_hz':       float(d['df_hz']),
        'dt_snap_s':   float(d['dt_snap_s']),
        'cpa_r_km':    float(d['cpa_r_km']),
        'cpa_t_min':   float(d['cpa_t_min']),
        'src':         str(d[f'src_{f_key}'][0]),
        't_snaps_min': d['t_snaps_min'],
    }
    return snaps, r_gps, snr1, vla_z, zs, meta


def extract_envelope_dataset(snaps, r_gps_km, snr1, vla_z_m, zs_m,
                              freq_hz, r_min_km, r_max_km, snr_min_db,
                              direction='approach', train_range_pct=50,
                              vla_subset=None,
                              fm_mask=None,
                              n_snap_train=0, range_step_m=0.0):
    """
    Extracts the data set of one event with interleaved on/off-grid sampling.

    Convention: ψ = conj(snaps) / H₀¹(k₀r)  [consistent with the KRAKEN simulation]

    Sampling strategy:
      Range : snapshots sorted by range → interleaved selection (1 out of every K)
              Training (on-grid r) : snap[0, K, 2K, ...]
              Off-grid r           : the remaining snapshots (between the training ones)
      Depth : the VLA_SUBSET elements for training
              Off-grid z : the remaining elements (between the training depths)

    4 output splits:
      train     : on-grid r  × on-grid z   ← used to train the PINN
      offgrid_r : off-grid r × on-grid z   ← test of interpolation in range
      offgrid_z : on-grid r  × off-grid z  ← test of interpolation in depth
      offgrid_rz: off-grid r × off-grid z  ← test of interpolation in both

    Parameters
    ----------
    direction       : 'approach' | 'retreat' | 'both'
    train_range_pct : % of the snapshots used for training [10–90]
    vla_subset      : [int] | None  — training VLA indices (None = all)

    Returns
    -------
    splits : dict with keys 'train','offgrid_r','offgrid_z','offgrid_rz'
             each key → {'X': (N,3), 'Y': (N,2), 'r_km': (N//n_elem,)}
    meta   : dict of information
    """
    k0 = 2.0 * np.pi * freq_hz / C_0

    # ── 1. Basic filtering: range + SNR + FM mask ────────────────────────────────
    # fm_mask: True = FM period → removed (only with T-49-13, zs = 54 m)
    mask_cw = (~fm_mask) if fm_mask is not None \
              else np.ones(len(r_gps_km), dtype=bool)

    mask_base = (
        (r_gps_km >= r_min_km) &
        (r_gps_km <= r_max_km) &
        np.isfinite(snr1) &
        (snr1 >= snr_min_db) &
        mask_cw                  # remove the FM periods if there is a mask
    )

    # ── 2. Direction (approach / retreat / both) ─────────────────────────────
    mask_app, mask_ret, cpa_idx = detect_approach_retreat(r_gps_km)
    if direction == 'approach':
        mask_dir = mask_app
    elif direction == 'retreat':
        mask_dir = mask_ret
    else:
        mask_dir = np.ones(len(r_gps_km), dtype=bool)

    idx_valid = np.where(mask_base & mask_dir)[0]

    if len(idx_valid) == 0:
        empty = {'X': np.zeros((0, 3)), 'Y': np.zeros((0, 2)), 'r_km': np.array([])}
        return {k: dict(empty) for k in ('train', 'offgrid_r', 'offgrid_z', 'offgrid_rz')}, \
               {'n_snap_train': 0}

    # ── 3. Interleaved range split ───────────────────────────────────────────
    if range_step_m:                                                   # labels equally spaced in range (like the simulation grid)
        idx_on_r, idx_off_r = uniform_range_split(idx_valid, r_gps_km, range_step_m)
    else:
        idx_on_r, idx_off_r = interleaved_range_split(idx_valid, r_gps_km,
                                                       train_range_pct,
                                                       n_train=n_snap_train)

    # ── 4. VLA depth split ───────────────────────────────────────────────────
    n_total_elem  = len(vla_z_m)
    all_elem      = np.arange(n_total_elem)
    if vla_subset is not None:
        elem_on_z  = np.array(vla_subset, dtype=int)
        elem_off_z = np.setdiff1d(all_elem, elem_on_z)
    else:
        elem_on_z  = all_elem
        elem_off_z = np.array([], dtype=int)

    # ── 5. Function computing (X, Y) for a combination (snap_indices × elem_indices) ─────
    def _build(snap_idx, elem_idx):
        if len(snap_idx) == 0 or len(elem_idx) == 0:
            return {'X': np.zeros((0, 3)), 'Y': np.zeros((0, 2)),
                    'r_km': np.array([])}
        vla_use = vla_z_m[elem_idx]
        n_e     = len(elem_idx)
        r_m     = r_gps_km[snap_idx].astype(np.float64) * 1000.0
        H       = sp.hankel1(0, k0 * r_m)
        snp     = snaps[np.ix_(elem_idx, snap_idx)].astype(np.complex128)
        env     = np.conj(snp) / H[np.newaxis, :]   # ψ = conj(p)/H₀¹
        n_s     = len(snap_idx)
        R  = np.broadcast_to(r_m[np.newaxis, :],      (n_e, n_s))
        Zr = np.broadcast_to(vla_use[:, np.newaxis],  (n_e, n_s))
        Zs = np.full((n_e, n_s), zs_m)
        X  = np.vstack([R.ravel('F'), Zr.ravel('F'), Zs.ravel('F')]).T.astype(np.float64)
        Y  = np.vstack([np.real(env).ravel('F'), np.imag(env).ravel('F')]).T.astype(np.float64)
        return {'X': X, 'Y': Y, 'r_km': r_gps_km[snap_idx].astype(np.float64)}

    splits = {
        'train'     : _build(idx_on_r,  elem_on_z),   # on-r  × on-z
        'offgrid_r' : _build(idx_off_r, elem_on_z),   # off-r × on-z
        'offgrid_z' : _build(idx_on_r,  elem_off_z),  # on-r  × off-z
        'offgrid_rz': _build(idx_off_r, elem_off_z),  # off-r × off-z
    }

    meta = {
        'n_snap_valid'    : int(len(idx_valid)),
        'n_snap_train'    : int(len(idx_on_r)),
        'n_snap_offgrid'  : int(len(idx_off_r)),
        'n_elem_train'    : int(len(elem_on_z)),
        'n_elem_offgrid'  : int(len(elem_off_z)),
        'train_pct_actual': round(100 * len(idx_on_r) / max(1, len(idx_valid)), 1),
        'cpa_idx'         : cpa_idx,
        'r_train_range'   : (float(r_gps_km[idx_on_r].min()),
                             float(r_gps_km[idx_on_r].max()))
                             if len(idx_on_r) else (0., 0.),
        'vla_train_z_m'   : vla_z_m[elem_on_z].tolist(),
        'vla_offgrid_z_m' : vla_z_m[elem_off_z].tolist() if len(elem_off_z) else [],
        # Raw indices — used for visualisation
        'idx_valid'       : idx_valid,    # snapshots passing the basic filter + direction
        'idx_train_r'     : idx_on_r,     # training range snapshots
        'idx_offgrid_r'   : idx_off_r,    # off-grid range snapshots
    }
    return splits, meta


def detect_approach_retreat(r_gps_km):
    """
    Splits the snapshots into the APPROACH (r decreasing) and RETREAT (r increasing) segments.

    Based on the CPA (position of the minimum range): snapshots before the CPA are approach,
    after the CPA retreat. Also handles non-monotonic tracks.

    Returns:
        mask_approach : (N_snap,) bool
        mask_retreat  : (N_snap,) bool
        cpa_idx       : int
    """
    cpa_idx = int(np.argmin(r_gps_km))
    mask_approach = np.zeros(len(r_gps_km), dtype=bool)
    mask_retreat  = np.zeros(len(r_gps_km), dtype=bool)
    mask_approach[:cpa_idx + 1] = True
    mask_retreat[cpa_idx:]      = True
    return mask_approach, mask_retreat, cpa_idx


def interleaved_range_split(idx_valid, r_gps_km, train_pct, n_train=0):
    """
    Interleaved sampling in range: sort the snapshots by range, then split them evenly.

    Principle (FIX v2 — linspace instead of stride K):
        n_train = round(N * train_pct / 100)
        Training: n_train positions evenly spread over [0, N-1] with linspace
        Off-grid: all the others (interleaved between the training ones)

    Why linspace instead of stride K:
        The old formula K = round(100/train_pct) was heavily quantized:
          - PCT=60 → K=round(1.667)=2 → same as PCT=50 (wrong!)
          - PCT=70 → K=round(1.428)=1 → same as PCT=100 (wrong!)
          - every PCT ∈ [67,99] gives K=1 → 100% training
          - every PCT ∈ [40,66] gives K=2 → 50% training
        Linspace gives exactly the requested number of samples and still keeps
        the off-grid snapshots interleaved between the training points.

    Example train_pct=75%, N=8:
        Sorted by range: s0  s1  s2  s3  s4  s5  s6  s7
        Training (6 pts): s0  s1      s3  s4      s6  s7
        Off-grid (2 pts):         s2          s5
        → the off-grid snapshots still lie between the training points ✓

    Parameters
    ----------
    idx_valid   : snapshot indices (in the original array) passing the range+SNR+direction filter
    r_gps_km    : (N_total,) float — GPS range of the whole event
    train_pct   : float [10–100] — % of the snapshots used for training

    Returns
    -------
    idx_train   : indices of the training snapshots (in the original array)
    idx_offgrid : indices of the off-grid snapshots (in the original array)
    """
    if len(idx_valid) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    # Sort by range (increasing)
    r_valid   = r_gps_km[idx_valid]
    sort_pos  = np.argsort(r_valid)
    sorted_idx = idx_valid[sort_pos]
    N = len(sorted_idx)

    if train_pct >= 100.0 and not n_train:
        # Everything → training, off-grid empty
        return sorted_idx, np.array([], dtype=int)

    # Choose n_train evenly spread positions with linspace
    # n_train > 0 → exactly n_train snapshots (e.g. 87 = the same 957 labels as n957), train_pct ignored
    n_train   = min(N, int(n_train)) if n_train else max(1, round(N * train_pct / 100.0))
    train_pos = np.unique(np.round(np.linspace(0, N - 1, n_train)).astype(int))
    offgrid_pos = np.setdiff1d(np.arange(N), train_pos)

    return sorted_idx[train_pos], sorted_idx[offgrid_pos]


def uniform_range_split(idx_valid, r_gps_km, step_m):
    """
    Labels equally spaced in RANGE, like the simulation grid (g110 → step_m = 110).
    Grid r_min + k·step_m (m) within the range interval of idx_valid; each grid point takes the snapshot with the nearest range (no repetition).
    Off-grid: all other valid snapshots. Returns (idx_train, idx_offgrid); idx_train sorted by increasing range.
    """
    if len(idx_valid) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    r_m = r_gps_km[idx_valid].astype(np.float64) * 1000.0
    grid = np.arange(r_m.min(), r_m.max() + 1e-6, float(step_m))
    pick = np.unique([int(np.argmin(np.abs(r_m - g))) for g in grid])
    idx_train = idx_valid[pick][np.argsort(r_m[pick])]
    return idx_train, np.setdiff1d(idx_valid, idx_train)


def normalize_envelope(Y, method='percentile99'):
    """
    Normalizes the matrix Y (Re, Im) — preserves the homogeneity of the PDE.

    'percentile99' (recommended for real data):
        gamma = P99(|Y|) — robust to outlier noise, avoids 1-2 spikes
        pulling the whole data set down. In practice ~1% of the points have |Y| > gamma,
        clipped to 1.0 after division (little effect on the trainer).

    'max_abs' (used for simulated data — no noise spikes):
        gamma = max(|Y|) — correct for simulations, but sensitive to outliers in real data.

    'none': no normalization.
    """
    amp = np.sqrt(Y[:, 0]**2 + Y[:, 1]**2)
    if method == 'none':
        return Y, 1.0
    elif method == 'max_abs':
        gamma = float(np.max(amp))
        if gamma < 1e-12:
            return Y, 1.0
        return Y / gamma, gamma
    elif method == 'percentile99':
        gamma = float(np.percentile(amp, 99))
        if gamma < 1e-12:
            return Y, 1.0
        return Y / gamma, gamma
    else:
        raise ValueError(f"Method '{method}' is not supported.")


def build_dataset_name(freq_hz, events, r_min_km, r_max_km, snr_min_db,
                        norm_method, n_total):
    """Builds the data-set file name automatically."""
    if isinstance(events, str):
        events = [events]
    ev_str   = '_'.join(e.lower() for e in events)
    rmin_str = f'{r_min_km:.1f}'.replace('.', 'p')
    rmax_str = f'{r_max_km:.1f}'.replace('.', 'p')
    snr_str  = f'{snr_min_db:.0f}'
    return (f"swellex_3D_real_{ev_str}_{int(freq_hz)}hz"
            f"_r{rmin_str}to{rmax_str}km_snr{snr_str}db"
            f"_{norm_method}_n{n_total}")


# ==============================================================================
# MAIN FUNCTION
# ==============================================================================

def build_real_pinn_dataset(
        freq_hz          = FREQ_HZ,
        events           = EVENTS,
        r_min_km         = R_MIN_KM,
        r_max_km         = R_MAX_KM,
        snr_min_db       = SNR_MIN_DB,
        norm_method      = NORM_METHOD,
        direction        = DIRECTION,
        train_range_pct  = TRAIN_RANGE_PCT,
        vla_subset       = VLA_SUBSET,
        smooth_gps       = SMOOTH_GPS,
        stft_variant     = '',
        n_snap_train     = 0,
        range_step_m     = 0.0,
):
    """
    Builds the PINN data set from the measured data with interleaved on/off-grid sampling.

    Saves 2 files:
      {name}.npz      — training dataset (on-grid r × on-grid z)
      {name}_eval.npz — evaluation datasets (3 splits off-grid)
    """
    t_start = time.time()

    if isinstance(events, str):
        events = [events]
    events = [e.upper() for e in events]
    if freq_hz not in FREQ_META:
        raise ValueError(f"Frequency {freq_hz} Hz is not in FREQ_META.")
    zs_m = FREQ_META[freq_hz]['zs_m']
    src  = FREQ_META[freq_hz]['source']
    k0   = 2.0 * np.pi * freq_hz / C_0
    n_elem_train = len(vla_subset) if vla_subset else 21
    n_elem_total = 21
    n_elem_off_z = n_elem_total - n_elem_train

    print("=" * 65)
    print("  BUILD PINN DATASET — SWELLEX-96 (interleaved sparse)")
    print("=" * 65)
    print(f"  Frequency   : {freq_hz:.0f} Hz  ({src}, zs={zs_m:.0f}m)")
    print(f"  Events      : {events}  direction={direction}")
    print(f"  Range       : {r_min_km:.1f}–{r_max_km:.1f} km  SNR≥{snr_min_db:.0f}dB")
    print(f"  Range split : train={train_range_pct:.0f}%  (linspace, exact count)")
    print(f"  VLA split   : train={n_elem_train}/21 elements  "
          f"off-grid-z={n_elem_off_z}/21")
    print(f"  Norm        : {norm_method}")
    print(f"  STFT        : " + (f"stft_raw_<ev>_{stft_variant}.npz (source range)" if stft_variant else "stft_raw_<ev>.npz (original range of the file)"))
    if n_snap_train and range_step_m:
        raise ValueError('--n_snap_train and --range_step_m cannot be used together')
    if n_snap_train:
        print(f"  Labels      : exactly {n_snap_train} snapshots (--train_pct ignored)")
    if range_step_m:
        print(f"  Labels      : equally spaced by {range_step_m:g} m in range (--train_pct ignored)")
    print()

    # 1. SSP profile — the SSP of the first event is used as the reference for training
    #    When several events are merged: the SSP of the first event is used (or the average)
    #    Reason: the training script uses a single SSP for the whole PDE
    print("[1] Building the SSP profile...")
    primary_event = events[0]
    z_profile, c_profile = build_ssp_profile(event=primary_event)
    if len(events) > 1:
        print(f"    [INFO] Merging {events}: the SSP of {primary_event} is used for the PDE.")
        print(f"    [INFO] S5↔S59 SSP deviation ≤ 3.5 m/s at z = 9 m — acceptable.")

    # 2. Extraction
    # Merge the 4 splits over the events
    all_splits = {k: {'X': [], 'Y': []} for k in
                  ('train', 'offgrid_r', 'offgrid_z', 'offgrid_rz')}
    events_info = []
    zs_use = zs_m

    for ev in events:
        print(f"\n[2] Event {ev}...")
        try:
            snaps, r_gps, snr1, vla_z, zs_check, stft_meta = \
                load_stft_event(ev, freq_hz, smooth_gps=smooth_gps,
                                stft_variant=stft_variant)
        except (FileNotFoundError, KeyError) as e:
            print(f"  [ERROR] {e}"); sys.exit(1)

        zs_use = zs_check if abs(zs_check - zs_m) > 0.5 else zs_m

        # FM mask — only for T-49-13 (zs = 54 m) when USE_FM_MASK=True
        fm_mask = None
        d_stft  = None
        if USE_FM_MASK:
            fpath_stft = os.path.join(_STFT_DIR,
                                      f'stft_raw_{ev.lower()}.npz')
            d_stft  = np.load(fpath_stft, allow_pickle=True)
            fm_mask = load_fm_mask(d_stft, freq_hz)

            # Plot and save the FM analysis figure if there is a mask
            if fm_mask is not None:
                try:
                    from e_pinn_dataset_real_fm_analysis import (
                        detect_fm_periods, plot_fm_analysis, FM_THRESHOLD_DB
                    )
                    import matplotlib; matplotlib.use('Agg')
                    import matplotlib.pyplot as plt

                    fm_periods = detect_fm_periods(d_stft)
                    fig = plot_fm_analysis(d_stft, fm_periods,
                                          event=ev,
                                          threshold=FM_THRESHOLD_DB)
                    fig_path = os.path.join(_FIGURES_DIR,
                                            f'fm_analysis_{ev.lower()}.png')
                    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    print(f"    FM analysis figure: {fig_path}")
                except Exception as e:
                    print(f"    [WARN] Could not plot the FM analysis: {e}")

        splits, m = extract_envelope_dataset(
            snaps, r_gps, snr1, vla_z, zs_use, freq_hz,
            r_min_km, r_max_km, snr_min_db,
            direction=direction,
            train_range_pct=train_range_pct,
            vla_subset=vla_subset,
            fm_mask=fm_mask,
            n_snap_train=n_snap_train,
            range_step_m=range_step_m,
        )

        n_tr = m['n_snap_train']
        n_og = m['n_snap_offgrid']
        n_ez = m['n_elem_train']
        n_oz = m['n_elem_offgrid']

        print(f"    Valid snapshots (r+SNR+dir)   : {m['n_snap_valid']:,}")
        print(f"    Range split  (linspace {train_range_pct:.0f}%):")
        print(f"      on-grid r  : {n_tr:,} snaps ({m['train_pct_actual']:.0f}%)")
        print(f"      off-grid r : {n_og:,} snaps ({100-m['train_pct_actual']:.0f}%)")
        print(f"    VLA split:")
        print(f"      on-grid z  : {n_ez} elements  "
              f"z={[f'{z:.1f}' for z in m['vla_train_z_m'][:3]]}...m")
        print(f"      off-grid z : {n_oz} elements  "
              f"z={[f'{z:.1f}' for z in m['vla_offgrid_z_m'][:3]]}...m")
        print(f"    Training pts : {len(splits['train']['X']):,}  "
              f"({n_tr}×{n_ez})")
        print(f"    off-grid-r   : {len(splits['offgrid_r']['X']):,}  "
              f"({n_og}×{n_ez})")
        print(f"    off-grid-z   : {len(splits['offgrid_z']['X']):,}  "
              f"({n_tr}×{n_oz})")
        print(f"    off-grid-rz  : {len(splits['offgrid_rz']['X']):,}  "
              f"({n_og}×{n_oz})")

        if len(splits['train']['X']) == 0:
            print(f"  [WARN] Event {ev}: no training data — skipped.")
            continue

        for k in all_splits:
            all_splits[k]['X'].append(splits[k]['X'])
            all_splits[k]['Y'].append(splits[k]['Y'])

        events_info.append({
            'event'          : ev,
            'n_snap'         : n_tr,
            'r_all'          : r_gps,
            'snr_all'        : snr1,
            't_snaps_min'    : stft_meta['t_snaps_min'],
            'cpa_r_km'       : stft_meta['cpa_r_km'],
            'cpa_t_min'      : stft_meta['cpa_t_min'],
            'mask_filter'    : (r_gps >= r_min_km) & (r_gps <= r_max_km) &
                               np.isfinite(snr1) & (snr1 >= snr_min_db),
            'idx_train_r'    : m['idx_train_r'],
            'idx_offgrid_r'  : m['idx_offgrid_r'],
            'idx_valid'      : m['idx_valid'],
            'train_pct_actual': m['train_pct_actual'],
            'vla_train_z_m'  : m['vla_train_z_m'],    # cho sampling_grid plot
            'vla_offgrid_z_m': m['vla_offgrid_z_m'],
        })

    if not events_info:
        print("\n[ERROR] No data. Stopping."); sys.exit(1)

    # 3. Merge the events
    print(f"\n[3] Merging {len(events_info)} event(s)...")
    stacked = {}
    for k in all_splits:
        Xk = np.vstack(all_splits[k]['X']) if all_splits[k]['X'] else np.zeros((0,3))
        Yk = np.vstack(all_splits[k]['Y']) if all_splits[k]['Y'] else np.zeros((0,2))
        stacked[k] = (Xk, Yk)
        print(f"    {k:12s}: {len(Xk):,} pts")

    X_train_all, Y_train_all = stacked['train']

    # 4. Normalization — gamma computed from the training data, applied to all splits
    print(f"\n[4] Normalization ({norm_method})...")
    Y_train_norm, gamma = normalize_envelope(Y_train_all, method=norm_method)
    print(f"    gamma (from the training data) : {gamma:.6e}")
    amp = np.sqrt(Y_train_norm[:,0]**2 + Y_train_norm[:,1]**2)
    print(f"    |ψ_norm| train: P50={np.percentile(amp,50):.4f}  "
          f"P99={np.percentile(amp,99):.4f}  max={amp.max():.4f}")
    if np.any(~np.isfinite(Y_train_norm)):
        print(f"  [WARN] {(~np.isfinite(Y_train_norm)).sum()} NaN/Inf!")

    # The same gamma is applied to the eval splits (consistent scale)
    def _norm_apply(Y):
        return Y / gamma if gamma > 1e-12 else Y.copy()

    # 5. Shuffle training
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X_train_all))
    X_final = X_train_all[perm]
    Y_final = Y_train_norm[perm]

    # 6. File name
    ev_str  = '_'.join(e.lower() for e in events)
    rstr    = f"r{r_min_km:.1f}to{r_max_km:.1f}".replace('.', 'p')
    snrstr  = f"snr{snr_min_db:.0f}db"
    dir_tag = f'_{direction}'
    pct_tag = (f'_dr{range_step_m:g}m' if range_step_m else
               f'_ns{int(n_snap_train)}' if n_snap_train else f'_tr{train_range_pct:.0f}pct')
    vla_tag = f'_vla{n_elem_train}of21'
    # FM tag: _nofm if the FM periods were removed (T-49-13 only)
    fm_tag  = '_nofm' if (USE_FM_MASK and src == 'T-49-13') else ''
    # Smooth-GPS tag: _sgps{W} — labels smoothed with a W-min window
    sgps_tag = f'_sgps{int(smooth_gps)}' if smooth_gps else ''
    src_tag  = f'_{stft_variant}' if stft_variant else ''      # source range
    dataset_name = (f"swellex_3D_real_{ev_str}_{int(freq_hz)}hz"
                    f"_{rstr}_{snrstr}{dir_tag}{pct_tag}{vla_tag}"
                    f"{fm_tag}{sgps_tag}{src_tag}_{norm_method}_n{len(X_final)}")
    save_train = os.path.join(_OUT_DIR, f'{dataset_name}.npz')
    save_eval  = os.path.join(_OUT_DIR, f'{dataset_name}_eval.npz')

    common_meta = dict(
        z_profile       = z_profile,   c_profile   = c_profile,
        gamma           = np.float64(gamma),
        norm_method     = np.array([norm_method]),
        n_zs            = np.int32(1),
        n_zr            = np.int32(n_elem_train),
        n_r             = np.int32(len(X_final) // max(1, n_elem_train)),
        freq_hz         = np.float32(freq_hz),
        zs_m            = np.float32(zs_use),
        source_name     = np.array([src]),
        r_min_km        = np.float32(r_min_km),
        r_max_km        = np.float32(r_max_km),
        snr_min_db      = np.float32(snr_min_db),
        events_used     = np.array(events),
        k0              = np.float64(k0),
        z1_bottom       = np.float32(Z1_BOTTOM),
        direction       = np.array([direction]),
        train_range_pct = np.float32(events_info[0]['train_pct_actual']
                                     if ((n_snap_train or range_step_m) and len(events_info) == 1) else train_range_pct),
        vla_subset      = np.array(vla_subset if vla_subset else list(range(21))),
        gps_smooth_window = np.int32(smooth_gps),
        stft_variant    = np.array([stft_variant]),                  # 15/11
        n_snap_train    = np.int32(events_info[0]['n_snap'] if (range_step_m and len(events_info) == 1) else n_snap_train),
        range_step_m    = np.float32(range_step_m),                  # 17/11
        idx_train_snap  = (np.sort(np.asarray(events_info[0]['idx_train_r'], dtype=np.int32))
                           if len(events_info) == 1 else np.zeros(0, dtype=np.int32)),
    )

    print(f"\n[5] Saving files...")
    np.savez_compressed(save_train,
                        X_train=X_final, Y_train=Y_final, **common_meta)

    X_ogr, Y_ogr   = stacked['offgrid_r']
    X_ogz, Y_ogz   = stacked['offgrid_z']
    X_ogrz, Y_ogrz = stacked['offgrid_rz']
    np.savez_compressed(
        save_eval,
        X_offgrid_r  = X_ogr,   Y_offgrid_r  = _norm_apply(Y_ogr),
        X_offgrid_z  = X_ogz,   Y_offgrid_z  = _norm_apply(Y_ogz),
        X_offgrid_rz = X_ogrz,  Y_offgrid_rz = _norm_apply(Y_ogrz),
        **common_meta
    )

    # 7. Diagnostic plots
    print(f"\n[6] Plotting diagnostics...")
    plot_params = dict(
        freq_hz=freq_hz, zs_m=zs_use,
        r_min_km=r_min_km, r_max_km=r_max_km,
        snr_min_db=snr_min_db, direction=direction,
        train_range_pct=train_range_pct,
    )
    # Add the VLA information to events_info for the plots
    for ei in events_info:
        m_ev = next((m for ev_n, m in zip(events, [None]*len(events))
                     if ev_n == ei['event']), None)
        ei.setdefault('vla_train_z_m',   [])
        ei.setdefault('vla_offgrid_z_m', [])
    try:
        run_all_plots(X_final, Y_final, events_info,
                      plot_params, dataset_name, _OUT_DIR)
    except Exception as e:
        print(f"  [WARN] Plotting failed: {e}")

    sz_tr = os.path.getsize(save_train) / 1e6
    sz_ev = os.path.getsize(save_eval)  / 1e6

    print(f"\n{'='*65}")
    print(f"  DONE  —  {time.time()-t_start:.1f}s")
    print(f"{'='*65}")
    print(f"  Dataset   : {dataset_name}")
    print(f"  Training  : {save_train}  ({sz_tr:.1f} MB)")
    print(f"             X_train={X_final.shape}  gamma={gamma:.4e}")
    print(f"  Eval      : {save_eval}  ({sz_ev:.1f} MB)")
    print(f"    off-grid-r  : {len(X_ogr):,} pts")
    print(f"    off-grid-z  : {len(X_ogz):,} pts")
    print(f"    off-grid-rz : {len(X_ogrz):,} pts")
    print()
    print("  DATA_NAME cho training script:")
    print(f'    DATA_NAME = r"{save_train}"')
    print(f"{'='*65}")
    return save_train


# ==============================================================================
# ENTRY POINT
# ==============================================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Xay dung PINN dataset tu Swellex-96',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--freq',       type=float, default=FREQ_HZ)
    parser.add_argument('--events',     nargs='+',  default=EVENTS)
    parser.add_argument('--r_min',      type=float, default=R_MIN_KM)
    parser.add_argument('--r_max',      type=float, default=R_MAX_KM)
    parser.add_argument('--snr',        type=float, default=SNR_MIN_DB)
    parser.add_argument('--norm',       type=str,   default=NORM_METHOD,
                        choices=['percentile99', 'max_abs', 'none'])
    parser.add_argument('--direction',  type=str,   default=DIRECTION,
                        choices=['approach', 'retreat', 'both'])
    parser.add_argument('--train_pct',  type=float, default=TRAIN_RANGE_PCT)
    parser.add_argument('--smooth_gps', type=int,   default=SMOOTH_GPS,
                        help='0=off; W (odd, >=5) = smooth the GPS series with a '
                             '2nd-order fit over a W-min window before labelling '
                             '(default: the SMOOTH_GPS constant in the code; '
                             'label-noise causality experiment; tag _sgpsW)')
    parser.add_argument('--stft_variant', type=str, default='',
                        help='source-range tag from x_source_range_correction.py (e.g. src25) '
                             '→ reads stft_raw_<ev>_<tag>.npz; tag _<tag> in the data-set name')
    parser.add_argument('--n_snap_train', type=int, default=0,
                        help='take exactly this number of labeled snapshots (e.g. 87), --train_pct ignored; tag _ns<N>')
    parser.add_argument('--range_step_m', type=float, default=0.0,
                        help='labels equally spaced in range with this step (m), like the simulation grid (e.g. 110); '
                             '--train_pct ignored; tag _dr<step>m')
    parser.add_argument('--vla', type=str, default='11', choices=['11', '21'],
                        help="labeled elements — '11' = the 11 even-index elements VLA_SUBSET (default); "
                             "'21' = all 21 elements (no withheld element: offgrid_z, offgrid_rz empty); tag _vla<N>of21")
    args = parser.parse_args()

    build_real_pinn_dataset(
        freq_hz         = args.freq,
        events          = args.events,
        r_min_km        = args.r_min,
        r_max_km        = args.r_max,
        snr_min_db      = args.snr,
        norm_method     = args.norm,
        direction       = args.direction,
        train_range_pct = args.train_pct,
        vla_subset      = VLA_SUBSET if args.vla == '11' else None,     # --vla 21 → all 21 elements
        smooth_gps      = args.smooth_gps,
        stft_variant    = args.stft_variant,
        n_snap_train    = args.n_snap_train,
        range_step_m    = args.range_step_m,
    )
