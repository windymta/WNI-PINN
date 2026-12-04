# Training script for the OceanPINN baseline on the SWellEx-96 measured data. Data and models are relative to this script folder:
#   • <this folder>/dataset_Swellex-96_exp_train/ and <this folder>/pinn_models_exp/;
#   • --save_every N: also saves the model at iterations N, 2N, … (tag _ep<iteration> in the name), same format as the final model.
#   Example (from the experimental/ folder):
#     python -u f_oceanpinn_baseline_orig_exp.py --dataset <set>.npz --lam 1e6 --seed 42
"""
==============================================================================
  OceanPINN ORIGINAL BASELINE — 256 NEURONS — SWELLEX-96 EXPERIMENTAL DATA
==============================================================================
Purpose:
  Trains the baseline OceanPINN model with the original configuration
  of Park et al. (ICASSP 2025) and Park (JASA 2025), on the SWellEx-96
  measured data. The number of neurons is increased from 160 → 256 for a fair comparison with
  the improved SIREN+WINNER network (also 256 neurons).

Differences from f_oceanpinn_baseline_orig.py (simulated data):
  ┌──────────────────────────┬──────────────────────┬──────────────────────────┐
  │ Parameter                │ Baseline sim (160)   │ Baseline EXP (this file) │
  ├──────────────────────────┼──────────────────────┼──────────────────────────┤
  │ HIDDEN_NEURONS           │ 160                  │ 256                      │
  │ Data source              │ dataset_swellex_sim  │ dataset_Swellex-96_exp_  │
  │                          │                      │ train                    │
  │ Frequency                │ import a_environment │ from data['freq_hz']     │
  │ zs_min / zs_max          │ from X_train[:,2]    │ hard-coded [5, 215] m    │
  │ BC sampling              │ grid 10×10           │ random uniform           │
  │ ENV_MODULE               │ None                 │ S5 / S59                 │
  │ Model dir                │ pinn_models          │ pinn_models_exp          │
  └──────────────────────────┴──────────────────────┴──────────────────────────┘

Unchanged with respect to the original paper:
  - Activation  : PlainSine  sin(W·x+b), Xavier initialization (NO SIREN)
  - Loss weights: [1e9, 1e9, 1e4, 1e4, 1e4, 1e4]  (λ_N/λ_M = 1e5, ×1e4)
  - LR scheduler: NONE  (as in the paper)
  - N_pde = 3000, N_bc = 100  (as in the paper)
  - NUM_LAYERS = 5

References:
  [1] Park et al., "Physics-Informed Neural Networks for Ocean Acoustic
      Field Prediction with Envelope Smoothing," IEEE ICASSP 2025.
  [2] Park, "Physics-informed machine learning for matched field
      source-range estimation," JASA 158(6), 4623–4636 (2025).

Usage:
  - Set ENV_MODULE = 'S5' or 'S59'
  - Command-line options as in E8; defaults n957, λ_pde = 1e6, 200k iterations, seed 42:
      python f_oceanpinn_baseline_orig_exp.py --lam 1e6 --seed 43
    --seed / --lam add the tags _seed<N> / _lam<λ> to the model name; --epochs (≠ 200k adds the tag _ep<N>k); --dataset <.npz file>.
    Apart from the architecture / initialization (PlainSine + Xavier), every training setting equals E8 (experimental WNI/SIREN):
    PDE domain, 5000 fixed PDE points + 1000 boundary points, anchors = data points, LR, decay, RLP. Also saves *_losshistory.npz.
==============================================================================
"""

import os
import sys
import torch
import time
import importlib
import numpy as np
import deepxde as dde
import matplotlib.pyplot as plt
import json
from datetime import datetime
from tqdm import tqdm

# ============================================================
# <<< EXP: import the environment of event S5 or S59 >>>>>>>
# Only z1_bottom is taken (depends on the SSP of each event)
# frequency + k_0 are loaded from the data set to avoid confusing 109/112 Hz
# ============================================================
ENV_MODULE = 'S5'    # <<< CHANGE: 'S5' or 'S59'
_env      = importlib.import_module(f'a_environment_{ENV_MODULE}')
z1_bottom = _env.z1_bottom

# ============================================================
# FIXED RANDOMNESS — reproducibility
# ============================================================
# Command-line options as in E8 (parsed BEFORE fixing the seed): --seed, --lam, --epochs, --dataset
import argparse
_cli = argparse.ArgumentParser(add_help=False)
_cli.add_argument("--seed", type=int, default=None)      # default 42; with the flag → the model name gets _seed<N>
_cli.add_argument("--lam", type=float, default=None)     # λ_pde (λ_bc = λ_data = 1); default 1e6; with the flag → adds _lam<λ>
_cli.add_argument("--epochs", type=int, default=None)    # default 200 000 as in E8 (original Park: 1 200 000)
_cli.add_argument("--dataset", type=str, default=None)   # file in dataset_Swellex-96_exp_train/ (default n957)
_cli.add_argument("--save_every", type=int, default=None)  # > 0 = also save the model every N iterations (tag _ep<iteration>)
_cli_args, _ = _cli.parse_known_args()
_BATCH_MODE = any(v is not None for v in vars(_cli_args).values())   # command-line options given → no figure windows
seed = 42 if _cli_args.seed is None else int(_cli_args.seed)
_seed_tag = "" if _cli_args.seed is None else f"_seed{seed}"
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
dde.config.set_random_seed(seed)

# ============================================================
# PHYSICAL CONSTANTS
# ============================================================
c_0 = 1500.0
# k_0 is computed in the training function after loading the frequency from the data set

# ============================================================
# ── NETWORK CONFIGURATION — ORIGINAL PAPER [1][2] ──────────────────
# PlainSine: sin(W·x+b), Xavier init — NO SIREN / ω₀
# Neurons increased 160 → 256 for a fair comparison with the improved network
# ============================================================
NUM_LAYERS     = 5      # number of hidden layers — as in paper [1][2]
HIDDEN_NEURONS = 256    # increased from 160 (original paper) to 256 (comparison baseline)

# ============================================================
# ── TRAINING CONFIGURATION — ORIGINAL PAPER [1][2] ────────────
# ============================================================
OPTIMIZER = "adam"
EPOCHS    = _cli_args.epochs or 200000   # default 200k as in E8 (original Park 1.2M: --epochs 1200000)
LR        = 1e-4

# ── Loss weights — match the compared WNI/SIREN models ──
# All WNI/SIREN models use [1e6,1e6,1,1,1,1]
# → ratio λ_pde/λ_data = 1e6.
# OPTION A (original paper): L = (λ_M·L_M + λ_B·L_B + λ_N·L_N) × 1e4
#   λ_N=1e5, λ_M=1, λ_B=1, global scale=1e4 → [1e9,1e9,1e4,1e4,1e4,1e4]
#   (ratio only 1e5 — does NOT match the compared models)
# Option A, original paper
_LAM = 1e6 if _cli_args.lam is None else float(_cli_args.lam)   # --lam (default 1e6 = λ* of the experimental WNI)
LOSS_WEIGHTS = [_LAM, _LAM, 1.0, 1.0, 1.0, 1.0]
_lam_tag = "" if _cli_args.lam is None else "_lam" + (f"{_LAM:.3g}".replace("e+0", "e").replace("e+", "e")
                                                    .replace("e-0", "e-").replace(".", "p"))   # 1e6 → _lam1e6
def _ep_tag_of(n):
    """Iteration tag in the model name: 200000 → "" (original convention), 100000 → "_ep100k", 2500 → "_ep2500"."""
    return "" if n == 200000 else ("_ep" + (f"{n // 1000}k" if n % 1000 == 0 else str(n)))
_ep_tag = _ep_tag_of(EPOCHS)                                                       # 1.2M → _ep1200k
SAVE_EVERY = int(_cli_args.save_every or 0)   # save intermediate models every N iterations (SaveEveryCallback)
HERE = os.path.dirname(os.path.abspath(__file__))   # data / models relative to the script folder

# ── LR decay & scheduler — match winner_exp_109 / sirenbase_exp_109 ──
# The original paper uses no scheduler; set DECAY_TYPE="none" and USE_RLP=False
# to recover the exact paper configuration.
DECAY_TYPE  = "none"
DECAY_STEPS = 15000
DECAY_RATE  = 0.95

USE_RLP       = True
RLP_FACTOR    = 0.9
RLP_THRESHOLD = 5e-4
RLP_PATIENCE  = 50000
RLP_MIN_LR    = 1e-7

# No WINNER / SIREN — plain Xavier initialization (PlainSine)

# ── Collocation points — match the WNI/SIREN models (original paper: 3000 / 100) ──
NUM_DOMAIN_POINTS   = 5000   # N_n collocation points
NUM_BOUNDARY_POINTS = 1000   # N_b boundary points at z_r = 0

DISPLAY_EVERY = 1000
BATCH_SIZE    = 32768

# ============================================================
# <<< EXP: EXPERIMENTAL DATA PATHS >>>>>>>>>>>>>>>>>>>>
# Set DATA_NAME according to the data set and event to be trained
# ============================================================
DATA_DIR  = os.path.join(HERE, "dataset_Swellex-96_exp_train")   # relative to the script folder
os.makedirs(DATA_DIR, exist_ok=True)
DATA_NAME = os.path.join(DATA_DIR,   # default n957 as in E8
    "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr5pct_vla11of21_max_abs_n957.npz")
    # "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr60pct_vla11of21_max_abs_n11539.npz")
    # "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr10pct_vla11of21_max_abs_n1925.npz")
if _cli_args.dataset:
    DATA_NAME = (_cli_args.dataset if os.path.isfile(_cli_args.dataset)
                 else os.path.join(DATA_DIR, os.path.basename(_cli_args.dataset)))
# <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

MODEL_DIR = os.path.join(HERE, "pinn_models_exp")   # <<< EXP: same folder as winner_exp (relative to the script folder)
os.makedirs(MODEL_DIR, exist_ok=True)

timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
# MODEL_NAME is assigned in train() after reading the data-set metadata
MODEL_NAME = None

# ============================================================
# CONFIG JSON — updated after loading the data set
# ============================================================
config = {
    "model_architecture": "Sparse_OceanPINN_3D_Sine",
    "baseline": True,
    "paper_reference": [
        "Park et al. ICASSP 2025 - OceanPINN envelope smoothing",
        "Park JASA 2025 - Physics-informed ML for MFP"
    ],
    "network": {
        "type":           "plainsine",   # sin(W·x+b) + Xavier — NO ω₀
        "num_layers":     NUM_LAYERS,
        "hidden_neurons": HIDDEN_NEURONS,
        "omega_0":        None,
        "note":           "neurons increased 160→256 for fair comparison with SIREN+WINNER"
    },
    "seed":          seed,
    "frequency":     None,   # overridden by data_file['freq_hz']
    "optimizer":     OPTIMIZER,
    "epochs_total":  EPOCHS,
    "batch_size":    BATCH_SIZE,
    "learning_rate": LR,
    "lr_scheduler":  "reduce_lr_plateau" if USE_RLP else "none",
    "decay": {
        "type":  DECAY_TYPE,
        "steps": DECAY_STEPS,
        "rate":  DECAY_RATE,
    },
    # When USE_RLP = False, every field is set to None so that the comparison table does not
    # show the parameters of a scheduler that never ran.
    "reduce_lr_plateau": {
        "factor":        RLP_FACTOR    if USE_RLP else None,
        "patience":      RLP_PATIENCE  if USE_RLP else None,
        "min_lr":        RLP_MIN_LR    if USE_RLP else None,
        "rlp_threshold": RLP_THRESHOLD if USE_RLP else None,
    },
    "active_callbacks": (["reduce_lr_plateau"] if USE_RLP else []),
    "points": {
        "data":     0,
        "domain":   NUM_DOMAIN_POINTS,
        "boundary": NUM_BOUNDARY_POINTS,
    },
    "loss_weights":  LOSS_WEIGHTS,
    "loss_option":   ("B — khop 102402/044723: [1e6,1e6,1,1,1,1]"
                      if LOSS_WEIGHTS[0] == 1e6 else
                      "A — paper original: [1e9,1e9,1e4,1e4,1e4,1e4]"),
    "hankel_convention": "Hankel-1 (KRAKEN e^{-iwt})",
    "pde_normalized":    False,
    "dataset_file":      os.path.basename(DATA_NAME),   # 14/11
    # <<< EXP metadata — override sau khi load dataset >>>>>>>
    "data_source":       "experimental",
    "env_module":        ENV_MODULE,
    "direction":         "unknown",
    "train_range_pct":   0,
    "n_vla":             0,
    "r_min_km":          0.0,
    "r_max_km":          0.0,
    "zs_domain_note":    "hardcoded [5, 215]m — PDE covers full zs for MF-MUSIC",
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
}


# ============================================================
# CALLBACK: PROGRESS BAR
# ============================================================
class ProgressBarCallback(dde.callbacks.Callback):
    def __init__(self, epochs, display_every):
        super().__init__()
        self.epochs        = epochs
        self.display_every = display_every
        self.pbar          = None

    def on_train_begin(self):
        self.pbar = tqdm(
            total=self.epochs,
            desc="OceanPINN Baseline Orig (PlainSine 256)",
            unit="ep",
            dynamic_ncols=True,
            file=sys.__stdout__,
            colour='cyan',
        )

    def get_current_lr(self):
        try:
            if hasattr(self.model, 'opt') and hasattr(self.model.opt, 'param_groups'):
                return self.model.opt.param_groups[0]['lr']
        except Exception:
            pass
        return 0.0

    def on_epoch_end(self):
        self.pbar.update(1)
        loss = self.model.train_state.loss_train
        step = self.model.train_state.step
        lr   = self.get_current_lr()
        if loss is not None and len(loss) == 6:
            total     = sum(loss)
            pde_loss  = loss[0] + loss[1]
            bc_loss   = loss[2] + loss[3]
            data_loss = loss[4] + loss[5]
            self.pbar.set_postfix({
                "LR":    f"{lr:.1e}",
                "Total": f"{total:.2e}",
                "PDE":   f"{pde_loss:.2e}",
                "BC":    f"{bc_loss:.2e}",
                "Data":  f"{data_loss:.2e}",
            })
            if step % self.display_every == 0:
                tqdm.write(
                    f"Step {step:07d}/{self.epochs} | LR:{lr:.1e} | "
                    f"Total:{total:.3e} | PDE:{pde_loss:.3e} | "
                    f"BC:{bc_loss:.3e} | Data:{data_loss:.3e}",
                    file=sys.__stdout__
                )

    def on_train_end(self):
        self.pbar.close()


# ============================================================
# CALLBACK: REDUCE LR ON PLATEAU
# Active only when USE_RLP = True. Verbatim copy from
# f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109.py so that the compared models
# use exactly the same scheduler settings.
# ============================================================
class ReduceLROnPlateauCallback(dde.callbacks.Callback):
    def __init__(self, factor=0.5, patience=10000, min_lr=1e-7, threshold=1e-4):
        super().__init__()
        self.factor    = factor
        self.patience  = patience
        self.min_lr    = min_lr
        self.threshold = threshold
        self.scheduler = None

    def on_train_begin(self):
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model.opt,
            mode='min', factor=self.factor, patience=self.patience,
            min_lr=self.min_lr, threshold=self.threshold,
            threshold_mode='rel',
        )

    def on_epoch_end(self):
        loss_train = self.model.train_state.loss_train
        if loss_train is None or len(loss_train) == 0:
            return
        self.scheduler.step(sum(loss_train))


# ============================================================
# IMPORT OF THE NETWORK ARCHITECTURE
# ============================================================
class SaveEveryCallback(dde.callbacks.Callback):
    """(--save_every N): saves the model at iterations N, 2N, … below the total (the final iteration is saved at the end of the file).
    Training is deterministic and the schedule (ReduceLROnPlateau, optional step decay) does not depend on the total number of iterations, so the model
    saved at iteration k equals the model of an --epochs k run with the same seed: one long run also gives the results at fewer iterations."""
    def __init__(self, every, total, save_fn):
        super().__init__()
        self.every, self.total, self.save_fn = int(every), int(total), save_fn

    def on_epoch_end(self):
        step = self.model.train_state.step
        if step % self.every == 0 and step < self.total:
            self.save_fn(step)


from d_oceanpinn_model import Sparse_OceanPINN_3D_Sine


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================
def train_oceanpinn_baseline_exp():
    global MODEL_NAME
    start_time = time.time()

    # ── 1. Check the data set ───────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  OceanPINN ORIGINAL BASELINE — PlainSine 256 — REAL DATA")
    print(f"{'='*65}")
    print(f"  Refs : Park et al. ICASSP 2025 + Park JASA 2025")
    print(f"  Role      : equal-budget control for WNI / SIREN")
    print(f"  Architecture : PlainSine sin(W·x+b), Xavier init, no ω₀")
    print(f"  Neurons   : {NUM_LAYERS}×{HIDDEN_NEURONS}  (increased from 160 in the original paper)")
    print(f"  Loss weights: {LOSS_WEIGHTS}")
    print(f"  Ratio λ_pde/λ_data = {LOSS_WEIGHTS[0]/LOSS_WEIGHTS[4]:.0e}")
    print(f"  LR scheduler : " +
          (f"ReduceLROnPlateau (factor={RLP_FACTOR}, threshold={RLP_THRESHOLD:.0e})"
           if USE_RLP else "NONE (as in the paper)"))
    print(f"  N_pde={NUM_DOMAIN_POINTS} | N_bc={NUM_BOUNDARY_POINTS}")
    print(f"  Epochs: {EPOCHS:,}")
    print(f"  Dataset: {os.path.basename(DATA_NAME)}")
    print(f"{'='*65}\n")

    if not os.path.exists(DATA_NAME):
        print(f"[ERROR] Data set not found: {DATA_NAME}")
        print("  → Run e_pinn_dataset_real.py first.")
        return

    # ── 2. Load dataset ──────────────────────────────────────
    data_file = np.load(DATA_NAME)
    X_train   = data_file['X_train']
    Y_train   = data_file['Y_train']

    gamma = float(data_file['gamma']) if 'gamma' in data_file else 1.0
    if 'norm_method' in data_file:
        _nm = data_file['norm_method']
        norm_method = str(_nm.item() if hasattr(_nm, 'item') else _nm)
        if norm_method.startswith("['") and norm_method.endswith("']"):
            norm_method = norm_method[2:-2]
    else:
        norm_method = 'none'

    # <<< EXP: load the frequency from the data set ─────────────────────
    if 'freq_hz' in data_file:
        frequency = float(data_file['freq_hz'])
    else:
        import re as _re
        _m = _re.search(r'_(\d{2,3})hz_', os.path.basename(DATA_NAME))
        frequency = float(_m.group(1)) if _m else 109.0
        print(f"[WARN] 'freq_hz' not found in the data set → using {frequency}Hz from the file name")
    k_0 = 2 * np.pi * frequency / c_0
    config['frequency'] = frequency
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    print(f"[*] Dataset   : {len(X_train):,} pts | norm='{norm_method}' | gamma={gamma:.4e}")
    print(f"[*] Frequency : {frequency:.1f} Hz  →  k₀={k_0:.5f} rad/m")

    # <<< EXP: read the metadata to build MODEL_NAME >>>>>>>>>>>>>>
    def _arr_to_str(arr):
        return str(arr.item() if hasattr(arr, 'item') else
                   (arr[0] if hasattr(arr, '__len__') and len(arr) == 1 else arr))
    _ds_direction = _arr_to_str(data_file['direction']) if 'direction' in data_file else 'unk'
    _ds_pct       = int(float(data_file['train_range_pct'])) if 'train_range_pct' in data_file else 0
    _ds_vla       = data_file['vla_subset'] if 'vla_subset' in data_file else []
    _ds_n_vla     = int(len(_ds_vla)) if len(_ds_vla) > 0 else 21
    _ds_n_pts     = len(X_train)
    _ds_rmin      = float(data_file['r_min_km']) if 'r_min_km' in data_file else 0.0
    _ds_rmax      = float(data_file['r_max_km']) if 'r_max_km' in data_file else 0.0
    _ds_variant   = (_arr_to_str(data_file['stft_variant'])
                     if 'stft_variant' in data_file else '')         # source range (e.g. src25)
    _ds_src_tag   = f"_{_ds_variant}" if _ds_variant else ''
    _r_tag = (f"r{_ds_rmin:.1f}to{_ds_rmax:.1f}km"
              .replace('.', 'p').replace('kmkm', 'km'))
    _name_head = os.path.join(MODEL_DIR,
        f"exp_baseline_orig_{ENV_MODULE}_{int(frequency)}hz_{_r_tag}"
        f"_{_ds_direction}{_ds_src_tag}_tr{_ds_pct}pct_vla{_ds_n_vla}of21_n{_ds_n_pts}"
        f"_plainsine{HIDDEN_NEURONS}{_lam_tag}")
    _name_tail = f"{_seed_tag}_{timestamp}"
    MODEL_NAME = _name_head + _ep_tag + _name_tail          # intermediate model = _name_head + _ep_tag_of(iteration) + _name_tail
    config['save_every'] = SAVE_EVERY
    print(f"[*] Model name: {os.path.basename(MODEL_NAME)}")

    config['direction']       = _ds_direction
    config['train_range_pct'] = _ds_pct
    config['n_vla']           = _ds_n_vla
    config['r_min_km']        = _ds_rmin
    config['r_max_km']        = _ds_rmax
    config['points']['data']  = _ds_n_pts
    config['stft_variant']    = _ds_variant                            # 15/11
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device    : {device}")

    # ── 3. SSP profile ───────────────────────────────────────
    z_prof_t = torch.tensor(data_file['z_profile'], dtype=torch.float32).to(device)
    c_prof_t = torch.tensor(data_file['c_profile'],  dtype=torch.float32).to(device)

    assert torch.all(z_prof_t[1:] > z_prof_t[:-1]), "z_profile must be increasing!"
    assert z_prof_t[0]  <= 1e-6,            f"z_profile[0]={z_prof_t[0]} must be ≤ 0"
    assert z_prof_t[-1] >= z1_bottom - 1e-6, f"z_profile[-1] must be ≥ {z1_bottom}"

    # ── 4. Spatial domain ───────────────────────────────────
    r_min  = float(np.min(X_train[:, 0]))
    r_max  = float(np.max(X_train[:, 0]))   # <<< EXP: PDE within the region covered by data
    zr_min = 0.0
    zr_max = float(z1_bottom)

    # <<< EXP: zs hardcode [5, 215]m cho MF-MUSIC replica >>>>
    # DO NOT use X_train[:,2] because zs = const → degenerate Cuboid
    zs_min = 5.0
    zs_max = 215.0
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    X_min = [r_min, zr_min, zs_min]
    X_max = [r_max, zr_max, zs_max]
    geom  = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)

    print(f"[*] Domain: r=[{r_min/1000:.3f},{r_max/1000:.3f}]km | "
          f"zr=[{zr_min:.0f},{zr_max:.0f}]m | zs=[{zs_min:.0f},{zs_max:.0f}]m")

    # ── 5. PDE: complex envelope Helmholtz equation ───────────────────────
    # Hankel-1 (KRAKEN e^{-iωt}):
    #   f_r = ∂²u_r/∂r² + ∂²u_r/∂z² - 2k₀·∂u_i/∂r + k₀²(n²-1)·u_r = 0
    #   f_i = ∂²u_i/∂r² + ∂²u_i/∂z² + 2k₀·∂u_r/∂r + k₀²(n²-1)·u_i = 0
    def pde(x, y):
        r, z_r = x[:, 0:1], x[:, 1:2]
        u_r,  u_i  = y[:, 0:1], y[:, 1:2]

        dur_dr   = dde.grad.jacobian(y, x, i=0, j=0)
        dui_dr   = dde.grad.jacobian(y, x, i=1, j=0)
        d2ur_dr2 = dde.grad.hessian(y, x, component=0, i=0, j=0)
        d2ur_dz2 = dde.grad.hessian(y, x, component=0, i=1, j=1)
        d2ui_dr2 = dde.grad.hessian(y, x, component=1, i=0, j=0)
        d2ui_dz2 = dde.grad.hessian(y, x, component=1, i=1, j=1)

        idx_z = torch.clamp(
            torch.searchsorted(z_prof_t, z_r.contiguous().view(-1)),
            1, len(z_prof_t) - 1
        )
        z_lo  = z_prof_t[idx_z - 1].view(-1, 1)
        z_hi  = z_prof_t[idx_z].view(-1, 1)
        c_lo  = c_prof_t[idx_z - 1].view(-1, 1)
        c_hi  = c_prof_t[idx_z].view(-1, 1)
        c_val = c_lo + (z_r - z_lo) / (z_hi - z_lo + 1e-8) * (c_hi - c_lo)
        n     = c_0 / c_val

        k0sq_nm1 = k_0 ** 2 * (n ** 2 - 1)
        eq_r = d2ur_dr2 + d2ur_dz2 - 2.0 * k_0 * dui_dr + k0sq_nm1 * u_r
        eq_i = d2ui_dr2 + d2ui_dz2 + 2.0 * k_0 * dur_dr + k0sq_nm1 * u_i
        return [eq_r, eq_i]

    # ── 6. Boundary conditions at z_r = 0 (pressure-release sea surface) ──
    # <<< EXP: random sampling (more flexible than a 10×10 grid) >
    bc_pts = np.column_stack([
        np.random.uniform(r_min, r_max, NUM_BOUNDARY_POINTS),
        np.zeros(NUM_BOUNDARY_POINTS),                        # z_r = 0
        np.random.uniform(zs_min, zs_max, NUM_BOUNDARY_POINTS),
    ])
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    bc_r = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=0)
    bc_i = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=1)

    # ── 7. Data constraints ──────────────────────────────────
    observe_r = dde.icbc.PointSetBC(X_train, Y_train[:, 0:1], component=0)
    observe_i = dde.icbc.PointSetBC(X_train, Y_train[:, 1:2], component=1)

    data = dde.data.PDE(
        geom, pde, [bc_r, bc_i, observe_r, observe_i],
        num_domain=NUM_DOMAIN_POINTS, num_boundary=0, anchors=X_train
    )

    # ── 8. Initialization of the PlainSine 256 network ──────────────────────
    net = Sparse_OceanPINN_3D_Sine(
        X_min=X_min, X_max=X_max,
        num_layers=NUM_LAYERS,
        hidden_neurons=HIDDEN_NEURONS
    )
    # NO WINNER — plain Xavier initialization

    model = dde.Model(data, net)
    decay_config = None if DECAY_TYPE == "none" \
                   else (DECAY_TYPE, DECAY_STEPS, DECAY_RATE)
    model.compile(OPTIMIZER, lr=LR, loss_weights=LOSS_WEIGHTS,
                  decay=decay_config)

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n[*] Architecture : PlainSine {NUM_LAYERS}×{HIDDEN_NEURONS}  (total {total_params:,} params)")
    print(f"[*] Initialization: Xavier uniform for W, bias = 0 (no ω₀, no WINNER noise)")
    print(f"[*] Loss weights: {LOSS_WEIGHTS}")
    print(f"    Ratio λ_pde/λ_data = {LOSS_WEIGHTS[0]/LOSS_WEIGHTS[4]:.0e}")
    print(f"[*] Decay     : {DECAY_TYPE}" +
          (f" (steps={DECAY_STEPS}, rate={DECAY_RATE})" if DECAY_TYPE != "none" else ""))

    # ── 9. Training ────────────────────────────────────────
    callbacks_list = [ProgressBarCallback(EPOCHS, DISPLAY_EVERY)]

    if USE_RLP:
        callbacks_list.append(ReduceLROnPlateauCallback(
            factor=RLP_FACTOR, patience=RLP_PATIENCE,
            min_lr=RLP_MIN_LR, threshold=RLP_THRESHOLD))
        print(f"[*] Callback  : ReduceLROnPlateau "
              f"(factor={RLP_FACTOR}, patience={RLP_PATIENCE}, "
              f"threshold={RLP_THRESHOLD:.0e})")
    else:
        print(f"[*] No LR scheduler (as in the original paper)")

    def _save_model_files(stem, cfg):
        """Writes <stem>_config.json and <stem>.pth — shared by the final model and the intermediate models (same format)."""
        with open(f"{stem}_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
        torch.save({
            'model_state': net.state_dict(),
            'X_min':       X_min,
            'X_max':       X_max,
            'gamma':       gamma,
            'norm_method': norm_method,
            'config':      cfg,
            'arch': {
                'type':           'plainsine',
                'num_layers':     NUM_LAYERS,
                'hidden_neurons': HIDDEN_NEURONS,
                'omega_0':        None,
            },
        }, f"{stem}.pth")

    def _save_checkpoint(step):
        stem = _name_head + _ep_tag_of(int(step)) + _name_tail
        _save_model_files(stem, dict(config, epochs_total=int(step), epochs_run_total=EPOCHS,
                                     checkpoint_of=os.path.basename(MODEL_NAME)))
        tqdm.write(f"[save_every] iteration {int(step)}: {os.path.basename(stem)}.pth", file=sys.__stdout__)

    if SAVE_EVERY > 0:
        callbacks_list.append(SaveEveryCallback(SAVE_EVERY, EPOCHS, _save_checkpoint))
        print(f"[*] Callback: saving the model every {SAVE_EVERY} iterations ({max(0, (EPOCHS - 1) // SAVE_EVERY)} intermediate models, tag _ep<iteration> in the name)")

    print(f"[*] Training for {EPOCHS:,} epochs...\n")

    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    try:
        losshistory, train_state = model.train(
            iterations=EPOCHS,
            display_every=DISPLAY_EVERY,
            batch_size=BATCH_SIZE,
            callbacks=callbacks_list,
        )
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout

    # ── 10. Save the model ────────────────────────────────────────
    config_path = f"{MODEL_NAME}_config.json"
    model_path = f"{MODEL_NAME}.pth"
    _save_model_files(MODEL_NAME, config)
    print(f"\n  Config: {config_path}")
    print(f"  Model: {model_path}")

    # ── 11. Loss plot ──────────────────────────────────────
    loss_arr  = np.array(losshistory.loss_train)
    steps     = np.array(losshistory.steps)
    l_pde     = loss_arr[:, 0] + loss_arr[:, 1]
    l_bc      = loss_arr[:, 2] + loss_arr[:, 3]
    l_data    = loss_arr[:, 4] + loss_arr[:, 5]
    l_tot     = l_pde + l_bc + l_data
    # save the loss history (weighted) as in E8 / f_twin_pinn.py
    np.savez(f"{MODEL_NAME}_losshistory.npz", steps=steps, loss_train=loss_arr,
             loss_weights=np.asarray(LOSS_WEIGHTS, dtype=float))
    print(f"  Loss history: {MODEL_NAME}_losshistory.npz")

    plt.figure(figsize=(11, 6))
    plt.yscale('log')
    plt.plot(steps, l_tot,  label='Total',            color='black', lw=2.0, ls='--')
    plt.plot(steps, l_pde,  label='PDE (Helmholtz)',  color='blue',  lw=1.5)
    plt.plot(steps, l_bc,   label='BC (Surface z=0)', color='green', lw=1.5)
    plt.plot(steps, l_data, label='Data (VLA sparse)', color='red',  lw=1.5)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (Log Scale)', fontsize=12)
    plt.title(
        f'Plain OceanPINN (PlainSine) {NUM_LAYERS}×{HIDDEN_NEURONS} — '
        f'{EPOCHS//1000}K epochs  |  {ENV_MODULE} {frequency:.0f}Hz\n'
        f'λ_pde = {LOSS_WEIGHTS[0]:.0e}, LR = {LR:.0e}, '
        f'n_pde = {NUM_DOMAIN_POINTS}, n_bc = {NUM_BOUNDARY_POINTS}, '
        f'tr{config["train_range_pct"]}% (n={config["points"]["data"]})',
        fontsize=11, fontweight='bold'
    )
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    loss_plot_path = f"{MODEL_NAME}_loss.jpg"
    plt.savefig(loss_plot_path, dpi=300)
    print(f"  Loss plot: {loss_plot_path}")

    # ── 12. Timing statistics ───────────────────────────────
    elapsed  = time.time() - start_time
    h, rem   = divmod(elapsed, 3600)
    m, s     = divmod(rem, 60)
    print(f"\n  Total time: {int(h)}h {int(m)}m {s:.1f}s")
    print(f"\n{'='*65}")
    print(f"  DONE — OceanPINN original baseline (PlainSine {HIDDEN_NEURONS})")
    print(f"  Model: {os.path.basename(model_path)}")
    print(f"{'='*65}\n")
    if _BATCH_MODE:
        plt.close('all')   # run from the command line → do not wait for figure windows to be closed
    else:
        plt.show()


if __name__ == '__main__':
    train_oceanpinn_baseline_exp()
