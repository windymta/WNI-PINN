# Training script for SIREN-PINN / WNI-PINN on the SWellEx-96 measured data. Data and models are relative to this script folder:
#   • <this folder>/dataset_Swellex-96_exp_train/ and <this folder>/pinn_models_exp/;
#   (models of the revised manuscript: --dataset ..._approach_dr110m_vla21of21_src25_max_abs_n504.npz);
#   • --epochs N (default 200000): a value other than 200k → tag _ep<N>k in the model name, just before _seed;
#   • --save_every N: also saves the model at iterations N, 2N, … (tag _ep<iteration>), same format as the final model.
#   Example (from the experimental/ folder):
#     python -u f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109_E8.py --dataset <set>.npz --lam 1e8 --s0 1.5 --s1 0.2 --omega0 5 --seed 42
# E8 experimental — λ_pde ablation.
# Derived from f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109.py; changes only:
#   DATA_NAME → 5% data (n957); LOSS_WEIGHTS from LAMBDA_PDE (or --lam);
#   tag _lam<λ> in the model name; also saves *_losshistory.npz; no figure windows when run with --lam.
# Added --s0, --s1 (default 2.7 / 0.3; 0 0 = SIREN) and --omega0 (default 10).
#   ω0 other than 10 → tag _w<ω0> after _lam in the model name; the checkpoint stores omega_0, so the test script rebuilds the same network.
#   Example: python f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109_E8.py --lam 1e8 --s0 1.5 --s1 0.2 --omega0 5 --seed 43
# Added --dataset (file in dataset_Swellex-96_exp_train/, default n957); a data set with stft_variant
#   (source range, x_source_range_correction.py) → tag _<variant> after the direction in the model name, written to the config.
"""
==============================================================================
  SIREN OceanPINN 3D — WINNER — SWELLEX-96 EXPERIMENTAL DATA
==============================================================================
Adapter of f_sparse_oceanpinn_deepxde_3D_siren_winner.py for real data.

Keeps the ENTIRE structure, callbacks and network architecture of the original file.
Only 4 places are changed (marked # <<< EXP):
  1. Import of a_environment → dynamic import per event (S5 or S59)
     Reason: S5 and S59 have SSPs that differ by up to 3.5 m/s at z = 9 m
  2. DATA_NAME → experimental data set from e_pinn_dataset_real.py
  3. MODEL_NAME → prefix "exp_" to distinguish from simulation models
  4. zs_min / zs_max → hard-coded [5, 215] m (the whole physical domain)
     Reason: X_train has zs = const (source at a known depth), but the PDE
     must cover [5, 215] m uniformly so that the network learns ψ(r, z, zs) for every zs.
     → generate_3d_replica can then query every zs_candidate in MF-MUSIC.
==============================================================================
"""

import os
import sys
import torch
import time
import numpy as np
import deepxde as dde
import matplotlib.pyplot as plt
import json
from datetime import datetime
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))   # all data / model paths are relative to the script folder

# <<< EXP: dynamic import of a_environment per event >>>>>>>>>>>>>>>>>>>>>>>>>>>
import importlib

ENV_MODULE = 'S5'    # <<< EXP: change to 'S59' to use event S59
# Only z1_bottom is taken from the environment (SSP-specific, frequency-independent)
# frequency and k_0 are loaded from the data set to avoid confusing 109/112 Hz
_env = importlib.import_module(f'a_environment_{ENV_MODULE}')
z1_bottom  = _env.z1_bottom
# <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

from f_resamplers import (RandomResampler, RARCallback,
                           RADCallback, FIPINNsCallback)

# Fix all sources of randomness
# seed = 42 # original
seed = 43
# seed = 44
# --seed <int> overrides the seed from the command line (parsed BEFORE fixing the seed); the model name gets _seed<N> when this flag is used
import argparse as _argparse_seed

_seed_p = _argparse_seed.ArgumentParser(add_help=False); _seed_p.add_argument("--seed", type=int, default=None)
_seed_args, _ = _seed_p.parse_known_args()
_seed_tag = ""
if _seed_args.seed is not None:
    seed = int(_seed_args.seed); _seed_tag = f"_seed{seed}"
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
dde.config.set_random_seed(seed)

c_0 = 1500.0
# frequency and k_0 are NOT declared at module level:
# → they are loaded from data_file['freq_hz'] in train_sparse_oceanpinn_3d()
# → avoids confusion between 109 Hz (C-109-9S) and 112 Hz (T-49-13)

OPTIMIZER   = "adam"
EPOCHS      = 200000
ADAM_EPOCHS = 700000

# ========================================================
# NETWORK ARCHITECTURE SETTINGS
# ========================================================
NUM_LAYERS      = 5
HIDDEN_NEURONS  = 256    # 256 neurons (not 160 as in the published OceanPINN)
OMEGA0          = 10.0

# ========================================================
# WINNER HYPERPARAMETERS
# ========================================================
WINNER_S0 = 2.7
WINNER_S1 = 0.3

# ========================================================
# LEARNING-RATE AND CALLBACK SETTINGS
# ========================================================
DECAY_TYPE  = "none"
DECAY_STEPS = 15000
DECAY_RATE  = 0.95

MIN_DELTA = 1e-15
PATIENCE  = 50000
MONITOR   = "loss_train"

FACTOR        = 0.9
PATIENCE_RE   = 50000
MIN_LR        = 1e-7
RLP_THRESHOLD = 5e-4

GB_ALPHA      = 0.001
GB_UPDATE_FREQ = 1000

LBFGS_MAX_ITER         = 30000
LBFGS_MAX_EVAL         = None
LBFGS_TOLERANCE_GRAD   = 1e-8
LBFGS_TOLERANCE_CHANGE = 1e-9
LBFGS_HISTORY_SIZE     = 100

DISPLAY_EVERY        = 1000
BATCH_SIZE           = 32768
NUM_DOMAIN_POINTS    = 5000
NUM_BOUNDARY_POINTS  = 1000
PERIOD_RESAMPLE      = 50000

RESAMPLE_METHOD  = "random"
RAR_N_CANDIDATE  = 20000
RAR_N_ADD        = 1000
RAD_K            = 1.0
RAD_MODE         = "RAR-D"
FI_THRESHOLD_PCT = 90
FI_N_FAILURE     = 2500

LR           = 1e-4
# ── E8 experimental: λ_pde ablation ─────────────────
# All other settings as in the original experimental model: S5, 109 Hz, 5% data (n957),
# seed 44, LR 1e-4, decay step 15000/0.95, RLP 0.9/50k/1e-4, 200k epoch, s0 = 2.7, s1 = 0.3.
# In Spyder: edit LAMBDA_PDE and press Run.
# Command line : python f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109_E8.py --lam 0
# λ_pde = 1e6 was the default of the original manuscript.
import argparse
LAMBDA_PDE = 0.0
_cli = argparse.ArgumentParser(add_help=False)
_cli.add_argument("--lam", type=float, default=None)
_cli.add_argument("--s0", type=float, default=None)      # WINNER s0 (default 2.7; 0 = SIREN)
_cli.add_argument("--s1", type=float, default=None)      # WINNER s1 (default 0.3)
_cli.add_argument("--omega0", type=float, default=None)  # ω0 of every sine layer (default 10); other values → tag _w<ω0>
_cli.add_argument("--dataset", type=str, default=None)   # file in dataset_Swellex-96_exp_train/ (default n957)
_cli.add_argument("--epochs", type=int, default=None)    # number of Adam iterations (default 200000); other values → tag _ep<N>k
_cli.add_argument("--save_every", type=int, default=None)  # > 0 = also save the model every N iterations (tag _ep<iteration>)
_cli_args, _ = _cli.parse_known_args()
if _cli_args.epochs:
    EPOCHS = int(_cli_args.epochs)
SAVE_EVERY = int(_cli_args.save_every or 0)
if _cli_args.s0 is not None:
    WINNER_S0 = _cli_args.s0
if _cli_args.s1 is not None:
    WINNER_S1 = _cli_args.s1
if _cli_args.omega0 is not None:
    OMEGA0 = _cli_args.omega0
_BATCH_MODE = (_cli_args.lam is not None) or (_seed_args.seed is not None)      # run from the command line → no figure windows
if _BATCH_MODE:
    LAMBDA_PDE = _cli_args.lam
LOSS_WEIGHTS = [LAMBDA_PDE, LAMBDA_PDE, 1.0, 1.0, 1.0, 1.0]
_lam_tag = (f"{LAMBDA_PDE:.3g}".replace("e+0", "e").replace("e+", "e")
            .replace("e-0", "e-").replace(".", "p"))          # 0 → "0", 1e6 → "1e6"

# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rar"]
ACTIVE_CALLBACKS = ["reduce_lr_plateau"]

# ========================================================
# DATA AND MODEL PATHS
# <<< EXP: points to the experimental data set
# ========================================================
DATA_DIR  = os.path.join(HERE, "dataset_Swellex-96_exp_train")   # <<< EXP (relative to the script folder)
os.makedirs(DATA_DIR, exist_ok=True)
DATA_NAME = os.path.join(DATA_DIR,           # <<< EXP: 11 measured VLA elements, r = [CPA, 3 km], max_abs
    "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr5pct_vla11of21_max_abs_n957.npz")   # E8: data of the original experimental model
if _cli_args.dataset:   # e.g. the approach-leg set with the source range (…_approach_dr110m_vla21of21_src25_max_abs_n504.npz)
    DATA_NAME = (_cli_args.dataset if os.path.isfile(_cli_args.dataset)
                 else os.path.join(DATA_DIR, os.path.basename(_cli_args.dataset)))
# EXPERIMENTAL DESIGN (original script):
#   Data constraint : 11/21 VLA elements (anchors — measured)
#   PDE coverage   : zr ∈ [0, 216.5] m — Helmholtz enforced at EVERY depth
#   → the other 10 VLA elements and all intermediate depths are inferred through the PDE, without data
#   → the MF-MUSIC replica uses all 21 VLA elements → tests the depth interpolation of the PINN
# <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

MODEL_DIR = os.path.join(HERE, "pinn_models_exp")   # relative to the script folder
os.makedirs(MODEL_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
def _num_tag(v, nd):
    """nd decimals as before (2.7 → 2p7, 0.3 → 0p30); more digits when needed (0.026 → 0p026)."""
    k = nd
    while k < 6 and abs(round(v, k) - v) > 1e-9:
        k += 1
    return f"{v:.{k}f}".replace(".", "p")
_s0_tag   = _num_tag(WINNER_S0, 1) if WINNER_S0 is not None else "auto"
_s1_tag   = _num_tag(WINNER_S1, 2) if WINNER_S1 is not None else "auto"
_w_tag    = "" if OMEGA0 == 10.0 else "_w" + f"{OMEGA0:g}".replace(".", "p")   # 12/11: ω0 ≠ 10
def _ep_tag_of(n):
    """Iteration tag in the model name: 200000 → "" (original convention), 100000 → "_ep100k", 2500 → "_ep2500"."""
    return "" if n == 200000 else ("_ep" + (f"{n // 1000}k" if n % 1000 == 0 else str(n)))
_ep_tag   = _ep_tag_of(EPOCHS)   # 20/11
# MODEL_NAME is built INSIDE train_sparse_oceanpinn_3d() after reading the data set
# to embed: direction, train_range_pct, n_vla, n_samples from the .npz metadata
# Format: exp_{ENV}_{FREQ}hz_{direction}_tr{pct}pct_vla{n}of21_n{N}_winner_s0{s0}_s1{s1}_{ts}
MODEL_NAME = None   # placeholder — assigned in the training function

# ========================================================
# CONFIG JSON
# ========================================================
config = {
    "model_architecture": "Sparse_OceanPINN_3D",
    "network": {
        "num_layers":     NUM_LAYERS,
        "hidden_neurons": HIDDEN_NEURONS,
        "omega_0":        OMEGA0,
    },
    "winner": {
        "enabled":     True,
        "s0":          WINNER_S0,
        "s1":          WINNER_S1,
        "description": (
            "WINNER init: Gaussian noise added to weights of layers 1&2. "
            "Chandravamsi et al. (2025) — Spectral Bottleneck in SIRENs."
        ),
    },
    "seed":        seed,
    "frequency":   None,   # overridden from data_file['freq_hz'] after dataset load
    "optimizer":   OPTIMIZER,
    "epochs_adam": ADAM_EPOCHS,
    "epochs_total": EPOCHS,
    "batch_size":  BATCH_SIZE,
    "points": {
        "data":            0,
        "domain":          NUM_DOMAIN_POINTS,
        "boundary":        NUM_BOUNDARY_POINTS,
        "resample_period": PERIOD_RESAMPLE,
    },
    "learning_rate": LR,
    "decay": {
        "type":  DECAY_TYPE,
        "steps": DECAY_STEPS,
        "rate":  DECAY_RATE,
    },
    "early_stopping": {
        "patience":  PATIENCE,
        "min_delta": MIN_DELTA,
        "monitor":   MONITOR,
    },
    "reduce_lr_plateau": {
        "factor":        FACTOR,
        "patience":      PATIENCE_RE,
        "min_lr":        MIN_LR,
        "rlp_threshold": RLP_THRESHOLD,
    },
    "gradient_balancing": {
        "alpha":       GB_ALPHA,
        "update_freq": GB_UPDATE_FREQ,
    },
    "lbfgs": {
        "max_iter":        LBFGS_MAX_ITER,
        "max_eval":        LBFGS_MAX_EVAL,
        "tolerance_grad":  LBFGS_TOLERANCE_GRAD,
        "tolerance_change":LBFGS_TOLERANCE_CHANGE,
        "history_size":    LBFGS_HISTORY_SIZE,
    },
    "loss_weights":     LOSS_WEIGHTS,
    "active_callbacks": ACTIVE_CALLBACKS,
    "pde_normalized":   False,
    "pde_norm_factor":  None,
    "resampler": {
        "method":           RESAMPLE_METHOD,
        "period":           PERIOD_RESAMPLE,
        "n_candidate":      RAR_N_CANDIDATE,
        "rar_n_add":        RAR_N_ADD,
        "rad_k":            RAD_K,
        "rad_mode":         RAD_MODE,
        "fi_threshold_pct": FI_THRESHOLD_PCT,
        "fi_n_failure":     FI_N_FAILURE,
    },
    # <<< EXP: experimental metadata — updated from the data set after loading >>>>>>>
    "data_source":    "experimental",
    "env_module":     ENV_MODULE,
    "direction":      "unknown",   # overridden after dataset load
    "train_range_pct": 0,          # overridden after dataset load
    "n_vla":          0,           # overridden after dataset load
    "r_min_km":       0.0,         # overridden after dataset load
    "r_max_km":       0.0,         # overridden after dataset load
    "zs_domain_note": "hardcoded [5, 215]m — PDE covers full zs for MF-MUSIC",
    "r_domain_note":  "r_max = r_data_max (max range of training data); "
                      "PDE sampling confined to data range [r_CPA, r_max]; "
                      "no extrapolation zone — removed due to poor performance",
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
}


# ========================================================
# CALLBACK: PROGRESS BAR
# ========================================================
class ProgressBarCallback(dde.callbacks.Callback):
    def __init__(self, epochs, display_every):
        super().__init__()
        self.epochs = epochs
        self.display_every = display_every
        self.pbar = None

    def on_train_begin(self):
        self.pbar = tqdm(
            total=self.epochs,
            desc="🚀 Training OceanPINN WINNER",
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
            total = sum(loss)
            pde   = loss[0] + loss[1]
            bc    = loss[2] + loss[3]
            data  = loss[4] + loss[5]
            self.pbar.set_postfix({
                "LR":    f"{lr:.1e}",
                "Total": f"{total:.2e}",
                "PDE":   f"{pde:.2e}",
                "BC":    f"{bc:.2e}",
                "Data":  f"{data:.2e}",
            })
            if step % self.display_every == 0:
                tqdm.write(
                    f"Step {step:06d}/{self.epochs} | LR: {lr:.2e} | "
                    f"Total: {total:.3e} | PDE: {pde:.3e} | "
                    f"BC: {bc:.3e} | Data: {data:.3e}",
                    file=sys.__stdout__)

    def on_train_end(self):
        self.pbar.close()


# ========================================================
# CALLBACK: REDUCE LR ON PLATEAU
# ========================================================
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


# ========================================================
# CALLBACK: GRADIENT BALANCING (Wang et al. 2021)
# ========================================================
class GradientBalancingCallback(dde.callbacks.Callback):
    def __init__(self, alpha=0.1, update_freq=100):
        super().__init__()
        self.alpha       = alpha
        self.update_freq = update_freq

    def on_epoch_begin(self):
        step = self.model.train_state.step
        if step == 0 or step % self.update_freq != 0:
            return

        last_layer   = self.model.net.net[-1]
        device       = next(self.model.net.parameters()).device
        X_train      = self.model.train_state.X_train
        y_train      = self.model.train_state.y_train
        X_train_t    = torch.tensor(X_train, dtype=torch.float32,
                                    device=device, requires_grad=True)
        if y_train is None:
            y_train_t = None
        elif isinstance(y_train, (list, tuple)):
            y_train_t = tuple(
                torch.tensor(y, dtype=torch.float32, device=device)
                if y is not None else None for y in y_train)
        else:
            y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)

        self.model.net.train()
        outputs = self.model.net(X_train_t)

        def mse(y_true, y_pred):
            if y_true is None:
                return torch.mean(torch.square(y_pred))
            return torch.mean(torch.square(y_true - y_pred))

        losses    = self.model.data.losses(y_train_t, outputs, mse,
                                           X_train_t, self.model)
        loss_pde  = losses[0] + losses[1]
        loss_bc   = losses[2] + losses[3]
        loss_data = losses[4] + losses[5]
        eps       = 1e-8

        self.model.net.zero_grad()
        loss_data.backward(retain_graph=True)
        max_grad_data = torch.max(torch.abs(last_layer.weight.grad.detach()))

        self.model.net.zero_grad()
        loss_pde.backward(retain_graph=True)
        mean_grad_pde = torch.mean(torch.abs(last_layer.weight.grad.detach()))

        self.model.net.zero_grad()
        loss_bc.backward(retain_graph=False)
        mean_grad_bc  = torch.mean(torch.abs(last_layer.weight.grad.detach()))
        self.model.net.zero_grad()

        hat_w_pde = max_grad_data / (mean_grad_pde + eps)
        hat_w_bc  = max_grad_data / (mean_grad_bc  + eps)
        old       = self.model.loss_weights or [1.0] * 6
        new_pde   = (1 - self.alpha) * old[0] + self.alpha * hat_w_pde.item()
        new_bc    = (1 - self.alpha) * old[2] + self.alpha * hat_w_bc.item()
        self.model.loss_weights = [new_pde, new_pde, new_bc, new_bc, 1.0, 1.0]
        tqdm.write(f"[GB] Step {step:06d} | W_PDE: {new_pde:.1e} | W_BC: {new_bc:.1e}",
                   file=sys.__stdout__)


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


# ========================================================
# IMPORT OF THE ARCHITECTURE AND THE WINNER FUNCTIONS
# ========================================================
from d_oceanpinn_model import (SirenLayer, Sparse_OceanPINN_3D,
                                compute_spectral_centroid,
                                winner_noise_scales,
                                apply_winner_init)


# ========================================================
# MAIN TRAINING FUNCTION
# ========================================================
def train_sparse_oceanpinn_3d():
    start_time = time.time()

    data_file = np.load(DATA_NAME)
    X_train_full = data_file['X_train']
    Y_train_full = data_file['Y_train']

    gamma = float(data_file['gamma']) if 'gamma' in data_file else 1.0
    if 'norm_method' in data_file:
        _nm = data_file['norm_method']
        norm_method = str(_nm.item() if hasattr(_nm, 'item') else _nm)
        if norm_method.startswith("['") and norm_method.endswith("']"):
            norm_method = norm_method[2:-2]
    else:
        norm_method = 'none'

    # ── Load the frequency from the data set (avoids confusing 109 Hz and 112 Hz) ───────────
    if 'freq_hz' in data_file:
        frequency = float(data_file['freq_hz'])
    else:
        # Fallback: parse from the file name if an older data set has no freq_hz field
        import re as _re
        _m = _re.search(r'_(\d{2,3})hz_', os.path.basename(DATA_NAME))
        frequency = float(_m.group(1)) if _m else _env.frequency
        print(f"[WARN] 'freq_hz' not found in the data set → using frequency={frequency}Hz from the file name")
    k_0 = 2 * np.pi * frequency / c_0
    config['frequency'] = frequency
    print(f"[*] Loaded dataset | norm_method='{norm_method}', gamma={gamma:.4e}")
    print(f"[*] Frequency (from data set): {frequency:.1f} Hz  →  k₀={k_0:.5f} rad/m")
    # ── Log the source of the GPS labels (smooth-GPS experiment trace) ────────────────
    _sgps_w = (int(data_file['gps_smooth_window'])
               if 'gps_smooth_window' in data_file else 0)
    print(f"[*] Dataset file : {os.path.basename(DATA_NAME)}")
    if _sgps_w:
        print(f"[*] GPS label    : ⚠️  SMOOTHED (2nd-order fit, window "
              f"{_sgps_w} min) — tag sgps{_sgps_w}")
    else:
        print(f"[*] GPS label    : original (not smoothed)")

    # ── Read the data-set metadata to build MODEL_NAME ─────────────────────────
    global MODEL_NAME
    def _arr_to_str(arr):
        return str(arr.item() if hasattr(arr, 'item') else
                   (arr[0] if hasattr(arr,'__len__') and len(arr)==1 else arr))
    _ds_direction = _arr_to_str(data_file['direction']) if 'direction' in data_file else 'unk'
    _ds_pct       = int(float(data_file['train_range_pct'])) if 'train_range_pct' in data_file else 0
    _ds_vla       = data_file['vla_subset'] if 'vla_subset' in data_file else []
    _ds_n_vla     = int(len(_ds_vla)) if len(_ds_vla) > 0 else 21
    _ds_n_pts     = len(X_train_full)
    _ds_rmin      = float(data_file['r_min_km']) if 'r_min_km' in data_file else 0.0
    _ds_rmax      = float(data_file['r_max_km']) if 'r_max_km' in data_file else 0.0
    _ds_variant   = (_arr_to_str(data_file['stft_variant'])
                     if 'stft_variant' in data_file else '')         # source range (e.g. src25)
    _ds_src_tag   = f"_{_ds_variant}" if _ds_variant else ''
    _r_tag = (f"r{_ds_rmin:.1f}to{_ds_rmax:.1f}km"
              .replace('.','p').replace('kmkm','km'))   # r0p0to3p0km
    _name_head = os.path.join(MODEL_DIR,
        f"exp_{ENV_MODULE}_{int(frequency)}hz_{_r_tag}"
        f"_{_ds_direction}{_ds_src_tag}_tr{_ds_pct}pct_vla{_ds_n_vla}of21_n{_ds_n_pts}"
        f"_winner_s0{_s0_tag}_s1{_s1_tag}_lam{_lam_tag}{_w_tag}")
    _name_tail = f"{_seed_tag}_{timestamp}"
    MODEL_NAME = _name_head + _ep_tag + _name_tail          # intermediate model = _name_head + _ep_tag_of(iteration) + _name_tail
    config['save_every'] = SAVE_EVERY
    print(f"[*] Model name: {os.path.basename(MODEL_NAME)}")

    # Update the config with the actual data-set metadata
    config['direction']       = _ds_direction
    config['train_range_pct'] = _ds_pct
    config['n_vla']           = _ds_n_vla
    config['r_min_km']        = _ds_rmin
    config['r_max_km']        = _ds_rmax
    # Training-data trace: npz file name + smoothed-GPS label flag (sgps)
    config['dataset_file']      = os.path.basename(DATA_NAME)
    config['stft_variant']      = _ds_variant                          # 15/11
    config['gps_smooth_window'] = (int(data_file['gps_smooth_window'])
                                   if 'gps_smooth_window' in data_file else 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z_prof_t = torch.tensor(data_file['z_profile'], dtype=torch.float32).to(device)
    c_prof_t = torch.tensor(data_file['c_profile'],  dtype=torch.float32).to(device)

    assert torch.all(z_prof_t[1:] > z_prof_t[:-1]), "z_profile must be increasing!"
    assert z_prof_t[0]  <= 0.0 + 1e-6,      f"z_profile[0] must be ≤ 0"
    assert z_prof_t[-1] >= z1_bottom - 1e-6, f"z_profile[-1] must be ≥ {z1_bottom}"

    X_train = X_train_full
    Y_train = Y_train_full
    NUM_DATA_POINTS = len(X_train)
    config['points']['data'] = NUM_DATA_POINTS
    print(f"[*] Full dataset: {NUM_DATA_POINTS:,} pts")

    # ── Geometry ─────────────────────────────────
    r_min      = float(np.min(X_train_full[:, 0]))   # = CPA range (~903m)
    r_data_max = float(np.max(X_train_full[:, 0]))   # = max range trong dataset
    zr_min = 0.0
    zr_max = float(z1_bottom)

    # <<< EXP: r_max = r_data_max — PDE only within the region covered by data >>>>>>>>>>>>>>
    # The extrapolation region [3, 4.2 km] is excluded: the network fails completely there
    # PDE sampling is concentrated in [r_CPA, r_data_max] — the region with data supervision
    r_max  = r_data_max   # <<< EXP: use the maximum range of the data set, not a hard-coded 4200 m

    # zs domain: hardcode [5, 215]m
    # DO NOT use min/max(X_train[:,2]) because zs = const → degenerate Cuboid
    zs_min = 5.0      # <<< EXP
    zs_max = 215.0    # <<< EXP
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    X_min  = [r_min, zr_min, zs_min]
    X_max  = [r_max, zr_max, zs_max]

    geom = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)
    print(f"[*] Domain: r=[{r_min/1000:.3f},{r_max/1000:.3f}]km  "
          f"zr=[{zr_min},{zr_max}]m  zs=[{zs_min},{zs_max}]m")
    print(f"    PDE domain = Data domain [CPA, {r_max/1000:.3f}km] "
          f"(no extrapolation region)")

    # ── PDE: complex envelope Helmholtz equation (Hankel-1, KRAKEN convention) ──
    def pde(x, y):
        r, z_r = x[:, 0:1], x[:, 1:2]

        dur_dr   = dde.grad.jacobian(y, x, i=0, j=0)
        dui_dr   = dde.grad.jacobian(y, x, i=1, j=0)
        d2ur_dr2 = dde.grad.hessian(y, x, component=0, i=0, j=0)
        d2ur_dz2 = dde.grad.hessian(y, x, component=0, i=1, j=1)
        d2ui_dr2 = dde.grad.hessian(y, x, component=1, i=0, j=0)
        d2ui_dz2 = dde.grad.hessian(y, x, component=1, i=1, j=1)

        idx_z = torch.clamp(
            torch.searchsorted(z_prof_t, z_r.contiguous().view(-1)),
            1, len(z_prof_t) - 1)
        z_lo  = z_prof_t[idx_z - 1].view(-1, 1)
        z_hi  = z_prof_t[idx_z].view(-1, 1)
        c_lo  = c_prof_t[idx_z - 1].view(-1, 1)
        c_hi  = c_prof_t[idx_z].view(-1, 1)
        c_val = c_lo + (z_r - z_lo) / (z_hi - z_lo + 1e-8) * (c_hi - c_lo)
        n     = c_0 / c_val

        eq_r = d2ur_dr2 + d2ur_dz2 - 2*k_0*dui_dr + (k_0**2)*(n**2 - 1)*y[:, 0:1]
        eq_i = d2ui_dr2 + d2ui_dz2 + 2*k_0*dur_dr + (k_0**2)*(n**2 - 1)*y[:, 1:2]
        return [eq_r, eq_i]

    # ── Boundary conditions ──────────────────────────────────
    # Surface BC (z = 0): ψ = 0 enforced over the whole data domain [r_min, r_data_max]
    bc_pts = np.column_stack([
        np.random.uniform(r_min, r_max, NUM_BOUNDARY_POINTS),
        np.zeros(NUM_BOUNDARY_POINTS),
        np.random.uniform(zs_min, zs_max, NUM_BOUNDARY_POINTS),
    ])
    bc_r = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=0)
    bc_i = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=1)

    observe_r = dde.icbc.PointSetBC(X_train, Y_train[:, 0:1], component=0)
    observe_i = dde.icbc.PointSetBC(X_train, Y_train[:, 1:2], component=1)

    data = dde.data.PDE(
        geom, pde, [bc_r, bc_i, observe_r, observe_i],
        num_domain=NUM_DOMAIN_POINTS, num_boundary=0, anchors=X_train)

    # ── Network initialization ───────────────────────────────────────
    net = Sparse_OceanPINN_3D(
        X_min, X_max,
        num_layers=NUM_LAYERS, hidden_neurons=HIDDEN_NEURONS, omega_0=OMEGA0)

    # ── WINNER initialization ────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  WINNER Weight Initialization")
    print(f"{'='*55}")

    # Spectral centroid computed from the training data
    psi = compute_spectral_centroid(X_train_full, Y_train_full)
    print(f"  Spectral centroid ψ = {psi:.4f}  (range [0, 2])")

    # Noise scales
    s0, s1 = winner_noise_scales(
        psi, OMEGA0, N_d=3, C=2,
        s0_override=WINNER_S0, s1_override=WINNER_S1)
    print(f"  s0 = {s0:.4f}  (layer-1 noise,  η_std = {s0/OMEGA0:.5f})")
    print(f"  s1 = {s1:.4f}  (layer-2 noise,  η_std = {s1/OMEGA0:.5f})")

    # Apply the noise
    winner_info = apply_winner_init(net, s0, s1, OMEGA0)
    for lname, linfo in winner_info.items():
        if linfo.get('skipped'):
            print(f"  {lname}: SKIPPED (s=0)")
            continue
        pstd = f", σ_preact={linfo['preact_std']:.3f}" \
               if linfo['preact_std'] is not None else ""
        print(f"  {lname}: s={linfo['s']:.3f}, "
              f"η_std={linfo['eta_std']:.5f}, "
              f"noise/weight={linfo['ratio']:.3f}×"
              f"{pstd}")
    print(f"{'='*55}\n")

    # Update the config with the values actually used
    config['winner']['psi']     = round(psi, 6)
    config['winner']['s0_used'] = round(s0, 6)
    config['winner']['s1_used'] = round(s1, 6)
    config['winner']['winner_info'] = {
        k: {kk: (round(vv, 8) if isinstance(vv, float) else vv)
            for kk, vv in v.items()}
        for k, v in winner_info.items()
    }

    # ── Compile & train ──────────────────────────────────────
    model = dde.Model(data, net)
    decay_config = None if DECAY_TYPE == "none" \
                   else (DECAY_TYPE, DECAY_STEPS, DECAY_RATE)
    model.compile(OPTIMIZER, lr=LR, loss_weights=LOSS_WEIGHTS,
                  decay=decay_config)

    pbar_callback = ProgressBarCallback(EPOCHS, DISPLAY_EVERY)
    callbacks_list = [pbar_callback]

    if "early_stopping" in ACTIVE_CALLBACKS:
        early_stopping = dde.callbacks.EarlyStopping(
            min_delta=MIN_DELTA,
            patience=PATIENCE,
            monitor=MONITOR
        )
        callbacks_list.append(early_stopping)
        print(f"[*] Callback enabled: Early Stopping (patience={PATIENCE}, "
              f"min_delta={MIN_DELTA}, monitor='{MONITOR}')")

    if "reduce_lr_plateau" in ACTIVE_CALLBACKS:
        callbacks_list.append(ReduceLROnPlateauCallback(
            factor=FACTOR, patience=PATIENCE_RE,
            min_lr=MIN_LR, threshold=RLP_THRESHOLD))
        print(f"[*] Callback: ReduceLROnPlateau "
              f"(patience={PATIENCE_RE}, factor={FACTOR})")

    if "gradient_balancing" in ACTIVE_CALLBACKS:
        callbacks_list.append(GradientBalancingCallback(
            alpha=GB_ALPHA, update_freq=GB_UPDATE_FREQ))
        print(f"[*] Callback: Gradient Balancing "
              f"(alpha={GB_ALPHA}, freq={GB_UPDATE_FREQ})")

    if "random_resample" in ACTIVE_CALLBACKS:
        callbacks_list.append(RandomResampler(period=PERIOD_RESAMPLE))
        print(f"[*] Callback: Random Resampler (period={PERIOD_RESAMPLE})")

    if "rar" in ACTIVE_CALLBACKS:
        callbacks_list.append(RARCallback(
            period=PERIOD_RESAMPLE, n_candidate=RAR_N_CANDIDATE,
            n_add=RAR_N_ADD, max_domain_pts=NUM_DOMAIN_POINTS*3))
        print(f"[*] Callback: RAR")

    if "rad" in ACTIVE_CALLBACKS:
        callbacks_list.append(RADCallback(
            period=PERIOD_RESAMPLE, n_candidate=RAR_N_CANDIDATE,
            n_domain=NUM_DOMAIN_POINTS, k=RAD_K, mode=RAD_MODE, rar_ratio=0.5))
        print(f"[*] Callback: {RAD_MODE}")

    if "fi_pinns" in ACTIVE_CALLBACKS:
        callbacks_list.append(FIPINNsCallback(
            period=PERIOD_RESAMPLE, n_candidate=RAR_N_CANDIDATE,
            n_domain=NUM_DOMAIN_POINTS, threshold_pct=FI_THRESHOLD_PCT,
            n_failure=FI_N_FAILURE))
        print(f"[*] Callback: FI-PINNs")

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
                'num_layers':     NUM_LAYERS,
                'hidden_neurons': HIDDEN_NEURONS,
                'omega_0':        OMEGA0,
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

    print(f"\n=== TRAINING STARTED (WINNER s0={s0:.2f}, s1={s1:.4f}) ===")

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

    # ── (Optional) L-BFGS after Adam ──────────────────────────
    if "lbfgs" in ACTIVE_CALLBACKS:
        print(f"\n=== SWITCHING TO L-BFGS ===")
        dde.optimizers.set_LBFGS_options(
            maxcor=LBFGS_HISTORY_SIZE, ftol=LBFGS_TOLERANCE_CHANGE,
            gtol=LBFGS_TOLERANCE_GRAD, maxiter=LBFGS_MAX_ITER,
            maxfun=LBFGS_MAX_EVAL, maxls=50)
        model.compile("L-BFGS", loss_weights=LOSS_WEIGHTS)
        pbar_lbfgs = ProgressBarCallback(LBFGS_MAX_ITER, DISPLAY_EVERY)
        old_stdout2 = sys.stdout
        sys.stdout  = open(os.devnull, 'w')
        try:
            losshistory, train_state = model.train(
                display_every=DISPLAY_EVERY, callbacks=[pbar_lbfgs])
        finally:
            sys.stdout.close()
            sys.stdout = old_stdout2
        print("✅ L-BFGS finished")

    # ── Save model & config ───────────────────────────────────
    config_path = f"{MODEL_NAME}_config.json"
    model_path = f"{MODEL_NAME}.pth"
    _save_model_files(MODEL_NAME, config)
    print(f"\n📄 Config: {config_path}")
    print(f"Model saved: {model_path}")

    # Loss curve
    print("Drawing loss curve...")
    loss_arr = np.array(losshistory.loss_train)
    steps    = np.array(losshistory.steps)

    l_pde  = loss_arr[:, 0] + loss_arr[:, 1]
    l_bc   = loss_arr[:, 2] + loss_arr[:, 3]
    l_data = loss_arr[:, 4] + loss_arr[:, 5]
    l_tot  = l_pde + l_bc + l_data

    # E8: save the loss history (weighted) to compute the magnitude of each term at convergence.
    np.savez(f"{MODEL_NAME}_losshistory.npz", steps=steps, loss_train=loss_arr,
             loss_weights=np.asarray(LOSS_WEIGHTS, dtype=float))
    print(f"Loss history: {MODEL_NAME}_losshistory.npz")

    plt.figure(figsize=(10, 6))
    plt.yscale('log')
    plt.plot(steps, l_tot,  label='Total',           color='black',  lw=2.0, ls='--')
    if LAMBDA_PDE > 0:   # λ_pde = 0 → the weighted PDE term ≡ 0 and cannot be plotted on a log scale
        plt.plot(steps, l_pde,  label='PDE (Helmholtz)', color='blue',   lw=1.5)
    plt.plot(steps, l_bc,   label='BC (Surface)',    color='green',  lw=1.5)
    plt.plot(steps, l_data, label='Data (VLA)',      color='red',    lw=1.5)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (log scale)', fontsize=12)
    psi = config.get('winner', {}).get('psi', 0.0)
    plt.title(f'OceanPINN WINNER EXP  s0={s0:.2f}  s1={s1:.4f}  psi={psi:.3f}  λ_pde={LAMBDA_PDE:g}',
              fontsize=13, fontweight='bold')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{MODEL_NAME}_loss.jpg", dpi=300)

    elapsed = time.time() - start_time
    h, rem  = divmod(elapsed, 3600)
    m2, s2  = divmod(rem, 60)
    print(f"\n  {int(h)}h {int(m2)}m {s2:.1f}s")
    if _BATCH_MODE:
        plt.close('all')     # run sequentially from the command line: do not wait for figure windows to be closed
    else:
        plt.show()


if __name__ == '__main__':
    train_sparse_oceanpinn_3d()
