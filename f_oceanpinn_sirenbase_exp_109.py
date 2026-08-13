"""
==============================================================================
  SIREN OceanPINN 3D — BASELINE KHÔNG WINNER — DỮ LIỆU THỰC NGHIỆM SWELLEX-96
  (Thống nhất với baseline 'OceanPINN (SIREN, không WINNER)' của kịch bản mô phỏng:
   SIREN 5x256, Sitzmann init, omega0=10, s0=s1=0 → không nhiễu WINNER;
   mọi thiết lập khác GIỮ NGUYÊN như model WINNER 20260607_091818)
==============================================================================
Adapter của f_sparse_oceanpinn_deepxde_3D_siren_winner.py cho dữ liệu thực.

Giữ nguyên TOÀN BỘ cấu trúc, callback, kiến trúc mạng từ file gốc.
Chỉ thay đổi 4 vị trí (đánh dấu # <<< EXP):
  1. Import a_environment → import động theo sự kiện (S5 hoặc S59)
     Lý do: S5 và S59 có SSP khác nhau đến 3.5 m/s tại z=9m
  2. DATA_NAME → dataset thực nghiệm từ e_pinn_dataset_real.py
  3. MODEL_NAME → prefix "exp_" để phân biệt với model mô phỏng
  4. zs_min / zs_max → hardcode [5, 215]m (toàn bộ domain vật lý)
     Lý do: X_train có zs=const (nguồn tại độ sâu đã biết), nhưng PDE
     phải trải đều [5, 215]m để mạng học ψ(r,z,zs) cho mọi zs.
     → generate_3d_replica mới query được toàn bộ zs_candidate trong MF-MUSIC.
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

# <<< EXP: import động a_environment theo sự kiện >>>>>>>>>>>>>>>>>>>>>>>>>>>
import importlib

ENV_MODULE = 'S5'    # <<< EXP: đổi sang 'S59' nếu dùng sự kiện S59
# Chỉ lấy z1_bottom từ environment (SSP-specific, không phụ thuộc tần số)
# frequency và k_0 sẽ được load từ dataset để tránh nhầm lẫn giữa 109/112Hz
_env = importlib.import_module(f'a_environment_{ENV_MODULE}')
z1_bottom  = _env.z1_bottom
# <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

from f_resamplers import (RandomResampler, RARCallback,
                           RADCallback, FIPINNsCallback)

# Khóa toàn bộ tính ngẫu nhiên
# seed = 42 # gốc
# seed = 43
seed = 44
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
dde.config.set_random_seed(seed)

c_0 = 1500.0
# frequency và k_0 KHÔNG khai báo ở module level:
# → được load từ data_file['freq_hz'] trong train_sparse_oceanpinn_3d()
# → tránh nhầm lẫn khi chuyển giữa 109Hz (C-109-9S) và 112Hz (T-49-13)

OPTIMIZER   = "adam"
EPOCHS      = 200000
ADAM_EPOCHS = 700000

# ========================================================
# THIẾT LẬP CẤU TRÚC MẠNG — GIỐNG HỆT model 103148
# ========================================================
NUM_LAYERS      = 5
HIDDEN_NEURONS  = 256    # 256 như model 103148 (không phải 160)
OMEGA0          = 10.0

# ========================================================
# WINNER HYPERPARAMETERS
# ========================================================
WINNER_S0 = 0.0   # BASELINE: 0.0 = tắt nhiễu WINNER (SIREN thuần)
WINNER_S1 = 0.0   # BASELINE: 0.0 = tắt nhiễu WINNER (SIREN thuần)

# ========================================================
# THIẾT LẬP LR & CALLBACKS — GIỐNG HỆT model 103148
# ========================================================
DECAY_TYPE  = "step"
DECAY_STEPS = 15000
DECAY_RATE  = 0.95

MIN_DELTA = 1e-15
PATIENCE  = 50000
MONITOR   = "loss_train"

FACTOR        = 0.9
PATIENCE_RE   = 50000
MIN_LR        = 1e-7
RLP_THRESHOLD = 1e-4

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
# LOSS_WEIGHTS = [1e5, 1e5, 1.0, 1.0, 1.0, 1.0]
LOSS_WEIGHTS = [1e6, 1e6, 1.0, 1.0, 1.0, 1.0]   # nhu model WINNER 091818

# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rar"]
ACTIVE_CALLBACKS = ["reduce_lr_plateau"]

# ========================================================
# ĐƯỜNG DẪN DỮ LIỆU & MODEL
# <<< EXP: trỏ sang dataset thực nghiệm
# ========================================================
DATA_DIR  = "dataset_Swellex-96_exp_train"   # <<< EXP
os.makedirs(DATA_DIR, exist_ok=True)
DATA_NAME = os.path.join(DATA_DIR,           # <<< EXP: 11 VLA đo được, r=[CPA,3km], max_abs
    "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr5pct_vla11of21_max_abs_n957.npz")
# THIẾT KẾ THỰC NGHIỆM:
#   Data constraint : 11/21 VLA elements (anchor — đo được từ thực tế)
#   PDE coverage   : zr ∈ [0, 216.5]m — Helmholtz enforced tại MỌI độ sâu
#   → 10 VLA còn lại + mọi độ sâu trung gian được suy luận qua PDE, không có data
#   → Replica cho MF-MUSIC dùng đủ 21 VLA → test depth interpolation của PINN
# <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

MODEL_DIR = "pinn_models_exp"
os.makedirs(MODEL_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
_s0_tag   = f"{WINNER_S0:.1f}".replace(".", "p") if WINNER_S0 is not None else "auto"
_s1_tag   = f"{WINNER_S1:.2f}".replace(".", "p") if WINNER_S1 is not None else "auto"
# MODEL_NAME được xây dựng TRONG train_sparse_oceanpinn_3d() sau khi đọc dataset
# để nhúng: direction, train_range_pct, n_vla, n_samples từ metadata file .npz
# Format: exp_{ENV}_{FREQ}hz_{direction}_tr{pct}pct_vla{n}of21_n{N}_winner_s0{s0}_s1{s1}_{ts}
MODEL_NAME = None   # placeholder — sẽ được gán trong hàm training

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
        "enabled":     bool(WINNER_S0 or WINNER_S1),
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
    # <<< EXP: metadata thực nghiệm — cập nhật từ dataset sau khi load >>>>>>>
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
# CALLBACK: THANH TIẾN TRÌNH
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


# ========================================================
# IMPORT KIẾN TRÚC & HÀM WINNER
# ========================================================
from d_oceanpinn_model import (SirenLayer, Sparse_OceanPINN_3D,
                                compute_spectral_centroid,
                                winner_noise_scales,
                                apply_winner_init)


# ========================================================
# HÀM HUẤN LUYỆN CHÍNH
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

    # ── Load frequency từ dataset (tránh nhầm lẫn 109Hz vs 112Hz) ───────────
    if 'freq_hz' in data_file:
        frequency = float(data_file['freq_hz'])
    else:
        # Fallback: parse từ tên file nếu dataset cũ không có trường freq_hz
        import re as _re
        _m = _re.search(r'_(\d{2,3})hz_', os.path.basename(DATA_NAME))
        frequency = float(_m.group(1)) if _m else _env.frequency
        print(f"[WARN] 'freq_hz' không có trong dataset → dùng frequency={frequency}Hz từ tên file")
    k_0 = 2 * np.pi * frequency / c_0
    config['frequency'] = frequency
    print(f"[*] Loaded dataset | norm_method='{norm_method}', gamma={gamma:.4e}")
    print(f"[*] Frequency (từ dataset): {frequency:.1f} Hz  →  k₀={k_0:.5f} rad/m")
    # ── Log nguồn nhãn GPS (truy vết thí nghiệm smooth-GPS) ────────────────
    _sgps_w = (int(data_file['gps_smooth_window'])
               if 'gps_smooth_window' in data_file else 0)
    print(f"[*] Dataset file : {os.path.basename(DATA_NAME)}")
    if _sgps_w:
        print(f"[*] GPS label    : ⚠️  LÀM TRƠN (fit bậc 2, cửa sổ "
              f"{_sgps_w} phút) — tag sgps{_sgps_w}")
    else:
        print(f"[*] GPS label    : gốc (không làm trơn)")

    # ── Đọc metadata dataset để build MODEL_NAME ─────────────────────────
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
    _r_tag = (f"r{_ds_rmin:.1f}to{_ds_rmax:.1f}km"
              .replace('.','p').replace('kmkm','km'))   # r0p0to3p0km
    _variant_tag = ("_sirenbase" if not (WINNER_S0 or WINNER_S1)
                    else f"_winner_s0{_s0_tag}_s1{_s1_tag}")
    MODEL_NAME = os.path.join(MODEL_DIR,
        f"exp_{ENV_MODULE}_{int(frequency)}hz_{_r_tag}"
        f"_{_ds_direction}_tr{_ds_pct}pct_vla{_ds_n_vla}of21_n{_ds_n_pts}"
        f"{_variant_tag}_{timestamp}")
    print(f"[*] Model name: {os.path.basename(MODEL_NAME)}")

    # Cập nhật config với metadata dataset thực tế
    config['direction']       = _ds_direction
    config['train_range_pct'] = _ds_pct
    config['n_vla']           = _ds_n_vla
    config['r_min_km']        = _ds_rmin
    config['r_max_km']        = _ds_rmax
    # Truy vết dữ liệu huấn luyện: tên file npz + cờ nhãn GPS làm trơn (sgps)
    config['dataset_file']      = os.path.basename(DATA_NAME)
    config['gps_smooth_window'] = (int(data_file['gps_smooth_window'])
                                   if 'gps_smooth_window' in data_file else 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z_prof_t = torch.tensor(data_file['z_profile'], dtype=torch.float32).to(device)
    c_prof_t = torch.tensor(data_file['c_profile'],  dtype=torch.float32).to(device)

    assert torch.all(z_prof_t[1:] > z_prof_t[:-1]), "z_profile phải tăng dần!"
    assert z_prof_t[0]  <= 0.0 + 1e-6,      f"z_profile[0] phải ≤ 0"
    assert z_prof_t[-1] >= z1_bottom - 1e-6, f"z_profile[-1] phải ≥ {z1_bottom}"

    X_train = X_train_full
    Y_train = Y_train_full
    NUM_DATA_POINTS = len(X_train)
    config['points']['data'] = NUM_DATA_POINTS
    print(f"[*] Full dataset: {NUM_DATA_POINTS:,} pts")

    # ── Không gian hình học ─────────────────────────────────
    r_min      = float(np.min(X_train_full[:, 0]))   # = CPA range (~903m)
    r_data_max = float(np.max(X_train_full[:, 0]))   # = max range trong dataset
    zr_min = 0.0
    zr_max = float(z1_bottom)

    # <<< EXP: r_max = r_data_max — PDE chỉ trong vùng có dữ liệu >>>>>>>>>>>>>>
    # Loại bỏ vùng ngoại suy [3,4.2km]: mạng thất bại hoàn toàn ở đây
    # PDE sampling tập trung trong [r_CPA, r_data_max] — vùng có data supervision
    r_max  = r_data_max   # <<< EXP: dùng max range của dataset, không hardcode 4200m

    # zs domain: hardcode [5, 215]m
    # KHÔNG dùng min/max(X_train[:,2]) vì zs=const → Cuboid degenerate
    zs_min = 5.0      # <<< EXP
    zs_max = 215.0    # <<< EXP
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    X_min  = [r_min, zr_min, zs_min]
    X_max  = [r_max, zr_max, zs_max]

    geom = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)
    print(f"[*] Domain: r=[{r_min/1000:.3f},{r_max/1000:.3f}]km  "
          f"zr=[{zr_min},{zr_max}]m  zs=[{zs_min},{zs_max}]m")
    print(f"    PDE domain = Data domain [CPA, {r_max/1000:.3f}km] "
          f"(không có vùng ngoại suy)")

    # ── PDE: Helmholtz hàm bao phức (Hankel-1, KRAKEN convention) ──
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
    # BC surface (z=0): ψ=0 enforced trong toàn bộ domain dữ liệu [r_min, r_data_max]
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

    # ── Khởi tạo mạng ───────────────────────────────────────
    net = Sparse_OceanPINN_3D(
        X_min, X_max,
        num_layers=NUM_LAYERS, hidden_neurons=HIDDEN_NEURONS, omega_0=OMEGA0)

    # ── WINNER initialization ────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  WINNER Weight Initialization")
    print(f"{'='*55}")

    # Tính spectral centroid từ dữ liệu training
    psi = compute_spectral_centroid(X_train_full, Y_train_full)
    print(f"  Spectral centroid ψ = {psi:.4f}  (range [0, 2])")

    # Tính noise scales
    s0, s1 = winner_noise_scales(
        psi, OMEGA0, N_d=3, C=2,
        s0_override=WINNER_S0, s1_override=WINNER_S1)
    print(f"  s0 = {s0:.4f}  (noise lớp 1,  η_std = {s0/OMEGA0:.5f})")
    print(f"  s1 = {s1:.4f}  (noise lớp 2,  η_std = {s1/OMEGA0:.5f})")

    # Áp dụng noise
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

    # Cập nhật config với giá trị thực tế đã dùng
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
        print(f"[*] Đã kích hoạt Callback: Early Stopping (patience={PATIENCE}, "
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

    print(f"\n=== BẮT ĐẦU HUẤN LUYỆN (WINNER s0={s0:.2f}, s1={s1:.4f}) ===")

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

    # ── (Tùy chọn) L-BFGS sau Adam ──────────────────────────
    if "lbfgs" in ACTIVE_CALLBACKS:
        print(f"\n=== CHUYỂN SANG L-BFGS ===")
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
        print("✅ Hoàn thành L-BFGS")

    # ── Lưu model & config ───────────────────────────────────
    config_path = f"{MODEL_NAME}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print(f"\n📄 Config: {config_path}")

    model_path = f"{MODEL_NAME}.pth"
    torch.save({
        'model_state': net.state_dict(),
        'X_min':       X_min,
        'X_max':       X_max,
        'gamma':       gamma,
        'norm_method': norm_method,
        'config':      config,
        'arch': {
            'num_layers':     NUM_LAYERS,
            'hidden_neurons': HIDDEN_NEURONS,
            'omega_0':        OMEGA0,
        },
    }, model_path)
    print(f"Model saved: {model_path}")

    # Loss curve
    print("Drawing loss curve...")
    loss_arr = np.array(losshistory.loss_train)
    steps    = np.array(losshistory.steps)

    l_pde  = loss_arr[:, 0] + loss_arr[:, 1]
    l_bc   = loss_arr[:, 2] + loss_arr[:, 3]
    l_data = loss_arr[:, 4] + loss_arr[:, 5]
    l_tot  = l_pde + l_bc + l_data

    plt.figure(figsize=(10, 6))
    plt.yscale('log')
    plt.plot(steps, l_tot,  label='Total',           color='black',  lw=2.0, ls='--')
    plt.plot(steps, l_pde,  label='PDE (Helmholtz)', color='blue',   lw=1.5)
    plt.plot(steps, l_bc,   label='BC (Surface)',    color='green',  lw=1.5)
    plt.plot(steps, l_data, label='Data (VLA)',      color='red',    lw=1.5)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (log scale)', fontsize=12)
    psi = config.get('winner', {}).get('psi', 0.0)
    plt.title(f'OceanPINN WINNER EXP  s0={s0:.2f}  s1={s1:.4f}  psi={psi:.3f}',
              fontsize=13, fontweight='bold')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{MODEL_NAME}_loss.jpg", dpi=300)

    elapsed = time.time() - start_time
    h, rem  = divmod(elapsed, 3600)
    m2, s2  = divmod(rem, 60)
    print(f"\n  {int(h)}h {int(m2)}m {s2:.1f}s")
    plt.show()


if __name__ == '__main__':
    train_sparse_oceanpinn_3d()
