"""
==============================================================================
  SIREN OceanPINN 3D — WINNER Weight Initialization
==============================================================================
Mục đích:
  Kết hợp WINNER (Weight Initialization with Noise for NEural Representations,
  Chandravamsi et al. 2025) với cấu hình tốt nhất hiện tại (model 103148)
  để cải thiện khả năng nội suy off-grid.

Baseline tham chiếu — model bias_fix_103148:
  - 5×256 SIREN, ω₀=10, Random PDE sampling
  - reduce_lr_plateau, 700K epochs, lr=1e-4
  - ON-GRID: 100%, OFF-GRID: 35.5%, ΣΣdR đa nguồn: 7195m

WINNER thay đổi DUY NHẤT: khởi tạo trọng số lớp 1 & 2
  W_jk^(l) ← W_jk^(l) + η_jk^(l),  η ~ N(0, (s_l / ω₀)²)
  s_l được tính tự động từ spectral centroid ψ của Y_train
  hoặc đặt thủ công qua WINNER_S0 / WINNER_S1.

Lý do chọn WINNER:
  - Spectral centroid ψ ≈ 0.80 (tính từ SWELLEX-96 training data)
  - Trường âm học theo chiều range có nội dung tần số cao
    → SIREN dễ bị spectral bottleneck tại off-grid locations
  - WINNER mở rộng phổ ban đầu của mạng, cải thiện high-freq receptivity

Tham số WINNER (Section IV của paper):
  s0 : noise scale cho lớp 1  (fan_in=3,   w_bound=1/3)
  s1 : noise scale cho lớp 2  (fan_in=256, w_bound=√(6/256)/ω₀)
  Khuyến nghị ban đầu: S0=2.0, S1=0.1 (noise/weight ratio ~60% lớp 1)
  → Thực nghiệm để tìm giá trị tối ưu: thử S0 ∈ {0.5, 1.0, 2.0, 5.0}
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

from a_environment import frequency, z1_bottom
from f_resamplers import (RandomResampler, RARCallback,
                           RADCallback, FIPINNsCallback)

# Khóa toàn bộ tính ngẫu nhiên
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
dde.config.set_random_seed(seed)

c_0 = 1500.0
k_0 = 2 * np.pi * frequency / c_0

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
# Cách 1 — Đặt thủ công:
#   σ_preact ≈ √(1 + fan_in·s₀²/2)  với fan_in=3 (lớp 1)
#   S0=0.5, S1 = 0.05
#   S0=2.0, S1 = 0.1
#   S0=5.0, S1 = 0.3
#
# Cách 2 — Tự động từ spectral centroid ψ:
#   WINNER_S0 = None → s0_auto ≈ 14.5 (σ_preact ≈ 17.8×, rủi ro với LW_pde=1e5)

WINNER_S0 = 2.7     # noise scale lớp 1: σ_preact ≈ 1.17×, ratio=15% (nhẹ, ổn định)
WINNER_S1 = 0.3    # noise scale lớp 2: η_std=0.005, ratio=33%

# WINNER_S0 = None  # auto formula: s0 ≈ 14.5 (không khuyến nghị với LW_pde=1e5)
# WINNER_S1 = None

# ========================================================
# THIẾT LẬP LR & CALLBACKS — GIỐNG HỆT model 103148
# ========================================================
DECAY_TYPE  = "step"
DECAY_STEPS = 15000
DECAY_RATE  = 0.95

# Thiết lập thông số của Early Stopping
MIN_DELTA = 1e-15   # Ngưỡng cải thiện tối thiểu (1e-15 ≈ tắt ES nếu không dùng)
PATIENCE  = 50000  # = EPOCHS → ES chỉ dừng khi vượt hẳn tổng epoch
MONITOR   = "loss_train"

# Thiết lập thông số của ReduceLROnPlateauCallback
FACTOR        = 0.9
PATIENCE_RE   = 50000    # ↓ từ 50000: trigger nhanh hơn khi plateau thực sự
MIN_LR        = 1e-7
RLP_THRESHOLD = 1e-4     # ↑ từ 1e-4: ngăn PDE-spike recovery reset counter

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

LR           = 8e-5
LOSS_WEIGHTS = [1e5, 1e5, 1.0, 1.0, 1.0, 1.0]
# LOSS_WEIGHTS = [1e4, 1e4, 1.0, 1.0, 1.0, 1.0]

# THIẾT LẬP CALLBACKS
# Tùy chọn hỗ trợ: "early_stopping", "gradient_balancing", "resampler", "reduce_lr_plateau", "lbfgs"
# ACTIVE_CALLBACKS = []
# ACTIVE_CALLBACKS = ["early_stopping"]
# ACTIVE_CALLBACKS = ["early_stopping", "gradient_balancing"]
# ACTIVE_CALLBACKS = ["early_stopping", "reduce_lr_plateau"]
# ACTIVE_CALLBACKS = ["early_stopping", "gradient_balancing", "reduce_lr_plateau"]
ACTIVE_CALLBACKS = ["reduce_lr_plateau"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "gradient_balancing"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "random_resample"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rar"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rad"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "fi_pinns"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "lbfgs"]

# ========================================================
# ĐƯỜNG DẪN DỮ LIỆU & MODEL
# ========================================================
DATA_DIR  = "dataset_swellex_sim"
os.makedirs(DATA_DIR, exist_ok=True)
DATA_NAME = os.path.join(DATA_DIR,
            "swellex_3D_sparse_max_abs_zs10_r110_n10626.npz")

MODEL_DIR = "pinn_models"
os.makedirs(MODEL_DIR, exist_ok=True)

timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
_s0_tag    = f"{WINNER_S0:.1f}".replace(".", "p") if WINNER_S0 is not None else "auto"
_s1_tag    = f"{WINNER_S1:.2f}".replace(".", "p") if WINNER_S1 is not None else "auto"
MODEL_NAME = os.path.join(MODEL_DIR,
    f"swellex_3D_sparse_max_abs_zs10_r110_n10626"
    f"_winner_s0{_s0_tag}_s1{_s1_tag}_{timestamp}")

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
    "frequency":   frequency,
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
    print(f"[*] Loaded dataset | norm_method='{norm_method}', gamma={gamma:.4e}")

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
    r_min  = float(np.min(X_train_full[:, 0]))
    r_max  = float(np.max(X_train_full[:, 0]))
    zr_min = 0.0
    zr_max = float(z1_bottom)
    zs_min = float(np.min(X_train_full[:, 2]))
    zs_max = float(np.max(X_train_full[:, 2]))
    X_min  = [r_min, zr_min, zs_min]
    X_max  = [r_max, zr_max, zs_max]

    geom = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)
    print(f"[*] Domain: {X_min} → {X_max}")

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
    print(f"✅ Model: {model_path}")

    # ── Loss curve ───────────────────────────────────────────
    print("📊 Đang vẽ biểu đồ loss...")
    loss_arr = np.array(losshistory.loss_train)
    steps    = np.array(losshistory.steps)

    l_pde  = loss_arr[:, 0] + loss_arr[:, 1]
    l_bc   = loss_arr[:, 2] + loss_arr[:, 3]
    l_data = loss_arr[:, 4] + loss_arr[:, 5]
    l_tot  = l_pde + l_bc + l_data

    plt.figure(figsize=(10, 6))
    plt.yscale('log')
    plt.plot(steps, l_tot,  label='Total',        color='black',  lw=2.0, ls='--')
    plt.plot(steps, l_pde,  label='PDE (Helmholtz)', color='blue', lw=1.5)
    plt.plot(steps, l_bc,   label='BC (Surface)',  color='green',  lw=1.5)
    plt.plot(steps, l_data, label='Data (21 VLA)', color='red',    lw=1.5)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (log scale)', fontsize=12)
    plt.title(f'OceanPINN WINNER  s0={s0:.2f}  s1={s1:.4f}  ψ={psi:.3f}',
              fontsize=13, fontweight='bold')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{MODEL_NAME}_loss.jpg", dpi=300)

    elapsed = time.time() - start_time
    h, rem  = divmod(elapsed, 3600)
    m, s    = divmod(rem, 60)
    print(f"\n⏱️  {int(h)}h {int(m)}m {s:.1f}s")
    plt.show()


if __name__ == '__main__':
    train_sparse_oceanpinn_3d()
