"""
Kiểm chứng ảnh hưởng của bias init SIREN mới (Sitzmann et al. 2020)

Mục đích: replicate đúng cấu hình model #3 (20260505_035919, P_good=81.2%)
và chạy lại với bias init đã fix trong d_oceanpinn_model.py.

Biến kiểm soát DUY NHẤT so với #3:
  - Bias init SirenLayer: PyTorch default U(-0.577, 0.577)
    → Sitzmann: first layer U(-π, π), hidden U(-bound, bound)

Mọi tham số khác GIỐNG HỆT #3 (20260505_035919):
  - LOSS_WEIGHTS = [1e5, 1e5, 1, 1, 1, 1]
  - ACTIVE_CALLBACKS = ["reduce_lr_plateau"]  (không có LBFGS)
  - FACTOR=0.5, PATIENCE_RE=50000
  - 5×160 SIREN, ω₀=10, lr=1e-4, 700K epoch
  - Dataset: zs10_r110 (10,626 pts)

Kết quả kỳ vọng:
  - Nếu P_good > 81.2% → bias init mới CÓ tác dụng tích cực
  - Nếu P_good ≈ 81.2% → bias init không ảnh hưởng đáng kể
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

# Khóa toàn bộ tính ngẫu nhiên để đảm bảo khả năng tái lập (Reproducibility)
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
dde.config.set_random_seed(seed)

c_0 = 1500.0
k_0 = 2 * np.pi * frequency / c_0

OPTIMIZER = "adam"
EPOCHS = 700000
ADAM_EPOCHS = 700000
# ADAM_EPOCHS = 1000000

# ========================================================
# THIẾT LẬP CẤU TRÚC MẠNG SIREN
# ========================================================
NUM_LAYERS = 5  # Số lượng lớp ẩn (Hidden Layers)
HIDDEN_NEURONS = 256  # Tăng từ 160 → 256 (Cấu hình BF3 + 256n)
OMEGA0 = 10.0  # Config 11: ω₀=10 — Goldilocks zone đã xác nhận

# Thiết lập tham số giảm LR:
DECAY_STEPS = 10000  # Không dùng (DECAY_TYPE="none")
DECAY_RATE = 0.7     # Không dùng (DECAY_TYPE="none")
DECAY_TYPE = "none"  # Structured 10K: dùng RLP giống Config 3

# Thiết lập thông số của early stopping
MIN_DELTA = 1e-15   # không dùng ES
PATIENCE = 700000   # = EPOCHS
MONITOR = "loss_train"

# Thiết lập thông số của ReduceLROnPlateauCallback
FACTOR = 0.5
PATIENCE_RE = 50000
MIN_LR = 1e-7       # LR tối thiểu
RLP_THRESHOLD = 1e-4

# Thiết lập thông số của GradientBalancingCallback (Wang et al. 2021)
GB_ALPHA = 0.01          # Hệ số EMA (Wang et al. 2021 dùng 0.1)
GB_UPDATE_FREQ = 1000    # Tần suất cập nhật trọng số (mỗi N epoch)

# Thiết lập thông số của pha tinh chỉnh L-BFGS (chạy sau Adam)
LBFGS_MAX_ITER         = 30000   # 30K steps — đủ để polish từ điểm Adam hội tụ
LBFGS_MAX_EVAL         = None    # Số đánh giá hàm tối đa (None = không giới hạn)
LBFGS_TOLERANCE_GRAD   = 1e-8    # Ngưỡng dừng khi |grad| nhỏ
LBFGS_TOLERANCE_CHANGE = 1e-9    # Ngưỡng dừng khi thay đổi loss nhỏ
LBFGS_HISTORY_SIZE     = 100     # Kích thước history cho approximate Hessian

DISPLAY_EVERY = 1000
BATCH_SIZE = 32768  # full-batch cho 10626+5000+1000=16626 points
# BATCH_SIZE = 8192
NUM_DOMAIN_POINTS = 5000  # Config 11: giữ nguyên
NUM_BOUNDARY_POINTS = 1000
PERIOD_RESAMPLE = 5000   # Số epoch giữa mỗi lần resample

# — đủ dày để coverage tốt, mỗi lần có 1000 epoch để mạng thích nghi

# ── Cấu hình Resampler ─────────────────────────────────────────────────────
RESAMPLE_METHOD  = "random"  # "random" | "rar" | "rad" | "fi_pinns"
RAR_N_CANDIDATE  = 20000     # [RAR/RAD/FI] Số điểm ứng viên đánh giá residual
RAR_N_ADD        = 500       # [RAR] Số điểm THÊM vào mỗi lần
RAD_K            = 1.0       # [RAD] Tham số tập trung (k=0: uniform, k=1: linear)
RAD_MODE         = "RAR-D"   # [RAD] "RAD" hoặc "RAR-D" (50% greedy + 50% distribution)
FI_THRESHOLD_PCT = 90        # [FI]  Percentile xác định failure region (top 10%)
FI_N_FAILURE     = 2500      # [FI]  Số điểm từ failure region (50% NUM_DOMAIN_POINTS)

LR = 1e-4
# LOSS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1e3, 1e3]
# LOSS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
# LOSS_WEIGHTS = [1e3, 1e3, 1.0, 1.0, 1.0, 1.0]
# LOSS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1e4, 1e4]
# LOSS_WEIGHTS = [1e9, 1e9, 1e4, 1e4, 1e4, 1e4]
LOSS_WEIGHTS = [1e5, 1e5, 1.0, 1.0, 1.0, 1.0]

# THIẾT LẬP CALLBACKS
# Tùy chọn hỗ trợ: "early_stopping", "gradient_balancing", "resampler", "reduce_lr_plateau", "lbfgs"
# ACTIVE_CALLBACKS = []
# ACTIVE_CALLBACKS = ["early_stopping"]
# ACTIVE_CALLBACKS = ["early_stopping","gradient_balancing"]
ACTIVE_CALLBACKS = ["reduce_lr_plateau"]
# ACTIVE_CALLBACKS = ["early_stopping", "resampler"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "lbfgs"]
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "random_resample"]  # Random resample mỗi 1000 epoch
# ACTIVE_CALLBACKS = ["reduce_lr_plateau"]                    # Không resample (như model #3)
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rar"]             # RAR: thêm điểm residual cao
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rad"]             # RAR-D: phân phối thông minh
# ACTIVE_CALLBACKS = ["reduce_lr_plateau", "fi_pinns"]        # FI-PINNs: tập trung vùng fail
# ACTIVE_CALLBACKS = ["early_stopping","gradient_balancing", "reduce_lr_plateau"]

# Đường dẫn đến dữ liệu
DATA_DIR = "dataset_swellex_sim"
os.makedirs(DATA_DIR, exist_ok=True)
DATA_NAME = os.path.join(DATA_DIR, "swellex_3D_sparse_max_abs_zs10_r110_n10626.npz")


# Đường dẫn lưu model
MODEL_DIR = "pinn_models"
os.makedirs(MODEL_DIR, exist_ok=True)

# TÊN TỆP VỚI TIMESTAMP
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_NAME = os.path.join(MODEL_DIR, f"swellex_3D_sparse_max_abs_zs10_r110_n10626_bias_fix_{timestamp}")

# GOM NHÓM SIÊU THAM SỐ (HYPERPARAMETERS)
config = {
    "model_architecture": "Sparse_OceanPINN_3D",
    "network": {
        "num_layers": NUM_LAYERS,
        "hidden_neurons": HIDDEN_NEURONS,
        "omega_0": OMEGA0
    },
    "seed": seed,
    "frequency": frequency,
    "optimizer": OPTIMIZER,
    "epochs_adam": ADAM_EPOCHS,
    "epochs_total": EPOCHS,
    "batch_size": BATCH_SIZE,
    "points": {
        "data": 0,  # cập nhật từ dataset trong hàm train
        "domain": NUM_DOMAIN_POINTS,
        "boundary": NUM_BOUNDARY_POINTS,
        "resample_period": PERIOD_RESAMPLE
    },
    "learning_rate": LR,
    "decay": {
        "type": DECAY_TYPE,
        "steps": DECAY_STEPS,
        "rate": DECAY_RATE
    },
    "early_stopping": {
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "monitor": MONITOR
    },
    "reduce_lr_plateau": {
        "factor": FACTOR,
        "patience": PATIENCE_RE,
        "min_lr": MIN_LR
    ,
        "rlp_threshold": RLP_THRESHOLD},
    "gradient_balancing": {
        "alpha": GB_ALPHA,
        "update_freq": GB_UPDATE_FREQ
    },
    "lbfgs": {
        "max_iter": LBFGS_MAX_ITER,
        "max_eval": LBFGS_MAX_EVAL,
        "tolerance_grad": LBFGS_TOLERANCE_GRAD,
        "tolerance_change": LBFGS_TOLERANCE_CHANGE,
        "history_size": LBFGS_HISTORY_SIZE
    },
    "loss_weights": LOSS_WEIGHTS,
    "active_callbacks": ACTIVE_CALLBACKS,
    "pde_normalized": False,
    "pde_norm_factor": None,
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
# CALLBACK: THANH TIẾN TRÌNH CHO DEEPXDE
# ========================================================
class ProgressBarCallback(dde.callbacks.Callback):
    def __init__(self, epochs, display_every):
        super().__init__()
        self.epochs = epochs
        self.display_every = display_every
        self.pbar = None

    def on_train_begin(self):
        # Khởi tạo thanh tiến trình, ép xuất ra luồng console gốc (sys.__stdout__)
        self.pbar = tqdm(
            total=self.epochs,
            desc="🚀 Training Sparse OceanPINN 3D",
            unit="ep",
            dynamic_ncols=True,
            file=sys.__stdout__,
            colour='blue'
        )

    def get_current_lr(self):
        # Hàm trích xuất Learning Rate trực tiếp từ PyTorch Optimizer
        try:
            if hasattr(self.model, 'opt') and hasattr(self.model.opt, 'param_groups'):
                return self.model.opt.param_groups[0]['lr']
        except Exception:
            pass
        return 0.0

    def on_epoch_end(self):
        self.pbar.update(1)

        # Lấy mảng loss, step và LR hiện tại
        loss = self.model.train_state.loss_train
        current_step = self.model.train_state.step
        current_lr = self.get_current_lr()

        if loss is not None and len(loss) == 6:
            # Tính toán tổng hàm mất mát và các thành phần
            total_loss = sum(loss)
            pde_loss = loss[0] + loss[1]
            bc_loss = loss[2] + loss[3]
            data_loss = loss[4] + loss[5]

            # 1. Cập nhật LR và Loss lên đuôi thanh tiến trình
            self.pbar.set_postfix({
                "LR": f"{current_lr:.1e}",
                "Total": f"{total_loss:.2e}",
                "PDE": f"{pde_loss:.2e}",
                "BC": f"{bc_loss:.2e}",
                "Data": f"{data_loss:.2e}"
            })

            # 2. In log lưu trữ cố định, ép xuất ra luồng console gốc
            if current_step % self.display_every == 0:
                log_msg = f"Step {current_step:05d}/{self.epochs} | LR: {current_lr:.2e} | Total: {total_loss:.3e} | PDE: {pde_loss:.3e} | BC: {bc_loss:.3e} | Data: {data_loss:.3e}"
                tqdm.write(log_msg, file=sys.__stdout__)

    def on_train_end(self):
        # Đóng thanh tiến trình khi kết thúc
        self.pbar.close()


# ========================================================
# CALLBACK: GIẢM TỐC ĐỘ HỌC KHI HÀM MẤT MÁT BÃO HÒA
# ========================================================
class ReduceLROnPlateauCallback(dde.callbacks.Callback):
    def __init__(self, factor=0.5, patience=10000, min_lr=1e-7, threshold=1e-4):
        super().__init__()
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.threshold = threshold
        self.scheduler = None

    def on_train_begin(self):
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model.opt,
            mode='min',
            factor=self.factor,
            patience=self.patience,
            min_lr=self.min_lr,
            threshold=self.threshold,
            threshold_mode='rel'
        )

    def on_epoch_end(self):
        loss_train = self.model.train_state.loss_train
        if loss_train is None or len(loss_train) == 0:
            return

        # Tính tổng loss thay vì chỉ pde_loss
        metric = sum(loss_train)
        self.scheduler.step(metric)

# ========================================================
# CALLBACK: CẬP NHẬT TRỌNG SỐ TỰ ĐỘNG (Wang et al. (2021)
# ========================================================
class GradientBalancingCallback(dde.callbacks.Callback):
    def __init__(self, alpha=0.1, update_freq=100):
        """
        alpha: Hệ số cập nhật EMA (Wang et al. dùng 0.1)
        update_freq: Số epoch giữa mỗi lần cập nhật trọng số
        """
        super().__init__()
        self.alpha = alpha
        self.update_freq = update_freq

    def on_epoch_begin(self):
        current_step = self.model.train_state.step

        if current_step == 0 or current_step % self.update_freq != 0:
            return

        last_layer = self.model.net.net[-1]

        # 1. Lấy dữ liệu thô (Numpy)
        X_train = self.model.train_state.X_train
        y_train = self.model.train_state.y_train

        # 2. Đẩy lên GPU/CPU
        device = next(self.model.net.parameters()).device
        X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device, requires_grad=True)

        if y_train is None:
            y_train_t = None
        elif isinstance(y_train, (list, tuple)):
            y_train_t = tuple(
                torch.tensor(y, dtype=torch.float32, device=device) if y is not None else None for y in y_train)
        else:
            y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)

        self.model.net.train()

        # 3. Tính outputs
        outputs = self.model.net(X_train_t)

        # ==========================================================
        # Ự ĐỊNH NGHĨA HÀM MSE LOSS ĐỘC LẬP
        # ==========================================================
        def explicit_mse_loss(y_true, y_pred):
            # Với PDE, DeepXDE đôi khi truyền y_true = None (do residual = 0)
            if y_true is None:
                return torch.mean(torch.square(y_pred))
            return torch.mean(torch.square(y_true - y_pred))

        # Truyền trực tiếp hàm explicit_mse_loss vào DeepXDE
        losses = self.model.data.losses(y_train_t, outputs, explicit_mse_loss, X_train_t, self.model)

        loss_pde = losses[0] + losses[1]
        loss_bc = losses[2] + losses[3]
        loss_data = losses[4] + losses[5]

        # 4. Tính Gradient của Data Loss
        self.model.net.zero_grad()
        loss_data.backward(retain_graph=True)
        grad_data = last_layer.weight.grad.detach().clone()
        max_grad_data = torch.max(torch.abs(grad_data))

        # 5. Tính Gradient của PDE Loss
        self.model.net.zero_grad()
        loss_pde.backward(retain_graph=True)
        grad_pde = last_layer.weight.grad.detach().clone()
        mean_grad_pde = torch.mean(torch.abs(grad_pde))

        # 6. Tính Gradient của BC Loss
        self.model.net.zero_grad()
        loss_bc.backward(retain_graph=False)
        grad_bc = last_layer.weight.grad.detach().clone()
        mean_grad_bc = torch.mean(torch.abs(grad_bc))

        self.model.net.zero_grad()

        # 7. Tính trọng số lý tưởng (Hat weights)
        eps = 1e-8
        hat_w_pde = max_grad_data / (mean_grad_pde + eps)
        hat_w_bc = max_grad_data / (mean_grad_bc + eps)

        # 8. Cập nhật EMA
        old_weights = self.model.loss_weights
        if old_weights is None:
            old_weights = [1.0] * 6

        new_w_pde = (1 - self.alpha) * old_weights[0] + self.alpha * hat_w_pde.item()
        new_w_bc = (1 - self.alpha) * old_weights[2] + self.alpha * hat_w_bc.item()

        # 9. Gán trọng số mới
        self.model.loss_weights = [
            new_w_pde, new_w_pde,
            new_w_bc, new_w_bc,
            1.0, 1.0  # Data Loss luôn neo ở 1.0
        ]

        # Log ra console để bạn theo dõi sự thay đổi trọng số
        tqdm.write(f"[Gradient Balancing] Step {current_step:05d} | W_PDE: {new_w_pde:.1e} | W_BC: {new_w_bc:.1e}",
                   file=sys.__stdout__)


# ========================================================
# KIẾN TRÚC MẠNG SIREN — Import từ file định nghĩa chung
# ========================================================
from d_oceanpinn_model import SirenLayer, Sparse_OceanPINN_3D

# ========================================================
# HÀM HUẤN LUYỆN CHÍNH
# ========================================================
def train_sparse_oceanpinn_3d():
    start_time = time.time()

    data_file = np.load(DATA_NAME)
    X_train_full, Y_train_full = data_file['X_train'], data_file['Y_train']

    # Đọc hằng số gamma và norm_method
    gamma = float(data_file['gamma']) if 'gamma' in data_file else 1.0
    if 'norm_method' in data_file:
        _nm = data_file['norm_method']
        norm_method = str(_nm.item() if hasattr(_nm, 'item') else _nm)
        # Gỡ bỏ bao ngoặc numpy nếu có (defensive parsing)
        if norm_method.startswith("['") and norm_method.endswith("']"):
            norm_method = norm_method[2:-2]
    else:
        norm_method = 'none'
    print(f"[*] Loaded dataset | norm_method='{norm_method}', gamma={gamma:.4e}")

    # Lấy thiết bị mà model sẽ chạy
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ép kiểu và đẩy thẳng lên GPU
    z_prof_t = torch.tensor(data_file['z_profile'], dtype=torch.float32).to(device)
    c_prof_t = torch.tensor(data_file['c_profile'], dtype=torch.float32).to(device)

    # Kiểm tra điều kiện tiên quyết của searchsorted
    assert torch.all(z_prof_t[1:] > z_prof_t[:-1]), "z_profile phải sắp xếp tăng dần!"
    assert z_prof_t[0] <= 0.0 + 1e-6, f"z_profile[0] = {z_prof_t[0]} phải ≤ 0 để bao điểm mặt biển"
    assert z_prof_t[-1] >= z1_bottom - 1e-6, f"z_profile[-1] = {z_prof_t[-1]} phải ≥ {z1_bottom}"

    # Dùng toàn bộ dataset — lưới đã được tạo đúng kích thước từ e_pinn_dataset_3D.py
    X_train = X_train_full
    Y_train = Y_train_full
    NUM_DATA_POINTS = len(X_train)           # đọc từ dataset
    config['points']['data'] = NUM_DATA_POINTS  # cập nhật metadata JSON
    print(f"[*] Full dataset: {NUM_DATA_POINTS:,} pts  (no subsampling)")

    # X_min, X_max = [1000.0, 0.0, 5.0], [3500.0, 216.5, 215.0]
    # geom = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)

    # --------------------------------------------------------
    # THAM SỐ HÓA KHÔNG GIAN HÌNH HỌC (X_min, X_max)
    # --------------------------------------------------------
    # 1. Trục r (Khoảng cách): Giới hạn theo không gian nội suy của dữ liệu
    r_min = float(np.min(X_train_full[:, 0]))
    r_max = float(np.max(X_train_full[:, 0]))

    # 2. Trục z_r (Độ sâu thu): Bắt buộc bao phủ toàn bộ cột nước
    zr_min = 0.0  # Luôn bắt đầu từ 0.0 để áp dụng điều kiện biên mặt thoáng
    zr_max = float(z1_bottom)  # Kéo dài đến đáy cột nước (z1_bottom), không phụ thuộc vào cảm biến

    # 3. Trục z_s (Độ sâu nguồn): Giới hạn theo không gian nội suy của dữ liệu
    zs_min = float(np.min(X_train_full[:, 2]))
    zs_max = float(np.max(X_train_full[:, 2]))

    X_min = [r_min, zr_min, zs_min]
    X_max = [r_max, zr_max, zs_max]

    geom = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)

    # In ra console để kiểm soát trong quá trình huấn luyện
    print(f"[*] Miền không gian PDE (X_min): {X_min}")
    print(f"[*] Miền không gian PDE (X_max): {X_max}")

    def pde(x, y):
        r, z_r = x[:, 0:1], x[:, 1:2]
        u_r, u_i = y[:, 0:1], y[:, 1:2]

        dur_dr = dde.grad.jacobian(y, x, i=0, j=0)
        dui_dr = dde.grad.jacobian(y, x, i=1, j=0)

        d2ur_dr2 = dde.grad.hessian(y, x, component=0, i=0, j=0)
        d2ur_dz2 = dde.grad.hessian(y, x, component=0, i=1, j=1)
        d2ui_dr2 = dde.grad.hessian(y, x, component=1, i=0, j=0)
        d2ui_dz2 = dde.grad.hessian(y, x, component=1, i=1, j=1)

        idx_z = torch.clamp(torch.searchsorted(z_prof_t, z_r.contiguous().view(-1)), 1, len(z_prof_t) - 1)
        z_lo = z_prof_t[idx_z - 1].view(-1, 1)
        z_hi = z_prof_t[idx_z].view(-1, 1)
        c_lo = c_prof_t[idx_z - 1].view(-1, 1)
        c_hi = c_prof_t[idx_z].view(-1, 1)

        c_val = c_lo + (z_r - z_lo) / (z_hi - z_lo + 1e-8) * (c_hi - c_lo)
        n = c_0 / c_val

        # Phương trình Helmholtz hàm bao phức khi dùng Hankel-2
        # eq_r = d2ur_dr2 + d2ur_dz2 + 2 * k_0 * dui_dr + (k_0 ** 2) * (n ** 2 - 1) * u_r
        # eq_i = d2ui_dr2 + d2ui_dz2 - 2 * k_0 * dur_dr + (k_0 ** 2) * (n ** 2 - 1) * u_i

        # Phương trình Helmholtz hàm bao phức đúng cho công ước KRAKEN (Hankel-1)
        eq_r = d2ur_dr2 + d2ur_dz2 - 2 * k_0 * dui_dr + (k_0 ** 2) * (n ** 2 - 1) * u_r  # Dấu Trừ
        eq_i = d2ui_dr2 + d2ui_dz2 + 2 * k_0 * dur_dr + (k_0 ** 2) * (n ** 2 - 1) * u_i  # Dấu Cộng

        return [eq_r, eq_i]

    # PointSetBC: sample trực tiếp trên mặt z_r=0 — 100% điểm có tác dụng (đúng paper gốc)
    # DirichletBC với Cuboid 3D chỉ hiệu quả ~24% (1/4.2 diện tích bề mặt là z_r=0)
    bc_pts = np.column_stack([
        np.random.uniform(r_min, r_max, NUM_BOUNDARY_POINTS),
        np.zeros(NUM_BOUNDARY_POINTS),              # z_r = 0 (mặt biển)
        np.random.uniform(zs_min, zs_max, NUM_BOUNDARY_POINTS)
    ])
    bc_r = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=0)
    bc_i = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=1)

    observe_r = dde.icbc.PointSetBC(X_train, Y_train[:, 0:1], component=0)
    observe_i = dde.icbc.PointSetBC(X_train, Y_train[:, 1:2], component=1)

    data = dde.data.PDE(geom, pde, [bc_r, bc_i, observe_r, observe_i],
                        num_domain=NUM_DOMAIN_POINTS, num_boundary=0, anchors=X_train)

    # --------------------------------------------------------
    # NẠP THAM SỐ VÀO KHỞI TẠO MẠNG
    # --------------------------------------------------------
    net = Sparse_OceanPINN_3D(X_min, X_max, num_layers=NUM_LAYERS, hidden_neurons=HIDDEN_NEURONS, omega_0=OMEGA0)

    model = dde.Model(data, net)

    # --------------------------------------------------------
    # CHẠY HUẤN LUYỆN VỚI ADAM THÔNG THƯỜNG
    # --------------------------------------------------------

    decay_config = None if DECAY_TYPE == "none" else (DECAY_TYPE, DECAY_STEPS, DECAY_RATE)

    model.compile(
        OPTIMIZER,
        lr=LR,
        loss_weights=LOSS_WEIGHTS,
        decay=decay_config
    )

    # --------------------------------------------------------
    # XÂY DỰNG DANH SÁCH CALLBACK ĐỘNG
    # --------------------------------------------------------
    pbar_callback = ProgressBarCallback(EPOCHS, DISPLAY_EVERY)
    callbacks_list = [pbar_callback]

    if "early_stopping" in ACTIVE_CALLBACKS:
        early_stopping = dde.callbacks.EarlyStopping(
            min_delta=MIN_DELTA,
            patience=PATIENCE,
            monitor=MONITOR
        )
        callbacks_list.append(early_stopping)
        print(f"[*] Đã kích hoạt Callback: Early Stopping (Patience: {PATIENCE})")

    if "reduce_lr_plateau" in ACTIVE_CALLBACKS:
        reduce_lr = ReduceLROnPlateauCallback(
            factor=FACTOR,
            patience=PATIENCE_RE,
            min_lr=MIN_LR,
            threshold=RLP_THRESHOLD
        )
        callbacks_list.append(reduce_lr)
        print(f"[*] Đã kích hoạt Callback: Reduce LR On Plateau (Patience: {PATIENCE_RE}, Factor: {FACTOR})")

    if "gradient_balancing" in ACTIVE_CALLBACKS:
        grad_balancer = GradientBalancingCallback(alpha=GB_ALPHA, update_freq=GB_UPDATE_FREQ)
        callbacks_list.append(grad_balancer)
        print(f"[*] Đã kích hoạt Callback: Gradient Balancing (alpha={GB_ALPHA}, freq={GB_UPDATE_FREQ})")

    if "random_resample" in ACTIVE_CALLBACKS:
        resampler = RandomResampler(period=PERIOD_RESAMPLE)
        callbacks_list.append(resampler)
        print(f"[*] Callback: Random Resampler  period={PERIOD_RESAMPLE} "
              f"→ {EPOCHS // PERIOD_RESAMPLE} lần trong {EPOCHS} epoch")

    if "rar" in ACTIVE_CALLBACKS:
        resampler = RARCallback(
            period         = PERIOD_RESAMPLE,
            n_candidate    = RAR_N_CANDIDATE,
            n_add          = RAR_N_ADD,
            max_domain_pts = NUM_DOMAIN_POINTS * 3,
        )
        callbacks_list.append(resampler)
        print(f"[*] Callback: RAR  period={PERIOD_RESAMPLE}  "
              f"n_candidate={RAR_N_CANDIDATE}  n_add={RAR_N_ADD}")

    if "rad" in ACTIVE_CALLBACKS:
        resampler = RADCallback(
            period      = PERIOD_RESAMPLE,
            n_candidate = RAR_N_CANDIDATE,
            n_domain    = NUM_DOMAIN_POINTS,
            k           = RAD_K,
            mode        = RAD_MODE,
            rar_ratio   = 0.5,
        )
        callbacks_list.append(resampler)
        print(f"[*] Callback: {RAD_MODE}  period={PERIOD_RESAMPLE}  "
              f"k={RAD_K}  n_domain={NUM_DOMAIN_POINTS}")

    if "fi_pinns" in ACTIVE_CALLBACKS:
        resampler = FIPINNsCallback(
            period        = PERIOD_RESAMPLE,
            n_candidate   = RAR_N_CANDIDATE,
            n_domain      = NUM_DOMAIN_POINTS,
            threshold_pct = FI_THRESHOLD_PCT,
            n_failure     = FI_N_FAILURE,
        )
        callbacks_list.append(resampler)
        print(f"[*] Callback: FI-PINNs  period={PERIOD_RESAMPLE}  "
              f"pct={FI_THRESHOLD_PCT}  n_failure={FI_N_FAILURE}")

    print(f"\n=== BẮT ĐẦU HUẤN LUYỆN SPARSE OCEANPINN 3D ===")
    if DECAY_TYPE != "none":
        print(f"   (Lưu ý: Sử dụng decay '{DECAY_TYPE}', LR nhân với {DECAY_RATE} sau {DECAY_STEPS} epochs)")
    else:
        print(f"   (Lưu ý: Không sử dụng LR Decay)")

    # Tắt log của DeepXDE
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')

    try:
        losshistory, train_state = model.train(
            iterations=EPOCHS,
            display_every=DISPLAY_EVERY,
            batch_size=BATCH_SIZE,
            callbacks=callbacks_list  # Sử dụng danh sách động
        )

    finally:
        # Quan trọng: Mở lại stdout sau khi train xong để in kết quả và vẽ đồ thị
        sys.stdout.close()
        sys.stdout = old_stdout

    # --------------------------------------------------------
    # (TÙY CHỌN) PHA TINH CHỈNH L-BFGS SAU ADAM
    # --------------------------------------------------------
    if "lbfgs" in ACTIVE_CALLBACKS:
        print(f"\n=== CHUYỂN SANG PHA TINH CHỈNH L-BFGS ===")
        print(f"   maxiter={LBFGS_MAX_ITER}, gtol={LBFGS_TOLERANCE_GRAD:.1e}, "
              f"ftol={LBFGS_TOLERANCE_CHANGE:.1e}, history={LBFGS_HISTORY_SIZE}")

        dde.optimizers.set_LBFGS_options(
            maxcor=LBFGS_HISTORY_SIZE,
            ftol=LBFGS_TOLERANCE_CHANGE,
            gtol=LBFGS_TOLERANCE_GRAD,
            maxiter=LBFGS_MAX_ITER,
            maxfun=LBFGS_MAX_EVAL,
            maxls=50,
        )

        model.compile("L-BFGS", loss_weights=LOSS_WEIGHTS)

        # Tạo progress bar mới cho L-BFGS
        pbar_lbfgs = ProgressBarCallback(LBFGS_MAX_ITER, DISPLAY_EVERY)

        # Tắt log của DeepXDE trong pha L-BFGS
        old_stdout_lbfgs = sys.stdout
        sys.stdout = open(os.devnull, 'w')
        try:
            losshistory, train_state = model.train(
                display_every=DISPLAY_EVERY,
                callbacks=[pbar_lbfgs]
            )
        finally:
            sys.stdout.close()
            sys.stdout = old_stdout_lbfgs

        print(f"✅ Hoàn thành pha L-BFGS")

    # --------------------------------------------------------
    # LƯU MODEL, CONFIG & VẼ ĐỒ THỊ
    # --------------------------------------------------------
    os.makedirs("pinn_models", exist_ok=True)

    # 1. Lưu cấu hình ra file JSON để dễ đọc
    config_path = f"{MODEL_NAME}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print(f"\n📄 Đã lưu file cấu hình tại {config_path}")

    # 2. Lưu trọng số và siêu tham số vào file .pth
    model_path = f"{MODEL_NAME}.pth"
    torch.save({
        'model_state': net.state_dict(),
        'X_min': X_min,
        'X_max': X_max,
        'gamma': gamma,
        'norm_method': norm_method,
        'config': config,
        'arch': {                           # Cấu hình kiến trúc để tái tạo model khi load
            'num_layers':     NUM_LAYERS,
            'hidden_neurons': HIDDEN_NEURONS,
            'omega_0':        OMEGA0,
        }
    }, model_path)
    print(f"✅ Đã lưu trọng số mô hình tại {model_path}")

    print("📊 Đang tạo biểu đồ huấn luyện...")
    loss_train = np.array(losshistory.loss_train)
    steps = np.array(losshistory.steps)

    loss_pde = loss_train[:, 0] + loss_train[:, 1]
    loss_bc = loss_train[:, 2] + loss_train[:, 3]
    loss_data = loss_train[:, 4] + loss_train[:, 5]
    total_loss_plot = loss_pde + loss_bc + loss_data

    plt.figure(figsize=(10, 6))
    plt.yscale('log')
    plt.plot(steps, total_loss_plot, label='Total Loss', color='black', linewidth=2.0, linestyle='--')
    plt.plot(steps, loss_pde, label='PDE Loss (Helmholtz)', color='blue', linewidth=1.5)
    plt.plot(steps, loss_bc, label='BC Loss (Surface)', color='green', linewidth=1.5)
    plt.plot(steps, loss_data, label='Data Loss (sparse 21 sensors)', color='red', linewidth=1.5)

    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss Value (Log Scale)', fontsize=12)
    plt.title('Sparse OceanPINN 3D - Training Loss Convergence', fontsize=14, fontweight='bold')
    plt.grid(True, which="both", ls="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()

    plt.savefig(f"{MODEL_NAME}_loss.jpg", dpi=300)

    # Tính toán và in ra tổng thời gian
    end_time = time.time()
    total_time = end_time - start_time
    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)

    print(f"\n⏱️ Tổng thời gian chạy chương trình: {int(hours)} giờ {int(minutes)} phút {seconds:.2f} giây")

    plt.show()


if __name__ == '__main__':
    train_sparse_oceanpinn_3d()