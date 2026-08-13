"""
==============================================================================
  OceanPINN BASELINE GỐC — 256 NEURONS — DỮ LIỆU THỰC NGHIỆM SWELLEX-96
==============================================================================
Mục đích:
  Huấn luyện mô hình OceanPINN cơ sở (baseline) theo đúng cấu hình gốc
  của Park et al. (ICASSP 2025) và Park (JASA 2025), với dữ liệu thực
  Swellex-96. Số nơ-ron tăng từ 160 → 256 để so sánh công bằng với
  mạng cải tiến SIREN+WINNER (cũng dùng 256 neurons).

Điểm khác biệt so với f_oceanpinn_baseline_orig.py (sim data):
  ┌──────────────────────────┬──────────────────────┬──────────────────────────┐
  │ Tham số                  │ Baseline sim (160)   │ Baseline EXP (file này)  │
  ├──────────────────────────┼──────────────────────┼──────────────────────────┤
  │ HIDDEN_NEURONS           │ 160                  │ 256                      │
  │ Data source              │ dataset_swellex_sim  │ dataset_Swellex-96_exp_  │
  │                          │                      │ train                    │
  │ Frequency                │ import a_environment │ load từ data['freq_hz']  │
  │ zs_min / zs_max          │ từ X_train[:,2]      │ hardcode [5, 215]m       │
  │ BC sampling              │ grid 10×10           │ random uniform           │
  │ ENV_MODULE               │ Không có             │ S5 / S59                 │
  │ Model dir                │ pinn_models          │ pinn_models_exp          │
  └──────────────────────────┴──────────────────────┴──────────────────────────┘

Điểm KHÔNG thay đổi so với paper gốc:
  - Activation  : PlainSine  sin(W·x+b), khởi tạo Xavier (KHÔNG dùng SIREN)
  - Loss weights: [1e9, 1e9, 1e4, 1e4, 1e4, 1e4]  (λ_N/λ_M = 1e5, ×1e4)
  - LR scheduler: KHÔNG có  (đúng chuẩn paper)
  - N_pde = 3000, N_bc = 100  (đúng chuẩn paper)
  - NUM_LAYERS = 5

Tài liệu tham khảo:
  [1] Park et al., "Physics-Informed Neural Networks for Ocean Acoustic
      Field Prediction with Envelope Smoothing," IEEE ICASSP 2025.
  [2] Park, "Physics-informed machine learning for matched field
      source-range estimation," JASA 158(6), 4623–4636 (2025).

Cách sử dụng:
  - Đổi ENV_MODULE = 'S5' hoặc 'S59'
  - Đổi DATA_NAME trỏ đúng dataset
  - python f_oceanpinn_baseline_orig_exp.py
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
# <<< EXP: Import environment theo sự kiện S5 hoặc S59 >>>>>>>
# Chỉ lấy z1_bottom (phụ thuộc SSP của từng sự kiện)
# frequency + k_0 được load từ dataset để tránh nhầm 109/112Hz
# ============================================================
ENV_MODULE = 'S5'    # <<< THAY ĐỔI: 'S5' hoặc 'S59'
_env      = importlib.import_module(f'a_environment_{ENV_MODULE}')
z1_bottom = _env.z1_bottom

# ============================================================
# KHÓA NGẪU NHIÊN — Reproducibility
# ============================================================
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
dde.config.set_random_seed(seed)

# ============================================================
# HẰNG SỐ VẬT LÝ
# ============================================================
c_0 = 1500.0
# k_0 được tính trong hàm train sau khi load frequency từ dataset

# ============================================================
# ── CẤU HÌNH MẠNG — CHUẨN GỐC PAPER [1][2] ──────────────────
# PlainSine: sin(W·x+b), Xavier init — KHÔNG dùng SIREN / ω₀
# Tăng neurons 160 → 256 để so sánh công bằng với mạng cải tiến
# ============================================================
NUM_LAYERS     = 5      # Số lớp ẩn — theo paper [1][2]
HIDDEN_NEURONS = 256    # Tăng từ 160 (paper gốc) lên 256 (baseline so sánh)

# ============================================================
# ── CẤU HÌNH HUẤN LUYỆN — CHUẨN GỐC PAPER [1][2] ────────────
# ============================================================
OPTIMIZER = "adam"
EPOCHS    = 1200000   # khớp epochs_total của 102402 (WNI) / 044723 (SIREN)
LR        = 1e-4

# ── Loss weights — khớp 6 mô hình của Bảng 15 ──
# Cả sáu mô hình WNI/SIREN ở ba mật độ đều dùng [1e6,1e6,1,1,1,1]
# → tỷ số λ_pde/λ_data = 1e6.
# OPTION A (chuẩn gốc paper): L = (λ_M·L_M + λ_B·L_B + λ_N·L_N) × 1e4
#   λ_N=1e5, λ_M=1, λ_B=1, global scale=1e4 → [1e9,1e9,1e4,1e4,1e4,1e4]
#   (tỷ số chỉ 1e5 — KHÔNG khớp các mô hình đem so sánh)
# LOSS_WEIGHTS = [1e9, 1e9, 1e4, 1e4, 1e4, 1e4]   # Option A, chuẩn paper
LOSS_WEIGHTS = [1e6, 1e6, 1.0, 1.0, 1.0, 1.0]

# ── LR decay & scheduler — khớp winner_exp_109 / sirenbase_exp_109 ──
# Paper gốc không dùng scheduler; đặt DECAY_TYPE="none" và USE_RLP=False
# để quay về đúng cấu hình paper.
DECAY_TYPE  = "step"
DECAY_STEPS = 15000
DECAY_RATE  = 0.95

USE_RLP       = True
RLP_FACTOR    = 0.9
RLP_THRESHOLD = 1e-4
RLP_PATIENCE  = 50000
RLP_MIN_LR    = 1e-7

# Không có WINNER / SIREN — đây là khởi tạo Xavier thuần (PlainSine)

# ── Điểm lấy mẫu — khớp 102402 / 044723 (paper gốc: 3000 / 100) ──
NUM_DOMAIN_POINTS   = 5000   # N_n collocation points
NUM_BOUNDARY_POINTS = 1000   # N_b boundary points tại z_r=0

DISPLAY_EVERY = 1000
BATCH_SIZE    = 32768

# ============================================================
# <<< EXP: ĐƯỜNG DẪN DỮ LIỆU THỰC NGHIỆM >>>>>>>>>>>>>>>>>>>>
# Thay DATA_NAME theo dataset và sự kiện cần huấn luyện
# ============================================================
DATA_DIR  = "dataset_Swellex-96_exp_train"
os.makedirs(DATA_DIR, exist_ok=True)
DATA_NAME = os.path.join(DATA_DIR,
    "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr60pct_vla11of21_max_abs_n11539.npz")
    # "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr10pct_vla11of21_max_abs_n1925.npz")
    # "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_both_tr5pct_vla11of21_max_abs_n957.npz")
# <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

MODEL_DIR = "pinn_models_exp"   # <<< EXP: cùng thư mục với winner_exp
os.makedirs(MODEL_DIR, exist_ok=True)

timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
# MODEL_NAME sẽ được gán trong hàm train() sau khi đọc metadata dataset
MODEL_NAME = None

# ============================================================
# CONFIG JSON — sẽ cập nhật sau khi load dataset
# ============================================================
config = {
    "model_architecture": "Sparse_OceanPINN_3D_Sine",
    "baseline": True,
    "paper_reference": [
        "Park et al. ICASSP 2025 - OceanPINN envelope smoothing",
        "Park JASA 2025 - Physics-informed ML for MFP"
    ],
    "network": {
        "type":           "plainsine",   # sin(W·x+b) + Xavier — KHÔNG có ω₀
        "num_layers":     NUM_LAYERS,
        "hidden_neurons": HIDDEN_NEURONS,
        "omega_0":        None,
        "note":           "neurons increased 160→256 for fair comparison with SIREN+WINNER"
    },
    "seed":          seed,
    "frequency":     None,   # override từ data_file['freq_hz']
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
    # Khi USE_RLP = False, ghi None cho MỌI trường để bảng so sánh không
    # hiển thị tham số của một scheduler không hề chạy.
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
# CALLBACK: THANH TIẾN TRÌNH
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
# Chỉ hoạt động khi USE_RLP = True. Bản sao nguyên văn từ
# f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109.py để các mô hình đem
# so sánh dùng đúng cùng một cài đặt scheduler.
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
# IMPORT KIẾN TRÚC MẠNG
# ============================================================
from d_oceanpinn_model import Sparse_OceanPINN_3D_Sine


# ============================================================
# HÀM HUẤN LUYỆN CHÍNH
# ============================================================
def train_oceanpinn_baseline_exp():
    global MODEL_NAME
    start_time = time.time()

    # ── 1. Kiểm tra dataset ───────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  OceanPINN BASELINE GỐC — PlainSine 256 — DỮ LIỆU THỰC")
    print(f"{'='*65}")
    print(f"  Refs : Park et al. ICASSP 2025 + Park JASA 2025")
    print(f"  Vai trò   : đối chứng cùng ngân sách cho 102402 (WNI) / 044723 (SIREN)")
    print(f"  Kiến trúc : PlainSine sin(W·x+b), Xavier init, không có ω₀")
    print(f"  Neurons   : {NUM_LAYERS}×{HIDDEN_NEURONS}  (tăng từ 160 của paper gốc)")
    print(f"  Loss weights: {LOSS_WEIGHTS}")
    print(f"  Ratio λ_pde/λ_data = {LOSS_WEIGHTS[0]/LOSS_WEIGHTS[4]:.0e}")
    print(f"  LR scheduler : " +
          (f"ReduceLROnPlateau (factor={RLP_FACTOR}, threshold={RLP_THRESHOLD:.0e})"
           if USE_RLP else "NONE (chuẩn paper)"))
    print(f"  N_pde={NUM_DOMAIN_POINTS} | N_bc={NUM_BOUNDARY_POINTS}")
    print(f"  Epochs: {EPOCHS:,}")
    print(f"  Dataset: {os.path.basename(DATA_NAME)}")
    print(f"{'='*65}\n")

    if not os.path.exists(DATA_NAME):
        print(f"[ERROR] Không tìm thấy dataset: {DATA_NAME}")
        print("  → Hãy chạy e_pinn_dataset_real.py trước.")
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

    # <<< EXP: Load frequency từ dataset ─────────────────────
    if 'freq_hz' in data_file:
        frequency = float(data_file['freq_hz'])
    else:
        import re as _re
        _m = _re.search(r'_(\d{2,3})hz_', os.path.basename(DATA_NAME))
        frequency = float(_m.group(1)) if _m else 109.0
        print(f"[WARN] 'freq_hz' không có trong dataset → dùng {frequency}Hz từ tên file")
    k_0 = 2 * np.pi * frequency / c_0
    config['frequency'] = frequency
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    print(f"[*] Dataset   : {len(X_train):,} pts | norm='{norm_method}' | gamma={gamma:.4e}")
    print(f"[*] Frequency : {frequency:.1f} Hz  →  k₀={k_0:.5f} rad/m")

    # <<< EXP: Đọc metadata để build MODEL_NAME >>>>>>>>>>>>>>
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
    _r_tag = (f"r{_ds_rmin:.1f}to{_ds_rmax:.1f}km"
              .replace('.', 'p').replace('kmkm', 'km'))
    MODEL_NAME = os.path.join(MODEL_DIR,
        f"exp_baseline_orig_{ENV_MODULE}_{int(frequency)}hz_{_r_tag}"
        f"_{_ds_direction}_tr{_ds_pct}pct_vla{_ds_n_vla}of21_n{_ds_n_pts}"
        f"_plainsine{HIDDEN_NEURONS}_{timestamp}")
    print(f"[*] Model name: {os.path.basename(MODEL_NAME)}")

    config['direction']       = _ds_direction
    config['train_range_pct'] = _ds_pct
    config['n_vla']           = _ds_n_vla
    config['r_min_km']        = _ds_rmin
    config['r_max_km']        = _ds_rmax
    config['points']['data']  = _ds_n_pts
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device    : {device}")

    # ── 3. SSP profile ───────────────────────────────────────
    z_prof_t = torch.tensor(data_file['z_profile'], dtype=torch.float32).to(device)
    c_prof_t = torch.tensor(data_file['c_profile'],  dtype=torch.float32).to(device)

    assert torch.all(z_prof_t[1:] > z_prof_t[:-1]), "z_profile phải tăng dần!"
    assert z_prof_t[0]  <= 1e-6,            f"z_profile[0]={z_prof_t[0]} phải ≤ 0"
    assert z_prof_t[-1] >= z1_bottom - 1e-6, f"z_profile[-1] phải ≥ {z1_bottom}"

    # ── 4. Miền không gian ───────────────────────────────────
    r_min  = float(np.min(X_train[:, 0]))
    r_max  = float(np.max(X_train[:, 0]))   # <<< EXP: PDE trong vùng có data
    zr_min = 0.0
    zr_max = float(z1_bottom)

    # <<< EXP: zs hardcode [5, 215]m cho MF-MUSIC replica >>>>
    # KHÔNG dùng X_train[:,2] vì zs=const → Cuboid degenerate
    zs_min = 5.0
    zs_max = 215.0
    # <<< END EXP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    X_min = [r_min, zr_min, zs_min]
    X_max = [r_max, zr_max, zs_max]
    geom  = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)

    print(f"[*] Domain: r=[{r_min/1000:.3f},{r_max/1000:.3f}]km | "
          f"zr=[{zr_min:.0f},{zr_max:.0f}]m | zs=[{zs_min:.0f},{zs_max:.0f}]m")

    # ── 5. PDE: Helmholtz hàm bao phức ───────────────────────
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

    # ── 6. Boundary conditions tại z_r=0 (mặt biển tự do) ──
    # <<< EXP: dùng random sampling (linh hoạt hơn grid 10×10) >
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

    # ── 8. Khởi tạo mạng PlainSine 256 ──────────────────────
    net = Sparse_OceanPINN_3D_Sine(
        X_min=X_min, X_max=X_max,
        num_layers=NUM_LAYERS,
        hidden_neurons=HIDDEN_NEURONS
    )
    # KHÔNG áp dụng WINNER — đây là khởi tạo Xavier thuần

    model = dde.Model(data, net)
    decay_config = None if DECAY_TYPE == "none" \
                   else (DECAY_TYPE, DECAY_STEPS, DECAY_RATE)
    model.compile(OPTIMIZER, lr=LR, loss_weights=LOSS_WEIGHTS,
                  decay=decay_config)

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n[*] Kiến trúc : PlainSine {NUM_LAYERS}×{HIDDEN_NEURONS}  (tổng {total_params:,} params)")
    print(f"[*] Khởi tạo  : Xavier uniform cho W, bias = 0 (không có ω₀, không có nhiễu WINNER)")
    print(f"[*] Loss weights: {LOSS_WEIGHTS}")
    print(f"    Ratio λ_pde/λ_data = {LOSS_WEIGHTS[0]/LOSS_WEIGHTS[4]:.0e}")
    print(f"[*] Decay     : {DECAY_TYPE}" +
          (f" (steps={DECAY_STEPS}, rate={DECAY_RATE})" if DECAY_TYPE != "none" else ""))

    # ── 9. Huấn luyện ────────────────────────────────────────
    callbacks_list = [ProgressBarCallback(EPOCHS, DISPLAY_EVERY)]

    if USE_RLP:
        callbacks_list.append(ReduceLROnPlateauCallback(
            factor=RLP_FACTOR, patience=RLP_PATIENCE,
            min_lr=RLP_MIN_LR, threshold=RLP_THRESHOLD))
        print(f"[*] Callback  : ReduceLROnPlateau "
              f"(factor={RLP_FACTOR}, patience={RLP_PATIENCE}, "
              f"threshold={RLP_THRESHOLD:.0e})")
    else:
        print(f"[*] Không dùng LR scheduler (chuẩn paper gốc)")

    print(f"[*] Bắt đầu huấn luyện {EPOCHS:,} epochs...\n")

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

    # ── 10. Lưu model ────────────────────────────────────────
    config_path = f"{MODEL_NAME}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print(f"\n  Config: {config_path}")

    model_path = f"{MODEL_NAME}.pth"
    torch.save({
        'model_state': net.state_dict(),
        'X_min':       X_min,
        'X_max':       X_max,
        'gamma':       gamma,
        'norm_method': norm_method,
        'config':      config,
        'arch': {
            'type':           'plainsine',
            'num_layers':     NUM_LAYERS,
            'hidden_neurons': HIDDEN_NEURONS,
            'omega_0':        None,
        },
    }, model_path)
    print(f"  Model: {model_path}")

    # ── 11. Đồ thị loss ──────────────────────────────────────
    loss_arr  = np.array(losshistory.loss_train)
    steps     = np.array(losshistory.steps)
    l_pde     = loss_arr[:, 0] + loss_arr[:, 1]
    l_bc      = loss_arr[:, 2] + loss_arr[:, 3]
    l_data    = loss_arr[:, 4] + loss_arr[:, 5]
    l_tot     = l_pde + l_bc + l_data

    plt.figure(figsize=(11, 6))
    plt.yscale('log')
    plt.plot(steps, l_tot,  label='Total',            color='black', lw=2.0, ls='--')
    plt.plot(steps, l_pde,  label='PDE (Helmholtz)',  color='blue',  lw=1.5)
    plt.plot(steps, l_bc,   label='BC (Surface z=0)', color='green', lw=1.5)
    plt.plot(steps, l_data, label='Data (VLA sparse)', color='red',  lw=1.5)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (Log Scale)', fontsize=12)
    plt.title(
        f'OceanPINN thuần (PlainSine) {NUM_LAYERS}×{HIDDEN_NEURONS} — '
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

    # ── 12. Thống kê thời gian ───────────────────────────────
    elapsed  = time.time() - start_time
    h, rem   = divmod(elapsed, 3600)
    m, s     = divmod(rem, 60)
    print(f"\n  Tổng thời gian: {int(h)}h {int(m)}m {s:.1f}s")
    print(f"\n{'='*65}")
    print(f"  HOÀN THÀNH — OceanPINN Baseline Gốc (PlainSine {HIDDEN_NEURONS})")
    print(f"  Model: {os.path.basename(model_path)}")
    print(f"{'='*65}\n")
    plt.show()


if __name__ == '__main__':
    train_oceanpinn_baseline_exp()
