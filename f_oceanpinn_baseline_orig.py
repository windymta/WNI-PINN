"""
==============================================================================
  OceanPINN BASELINE — Cấu hình chuẩn gốc theo paper (3D extension)
==============================================================================
Tài liệu tham khảo:
  [1] Park et al., "Physics-Informed Neural Networks for Ocean Acoustic Field
      Prediction with Envelope Smoothing," IEEE ICASSP 2025.
  [2] Park, "Physics-informed machine learning for matched field source-range
      estimation," J. Acoust. Soc. Am. 158(6), 4623–4636 (2025).

Mục đích:
  Huấn luyện mô hình OceanPINN CƠ SỞ (baseline) dùng kích hoạt PlainSine
  sin(W·x+b) với khởi tạo Xavier — đúng như mô tả của hai paper trên — mở rộng
  sang bài toán 3D (r, z_r, z_s) để ước lượng đồng thời cả cự ly (range) và
  độ sâu (depth) nguồn âm.

Tham số hiện tại (sửa trực tiếp ở phần CẤU HÌNH bên dưới):
  ┌──────────────────┬──────────────┬──────────────┬──────────────────────────┐
  │ Tham số          │ Paper gốc    │ ĐANG DÙNG    │ Ghi chú                  │
  ├──────────────────┼──────────────┼──────────────┼──────────────────────────┤
  │ Activation       │ PlainSine    │ PlainSine    │ Xavier init, không có ω₀ │
  │ Lớp × nơ-ron     │ 5 × 160      │ 5 × 256      │ khớp 083336 / 103148     │
  │ Epochs           │ 1.200.000    │ 200.000      │ khớp 083336 / 103148     │
  │ Loss weights     │ [1e9,1e9,    │ [1e5,1e5,    │ λ_pde = 1e5, đồng nhất   │
  │                  │  1e4×4]      │  1,1,1,1]    │ với mọi mô hình đem so   │
  │ LR scheduler     │ Không có     │ RLP 0,9/5e-4 │ khớp 083336              │
  │ N_pde            │ 3.000        │ 5.000        │ khớp 083336 / 103148     │
  │ N_bc             │ 100 (lưới)   │ 1.000 (ngẫu) │ khớp 083336 / 103148     │
  └──────────────────┴──────────────┴──────────────┴──────────────────────────┘
  → Cấu hình đang dùng biến file này thành ĐỐI CHỨNG CÙNG NGÂN SÁCH cho
    20260527_083336 (WNI) và 20260518_103148 (SIREN): mọi siêu tham số giống
    nhau, biến duy nhất khác biệt là PHÉP KHỞI TẠO / DẠNG KÍCH HOẠT.
  → Muốn quay lại cấu hình gốc paper (tái tạo mô hình 20260518_164456), đặt:
    HIDDEN_NEURONS=160, EPOCHS=1_200_000, NUM_DOMAIN_POINTS=3000,
    NUM_BOUNDARY_POINTS=100, BC_MODE="grid", USE_RLP=False.

⚠ LỖI ĐÃ VÁ (30/07/2026): trước đây dòng `EPOCHS = 1_200_000` bị một dòng
  `EPOCHS = 200000` ngay bên dưới ghi đè, nên file không còn phản ánh đúng
  cấu hình đã dùng. Nay chỉ còn một dòng EPOCHS duy nhất.

Ghi chú về quy ước Hankel:
  - Paper gốc dùng H₀^(2) (Hankel loại 2, quy ước e^{iωt}):
      f_r: ∂²u_r/∂r² +2k₀·∂u_i/∂r + ∂²u_r/∂z² + k₀²(n²-1)·u_r = 0
      f_i: ∂²u_i/∂r² -2k₀·∂u_r/∂r + ∂²u_i/∂z² + k₀²(n²-1)·u_i = 0
  - File này dùng H₀^(1) (Hankel loại 1, quy ước KRAKEN e^{-iωt}):
      f_r: ∂²u_r/∂r² -2k₀·∂u_i/∂r + ∂²u_r/∂z² + k₀²(n²-1)·u_r = 0
      f_i: ∂²u_i/∂r² +2k₀·∂u_r/∂r + ∂²u_i/∂z² + k₀²(n²-1)·u_i = 0
  Lý do: Dữ liệu được sinh bởi KRAKEN (H₀^(1)). Hàm bao được tính bằng cách
  chia cho H₀^(1)(k₀r) trong file e_pinn_dataset_3D.py.

Cách sử dụng:
  python f_oceanpinn_baseline_orig.py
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
k_0 = 2 * np.pi * frequency / c_0   # ≈ 0.4560 rad/m tại 109 Hz

# ============================================================
# ── CẤU HÌNH MẠNG — PlainSine (sin(W·x+b), Xavier init) ─────
# Kiến trúc: PlainSine — KHÔNG dùng SIREN, KHÔNG có ω₀
# Kích thước: 5 lớp ẩn × 256 nơ-ron, đầu vào 3D, đầu ra 2D
#   → 256 nơ-ron để khớp dung lượng mạng của 083336 (WNI) và 103148 (SIREN),
#     nhờ đó phép so sánh chỉ còn khác biệt ở PHÉP KHỞI TẠO.
#     Cấu hình gốc paper [1][2] là 160 nơ-ron (mô hình 20260518_164456).
# ============================================================
NUM_LAYERS     = 5      # Số lớp ẩn — theo paper [1][2]
HIDDEN_NEURONS = 256    # 256: khớp 083336/103148  |  160: chuẩn paper [1][2]
# Không có OMEGA0 vì PlainSine không dùng ω₀

# ============================================================
# ── CẤU HÌNH HUẤN LUYỆN ─────────────────────────────────────
# ============================================================
OPTIMIZER   = "adam"
EPOCHS      = 1200_000     # khớp epochs_total của 083336/103148
                          # (chuẩn paper [1][2] là 1_200_000)
LR          = 1e-4        # Learning rate — theo paper [1][2]

# ⚠ LƯU Ý DIỄN GIẢI KẾT QUẢ: hai run PlainSine 5×160 ở 200k epoch trước đây
#   (20260519_043645, 20260519_043927) chỉ đạt ≈31% ALL, so với 48,5% khi chạy
#   đủ 1,2 triệu epoch (20260518_164456). PlainSine hội tụ chậm hơn SIREN rất
#   nhiều, nên kết quả ở 200k epoch phải trình bày kèm ghi chú "cùng ngân sách
#   epoch" và báo cáo song song với 164456 (ngân sách đầy đủ), tránh phản biện
#   "baseline bị huấn luyện thiếu".

# ── Loss weights — công thức paper: L = (λ_M·L_M + λ_B·L_B + λ_N·L_N) × 1e4 ──
# Paper: λ_M = 1, λ_B = 1, λ_N = 1e5, global scale × 1e4
# → Trong DeepXDE: [w_pde_r, w_pde_i, w_bc_r, w_bc_i, w_data_r, w_data_i]
#   w_pde   = λ_N × 1e4 = 1e5 × 1e4 = 1e9
#   w_bc    = λ_B × 1e4 = 1   × 1e4 = 1e4
#   w_data  = λ_M × 1e4 = 1   × 1e4 = 1e4
# LOSS_WEIGHTS = [1e9, 1e9, 1e4, 1e4, 1e4, 1e4]   # chuẩn gốc paper
# Dùng λ_pde = 1e5 để đồng nhất với 083336/103148 (và với 164456 đã chạy).
LOSS_WEIGHTS = [1e5, 1e5, 1.0, 1.0, 1.0, 1.0]

# ── LR scheduler ──
# Paper không dùng scheduler (USE_RLP = False → giống 164456).
# Bật để khớp 083336/103148. CONFOUND ĐÃ BIẾT giữa hai mô hình đó:
#   083336 (WNI)  : factor = 0,9 | threshold = 5e-4   ← đang dùng
#   103148 (SIREN): factor = 0,5 | threshold = 1e-4
USE_RLP       = True
RLP_FACTOR    = 0.8
RLP_THRESHOLD = 5e-4
RLP_PATIENCE  = 50000
RLP_MIN_LR    = 1e-7

# ── Điểm lấy mẫu — khớp 083336/103148 (chuẩn paper: 3000 / 100) ──
NUM_DOMAIN_POINTS   = 5000    # N_n collocation points
NUM_BOUNDARY_POINTS = 1000    # N_b boundary points tại z_r=0
BC_MODE             = "random"   # "random": ngẫu nhiên đều, sinh y hệt
                                 #   f_sparse_oceanpinn_deepxde_3D_siren_winner_1.py
                                 # "grid"  : lưới đều √N×√N (chuẩn paper, N_b=100)

# ── Dataset ──
DISPLAY_EVERY = 1000
BATCH_SIZE    = 32768

DATA_DIR  = "dataset_swellex_sim"
DATA_NAME = os.path.join(DATA_DIR, "swellex_3D_sparse_max_abs_zs10_r110_n10626.npz")

MODEL_DIR = "pinn_models"
os.makedirs(MODEL_DIR, exist_ok=True)

timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
# Tên PHẢI chứa "plainsine" — s_build_comparison.py dựa vào đó để gán cột
# "Kieu init" = plain_sine (xem parse_config). Phần kiến trúc/epoch tự sinh
# từ hằng số ở trên nên luôn khớp khi bạn sửa tham số trực tiếp.
MODEL_NAME = os.path.join(
    MODEL_DIR,
    f"baseline_orig_plainsine_{NUM_LAYERS}x{HIDDEN_NEURONS}"
    f"_{EPOCHS//1000}k_{timestamp}")

# ============================================================
# GOM NHÓM SIÊU THAM SỐ (lưu vào JSON)
# ============================================================
config = {
    "model_architecture": "Sparse_OceanPINN_3D_Sine",   # PlainSine — chuẩn paper
    "baseline": True,
    "paper_reference": [
        "Park et al. ICASSP 2025 - OceanPINN envelope smoothing",
        "Park JASA 2025 - Physics-informed ML for MFP"
    ],
    "network": {
        "type": "plainsine",   # sin(W·x+b) + Xavier init — KHÔNG có ω₀
        "num_layers": NUM_LAYERS,
        "hidden_neurons": HIDDEN_NEURONS,
        "omega_0": None,       # Không áp dụng
    },
    "seed": seed,
    "frequency": frequency,
    "optimizer": OPTIMIZER,
    "epochs_total": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LR,
    "lr_scheduler": "reduce_lr_plateau" if USE_RLP else "none",
    # Khi USE_RLP = False, ghi None cho MỌI trường để bảng so sánh
    # (s_build_comparison.py) không hiển thị tham số của scheduler không chạy.
    "reduce_lr_plateau": {
        "factor":        RLP_FACTOR    if USE_RLP else None,
        "patience":      RLP_PATIENCE  if USE_RLP else None,
        "min_lr":        RLP_MIN_LR    if USE_RLP else None,
        "rlp_threshold": RLP_THRESHOLD if USE_RLP else None,
    },
    "active_callbacks": (["reduce_lr_plateau"] if USE_RLP else []),
    "bc_mode": BC_MODE,
    "points": {
        "data": 0,             # cập nhật sau khi load dataset
        "domain": NUM_DOMAIN_POINTS,
        "boundary": NUM_BOUNDARY_POINTS,
    },
    "loss_weights": LOSS_WEIGHTS,
    "loss_formula": "L = (lambda_M*L_M + lambda_B*L_B + lambda_N*L_N) * 1e4",
    "lambda_M": 1.0,
    "lambda_B": 1.0,
    "lambda_N": 1e5,
    "global_scale": 1e4,
    "hankel_convention": "Hankel-1 (KRAKEN e^{-iwt})",
    "paper_hankel": "Hankel-2 (e^{+iwt}) — adapted to Hankel-1 for KRAKEN data",
    "pde_normalized": False,
}

# ============================================================
# CALLBACK: THANH TIẾN TRÌNH
# ============================================================
class ProgressBarCallback(dde.callbacks.Callback):
    def __init__(self, epochs, display_every):
        super().__init__()
        self.epochs       = epochs
        self.display_every = display_every
        self.pbar          = None

    def on_train_begin(self):
        self.pbar = tqdm(
            total=self.epochs, desc="🔬 OceanPINN Baseline (PlainSine)",
            unit="ep", dynamic_ncols=True, file=sys.__stdout__, colour='cyan'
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
            total    = sum(loss)
            pde_loss = loss[0] + loss[1]
            bc_loss  = loss[2] + loss[3]
            data_loss = loss[4] + loss[5]
            self.pbar.set_postfix({
                "LR": f"{lr:.1e}", "Total": f"{total:.2e}",
                "PDE": f"{pde_loss:.2e}", "BC": f"{bc_loss:.2e}",
                "Data": f"{data_loss:.2e}"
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
# f_sparse_oceanpinn_deepxde_3D_siren_winner_1.py để các mô hình đem so sánh
# dùng đúng cùng một cài đặt scheduler.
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
# KIẾN TRÚC MẠNG — PlainSine (chuẩn paper)
# ============================================================
from d_oceanpinn_model import Sparse_OceanPINN_3D_Sine


# ============================================================
# HÀM HUẤN LUYỆN CHÍNH
# ============================================================
def train_oceanpinn_baseline():
    start_time = time.time()

    # ── 1. Load dataset ──────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  OceanPINN BASELINE — PlainSine {NUM_LAYERS}×{HIDDEN_NEURONS}")
    print(f"{'='*70}")
    print(f"  Refs: Park et al. ICASSP 2025 + Park JASA 2025")
    print(f"  Activation  : PlainSine  sin(W·x+b), Xavier init (không có ω₀)")
    print(f"  Kiến trúc   : {NUM_LAYERS}×{HIDDEN_NEURONS}")
    print(f"  Epochs      : {EPOCHS:,}")
    print(f"  Loss weights: {LOSS_WEIGHTS}  (λ_pde = {LOSS_WEIGHTS[0]:.0e})")
    print(f"  N_pde={NUM_DOMAIN_POINTS} | N_bc={NUM_BOUNDARY_POINTS} "
          f"({BC_MODE}) | batch={BATCH_SIZE}")
    if USE_RLP:
        print(f"  LR scheduler: ReduceLROnPlateau "
              f"(factor={RLP_FACTOR}, patience={RLP_PATIENCE}, "
              f"threshold={RLP_THRESHOLD:.0e})")
    else:
        print(f"  LR scheduler: NONE (chuẩn paper)")
    print(f"{'='*70}\n")

    if not os.path.exists(DATA_NAME):
        print(f"[ERROR] Không tìm thấy dataset: {DATA_NAME}")
        print("  → Hãy chạy e_pinn_dataset_3D.py trước để sinh dataset.")
        return

    data_file   = np.load(DATA_NAME)
    X_train     = data_file['X_train']
    Y_train     = data_file['Y_train']
    gamma       = float(data_file['gamma']) if 'gamma' in data_file else 1.0
    norm_method = str(data_file['norm_method'].item()
                      if hasattr(data_file.get('norm_method', ''), 'item')
                      else data_file.get('norm_method', 'none'))
    if norm_method.startswith("['") and norm_method.endswith("']"):
        norm_method = norm_method[2:-2]

    config['points']['data'] = len(X_train)
    print(f"[*] Dataset: {len(X_train):,} pts | norm='{norm_method}' | gamma={gamma:.4e}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device : {device}")

    # ── 2. SSP profile ───────────────────────────────────────
    z_prof_t = torch.tensor(data_file['z_profile'], dtype=torch.float32).to(device)
    c_prof_t = torch.tensor(data_file['c_profile'],  dtype=torch.float32).to(device)

    assert torch.all(z_prof_t[1:] > z_prof_t[:-1]), "z_profile phải tăng dần!"
    assert z_prof_t[0]  <= 1e-6,           f"z_profile[0]={z_prof_t[0]} phải ≤ 0"
    assert z_prof_t[-1] >= z1_bottom-1e-6, f"z_profile[-1] phải ≥ {z1_bottom}"

    # ── 3. Miền không gian ───────────────────────────────────
    r_min  = float(np.min(X_train[:, 0]))
    r_max  = float(np.max(X_train[:, 0]))
    zr_min = 0.0
    zr_max = float(z1_bottom)
    zs_min = float(np.min(X_train[:, 2]))
    zs_max = float(np.max(X_train[:, 2]))

    X_min = [r_min, zr_min, zs_min]
    X_max = [r_max, zr_max, zs_max]
    geom  = dde.geometry.Cuboid(xmin=X_min, xmax=X_max)

    print(f"[*] Miền PDE: r=[{r_min:.0f},{r_max:.0f}]m | "
          f"zr=[{zr_min},{zr_max}]m | zs=[{zs_min:.0f},{zs_max:.0f}]m")

    # ── 4. PDE residual — Hankel-1 (KRAKEN, quy ước e^{-iωt}) ──
    def pde(x, y):
        r, z_r = x[:, 0:1], x[:, 1:2]
        u_r, u_i = y[:, 0:1], y[:, 1:2]

        dur_dr  = dde.grad.jacobian(y, x, i=0, j=0)
        dui_dr  = dde.grad.jacobian(y, x, i=1, j=0)

        d2ur_dr2 = dde.grad.hessian(y, x, component=0, i=0, j=0)
        d2ur_dz2 = dde.grad.hessian(y, x, component=0, i=1, j=1)
        d2ui_dr2 = dde.grad.hessian(y, x, component=1, i=0, j=0)
        d2ui_dz2 = dde.grad.hessian(y, x, component=1, i=1, j=1)

        # Nội suy SSP → c(z) → n(z) = c₀/c(z)
        idx_z = torch.clamp(
            torch.searchsorted(z_prof_t, z_r.contiguous().view(-1)),
            1, len(z_prof_t) - 1
        )
        z_lo  = z_prof_t[idx_z - 1].view(-1, 1)
        z_hi  = z_prof_t[idx_z].view(-1, 1)
        c_lo  = c_prof_t[idx_z - 1].view(-1, 1)
        c_hi  = c_prof_t[idx_z].view(-1, 1)
        c_val = c_lo + (z_r - z_lo) / (z_hi - z_lo + 1e-8) * (c_hi - c_lo)
        n     = c_0 / c_val   # chỉ số chiết suất âm học

        # ── PDE Helmholtz bao phức — Hankel-1 (KRAKEN e^{-iωt}) ──────────────
        # Envelope: ψ = p / H₀^(1)(k₀r)
        # Phương trình (xem d_oceanpinn_model.py và f_sparse_oceanpinn_deepxde_3D_siren_1.py):
        #   f_r = ∂²u_r/∂r² + ∂²u_r/∂z² - 2k₀·∂u_i/∂r + k₀²(n²-1)·u_r = 0
        #   f_i = ∂²u_i/∂r² + ∂²u_i/∂z² + 2k₀·∂u_r/∂r + k₀²(n²-1)·u_i = 0
        # So sánh với paper (Hankel-2):
        #   f_r = ∂²u_r/∂r² + ∂²u_r/∂z² + 2k₀·∂u_i/∂r + k₀²(n²-1)·u_r = 0  ← DẤU TRÁI NGƯỢC
        #   f_i = ∂²u_i/∂r² + ∂²u_i/∂z² - 2k₀·∂u_r/∂r + k₀²(n²-1)·u_i = 0  ← DẤU TRÁI NGƯỢC
        # Xem ghi chú cuối file về lý do sử dụng Hankel-1 ở đây.
        k0sq_nm1 = k_0 ** 2 * (n ** 2 - 1)

        eq_r = d2ur_dr2 + d2ur_dz2 - 2.0 * k_0 * dui_dr + k0sq_nm1 * u_r
        eq_i = d2ui_dr2 + d2ui_dz2 + 2.0 * k_0 * dur_dr + k0sq_nm1 * u_i

        return [eq_r, eq_i]

    # ── 5. Điều kiện biên tại z_r=0 (mặt biển tự do) ───────
    if BC_MODE == "grid":
        # Paper: N_b=100, phân bố đều trên khoảng cự ly tại z_r=0
        # 3D extension: lưới đều trên (r, z_s) tại z_r=0
        n_r_bc  = int(round(np.sqrt(NUM_BOUNDARY_POINTS)))   # 10 × 10 = 100
        n_zs_bc = NUM_BOUNDARY_POINTS // n_r_bc
        bc_r_vals  = np.linspace(r_min,  r_max,  n_r_bc)
        bc_zs_vals = np.linspace(zs_min, zs_max, n_zs_bc)
        bc_r_grid, bc_zs_grid = np.meshgrid(bc_r_vals, bc_zs_vals)
        bc_pts = np.column_stack([
            bc_r_grid.flatten(),
            np.zeros(NUM_BOUNDARY_POINTS),   # z_r = 0
            bc_zs_grid.flatten()
        ])
    else:
        # Ngẫu nhiên đều — GIỐNG HỆT f_sparse_oceanpinn_deepxde_3D_siren_winner_1.py
        # (cùng seed=42, cùng thứ tự gọi RNG ⇒ cùng tập điểm BC với 083336/103148)
        bc_pts = np.column_stack([
            np.random.uniform(r_min,  r_max,  NUM_BOUNDARY_POINTS),
            np.zeros(NUM_BOUNDARY_POINTS),
            np.random.uniform(zs_min, zs_max, NUM_BOUNDARY_POINTS),
        ])
    assert len(bc_pts) == NUM_BOUNDARY_POINTS, \
        f"BC pts: {len(bc_pts)} ≠ {NUM_BOUNDARY_POINTS}"
    print(f"[*] BC: {NUM_BOUNDARY_POINTS} điểm tại z_r=0 (chế độ '{BC_MODE}')")

    bc_r = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=0)
    bc_i = dde.icbc.PointSetBC(bc_pts, np.zeros((NUM_BOUNDARY_POINTS, 1)), component=1)

    # ── 6. Data constraints ──────────────────────────────────
    observe_r = dde.icbc.PointSetBC(X_train, Y_train[:, 0:1], component=0)
    observe_i = dde.icbc.PointSetBC(X_train, Y_train[:, 1:2], component=1)

    data = dde.data.PDE(
        geom, pde, [bc_r, bc_i, observe_r, observe_i],
        num_domain=NUM_DOMAIN_POINTS, num_boundary=0, anchors=X_train
    )

    # ── 7. Khởi tạo mạng PlainSine ───────────────────────────
    # Sparse_OceanPINN_3D_Sine = PlainSine: sin(W·x+b) + Xavier init
    net = Sparse_OceanPINN_3D_Sine(
        X_min=X_min, X_max=X_max,
        num_layers=NUM_LAYERS,
        hidden_neurons=HIDDEN_NEURONS
    )

    model = dde.Model(data, net)
    model.compile(OPTIMIZER, lr=LR, loss_weights=LOSS_WEIGHTS)

    n_params = sum(p.numel() for p in net.parameters())
    print(f"\n[*] Kiến trúc : PlainSine {NUM_LAYERS}×{HIDDEN_NEURONS} "
          f"({n_params:,} tham số) — không có ω₀, không có nhiễu WINNER")
    print(f"[*] Khởi tạo  : Xavier uniform cho W, bias = 0 (mọi lớp)")
    print(f"[*] Loss weights: {LOSS_WEIGHTS}")
    print(f"    → Ratio λ_N/λ_M = {LOSS_WEIGHTS[0]/LOSS_WEIGHTS[4]:.0e}  (paper: 1e5)")
    print(f"[*] Huấn luyện {EPOCHS:,} epochs...")

    # ── 8. Huấn luyện ────────────────────────────────────────
    callbacks_list = [ProgressBarCallback(EPOCHS, DISPLAY_EVERY)]

    if USE_RLP:
        callbacks_list.append(ReduceLROnPlateauCallback(
            factor=RLP_FACTOR, patience=RLP_PATIENCE,
            min_lr=RLP_MIN_LR, threshold=RLP_THRESHOLD))
        print(f"[*] Callback: ReduceLROnPlateau "
              f"(factor={RLP_FACTOR}, patience={RLP_PATIENCE}, "
              f"threshold={RLP_THRESHOLD:.0e})")
    else:
        print(f"[*] Không dùng LR scheduler (chuẩn paper)")

    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    try:
        losshistory, train_state = model.train(
            iterations=EPOCHS,
            display_every=DISPLAY_EVERY,
            batch_size=BATCH_SIZE,
            callbacks=callbacks_list
        )
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout

    # ── 9. Lưu model ─────────────────────────────────────────
    config_path = f"{MODEL_NAME}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print(f"\n📄 Config: {config_path}")

    model_path = f"{MODEL_NAME}.pth"
    torch.save({
        'model_state': net.state_dict(),
        'X_min': X_min,
        'X_max': X_max,
        'gamma': gamma,
        'norm_method': norm_method,
        'config': config,
        'arch': {
            'type': 'plainsine',        # PlainSine — chuẩn paper
            'num_layers': NUM_LAYERS,
            'hidden_neurons': HIDDEN_NEURONS,
            'omega_0': None,
        }
    }, model_path)
    print(f"✅ Model: {model_path}")

    # ── 10. Đồ thị loss ──────────────────────────────────────
    loss_arr   = np.array(losshistory.loss_train)
    steps      = np.array(losshistory.steps)
    loss_pde   = loss_arr[:, 0] + loss_arr[:, 1]
    loss_bc    = loss_arr[:, 2] + loss_arr[:, 3]
    loss_data  = loss_arr[:, 4] + loss_arr[:, 5]
    total_loss = loss_pde + loss_bc + loss_data

    plt.figure(figsize=(11, 6))
    plt.yscale('log')
    plt.plot(steps, total_loss, label='Total Loss',            color='black', lw=2.0, ls='--')
    plt.plot(steps, loss_pde,   label='PDE Loss (Helmholtz)',  color='blue',  lw=1.5)
    plt.plot(steps, loss_bc,    label='BC Loss (Surface z=0)', color='green', lw=1.5)
    plt.plot(steps, loss_data,  label='Data Loss (sparse VLA)',color='red',   lw=1.5)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (Log Scale)', fontsize=12)
    plt.title(f'OceanPINN Baseline (PlainSine) {NUM_LAYERS}×{HIDDEN_NEURONS} — '
              f'{EPOCHS//1000}K epochs\n'
              f'λ_pde = {LOSS_WEIGHTS[0]:.0e}, LR = {LR:.0e}, '
              f'n_pde = {NUM_DOMAIN_POINTS}, n_bc = {NUM_BOUNDARY_POINTS}',
              fontsize=12, fontweight='bold')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{MODEL_NAME}_loss.jpg", dpi=300)
    print(f"📊 Loss plot: {MODEL_NAME}_loss.jpg")

    # ── 11. Thống kê thời gian ───────────────────────────────
    elapsed   = time.time() - start_time
    h, rem    = divmod(elapsed, 3600)
    m, s      = divmod(rem, 60)
    print(f"\n⏱  Tổng thời gian: {int(h)}h {int(m)}m {s:.1f}s")
    print(f"\n{'='*70}")
    print(f"  HOÀN THÀNH — OceanPINN Baseline (PlainSine {NUM_LAYERS}×{HIDDEN_NEURONS})")
    print(f"  Model : {os.path.basename(model_path)}")
    print(f"\n  BƯỚC TIẾP THEO")
    print(f"   1) Mở h_mf_subspace_pinn_test_general.py, sửa MODEL_NAME (dòng ~87):")
    print(f'      MODEL_NAME = os.path.join(MODEL_DIR, "{os.path.basename(model_path)}")')
    print(f"      rồi chạy:  python h_mf_subspace_pinn_test_general.py")
    print(f"   2) Dựng lại bảng:  python s_build_comparison.py")
    print(f"{'='*70}\n")
    plt.show()


# ============================================================
# GHI CHÚ KỸ THUẬT — Hankel-1 vs Hankel-2
# ============================================================
"""
VÌ SAO DÙNG HANKEL-1 THAY VÌ HANKEL-2 CỦA PAPER?

Paper gốc (Park et al. 2025) dùng quy ước e^{iωt} và Hankel loại 2:
    ψ(r,z) = p(r,z) / H₀^(2)(k₀r)
    PDE: ∂²ψ/∂r² - 2ik₀∂ψ/∂r + ∂²ψ/∂z² + k₀²(n²-1)ψ = 0

KRAKEN dùng quy ước e^{-iωt} và Hankel loại 1:
    ψ(r,z) = p(r,z) / H₀^(1)(k₀r)
    PDE: ∂²ψ/∂r² + 2ik₀∂ψ/∂r + ∂²ψ/∂z² + k₀²(n²-1)ψ = 0

Vì dữ liệu training được sinh bởi KRAKEN và hàm bao trong
e_pinn_dataset_3D.py được tính bởi chia cho H₀^(1)(k₀r),
ta phải dùng PDE Hankel-1. Đây là sự điều chỉnh bắt buộc
so với paper gốc khi làm việc với dữ liệu mô phỏng KRAKEN.

Kết quả vật lý giống nhau vì cả hai là nghiệm của cùng
phương trình sóng Helmholtz — chỉ khác nhau về quy ước phase.
"""

if __name__ == '__main__':
    train_oceanpinn_baseline()
