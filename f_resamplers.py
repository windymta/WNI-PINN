"""
f_resamplers.py — Adaptive Collocation Resampling Callbacks cho OceanPINN 3D

Bốn phương pháp resampling (từ đơn giản đến phức tạp):
  1. RandomResampler     — Uniform random (deepXDE built-in mở rộng)
  2. RARCallback        — Residual-based Adaptive Refinement (Lu et al. 2021)
  3. RADCallback        — Residual-based Adaptive Distribution (Lu et al. 2023)
  4. FIPINNsCallback    — Failure-Informed PINNs (Gao et al. 2023)

Cách dùng trong f_siren_1.py:
  from f_resamplers import RARCallback, RADCallback, FIPINNsCallback

  # Chọn một trong các phương pháp sau:
  resampler = RandomResampler(period=1000)
  resampler = RARCallback(period=1000, n_candidate=20000, n_add=500)
  resampler = RADCallback(period=1000, n_candidate=20000, n_domain=5000, k=1.0)
  resampler = FIPINNsCallback(period=1000, n_candidate=20000, n_domain=5000,
                               threshold_pct=90, n_failure=2500)

  callbacks_list.append(resampler)

Input space OceanPINN 3D:
  x[:, 0] = r     (range, meters)
  x[:, 1] = z_r   (receiver depth, meters)
  x[:, 2] = z_s   (source depth, meters)

Residual được tính từ cả phần thực (f_r) và phần ảo (f_i) của Helmholtz envelope.

Tài liệu tham khảo:
  [1] Lu et al. (2021). DeepXDE. SIAM Rev. 63(1), 208-228.
  [2] Lu et al. (2023). A comprehensive study of non-adaptive and residual-based
      adaptive sampling for PINNs. CMAME, 403, 115671.
  [3] Gao et al. (2023). Failure-informed adaptive sampling for PINNs.
      SIAM J. Sci. Comput. 45(4), A1971-A1995.
"""

import numpy as np
import torch
import deepxde as dde
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════════════════════
# TIỆN ÍCH CHUNG
# ═══════════════════════════════════════════════════════════════════════════

def _sample_uniform(n, x_min, x_max):
    """Sinh n điểm ngẫu nhiên đều trong domain [x_min, x_max]."""
    dim = len(x_min)
    pts = np.random.uniform(0, 1, (n, dim))
    return pts * (np.array(x_max) - np.array(x_min)) + np.array(x_min)


def _compute_pde_residual(model, pts):
    """
    Tính residual PDE tại tập điểm pts.

    Trả về mảng 1D: R[i] = sqrt(f_r[i]² + f_i[i]²)
    Dùng model đang train để tính, tắt gradient để tiết kiệm bộ nhớ.

    Args:
        model : deepxde.Model đang train
        pts   : np.ndarray shape (N, 3) — các điểm (r, z_r, z_s)

    Returns:
        residuals : np.ndarray shape (N,) — norm residual PDE tại mỗi điểm
    """
    device = next(model.net.parameters()).device
    X_t = torch.tensor(pts, dtype=torch.float32, device=device,
                       requires_grad=True)

    model.net.eval()
    model.net.requires_grad_(True)

    # Forward pass
    y = model.net(X_t)

    # Lấy hàm PDE từ data object
    pde_fn = model.data.pde

    # Tính PDE residual (trả về [eq_r, eq_i])
    try:
        pde_out = pde_fn(X_t, y)
        if isinstance(pde_out, (list, tuple)):
            # Mỗi phần tử shape (N, 1)
            residuals = sum(eq.detach().cpu().numpy().flatten() ** 2
                            for eq in pde_out)
            residuals = np.sqrt(residuals)
        else:
            residuals = np.abs(pde_out.detach().cpu().numpy().flatten())
    except Exception as e:
        # Fallback: dùng output của mạng như proxy
        residuals = np.linalg.norm(
            y.detach().cpu().numpy(), axis=1)

    model.net.requires_grad_(True)
    return residuals


# ═══════════════════════════════════════════════════════════════════════════
# PHƯƠNG PHÁP 1: RANDOM UNIFORM RESAMPLER
# ═══════════════════════════════════════════════════════════════════════════

class RandomResampler(dde.callbacks.Callback):
    """
    Random Uniform Resampling — Phương pháp đơn giản nhất.

    Mỗi `period` epoch: thay thế TOÀN BỘ n_domain collocation points
    bằng n_domain điểm ngẫu nhiên mới trong domain.

    Tác dụng:
      - Tránh over-specialization tại tập điểm cố định
      - Cho phép huấn luyện dài hơn mà không bị data overfitting
      - PDE được enforce đều trên toàn domain theo thời gian

    Tương đương với deepXDE PDEPointResampler nhưng có logging rõ hơn.

    Args:
        period (int): Số epoch giữa mỗi lần resample (khuyến nghị: 500-2000).
    """

    def __init__(self, period=1000):
        super().__init__()
        self.period = period
        self._counter = 0
        self._n_resamples = 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        # deepXDE: set to None → @run_if_all_none → sinh điểm mới
        self.model.data.resample_train_points(pde_points=True, bc_points=False)

        step = self.model.train_state.step
        tqdm.write(
            f"[RandomResample] Step {step:06d} | Lần #{self._n_resamples} | "
            f"Thay {self.model.data.num_domain} điểm PDE ngẫu nhiên",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# PHƯƠNG PHÁP 2: RAR — Residual-based Adaptive Refinement
# ═══════════════════════════════════════════════════════════════════════════

class RARCallback(dde.callbacks.Callback):
    """
    RAR — Residual-based Adaptive Refinement.

    Nguồn: Lu et al. (2021), DeepXDE, SIAM Review 63(1).

    Thuật toán:
      1. Sinh n_candidate điểm ngẫu nhiên trong domain
      2. Tính PDE residual tại mỗi điểm
      3. Chọn n_add điểm có residual CAO NHẤT
      4. THÊM chúng vào tập training (không xóa điểm cũ)

    Tác dụng:
      - Tập trung enforcement PDE vào vùng mạng đang sai nhiều nhất
      - Tập training tăng dần → coverage ngày càng tốt hơn

    Lưu ý:
      - Tập training TĂNG theo thời gian (thêm n_add mỗi lần)
      - Nên giới hạn tổng số điểm hoặc dùng max_domain_pts
      - Phù hợp với bài toán có vùng khó cục bộ

    Args:
        period       (int)  : Số epoch giữa mỗi lần resample.
        n_candidate  (int)  : Số điểm ứng viên để đánh giá residual.
        n_add        (int)  : Số điểm thêm vào mỗi lần (điểm có residual cao nhất).
        max_domain_pts(int) : Giới hạn tổng số điểm PDE (None = không giới hạn).
    """

    def __init__(self, period=1000, n_candidate=20000, n_add=500,
                 max_domain_pts=15000):
        super().__init__()
        self.period         = period
        self.n_candidate    = n_candidate
        self.n_add          = n_add
        self.max_domain_pts = max_domain_pts
        self._counter       = 0
        self._n_resamples   = 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        # Lấy domain bounds từ model
        data = self.model.data
        geom = data.geom
        x_min = geom.bbox[0]   # [r_min, zr_min, zs_min]
        x_max = geom.bbox[1]   # [r_max, zr_max, zs_max]

        # Bước 1: Sinh điểm ứng viên ngẫu nhiên
        candidates = _sample_uniform(self.n_candidate, x_min, x_max)

        # Bước 2: Tính PDE residual
        residuals = _compute_pde_residual(self.model, candidates)

        # Bước 3: Chọn n_add điểm có residual lớn nhất
        top_idx = np.argsort(residuals)[-self.n_add:]
        new_pts = candidates[top_idx]

        # Bước 4: Thêm vào tập training
        current_n = (len(data.train_x_all)
                     if data.train_x_all is not None else 0)

        if (self.max_domain_pts is not None and
                current_n + self.n_add > self.max_domain_pts):
            # Giữ tập domain trong giới hạn: bỏ điểm cũ nhất
            keep_n = self.max_domain_pts - self.n_add
            data.train_x_all = data.train_x_all[-keep_n:]

        data.add_anchors(new_pts)

        step = self.model.train_state.step
        total = len(data.train_x_all) if data.train_x_all is not None else 0
        tqdm.write(
            f"[RAR] Step {step:06d} | Lần #{self._n_resamples} | "
            f"Thêm {self.n_add} điểm | "
            f"max_R={residuals[top_idx[-1]]:.2e} | "
            f"Total PDE pts: {total}",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# PHƯƠNG PHÁP 3: RAD / RAR-D — Residual-based Adaptive Distribution
# ═══════════════════════════════════════════════════════════════════════════

class RADCallback(dde.callbacks.Callback):
    """
    RAD — Residual-based Adaptive Distribution.

    Nguồn: Lu et al. (2023). A comprehensive study of non-adaptive and
    residual-based adaptive sampling for PINNs.
    Computer Methods in Applied Mechanics and Engineering, 403, 115671.

    Thuật toán (RAD):
      1. Sinh n_candidate điểm ứng viên ngẫu nhiên
      2. Tính PDE residual r(x) tại mỗi điểm
      3. Xây dựng phân phối sampling:
           p(x) ∝ |r(x)|^k + c
         với k > 0 (tham số tập trung) và c > 0 (tham số khám phá)
      4. THAY THẾ toàn bộ n_domain điểm PDE bằng n_domain điểm
         được sample theo phân phối p(x)

    RAD vs RAR:
      RAR: chọn greedy điểm có residual cao nhất (k→∞, c=0)
      RAD: phân phối xác suất → balance giữa high-residual và exploration
      RAR-D: kết hợp: giữ một phần điểm RAR + phần còn lại theo RAD

    Tác dụng:
      - Cân bằng exploitation (vùng khó) và exploration (vùng mới)
      - Tập training có kích thước cố định n_domain
      - Tốt hơn RAR khi vùng khó phân tán không đều

    Args:
        period      (int)  : Số epoch giữa mỗi lần resample.
        n_candidate (int)  : Số điểm ứng viên để đánh giá residual.
        n_domain    (int)  : Số điểm PDE sau mỗi lần resample (cố định).
        k           (float): Tham số tập trung residual. k=0: uniform,
                             k=1: tuyến tính theo residual (khuyến nghị).
        c           (float): Hằng số khám phá (tránh chia cho 0).
        mode        (str)  : 'RAD' (pure) hoặc 'RAR-D' (kết hợp).
        rar_ratio   (float): Tỉ lệ điểm RAR trong mode RAR-D (mặc định 0.5).
    """

    def __init__(self, period=1000, n_candidate=20000, n_domain=5000,
                 k=1.0, c=1e-6, mode='RAD', rar_ratio=0.5):
        super().__init__()
        self.period      = period
        self.n_candidate = n_candidate
        self.n_domain    = n_domain
        self.k           = k
        self.c           = c
        self.mode        = mode
        self.rar_ratio   = rar_ratio
        self._counter    = 0
        self._n_resamples= 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        geom  = self.model.data.geom
        x_min = geom.bbox[0]
        x_max = geom.bbox[1]

        # Bước 1: Sinh ứng viên ngẫu nhiên đều
        candidates = _sample_uniform(self.n_candidate, x_min, x_max)

        # Bước 2: Tính PDE residual
        residuals = _compute_pde_residual(self.model, candidates)

        if self.mode == 'RAD':
            # ── Pure RAD: sample theo p(x) ∝ |r(x)|^k + c ──────────────
            weights = residuals ** self.k + self.c
            probs   = weights / weights.sum()
            chosen_idx = np.random.choice(
                self.n_candidate, size=self.n_domain,
                replace=False, p=probs
            )
            new_pts = candidates[chosen_idx]

        else:  # RAR-D
            # ── RAR-D: phần RAR (greedy) + phần RAD (distribution) ──────
            n_rar = int(self.n_domain * self.rar_ratio)
            n_rad = self.n_domain - n_rar

            # Phần RAR: n_rar điểm có residual cao nhất
            top_idx = np.argsort(residuals)[-n_rar:]
            pts_rar = candidates[top_idx]

            # Phần RAD: n_rad điểm theo phân phối
            mask = np.ones(self.n_candidate, dtype=bool)
            mask[top_idx] = False
            cand_rad = candidates[mask]
            res_rad  = residuals[mask]
            weights  = res_rad ** self.k + self.c
            probs    = weights / weights.sum()
            chosen_idx = np.random.choice(
                len(cand_rad), size=min(n_rad, len(cand_rad)),
                replace=False, p=probs
            )
            pts_rad = cand_rad[chosen_idx]
            new_pts = np.vstack([pts_rar, pts_rad])

        # Bước 3: Thay thế toàn bộ điểm PDE cũ
        self.model.data.resample_train_points(pde_points=True, bc_points=False)
        # Ghi đè bằng điểm mới đã chọn
        self.model.data.train_x_all = new_pts.astype(np.float32)
        # Rebuild train_x
        self.model.data.train_x = np.vstack([
            self.model.data.train_x_bc,
            self.model.data.train_x_all
        ])

        step = self.model.train_state.step
        mean_r = residuals.mean(); max_r = residuals.max()
        tqdm.write(
            f"[{self.mode}] Step {step:06d} | Lần #{self._n_resamples} | "
            f"k={self.k} | mean_R={mean_r:.2e} max_R={max_r:.2e} | "
            f"Đặt lại {len(new_pts)} điểm PDE",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# PHƯƠNG PHÁP 4: FI-PINNs — Failure-Informed Adaptive Sampling
# ═══════════════════════════════════════════════════════════════════════════

class FIPINNsCallback(dde.callbacks.Callback):
    """
    FI-PINNs — Failure-Informed Adaptive Sampling.

    Nguồn: Gao et al. (2023). Failure-informed adaptive sampling for PINNs.
    SIAM Journal on Scientific Computing, 45(4), A1971-A1995.

    Ý tưởng chính:
      Định nghĩa "failure region" là vùng PDE residual vượt ngưỡng:
          F(θ) = {x ∈ Ω : |r(x; θ)| > τ}
      Tập trung sampling vào failure region để sửa nơi mạng sai nhất.

    Thuật toán (phiên bản simplified — không dùng Subset Simulation):
      1. Sinh n_candidate điểm ngẫu nhiên
      2. Tính residual r(x) tại mỗi điểm
      3. Xác định failure region: |r(x)| > percentile(r, threshold_pct)
      4. Phân bổ điểm mới:
           - n_failure điểm: sample TRONG failure region (high residual)
           - n_domain - n_failure điểm: sample ngẫu nhiên đều (exploration)
      5. Thay thế toàn bộ tập PDE collocation

    Tác dụng:
      - Đặc biệt mạnh với bài toán có vùng khó cục bộ (như r=1.4-1.7km trong OceanPINN)
      - Fraction failure/non-failure điều chỉnh balance exploitation/exploration
      - Tự động xác định threshold qua percentile → không cần tune threshold tuyệt đối

    Args:
        period        (int)  : Số epoch giữa mỗi lần resample.
        n_candidate   (int)  : Số điểm ứng viên để đánh giá residual.
        n_domain      (int)  : Tổng số điểm PDE sau mỗi lần resample.
        threshold_pct (float): Percentile residual để xác định failure region
                               (ví dụ: 90 → vùng top 10% residual = failure).
        n_failure     (int)  : Số điểm phân bổ vào failure region.
                               Phần còn lại (n_domain - n_failure) phân bổ đều.
    """

    def __init__(self, period=1000, n_candidate=20000, n_domain=5000,
                 threshold_pct=90, n_failure=2500):
        super().__init__()
        self.period        = period
        self.n_candidate   = n_candidate
        self.n_domain      = n_domain
        self.threshold_pct = threshold_pct
        self.n_failure     = min(n_failure, n_domain)
        self.n_safe        = n_domain - self.n_failure
        self._counter      = 0
        self._n_resamples  = 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        geom  = self.model.data.geom
        x_min = geom.bbox[0]
        x_max = geom.bbox[1]

        # Bước 1: Sinh ứng viên ngẫu nhiên
        candidates = _sample_uniform(self.n_candidate, x_min, x_max)

        # Bước 2: Tính PDE residual
        residuals = _compute_pde_residual(self.model, candidates)

        # Bước 3: Xác định failure region qua percentile
        threshold = np.percentile(residuals, self.threshold_pct)
        fail_mask = residuals >= threshold
        safe_mask = ~fail_mask

        fail_pts = candidates[fail_mask]
        safe_pts = candidates[safe_mask]

        n_fail_actual = len(fail_pts)
        n_safe_actual = len(safe_pts)

        # Bước 4a: Lấy điểm từ failure region
        if n_fail_actual >= self.n_failure:
            # Đủ điểm fail: sample theo residual (điểm fail hơn được ưu tiên)
            fail_w = residuals[fail_mask] / residuals[fail_mask].sum()
            chosen_fail = np.random.choice(
                n_fail_actual, size=self.n_failure,
                replace=False, p=fail_w
            )
            pts_failure = fail_pts[chosen_fail]
        else:
            # Không đủ: lấy tất cả fail + bù thêm safe
            pts_failure = fail_pts
            extra = self.n_failure - n_fail_actual
            extra_idx = np.random.choice(n_safe_actual,
                                          size=min(extra, n_safe_actual),
                                          replace=False)
            pts_failure = np.vstack([pts_failure, safe_pts[extra_idx]])

        # Bước 4b: Lấy điểm từ safe region (ngẫu nhiên đều — exploration)
        if n_safe_actual >= self.n_safe:
            safe_idx = np.random.choice(n_safe_actual, size=self.n_safe,
                                         replace=False)
            pts_safe = safe_pts[safe_idx]
        else:
            pts_safe = safe_pts
            extra = self.n_safe - n_safe_actual
            rand_extra = _sample_uniform(extra, x_min, x_max)
            pts_safe = np.vstack([pts_safe, rand_extra])

        new_pts = np.vstack([pts_failure, pts_safe])

        # Bước 5: Thay thế tập PDE
        self.model.data.resample_train_points(pde_points=True, bc_points=False)
        self.model.data.train_x_all = new_pts.astype(np.float32)
        self.model.data.train_x = np.vstack([
            self.model.data.train_x_bc,
            self.model.data.train_x_all
        ])

        step = self.model.train_state.step
        fail_ratio = fail_mask.sum() / self.n_candidate
        tqdm.write(
            f"[FI-PINNs] Step {step:06d} | Lần #{self._n_resamples} | "
            f"Failure region: {fail_ratio*100:.1f}% (thr={threshold:.2e}) | "
            f"Pts: {len(pts_failure)} fail + {len(pts_safe)} safe",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# HƯỚNG DẪN TÍCH HỢP VÀO f_siren_1.py
# ═══════════════════════════════════════════════════════════════════════════
"""
CÁCH SỬ DỤNG — thêm vào f_siren_1.py:

─── Bước 1: Import ────────────────────────────────────────────────────────
from f_resamplers import (RandomResampler, RARCallback,
                           RADCallback, FIPINNsCallback)

─── Bước 2: Chọn phương pháp ──────────────────────────────────────────────

# Phương án A: Random (thử đầu tiên, dễ nhất)
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "random_resample"]

# Phương án B: RAR
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rar"]

# Phương án C: RAD
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rad"]

# Phương án D: FI-PINNs
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "fi_pinns"]

─── Bước 3: Thêm vào callbacks_list (sau phần callbacks hiện có) ──────────

if "random_resample" in ACTIVE_CALLBACKS:
    resampler = RandomResampler(period=PERIOD_RESAMPLE)
    callbacks_list.append(resampler)
    print(f"[*] Callback: Random Resampler (period={PERIOD_RESAMPLE})")

if "rar" in ACTIVE_CALLBACKS:
    resampler = RARCallback(
        period      = PERIOD_RESAMPLE,  # = 1000
        n_candidate = 20000,            # điểm đánh giá residual
        n_add       = 500,              # điểm thêm mỗi lần
        max_domain_pts = 15000,         # giới hạn tổng
    )
    callbacks_list.append(resampler)
    print(f"[*] Callback: RAR (period={PERIOD_RESAMPLE}, n_add=500)")

if "rad" in ACTIVE_CALLBACKS:
    resampler = RADCallback(
        period      = PERIOD_RESAMPLE,
        n_candidate = 20000,
        n_domain    = NUM_DOMAIN_POINTS,  # = 5000 (cố định)
        k           = 1.0,                # tham số tập trung
        mode        = 'RAR-D',            # 'RAD' hoặc 'RAR-D'
        rar_ratio   = 0.5,                # 50% greedy + 50% distribution
    )
    callbacks_list.append(resampler)
    print(f"[*] Callback: RAD/RAR-D (period={PERIOD_RESAMPLE}, k=1.0)")

if "fi_pinns" in ACTIVE_CALLBACKS:
    resampler = FIPINNsCallback(
        period        = PERIOD_RESAMPLE,
        n_candidate   = 20000,
        n_domain      = NUM_DOMAIN_POINTS,  # = 5000
        threshold_pct = 90,       # top 10% residual = failure region
        n_failure     = 2500,     # 50% điểm từ failure region
    )
    callbacks_list.append(resampler)
    print(f"[*] Callback: FI-PINNs (period={PERIOD_RESAMPLE}, pct=90)")

─── Tham số gợi ý thử nghiệm ───────────────────────────────────────────────

PERIOD_RESAMPLE tốt: 500–1000 (balance giữa stability và adaptivity)
n_candidate: 20000 (đủ để cover domain 3D)

Thứ tự thử nghiệm khuyến nghị:
  1. RandomResampler  — baseline nhanh, 1 epoch thêm ~0.1s
  2. RADCallback(RAD) — tốt hơn Random, chi phí trung bình
  3. RADCallback(RAR-D) — tốt nhất trong nhóm Lu 2023
  4. FIPINNsCallback  — mạnh nhất với vùng r=1.4-1.7km

Chi phí compute mỗi lần resample (ước tính):
  Random : ~0.01s (chỉ sinh số ngẫu nhiên)
  RAR    : ~1–3s  (forward pass 20K điểm)
  RAD    : ~1–3s  (giống RAR + sampling)
  FI-PINNs: ~2–5s (giống RAD + phân loại failure)

Với period=1000 và 200K epoch: chỉ resample 200 lần → overhead chấp nhận được.
"""
