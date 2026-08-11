"""
e_pinn_dataset_real.py
======================
Xây dựng dataset huấn luyện PINN từ dữ liệu thực nghiệm Swellex-96
(stft_raw_{event}.npz) để thay thế / bổ sung dữ liệu KRAKEN mô phỏng.

OUTPUT FORMAT: giống hệt dataset mô phỏng (e_pinn_dataset_3D.py):
  X_train  : (N, 3) float64  — (r_m, z_receiver_m, zs_m)
  Y_train  : (N, 2) float64  — (Re(ψ_norm), Im(ψ_norm))
  gamma    : float           — hằng số chuẩn hóa (percentile 99)
  z_profile: (M,)  float64   — lưới độ sâu SSP dày (0.1m bước)
  c_profile: (M,)  float64   — vận tốc âm tại z_profile
  norm_method: str
  n_zs, n_zr, n_r: int       — metadata kích thước

NGUYÊN LÝ TRÍCH XUẤT ENVELOPE (Convention H₀¹ — khớp sim KRAKEN):
  scipy STFT: X[k] = Σ x[n] e^{-j2πkn/N} → STFT(f>0) ≈ P_kraken* / 2
  Do đó: snaps ≈ P_kraken* = ψ_kraken* × H₀²(k₀r)
  Fix: ψ_exp = conj(snaps) / H₀¹  ≈ ψ_kraken  ← smooth, khớp sim

CHIẾN LƯỢC LẤY MẪU (interleaved on-grid / off-grid):
  1. Phân tách APPROACH (r giảm) / RETREAT (r tăng) theo CPA
  2. Sắp xếp theo range → lấy mỗi K snapshot (K=100/TRAIN_RANGE_PCT)
     - Training (on-grid r): snap[0, K, 2K, ...]
     - Off-grid r:           snap còn lại (nằm giữa training)
  3. VLA_SUBSET: 11 phần tử xen kẽ → off-grid depth = 10 phần tử giữa
  → 4 splits: train | offgrid_r | offgrid_z | offgrid_rz

CÁCH SỬ DỤNG:
  python e_pinn_dataset_real.py
  python e_pinn_dataset_real.py --train_pct 50 --events S5 --r_max 3.0
  python e_pinn_dataset_real.py --train_pct 33 --direction approach
"""

import os
import sys
import time
import numpy as np
import scipy.special as sp
from scipy.interpolate import CubicSpline

# Các hàm vẽ biểu đồ chẩn đoán — tách riêng để dễ chỉnh sửa
from e_pinn_dataset_real_plot import run_all_plots

# ==============================================================================
# CONFIG — THAY ĐỔI CÁC THAM SỐ NÀY
# ==============================================================================

# Tần số CW (Hz). Hỗ trợ: 49, 109, 112, 130 (có sẵn); 127, 145, 163 (cần preprocess)
FREQ_HZ = 109.0

# ── FM MASK — loại bỏ các snapshot phát FM Chirp ──────────────────────────────
# Chỉ áp dụng cho nguồn T-49-13 (zs=54m): 49, 112, 130 Hz,...
# C-109-9S (zs=9m): 109, 127, 145, 163 Hz — phát CW liên tục, KHÔNG cần mask.
# Tham chiếu: e_pinn_dataset_real_fm_analysis.py (detect_fm_periods)
USE_FM_MASK = False   # True = loại FM periods khỏi training + eval data

# Sự kiện: 'S5', 'S59', hoặc ['S5', 'S59']
EVENTS = ['S5']

# Vùng cự ly (km)
# Ghi chú: far-field approximation H₀¹(k₀r) hợp lệ khi k₀r >> 1.
#   Tại CPA S5 (r=0.903km, f=109Hz): k₀r = 2π×109/1500 × 903 ≈ 412 >> 1 → OK
#   Không cần cắt r < 1km như trước. R_MIN_KM = 0.0 lấy toàn bộ kể cả CPA.
R_MIN_KM = 0.0
R_MAX_KM = 3.5

# Ngưỡng SNR₁ tối thiểu (dB).
# C-109-9S (zs=9m): không phát FM nên không có dải suy giảm SNR đột ngột.
# SNR₁₀₉ trong r=[0.9,3]km: median≈11dB, ngay cả tại CPA SNR≈15.6dB → lấy tất cả.
SNR_MIN_DB = -999.0

# Phương pháp chuẩn hóa: 'max_abs' | 'percentile99' | 'none'
#
# ĐÁNH GIÁ THEO PAPER:
#   Tang et al. 2025 (PreT-OceanPINN): gamma = max_i |ψ(r_mi, z_im)| → 'max_abs'
#   Huang et al. 2025 (Envelope Smoothing): "normalized by respective maximum values"
#   → Cả hai paper dùng 'max_abs', đảm bảo |Y_norm| ≤ 1 (tối ưu cho SIREN [-1,1])
#
# So sánh trên dataset mới (r≤3km, both):
#   max_abs    : gamma=1.627e-3, |Y|∈[0,0.96], không điểm nào > 1  ← CHỌN
#   percentile99: gamma=1.135e-3, 0.2% điểm bị clip > 1, lệch khỏi chuẩn paper
#   rms         : |Y| lên đến 2.9 → quá rộng, không tốt cho SIREN
NORM_METHOD = 'max_abs'

# ── DIRECTION: APPROACH / RETREAT ─────────────────────────────────────────────
# S5/S59: nguồn tiến vào rồi rời đi → cùng range xuất hiện 2 lần (approach + retreat)
# 'both': lấy cả hai pha → tăng N_snap, đồng thời mỗi range có 2 quan sát độc lập
#         về thời gian (kiểm tra tính nhất quán của trường âm, tăng robustness)
DIRECTION = 'both'   # 'approach' | 'retreat' | 'both'

# ── SPARSE RANGE: LẤY MẪU XEN KẼ (on-grid / off-grid) ────────────────────────
# TRAIN_RANGE_PCT = 100 → K=1: lấy TOÀN BỘ snapshot vào training, không có off-grid split.
# Phù hợp khi mục tiêu là tối đa dữ liệu huấn luyện (không cần eval set riêng).
# eval.npz sẽ có mảng rỗng — đây là hành vi đúng.
TRAIN_RANGE_PCT = 2   # % snapshot dùng cho training [10–100]

# ── SMOOTH GPS: LÀM TRƠN NHÃN CỰ LY (thí nghiệm nhân quả nhiễu nhãn) ─────────
# 0 = tắt (nhãn gốc). W (số LẺ >= 5, ví dụ 7) = làm trơn chuỗi GPS 1 phút
# bằng fit bậc 2 cửa sổ W phút (tương đương Savitzky–Golay) TRƯỚC khi nội suy
# gán nhãn cho từng snapshot. Loại jitter GPS σ≈10–20 m tương quan theo khối
# 1 phút (xem BaoCao_KiemChung_NhieuGPS_MatDo_v1.docx). Dataset ra tên có
# tag _sgpsW và metadata 'gps_smooth_window'. CLI --smooth_gps sẽ ghi đè.
SMOOTH_GPS = 7        # 0 = tắt | 7 = cửa sổ 7 phút (khuyến nghị thí nghiệm)

# ── SPARSE VLA (on-grid / off-grid theo depth) ────────────────────────────────
# Chỉ số phần tử VLA (0-based) dùng cho training.
# Phần còn lại → off-grid depth test (PINN phải ngoại suy theo chiều sâu).
#
# None = toàn bộ 21 phần tử (không test off-grid depth)
#
# 11 phần tử xen kẽ (chẵn): [0,2,4,6,8,10,12,14,16,18,20]
#   Training z : 94.1, 105.4, 116.6, 127.9, 139.1, 150.4, 161.6, 172.9, 184.1, 195.4, 206.6 m
#   Off-grid z : 99.8, 111.0, 122.3, 133.5, 144.8, 156.0, 167.3, 178.5, 189.8, 201.0 m
#                (nằm giữa các training depths → test nội suy theo depth)
# 11 phần tử xen kẽ (chẵn) — DATA CONSTRAINT chỉ tại 11 vị trí này
# 10 phần tử còn lại (lẻ) → không có dữ liệu thực, PINN phải suy luận qua PDE
# Đây là kịch bản khoa học: PDE enforce physics tại TOÀN BỘ zr=[0,216.5]m
#   → 11 VLA đo được = anchor constraint
#   → 10 VLA còn lại = test nội suy theo chiều sâu (VLA interpolation)
#   → Mọi độ sâu trung gian giữa VLA = test PDE-driven depth generalization
VLA_SUBSET = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]   # 11 phần tử đo được
# VLA_SUBSET = None   # toàn bộ 21 phần tử (không test off-grid depth)

# Seed ngẫu nhiên
SEED = 42

# ==============================================================================
# METADATA TẦN SỐ SWELLEX-96
# Nguồn: S5/S59 source frequencies.txt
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
# THÔNG SỐ VẬT LÝ MÔI TRƯỜNG
# ==============================================================================
C_0      = 1500.0   # vận tốc âm tham chiếu (m/s)
Z1_BOTTOM = 216.5   # đáy cột nước (m) — dùng cho domain PINN

# ==============================================================================
# MAP EVENT → MODULE MÔI TRƯỜNG
# Mỗi sự kiện có SSP riêng từ đo CTD thực tế.
# S5 và S59 cách nhau ~3 ngày → SSP khác nhau tới 3.5 m/s tại z=9m.
# ==============================================================================
_ENV_MODULE = {
    'S5':  'a_environment_S5',
    'S59': 'a_environment_S59',
}

# ==============================================================================
# ĐƯỜNG DẪN
# ==============================================================================
_BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR     = os.path.join(_BASE_DIR, 'dataset_Swellex-96_exp_train')
_STFT_DIR    = os.path.join(_OUT_DIR, 'stft_data')   # nguồn dữ liệu thống nhất
_FIGURES_DIR = os.path.join(_OUT_DIR, 'figures')

os.makedirs(_OUT_DIR, exist_ok=True)
os.makedirs(_FIGURES_DIR, exist_ok=True)


# ==============================================================================
# HÀM TIỆN ÍCH
# ==============================================================================

def load_fm_mask(d_stft, freq_hz):
    """
    Tính FM mask từ dữ liệu STFT — chỉ áp dụng cho nguồn T-49-13 (zs=54m).

    Gọi detect_fm_periods() từ e_pinn_dataset_real_fm_analysis.py để tái sử dụng
    cùng logic và tham số (FM_THRESHOLD_DB, DELTA_SNAP, ...) đã được kiểm chứng.

    Parameters
    ----------
    d_stft   : dict  — kết quả np.load(stft_raw_{event}.npz)
    freq_hz  : float — tần số CW đang xử lý

    Returns
    -------
    mask : (N_snap,) bool  — True tại FM periods (cần loại bỏ)
           None nếu nguồn là C-109-9S (không cần mask)
    """
    src = FREQ_META.get(freq_hz, {}).get('source', '')
    if src != 'T-49-13':
        return None   # C-109-9S phát CW liên tục, không cần FM mask

    try:
        from e_pinn_dataset_real_fm_analysis import detect_fm_periods
    except ImportError as e:
        print(f"  [WARN] Không import được e_pinn_dataset_real_fm_analysis: {e}")
        print(f"  [WARN] FM mask bị bỏ qua — tiếp tục không có FM filtering.")
        return None

    fm_periods = detect_fm_periods(d_stft)
    n_snap = int(d_stft['n_snap_total'])
    mask   = np.zeros(n_snap, dtype=bool)
    for ss, se, *_ in fm_periods:
        mask[ss:se + 1] = True

    n_fm = int(mask.sum())
    pct  = 100.0 * n_fm / n_snap
    print(f"    FM mask ({src}): {len(fm_periods)} periods, "
          f"{n_fm}/{n_snap} snaps loại ({pct:.1f}%)")
    return mask


def build_ssp_profile(event='S5'):
    """
    Tạo z_profile / c_profile dày (bước 0.1m) bằng CubicSpline từ dữ liệu CTD.

    Import trực tiếp từ a_environment_{event}.py — mỗi sự kiện dùng SSP riêng.
    S5 và S59 sai lệch tới 3.5 m/s tại z=9m (đo CTD khác ngày).

    Parameters
    ----------
    event : 'S5' | 'S59'
    """
    import importlib

    mod_name = _ENV_MODULE.get(event.upper())
    if mod_name is None:
        raise ValueError(f"Event '{event}' không có trong _ENV_MODULE. "
                         f"Hỗ trợ: {list(_ENV_MODULE.keys())}")
    try:
        env = importlib.import_module(mod_name)
    except ImportError as e:
        raise ImportError(
            f"Không import được {mod_name}: {e}\n"
            f"Đảm bảo pyat đã được cài và thư mục dự án trong sys.path."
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
    Làm trơn chuỗi GPS 1 phút bằng fit đa thức bậc 2 cửa sổ trượt
    (tương đương Savitzky–Golay bậc 2, NumPy thuần — không cần scipy.signal).

    Mục đích (thí nghiệm nhân quả — xem BaoCao_KiemChung_NhieuGPS_MatDo_v1):
    loại jitter GPS phút-sang-phút (σ ≈ 10–20 m, tương quan theo khối 1 phút)
    khỏi nhãn cự ly TRƯỚC khi nội suy xuống từng snapshot; nếu "dữ liệu dày
    khớp nhiễu nhãn" là nguyên nhân của sàn median 31 m ở tr60% thì nhãn
    trơn phải kéo median về ~18–22 m.

    Biên: hai nửa cửa sổ đầu/cuối dùng fit của cửa sổ đầy đủ gần nhất,
    đánh giá tại đúng vị trí điểm (không cắt ngắn bậc fit).
    """
    r = np.asarray(r_gps_raw_km, dtype=np.float64)
    n = len(r)
    if window < 5 or window % 2 == 0 or n < window:
        raise ValueError('smooth_gps: cửa sổ phải lẻ, >=5 và <= số điểm GPS')
    half = window // 2
    out = np.empty_like(r)
    w = np.arange(-half, half + 1, dtype=np.float64)
    for i in range(n):
        j = min(max(i, half), n - 1 - half)      # tâm cửa sổ hợp lệ gần nhất
        c = np.polyfit(w, r[j - half:j + half + 1], 2)
        out[i] = np.polyval(c, float(i - j))
    return out


def load_stft_event(event_name, freq_hz, smooth_gps=0):
    """
    Đọc stft_raw_{event}.npz và trả về các mảng cần thiết.

    smooth_gps : int — 0 = giữ nhãn gốc; W (lẻ, >=5) = làm trơn chuỗi GPS
                 1 phút bằng cửa sổ W phút rồi nội suy lại nhãn r_gps
                 cho từng snapshot (thí nghiệm nhân quả nhiễu nhãn).

    Trả về:
        snaps   : (21, N_snap) complex64  — STFT tại tần số f
        r_gps   : (N_snap,) float32       — range GPS (km)
        snr1    : (N_snap,) float32       — SNR₁ Miao 2025
        vla_z   : (21,) float32           — độ sâu VLA (m)
        zs      : float                   — độ sâu nguồn (m)
        meta    : dict                    — metadata STFT
    """
    fpath = os.path.join(_STFT_DIR, f'stft_raw_{event_name.lower()}.npz')
    if not os.path.isfile(fpath):
        raise FileNotFoundError(
            f"Không tìm thấy: {fpath}\n"
            f"Hãy chạy x_preprocess_swellex96.py trước."
        )

    d = np.load(fpath, allow_pickle=True)

    f_key = f'{int(freq_hz)}hz'

    # Kiểm tra tần số có trong file không
    freqs_available = [int(float(f)) for f in d['frequencies_hz']]
    if int(freq_hz) not in freqs_available:
        raise KeyError(
            f"Tần số {freq_hz} Hz không có trong {os.path.basename(fpath)}.\n"
            f"Tần số có sẵn: {freqs_available}\n"
            f"Hãy chạy lại x_preprocess_swellex96.py với --freqs {int(freq_hz)}"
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
        print(f"    [SMOOTH_GPS] cửa sổ {int(smooth_gps)} phút: nhãn thay đổi "
              f"std={dstd:.1f} m, max={dmax:.1f} m so với nhãn gốc")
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
                              fm_mask=None):
    """
    Trích xuất dataset từ một sự kiện với sampling xen kẽ on/off-grid.

    Convention: ψ = conj(snaps) / H₀¹(k₀r)  [nhất quán với sim KRAKEN]

    Sampling strategy:
      Range : sắp xếp snapshot theo range → lấy xen kẽ (mỗi K snap lấy 1)
              Training (on-grid r) : snap[0, K, 2K, ...]
              Off-grid r           : snap còn lại (nằm giữa training)
      Depth : VLA_SUBSET phần tử cho training
              Off-grid z : phần tử còn lại (nằm giữa training depths)

    4 splits đầu ra:
      train     : on-grid r  × on-grid z   ← dùng để huấn luyện PINN
      offgrid_r : off-grid r × on-grid z   ← test nội suy theo range
      offgrid_z : on-grid r  × off-grid z  ← test nội suy theo depth
      offgrid_rz: off-grid r × off-grid z  ← test nội suy cả hai chiều

    Parameters
    ----------
    direction       : 'approach' | 'retreat' | 'both'
    train_range_pct : % snapshot dùng cho training [10–90]
    vla_subset      : [int] | None  — chỉ số VLA training (None = tất cả)

    Returns
    -------
    splits : dict với keys 'train','offgrid_r','offgrid_z','offgrid_rz'
             mỗi key → {'X': (N,3), 'Y': (N,2), 'r_km': (N//n_elem,)}
    meta   : dict thông tin
    """
    k0 = 2.0 * np.pi * freq_hz / C_0

    # ── 1. Lọc cơ bản: range + SNR + FM mask ────────────────────────────────
    # fm_mask: True = FM period → loại bỏ (chỉ có với T-49-13, zs=54m)
    mask_cw = (~fm_mask) if fm_mask is not None \
              else np.ones(len(r_gps_km), dtype=bool)

    mask_base = (
        (r_gps_km >= r_min_km) &
        (r_gps_km <= r_max_km) &
        np.isfinite(snr1) &
        (snr1 >= snr_min_db) &
        mask_cw                  # loại FM periods nếu có mask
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
    idx_on_r, idx_off_r = interleaved_range_split(idx_valid, r_gps_km,
                                                   train_range_pct)

    # ── 4. VLA depth split ───────────────────────────────────────────────────
    n_total_elem  = len(vla_z_m)
    all_elem      = np.arange(n_total_elem)
    if vla_subset is not None:
        elem_on_z  = np.array(vla_subset, dtype=int)
        elem_off_z = np.setdiff1d(all_elem, elem_on_z)
    else:
        elem_on_z  = all_elem
        elem_off_z = np.array([], dtype=int)

    # ── 5. Hàm tính (X, Y) cho một tổ hợp (snap_indices × elem_indices) ─────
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
        # Raw indices — dùng cho visualisation
        'idx_valid'       : idx_valid,    # snapshot qua bộ lọc cơ bản + direction
        'idx_train_r'     : idx_on_r,     # training range snapshots
        'idx_offgrid_r'   : idx_off_r,    # off-grid range snapshots
    }
    return splits, meta


def detect_approach_retreat(r_gps_km):
    """
    Phân tách snapshot thành đoạn APPROACH (r giảm) và RETREAT (r tăng).

    Dựa trên CPA (vị trí range nhỏ nhất): snapshot trước CPA là approach,
    sau CPA là retreat. Xử lý cả trường hợp track không đơn điệu.

    Trả về:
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


def interleaved_range_split(idx_valid, r_gps_km, train_pct):
    """
    Lấy mẫu xen kẽ theo range: sắp xếp snapshot theo range rồi chia đều.

    Nguyên lý (FIX v2 — linspace thay vì stride K):
        n_train = round(N * train_pct / 100)
        Training: n_train vị trí phân bố đều trong [0, N-1] bằng linspace
        Off-grid: tất cả còn lại (nằm xen giữa training)

    Tại sao dùng linspace thay vì stride K:
        Công thức cũ K = round(100/train_pct) bị lượng hoá nặng:
          - PCT=60 → K=round(1.667)=2 → giống PCT=50 (sai!)
          - PCT=70 → K=round(1.428)=1 → giống PCT=100 (sai!)
          - Mọi PCT ∈ [67,99] đều cho K=1 → 100% training
          - Mọi PCT ∈ [40,66] đều cho K=2 → 50% training
        Linspace cho đúng số mẫu theo yêu cầu và vẫn đảm bảo
        off-grid nằm xen kẽ giữa training points.

    Ví dụ train_pct=75%, N=8:
        Sorted by range: s0  s1  s2  s3  s4  s5  s6  s7
        Training (6 pts): s0  s1      s3  s4      s6  s7
        Off-grid (2 pts):         s2          s5
        → off-grid vẫn nằm giữa training points ✓

    Parameters
    ----------
    idx_valid   : chỉ số snapshot (trong mảng gốc) đã qua bộ lọc range+SNR+direction
    r_gps_km    : (N_total,) float — range GPS của toàn bộ event
    train_pct   : float [10–100] — % snapshot dùng cho training

    Returns
    -------
    idx_train   : chỉ số training snapshots (trong mảng gốc)
    idx_offgrid : chỉ số off-grid snapshots  (trong mảng gốc)
    """
    if len(idx_valid) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    # Sắp xếp theo range (tăng dần)
    r_valid   = r_gps_km[idx_valid]
    sort_pos  = np.argsort(r_valid)
    sorted_idx = idx_valid[sort_pos]
    N = len(sorted_idx)

    if train_pct >= 100.0:
        # Toàn bộ → training, off-grid rỗng
        return sorted_idx, np.array([], dtype=int)

    # Chọn n_train vị trí phân bố đều bằng linspace
    n_train   = max(1, round(N * train_pct / 100.0))
    train_pos = np.unique(np.round(np.linspace(0, N - 1, n_train)).astype(int))
    offgrid_pos = np.setdiff1d(np.arange(N), train_pos)

    return sorted_idx[train_pos], sorted_idx[offgrid_pos]


def normalize_envelope(Y, method='percentile99'):
    """
    Chuẩn hóa ma trận Y (Re, Im) — bảo toàn tính thuần nhất PDE.

    'percentile99' (khuyến nghị cho dữ liệu thực):
        gamma = P99(|Y|) — robust với outlier noise, tránh 1-2 spike
        làm hạ toàn bộ dữ liệu xuống. Thực tế: ~1% điểm có |Y|>gamma,
        clip về 1.0 sau khi chia (trainer không bị ảnh hưởng nhiều).

    'max_abs' (dùng cho dữ liệu mô phỏng — không có noise spike):
        gamma = max(|Y|) — đúng cho sim, nhưng dễ bị outlier với real data.

    'none': không chuẩn hóa.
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
        raise ValueError(f"Phương pháp '{method}' không được hỗ trợ.")


def build_dataset_name(freq_hz, events, r_min_km, r_max_km, snr_min_db,
                        norm_method, n_total):
    """Tạo tên file dataset tự động."""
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
# HÀM CHÍNH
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
):
    """
    Xây dựng dataset PINN từ dữ liệu thực nghiệm với interleaved on/off-grid sampling.

    Lưu 2 file:
      {name}.npz      — training dataset (on-grid r × on-grid z)
      {name}_eval.npz — evaluation datasets (3 splits off-grid)
    """
    t_start = time.time()

    if isinstance(events, str):
        events = [events]
    events = [e.upper() for e in events]
    if freq_hz not in FREQ_META:
        raise ValueError(f"Tần số {freq_hz} Hz không có trong FREQ_META.")
    zs_m = FREQ_META[freq_hz]['zs_m']
    src  = FREQ_META[freq_hz]['source']
    k0   = 2.0 * np.pi * freq_hz / C_0
    n_elem_train = len(vla_subset) if vla_subset else 21
    n_elem_total = 21
    n_elem_off_z = n_elem_total - n_elem_train

    print("=" * 65)
    print("  BUILD PINN DATASET — SWELLEX-96 (interleaved sparse)")
    print("=" * 65)
    print(f"  Tần số      : {freq_hz:.0f} Hz  ({src}, zs={zs_m:.0f}m)")
    print(f"  Events      : {events}  direction={direction}")
    print(f"  Range       : {r_min_km:.1f}–{r_max_km:.1f} km  SNR≥{snr_min_db:.0f}dB")
    print(f"  Range split : train={train_range_pct:.0f}%  (linspace, exact count)")
    print(f"  VLA split   : train={n_elem_train}/21 phần tử  "
          f"off-grid-z={n_elem_off_z}/21")
    print(f"  Norm        : {norm_method}")
    print()

    # 1. SSP profile — dùng SSP của event đầu tiên làm tham chiếu cho training
    #    Nếu gộp nhiều events: ưu tiên dùng SSP của event đầu tiên (hoặc trung bình)
    #    Lý do: training script dùng 1 SSP duy nhất cho toàn bộ PDE
    print("[1] Xây dựng SSP profile...")
    primary_event = events[0]
    z_profile, c_profile = build_ssp_profile(event=primary_event)
    if len(events) > 1:
        print(f"    [INFO] Gộp {events}: dùng SSP của {primary_event} cho PDE.")
        print(f"    [INFO] Sai lệch SSP S5↔S59 ≤ 3.5 m/s tại z=9m — chấp nhận được.")

    # 2. Trích xuất
    # Gộp 4 splits qua các event
    all_splits = {k: {'X': [], 'Y': []} for k in
                  ('train', 'offgrid_r', 'offgrid_z', 'offgrid_rz')}
    events_info = []
    zs_use = zs_m

    for ev in events:
        print(f"\n[2] Event {ev}...")
        try:
            snaps, r_gps, snr1, vla_z, zs_check, stft_meta = \
                load_stft_event(ev, freq_hz, smooth_gps=smooth_gps)
        except (FileNotFoundError, KeyError) as e:
            print(f"  [ERROR] {e}"); sys.exit(1)

        zs_use = zs_check if abs(zs_check - zs_m) > 0.5 else zs_m

        # FM mask — chỉ cho T-49-13 (zs=54m) khi USE_FM_MASK=True
        fm_mask = None
        d_stft  = None
        if USE_FM_MASK:
            fpath_stft = os.path.join(_STFT_DIR,
                                      f'stft_raw_{ev.lower()}.npz')
            d_stft  = np.load(fpath_stft, allow_pickle=True)
            fm_mask = load_fm_mask(d_stft, freq_hz)

            # Vẽ và lưu biểu đồ FM analysis nếu có mask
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
                    print(f"    [WARN] Không vẽ được FM analysis: {e}")

        splits, m = extract_envelope_dataset(
            snaps, r_gps, snr1, vla_z, zs_use, freq_hz,
            r_min_km, r_max_km, snr_min_db,
            direction=direction,
            train_range_pct=train_range_pct,
            vla_subset=vla_subset,
            fm_mask=fm_mask,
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
        print(f"      on-grid z  : {n_ez} phần tử  "
              f"z={[f'{z:.1f}' for z in m['vla_train_z_m'][:3]]}...m")
        print(f"      off-grid z : {n_oz} phần tử  "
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
            print(f"  [WARN] Event {ev}: không có training data — bỏ qua.")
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
            'vla_train_z_m'  : m['vla_train_z_m'],    # cho sampling_grid plot
            'vla_offgrid_z_m': m['vla_offgrid_z_m'],
        })

    if not events_info:
        print("\n[ERROR] Không có dữ liệu. Dừng."); sys.exit(1)

    # 3. Gộp events
    print(f"\n[3] Gộp {len(events_info)} event(s)...")
    stacked = {}
    for k in all_splits:
        Xk = np.vstack(all_splits[k]['X']) if all_splits[k]['X'] else np.zeros((0,3))
        Yk = np.vstack(all_splits[k]['Y']) if all_splits[k]['Y'] else np.zeros((0,2))
        stacked[k] = (Xk, Yk)
        print(f"    {k:12s}: {len(Xk):,} pts")

    X_train_all, Y_train_all = stacked['train']

    # 4. Chuẩn hóa — tính gamma từ training data, áp dụng cho tất cả splits
    print(f"\n[4] Chuẩn hóa ({norm_method})...")
    Y_train_norm, gamma = normalize_envelope(Y_train_all, method=norm_method)
    print(f"    gamma (từ training data) : {gamma:.6e}")
    amp = np.sqrt(Y_train_norm[:,0]**2 + Y_train_norm[:,1]**2)
    print(f"    |ψ_norm| train: P50={np.percentile(amp,50):.4f}  "
          f"P99={np.percentile(amp,99):.4f}  max={amp.max():.4f}")
    if np.any(~np.isfinite(Y_train_norm)):
        print(f"  [WARN] {(~np.isfinite(Y_train_norm)).sum()} NaN/Inf!")

    # Áp cùng gamma lên eval splits (để thang đo nhất quán)
    def _norm_apply(Y):
        return Y / gamma if gamma > 1e-12 else Y.copy()

    # 5. Shuffle training
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X_train_all))
    X_final = X_train_all[perm]
    Y_final = Y_train_norm[perm]

    # 6. Đặt tên file
    ev_str  = '_'.join(e.lower() for e in events)
    rstr    = f"r{r_min_km:.1f}to{r_max_km:.1f}".replace('.', 'p')
    snrstr  = f"snr{snr_min_db:.0f}db"
    dir_tag = f'_{direction}'
    pct_tag = f'_tr{train_range_pct:.0f}pct'
    vla_tag = f'_vla{n_elem_train}of21'
    # Tag FM: _nofm nếu đã loại FM periods (chỉ T-49-13)
    fm_tag  = '_nofm' if (USE_FM_MASK and src == 'T-49-13') else ''
    # Tag smooth GPS: _sgps{W} — nhãn đã làm trơn cửa sổ W phút
    sgps_tag = f'_sgps{int(smooth_gps)}' if smooth_gps else ''
    dataset_name = (f"swellex_3D_real_{ev_str}_{int(freq_hz)}hz"
                    f"_{rstr}_{snrstr}{dir_tag}{pct_tag}{vla_tag}"
                    f"{fm_tag}{sgps_tag}_{norm_method}_n{len(X_final)}")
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
        train_range_pct = np.float32(train_range_pct),
        vla_subset      = np.array(vla_subset if vla_subset else list(range(21))),
        gps_smooth_window = np.int32(smooth_gps),
    )

    print(f"\n[5] Lưu file...")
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

    # 7. Biểu đồ chẩn đoán
    print(f"\n[6] Vẽ biểu đồ chẩn đoán...")
    plot_params = dict(
        freq_hz=freq_hz, zs_m=zs_use,
        r_min_km=r_min_km, r_max_km=r_max_km,
        snr_min_db=snr_min_db, direction=direction,
        train_range_pct=train_range_pct,
    )
    # Thêm thông tin VLA vào events_info cho plot
    for ei in events_info:
        m_ev = next((m for ev_n, m in zip(events, [None]*len(events))
                     if ev_n == ei['event']), None)
        ei.setdefault('vla_train_z_m',   [])
        ei.setdefault('vla_offgrid_z_m', [])
    try:
        run_all_plots(X_final, Y_final, events_info,
                      plot_params, dataset_name, _OUT_DIR)
    except Exception as e:
        print(f"  [WARN] Vẽ biểu đồ thất bại: {e}")

    sz_tr = os.path.getsize(save_train) / 1e6
    sz_ev = os.path.getsize(save_eval)  / 1e6

    print(f"\n{'='*65}")
    print(f"  HOÀN THÀNH  —  {time.time()-t_start:.1f}s")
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
                        help='0=tắt; W (lẻ, >=5) = làm trơn chuỗi GPS bằng '
                             'fit bậc 2 cửa sổ W phút trước khi gán nhãn '
                             '(mặc định lấy hằng số SMOOTH_GPS trong code; '
                             'thí nghiệm nhân quả nhiễu nhãn; tag _sgpsW)')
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
        vla_subset      = VLA_SUBSET,
        smooth_gps      = args.smooth_gps,
    )
