"""
==============================================================================
 FILE TEST TỔNG QUÁT CHO MÔ HÌNH PINN + MF-MUSIC
==============================================================================
Phát triển từ g_mf_subspace_pinn_test_2D_multi.py với hai chế độ test:

  TEST 1 — QUÉT ĐƠN NGUỒN TRÊN LƯỚI (R, Z):
      Sinh nhiều điểm test đơn nguồn phủ toàn bộ không gian (cự ly × độ sâu)
      để đánh giá độ chính xác ước lượng đơn nguồn ở mọi vị trí. Xuất ra:
        - Excel chi tiết (ΔR, ΔZ tại từng điểm)
        - Heatmap 2D thể hiện sai số trên mặt phẳng (R, Z)
        - Thống kê tổng hợp (mean, median, % điểm chính xác)

  TEST 2 — KỊCH BẢN ĐA NGUỒN:
      Bộ kịch bản đa dạng kiểm tra khả năng MUSIC khi có 2/3/4 nguồn:
        - Cùng cự ly khác độ sâu / cùng độ sâu khác cự ly
        - Nguồn ở các góc của miền tìm kiếm
        - Cặp nguồn rất gần (test giới hạn phân giải)
        - Phân bố đều / phân bố thưa
      Mỗi kịch bản được ghép cặp Hungarian (chuẩn hóa trục) và lưu Excel.

Sử dụng:
    1. Sửa MODEL_NAME ở phần CẤU HÌNH để chọn mô hình muốn test
    2. (tùy chọn) Sửa SINGLE_RANGE_GRID, SINGLE_DEPTH_GRID, MULTI_SCENARIOS
    3. Chạy: python h_mf_subspace_pinn_test_general.py
    4. Kết quả lưu trong thư mục test_results/
==============================================================================
"""
import os
import glob
import sys
import platform
import subprocess
import time
import numpy as np
import pandas as pd
import scipy.special as sp
import matplotlib
import matplotlib.pyplot as plt
import torch

# ============================================================
# CẤU HÌNH FONT MATPLOTLIB CHO TIẾNG VIỆT
# ============================================================
matplotlib.rcParams['font.family']     = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = [
    'Tahoma', 'Segoe UI', 'Arial Unicode MS', 'DejaVu Sans', 'Arial',
]
matplotlib.rcParams['axes.unicode_minus'] = False

from scipy.spatial.distance import cdist  # giu lai de tuong thich (khong dung truc tiep)

from pyat.readwrite import read_shd, write_env, write_fieldflp
from pyat.env import Source, Dom, Pos

from a_environment import frequency, ssp, bdy, cint
from b_geomatry import field_ranges_km, vla_depths_swellex96, vla_depths_full
from d_mf_subspace_lib import mf_music_2D
from d_oceanpinn_model import load_model_from_checkpoint

# ============================================================
# HẰNG SỐ VẬT LÝ
# ============================================================
c_0 = 1500.0
# frequency = 109
k_0 = 2 * np.pi * frequency / c_0

# ============================================================
# TỰ ĐỘNG ĐỊNH TUYẾN MÔI TRƯỜNG THEO HỆ ĐIỀU HÀNH
# ============================================================
sys.path.insert(0, "pyat/")

if platform.system() == 'Windows':
    bin_dir = os.path.abspath("pyat/window_bin_at_2026_2_2")
    EXE_EXT = ".exe"
else:
    bin_dir = os.path.abspath("pyat/linux_bin_at_2026_2_2")
    EXE_EXT = ""

os.environ["PATH"] += os.pathsep + bin_dir


# ============================================================
# CẤU HÌNH
# ============================================================
MODEL_DIR  = "pinn_models"
MODEL_NAME = os.path.join(MODEL_DIR, "swellex_3D_sparse_max_abs_zs10_r110_n10626_winner_s00p0_s10p30_20260805_100209.pth")

RECEIVE_ARRAY = vla_depths_swellex96

SNAPSHOTS = 100
SNR_dB    = 0

RESULTS_DIR = "test_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

RUN_SINGLE_SWEEP    = True
RUN_MULTI_SCENARIOS = True

# ---- Lưới test đơn nguồn: hợp nhất on-grid + off-grid ----
# On-grid  : khớp đúng lưới training (23 range × 22 depth)
# Off-grid : điểm giữa giữa 2 điểm on-grid liên tiếp (22 range × 21 depth)
# Kết quả  : 45 range × 43 depth = 1,935 điểm, bước đều 0.055 km & 5 m
# Phủ toàn bộ [1.00, 3.42] km × [5, 215] m (biên đầy đủ của training)
_ongrid_r  = np.arange(1.00, 3.501, 0.11)          # 23 điểm on-grid
_offgrid_r = _ongrid_r[:-1] + 0.055                 # 22 điểm off-grid (giữa)
_ongrid_z  = np.arange(5.0, 216.0, 10.0)            # 22 điểm on-grid
_offgrid_z = _ongrid_z[:-1] + 5.0                   # 21 điểm off-grid (giữa)

SINGLE_RANGE_GRID = np.sort(np.concatenate([_ongrid_r, _offgrid_r]))  # 45 điểm
SINGLE_DEPTH_GRID = np.sort(np.concatenate([_ongrid_z, _offgrid_z]))  # 43 điểm

# Danh sách ngưỡng đánh giá — 1 lần chạy tính đủ cả 3 ngưỡng
THRESHOLD_PAIRS = [
    (110, 10),   # P1 — MOT O LUOI (dung bang buoc luoi ban sao 110 m x 10 m)
    (55,   5),   # P2 — NUA O LUOI (gioi han hinh hoc cua ban sao roi rac)
    (50,   4),   # P3 — DUOI NUA O LUOI (vung ban sao roi rac khong voi toi)
]

# ------------------------------------------------------------------
# DUNG SAI SO SANH NGUONG (them 29/07/2026)
# Luoi kiem thu co buoc dung bang NUA luoi ban sao, nen sai so cua
# KRAKEN luon la boi so chinh xac cua 55 m / 5 m. Hai muc nguong dau
# roi DUNG LEN luoi sai so do, va phep so sanh `dR <= thr` tren so
# thuc bi sai so dau phay dong cap 1e-13 lam loai oan cac diem nam
# chinh xac tren bien (vi du dR = 55.00000000000045 <= 55 -> False).
# Loi nay tung lam P2 off-grid cua KRAKEN bi bao 43.6% thay vi 52.8%.
# Moi so sanh nguong tu day dung THR_TOL.
# ------------------------------------------------------------------
THR_TOL = 1e-6   # m

HEATMAP_DR_MAX = 500.0
HEATMAP_DZ_MAX = 100.0

# ============================================================
# LƯỚI TRAINING (on-grid) — khớp với dataset zs10_r110_n10626
# Dùng để phân biệt điểm on-grid và off-grid khi đánh giá.
# Nếu dùng dataset khác, cập nhật 2 hằng số này cho phù hợp.
# ============================================================
_TRAIN_R_KM = np.arange(1.00, 3.501, 0.11)   # 23 điểm: 1.00, 1.11, ..., 3.42 km
_TRAIN_ZS_M = np.arange(5.0, 216.0, 10.0)    # 22 điểm: 5, 15, ..., 215 m

def _is_on_grid(r_km: float, z_m: float) -> bool:
    """Trả về True nếu (r_km, z_m) khớp với một điểm trong lưới training."""
    r_match = np.any(np.abs(r_km - _TRAIN_R_KM) < 0.005)   # dung sai 5m
    z_match = np.any(np.abs(z_m  - _TRAIN_ZS_M) < 0.5)     # dung sai 0.5m
    return bool(r_match and z_match)

MULTI_SCENARIOS = [
    {
        "name": "S1_classic_3src",
        "ranges": [1.45, 2.00, 2.50],
        "depths": [52.5, 101.0, 150.0],
        "description": "3 nguồn cổ điển — kịch bản đối chứng với test cũ",
    },
    {
        "name": "S2_2src_same_range",
        "ranges": [2.00, 2.00],
        "depths": [50.0, 150.0],
        "description": "2 nguồn cùng cự ly, khác độ sâu (test phân giải Z)",
    },
    {
        "name": "S3_2src_same_depth",
        "ranges": [1.50, 2.50],
        "depths": [100.0, 100.0],
        "description": "2 nguồn cùng độ sâu, khác cự ly (test phân giải R)",
    },
    {
        "name": "S4_close_pair",
        "ranges": [2.00, 2.10],
        "depths": [100.0, 110.0],
        "description": "Cặp nguồn rất gần (ΔR=100m, ΔZ=10m) — giới hạn phân giải",
    },
    {
        "name": "S5_corners_3src",
        "ranges": [1.20, 2.30, 3.30],
        "depths": [30.0, 110.0, 200.0],
        "description": "3 nguồn ở 3 góc (nông-gần / giữa / sâu-xa)",
    },
    {
        "name": "S6_dense_4src",
        "ranges": [1.50, 2.00, 2.50, 3.00],
        "depths": [60.0, 100.0, 140.0, 180.0],
        "description": "4 nguồn phân bố đều — stress test với K=4",
    },
    {
        "name": "S7_shallow_pair",
        "ranges": [1.30, 2.20],
        "depths": [25.0, 45.0],
        "description": "2 nguồn nông (z<50m, vùng trống dữ liệu)",
    },
]


# ============================================================
# HÀM PHỤ TRỢ
# ============================================================

def generate_3d_replica(model, device, gamma):
    print("[*] PINN nội suy thư viện Replica 2D...")
    ranges_m = field_ranges_km * 1000.0
    cand_source_depths = np.arange(5.0, 216.0, 1.0)

    Zs_grid, Zr_grid, R_grid = np.meshgrid(
        cand_source_depths, RECEIVE_ARRAY, ranges_m, indexing='ij'
    )
    X_query = np.vstack((R_grid.flatten(), Zr_grid.flatten(), Zs_grid.flatten())).T

    model.eval()
    batch_size = 50_000
    P_real_list, P_imag_list = [], []

    print(f"    Tổng số điểm cần dự đoán: {len(X_query):,}")
    with torch.no_grad():
        for i in range(0, len(X_query), batch_size):
            batch_X = torch.tensor(X_query[i:i + batch_size], dtype=torch.float32).to(device)
            preds = model(batch_X)
            P_real_list.append(preds[:, 0].cpu().numpy())
            P_imag_list.append(preds[:, 1].cpu().numpy())

    Env_complex = (np.concatenate(P_real_list) + 1j * np.concatenate(P_imag_list)) * gamma
    Hankel = sp.hankel1(0, k_0 * R_grid.flatten())
    P_complex = Env_complex * Hankel


    replica_matrix = P_complex.reshape(
        len(cand_source_depths), len(RECEIVE_ARRAY), len(field_ranges_km)
    )
    return replica_matrix, cand_source_depths


def generate_target_signal(true_ranges, true_depths, snapshots, snr_dB,
                           sim_prefix="signal", noise_seed=99):
    num_sources = len(true_ranges)
    p_trues = []

    for i in range(num_sources):
        s_true = Source([true_depths[i]])
        dom_true = Dom([true_ranges[i]], RECEIVE_ARRAY)
        pos_true = Pos(s_true, dom_true)

        sim_name = f"{sim_prefix}_src{i + 1}"
        write_env(f"{sim_name}.env", 'KRAKEN', 'Target',
                  frequency, ssp, bdy, pos_true, [], cint, true_ranges[i] + 0.5)
        write_fieldflp(sim_name, 'R', pos_true)

        subprocess.run([f"krakenc{EXE_EXT}", sim_name],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([f"field{EXE_EXT}", sim_name],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        [_, _, _, _, _, pt] = read_shd(f"{sim_name}.shd")
        p_trues.append(pt[0, 0, :, 0])

    signal_powers = [np.mean(np.abs(p) ** 2) for p in p_trues]
    avg_signal_power = np.mean(signal_powers)
    noise_power = avg_signal_power / (10 ** (snr_dB / 10))

    incident = np.zeros((len(RECEIVE_ARRAY), snapshots), dtype=complex)
    rng = np.random.default_rng(noise_seed)
    for i in range(snapshots):
        signal_sum = np.zeros(len(RECEIVE_ARRAY), dtype=complex)
        for j in range(num_sources):
            s_j = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
            signal_sum += p_trues[j] * s_j
        noise = np.sqrt(noise_power / 2) * (
            rng.standard_normal(len(RECEIVE_ARRAY))
            + 1j * rng.standard_normal(len(RECEIVE_ARRAY))
        )
        incident[:, i] = signal_sum + noise

    return incident


def greedy_nearest_neighbor(true_ranges_km, true_depths_m, est_ranges_km, est_depths_m):
    """
    Ghep cap Greedy Nearest-Neighbor: uu tien sai so tung cap nho nhat.

    Thuat toan:
      1. Tinh khoang cach Euclid vat ly (R va Z deu tinh bang met) cho moi cap (Ti, Ej).
      2. Lap: chon cap chua ghep co khoang cach nho nhat toan cuc, ghep chung, loai khoi pool.
      3. Dung khi het nguon that hoac het dinh uoc luong.

    Uu diem so voi Hungarian:
      - Hungarian toi thieu hoa TONG sai so => co the hy sinh cap rat tot (dR=10m) de cai
        thien tong, gay ghep cap phan truc giac (vi du S4_close_pair).
      - Greedy: moi nguon lay dinh gan nhat con trong => sai so tung cap la nho nhat co the.
      - Khi xung dot (2 nguon cung muon 1 dinh): nguon gan hon duoc uu tien (dung ve vat ly).

    Parameters:
      true_ranges_km / est_ranges_km : list/array cu ly (km)
      true_depths_m  / est_depths_m  : list/array do sau (m)

    Returns:
      row_ind, col_ind : mang chi so ghep cap (tuong thich voi giao dien linear_sum_assignment)
    """
    true_r = np.array(true_ranges_km) * 1000.0  # km -> m
    true_z = np.array(true_depths_m)
    est_r  = np.array(est_ranges_km)  * 1000.0  # km -> m
    est_z  = np.array(est_depths_m)

    # Ma tran khoang cach vat ly (met): shape (n_true, n_est)
    dr   = true_r[:, None] - est_r[None, :]
    dz   = true_z[:, None] - est_z[None, :]
    dist = np.sqrt(dr ** 2 + dz ** 2)

    n_pairs      = min(len(true_r), len(est_r))
    matched_true = set()
    matched_est  = set()
    row_ind, col_ind = [], []

    for _ in range(n_pairs):
        # Che cac hang/cot da ghep bang inf
        d = dist.copy()
        if matched_true:
            d[list(matched_true), :] = np.inf
        if matched_est:
            d[:, list(matched_est)] = np.inf

        # Cap chua ghep co khoang cach nho nhat toan cuc
        flat_idx = np.argmin(d)
        i, j = np.unravel_index(flat_idx, d.shape)

        matched_true.add(int(i))
        matched_est.add(int(j))
        row_ind.append(int(i))
        col_ind.append(int(j))

    return np.array(row_ind), np.array(col_ind)


def cleanup_kraken_files():
    for ext in ('*.env', '*.flp', '*.mod', '*.prt', '*.shd'):
        for f in glob.glob(ext):
            try:
                os.remove(f)
            except OSError:
                pass


# ============================================================
# TEST 1 — QUÉT ĐƠN NGUỒN TRÊN LƯỚI (R, Z)
# ============================================================

def run_single_source_sweep(replica_matrix, source_depths, model_basename):
    print("\n" + "=" * 70)
    print(" TEST 1 — QUÉT ĐƠN NGUỒN TRÊN LƯỚI (R, Z)")
    print("=" * 70)

    n_R = len(SINGLE_RANGE_GRID)
    n_Z = len(SINGLE_DEPTH_GRID)
    n_total = n_R * n_Z

    print(f"  Lưới test: {n_R} cự ly × {n_Z} độ sâu = {n_total} điểm")
    print(f"  Cự ly:  {SINGLE_RANGE_GRID[0]:.2f} → {SINGLE_RANGE_GRID[-1]:.2f} km "
          f"(bước {SINGLE_RANGE_GRID[1]-SINGLE_RANGE_GRID[0]:.2f} km)")
    print(f"  Độ sâu: {SINGLE_DEPTH_GRID[0]:.0f} → {SINGLE_DEPTH_GRID[-1]:.0f} m "
          f"(bước {SINGLE_DEPTH_GRID[1]-SINGLE_DEPTH_GRID[0]} m)")
    print(f"  SNR: {SNR_dB} dB, snapshots: {SNAPSHOTS}\n")

    err_R_grid = np.full((n_Z, n_R), np.nan)
    err_Z_grid = np.full((n_Z, n_R), np.nan)
    results = []

    t_start = time.time()
    counter = 0
    for i, R_true in enumerate(SINGLE_RANGE_GRID):
        for j, Z_true in enumerate(SINGLE_DEPTH_GRID):
            counter += 1
            grid_type = "on_grid" if _is_on_grid(float(R_true), float(Z_true)) else "off_grid"

            try:
                incident = generate_target_signal(
                    [float(R_true)], [float(Z_true)],
                    SNAPSHOTS, SNR_dB,
                    sim_prefix="single_test",
                    noise_seed=42 + counter,
                )
                _, est_ranges, est_depths, _ = mf_music_2D(
                    incident=incident,
                    range_grid=field_ranges_km, depth_grid=source_depths,
                    replica_matrix=replica_matrix, sources=1,
                )

                if len(est_ranges) > 0:
                    R_est = float(est_ranges[0])
                    Z_est = float(est_depths[0])
                    dR = abs(R_true - R_est) * 1000.0
                    dZ = abs(Z_true - Z_est)
                else:
                    R_est, Z_est, dR, dZ = np.nan, np.nan, np.nan, np.nan

            except Exception as e:
                print(f"  ⚠️  Lỗi tại (R={R_true:.2f}, Z={Z_true:.0f}): {e}")
                R_est, Z_est, dR, dZ = np.nan, np.nan, np.nan, np.nan

            err_R_grid[j, i] = dR
            err_Z_grid[j, i] = dZ
            results.append({
                "R_true_km": float(R_true), "Z_true_m": float(Z_true),
                "R_est_km":  R_est,         "Z_est_m":  Z_est,
                "dR_m":      dR,            "dZ_m":     dZ,
                "grid_type": grid_type,
            })

            elapsed = time.time() - t_start
            eta = elapsed / counter * (n_total - counter)
            tag = "[ON]" if grid_type == "on_grid" else "[OFF]"
            print(f"  [{counter:4d}/{n_total}] {tag} R={R_true:.3f} km, Z={Z_true:5.1f} m "
                  f"→ R̂={R_est:.3f}, Ẑ={Z_est:5.1f} | "
                  f"ΔR={dR:6.0f} m, ΔZ={dZ:5.1f} m | ETA: {eta:.0f}s")

    # ----- Luu file text (ASCII) tranh loi font -----
    df = pd.DataFrame(results)
    txt_path = os.path.join(RESULTS_DIR, f"{model_basename}_single_sweep.txt")

    valid_R_pre = df['dR_m'].dropna()
    valid_Z_pre = df['dZ_m'].dropna()

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 75 + "\n")
        f.write(" TEST 1 - QUET DON NGUON TREN LUOI (R, Z)\n")
        f.write("=" * 75 + "\n")
        f.write(f" Model      : {model_basename}\n")
        f.write(f" Date       : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f" SNR        : {SNR_dB} dB    Snapshots: {SNAPSHOTS}\n")
        f.write(f" Test grid  : {n_R} ranges x {n_Z} depths = {n_total} points\n")
        f.write(f" Range  (km): {SINGLE_RANGE_GRID[0]:.2f} -> {SINGLE_RANGE_GRID[-1]:.2f}, "
                f"step {SINGLE_RANGE_GRID[1]-SINGLE_RANGE_GRID[0]:.2f}\n")
        f.write(f" Depth   (m): {SINGLE_DEPTH_GRID[0]:.0f} -> {SINGLE_DEPTH_GRID[-1]:.0f}, "
                f"step {SINGLE_DEPTH_GRID[1]-SINGLE_DEPTH_GRID[0]:.0f}\n")
        f.write("=" * 75 + "\n\n")

        # Bang du lieu — cot can chinh, ASCII thuan
        f.write(f"  {'R_true':>7}  {'Z_true':>6}  {'R_est':>7}  {'Z_est':>6}  "
                f"{'dR (m)':>8}  {'dZ (m)':>8}\n")
        f.write(f"  {'(km)':>7}  {'(m)':>6}  {'(km)':>7}  {'(m)':>6}  "
                f"{'':>8}  {'':>8}\n")
        f.write("  " + "-" * 7 + "  " + "-" * 6 + "  " + "-" * 7 + "  " + "-" * 6
                + "  " + "-" * 8 + "  " + "-" * 8 + "\n")
        for row in results:
            R_t = row["R_true_km"]; Z_t = row["Z_true_m"]
            R_e = row["R_est_km"];  Z_e = row["Z_est_m"]
            dR  = row["dR_m"];      dZ  = row["dZ_m"]
            R_e_s = f"{R_e:.2f}"  if isinstance(R_e, (int, float)) and not np.isnan(R_e)  else "  N/A"
            Z_e_s = f"{Z_e:.1f}"  if isinstance(Z_e, (int, float)) and not np.isnan(Z_e)  else "  N/A"
            dR_s  = f"{dR:.0f}"   if isinstance(dR, (int, float))  and not np.isnan(dR)   else " N/A"
            dZ_s  = f"{dZ:.1f}"   if isinstance(dZ, (int, float))  and not np.isnan(dZ)   else " N/A"
            f.write(f"  {R_t:>7.2f}  {Z_t:>6.0f}  {R_e_s:>7}  {Z_e_s:>6}  "
                    f"{dR_s:>8}  {dZ_s:>8}\n")

        f.write("\n")
        f.write("=" * 75 + "\n")
        f.write(" SUMMARY\n")
        f.write("=" * 75 + "\n")
        if len(valid_R_pre) > 0:
            f.write(f"  dR : mean = {valid_R_pre.mean():7.1f} m  | "
                    f"median = {valid_R_pre.median():7.1f} m  | "
                    f"max = {valid_R_pre.max():7.1f} m\n")
            f.write(f"  dZ : mean = {valid_Z_pre.mean():7.1f} m  | "
                    f"median = {valid_Z_pre.median():7.1f} m  | "
                    f"max = {valid_Z_pre.max():7.1f} m\n")
            f.write("\n")
            f.write(f"  {'Nguong (dR, dZ)':<22}  {'pct_dR':>7}  {'pct_dZ':>7}  {'P_good':>7}\n")
            f.write("  " + "-"*22 + "  " + "-"*7 + "  " + "-"*7 + "  " + "-"*7 + "\n")
            for thr_dr, thr_dz in THRESHOLD_PAIRS:
                pct_R = (valid_R_pre <= thr_dr + THR_TOL).mean() * 100
                pct_Z = (valid_Z_pre <= thr_dz + THR_TOL).mean() * 100
                both  = ((df['dR_m'] <= thr_dr + THR_TOL) & (df['dZ_m'] <= thr_dz + THR_TOL)).mean() * 100
                f.write(f"  dR<={thr_dr:3.0f}m, dZ<={thr_dz:2.0f}m          "
                        f"{pct_R:>7.1f}%  {pct_Z:>7.1f}%  {both:>7.1f}%\n")
        f.write("=" * 75 + "\n")
    print(f"\n  [OK] Saved TXT: {txt_path}")

    # ----- Vẽ heatmap (pcolormesh — tọa độ thực tế, không dùng imshow+extent) -----
    R_mesh, Z_mesh = np.meshgrid(SINGLE_RANGE_GRID, SINGLE_DEPTH_GRID)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # --- Panel trái: sai số cự ly ΔR ---
    im0 = axes[0].pcolormesh(R_mesh, Z_mesh, err_R_grid,
                              cmap='hot_r', vmin=0, vmax=HEATMAP_DR_MAX,
                              shading='nearest')
    # Đường contour cho từng ngưỡng (nhiều màu để phân biệt)
    _contour_colors = ['cyan', 'lime', 'yellow']
    for (thr_dr, _thr_dz_), col in zip(THRESHOLD_PAIRS, _contour_colors):
        try:
            cs = axes[0].contour(R_mesh, Z_mesh, err_R_grid,
                                 levels=[thr_dr], colors=col,
                                 linewidths=1.2, linestyles='--')
            axes[0].clabel(cs, fmt=f'{thr_dr:.0f}m', fontsize=7, inline=True)
        except Exception:
            pass
    # Đánh dấu các điểm on-grid bằng dấu chấm nhỏ
    on_r = [r["R_true_km"] for r in results if r["grid_type"] == "on_grid"]
    on_z = [r["Z_true_m"]  for r in results if r["grid_type"] == "on_grid"]
    axes[0].scatter(on_r, on_z, s=4, c='white', marker='.', alpha=0.5,
                    label='on-grid', zorder=3)
    axes[0].set_xlabel('Cự ly thực R (km)', fontsize=11)
    axes[0].set_ylabel('Độ sâu nguồn Z_s (m)', fontsize=11)
    axes[0].set_title(f'Sai số cự ly ΔR (m)  —  SNR={SNR_dB} dB',
                      fontsize=12, fontweight='bold')
    cb0 = plt.colorbar(im0, ax=axes[0])
    cb0.set_label('ΔR (m)')
    axes[0].invert_yaxis()
    axes[0].legend(loc='upper right', fontsize=8, markerscale=3)

    # --- Panel phải: sai số độ sâu ΔZ ---
    im1 = axes[1].pcolormesh(R_mesh, Z_mesh, err_Z_grid,
                              cmap='hot_r', vmin=0, vmax=HEATMAP_DZ_MAX,
                              shading='nearest')
    for (_thr_dr_, thr_dz), col in zip(THRESHOLD_PAIRS, _contour_colors):
        try:
            cs = axes[1].contour(R_mesh, Z_mesh, err_Z_grid,
                                 levels=[thr_dz], colors=col,
                                 linewidths=1.2, linestyles='--')
            axes[1].clabel(cs, fmt=f'{thr_dz:.0f}m', fontsize=7, inline=True)
        except Exception:
            pass
    axes[1].scatter(on_r, on_z, s=4, c='white', marker='.', alpha=0.5,
                    label='on-grid', zorder=3)
    axes[1].set_xlabel('Cự ly thực R (km)', fontsize=11)
    axes[1].set_ylabel('Độ sâu nguồn Z_s (m)', fontsize=11)
    axes[1].set_title(f'Sai số độ sâu ΔZ (m)  —  SNR={SNR_dB} dB',
                      fontsize=12, fontweight='bold')
    cb1 = plt.colorbar(im1, ax=axes[1])
    cb1.set_label('ΔZ (m)')
    axes[1].invert_yaxis()
    axes[1].legend(loc='upper right', fontsize=8, markerscale=3)

    n_on  = sum(1 for r in results if r["grid_type"] == "on_grid")
    n_off = sum(1 for r in results if r["grid_type"] == "off_grid")
    plt.suptitle(
        f'Quét đơn nguồn — Model: {model_basename}\n'
        f'({n_on} on-grid  |  {n_off} off-grid  |  tổng {n_on+n_off} điểm)',
        fontsize=12, fontweight='bold')
    plt.tight_layout()
    png_path = os.path.join(RESULTS_DIR, f"{model_basename}_single_sweep.jpg")
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Heatmap: {png_path}")

    # ----- Thống kê tổng hợp và riêng on/off-grid — lặp qua tất cả ngưỡng -----
    def _stat_block(subset_df, label, thr_dr, thr_dz):
        """In và trả về dict thống kê cho một nhóm điểm tại ngưỡng (thr_dr, thr_dz)."""
        dr = subset_df['dR_m'].dropna()
        dz = subset_df['dZ_m'].dropna()
        n  = len(subset_df)
        if len(dr) == 0:
            print(f"     [{label:8s}]  không có dữ liệu hợp lệ")
            return {}
        pct_R    = (dr <= thr_dr + THR_TOL).mean() * 100
        pct_Z    = (dz <= thr_dz + THR_TOL).mean() * 100
        pct_both = ((subset_df['dR_m'] <= thr_dr + THR_TOL) &
                    (subset_df['dZ_m'] <= thr_dz + THR_TOL)).mean() * 100
        print(f"     [{label:8s}] n={n:4d} | "
              f"ΔR: mean={dr.mean():6.1f} med={dr.median():6.1f} max={dr.max():7.1f} m | "
              f"ΔZ: mean={dz.mean():5.1f} med={dz.median():5.1f} max={dz.max():6.1f} m | "
              f"P_good={pct_both:5.1f}%")
        return {"n": n, "dR_mean": dr.mean(), "dR_median": dr.median(), "dR_max": dr.max(),
                "dZ_mean": dz.mean(), "dZ_median": dz.median(), "dZ_max": dz.max(),
                "pct_R": pct_R, "pct_Z": pct_Z, "pct_both": pct_both}

    hdr = (f"  {'Group':<10} {'n':>5}  {'dR_mean':>8}  {'dR_med':>7}  {'dR_max':>8}  "
           f"{'dZ_mean':>8}  {'dZ_med':>7}  {'dZ_max':>8}  {'P_good':>7}\n")
    sep = ("  " + "-"*10 + "  " + "-"*5 + "  " + "  ".join(["-"*8]*3) + "  " +
           "  ".join(["-"*8]*3) + "  " + "-"*7 + "\n")

    with open(txt_path, "a", encoding="utf-8") as f:
        for thr_dr, thr_dz in THRESHOLD_PAIRS:
            print(f"\n  📊 THỐNG KÊ  [dR<={thr_dr:.0f}m, dZ<={thr_dz:.0f}m]")
            stat_all = _stat_block(df, "ALL",      thr_dr, thr_dz)
            stat_on  = _stat_block(df[df['grid_type'] == 'on_grid'],  "ON-GRID",  thr_dr, thr_dz)
            stat_off = _stat_block(df[df['grid_type'] == 'off_grid'], "OFF-GRID", thr_dr, thr_dz)

            f.write("\n")
            f.write("=" * 75 + "\n")
            f.write(f" SUMMARY ON-GRID vs OFF-GRID  [dR<={thr_dr:.0f}m, dZ<={thr_dz:.0f}m]\n")
            f.write("=" * 75 + "\n")
            f.write(hdr)
            f.write(sep)
            for lbl, st in [("ALL", stat_all), ("ON-GRID", stat_on), ("OFF-GRID", stat_off)]:
                if not st:
                    f.write(f"  {lbl:<10}  (no data)\n")
                    continue
                f.write(f"  {lbl:<10} {st['n']:>5}  {st['dR_mean']:>8.1f}  {st['dR_median']:>7.1f}  "
                        f"{st['dR_max']:>8.1f}  {st['dZ_mean']:>8.1f}  {st['dZ_median']:>7.1f}  "
                        f"{st['dZ_max']:>8.1f}  {st['pct_both']:>6.1f}%\n")
            f.write("=" * 75 + "\n")
    print(f"\n  [OK] Appended on/off-grid stats to: {txt_path}")

    return df, err_R_grid, err_Z_grid


# ============================================================
# TEST 2 — KỊCH BẢN ĐA NGUỒN
# ============================================================

def run_multi_source_scenarios(replica_matrix, source_depths, model_basename):
    print("\n" + "=" * 70)
    print(" TEST 2 — KỊCH BẢN ĐA NGUỒN")
    print("=" * 70)

    all_rows = []
    summary = []

    for sc_idx, sc in enumerate(MULTI_SCENARIOS, start=1):
        name        = sc["name"]
        true_ranges = sc["ranges"]
        true_depths = sc["depths"]
        desc        = sc["description"]
        n_src       = len(true_ranges)

        print(f"\n  --- [{sc_idx}/{len(MULTI_SCENARIOS)}] {name} ({n_src} nguon)")
        print(f"      {desc}")
        print(f"      Vi tri thuc: " +
              ", ".join([f"({r:.2f}km, {z:.1f}m)"
                         for r, z in zip(true_ranges, true_depths)]))

        try:
            incident = generate_target_signal(
                true_ranges, true_depths,
                SNAPSHOTS, SNR_dB,
                sim_prefix=f"multi_{name}",
                noise_seed=99,
            )

            _, est_ranges, est_depths, _ = mf_music_2D(
                incident=incident,
                range_grid=field_ranges_km, depth_grid=source_depths,
                replica_matrix=replica_matrix, sources=n_src,
            )

            n_found = len(est_ranges)

            # ------------------------------------------------------------------
            # BUG FIX 1: Kiem tra so dinh tim duoc co du khong
            # mf_music_2D tra ve n_peaks = min(n_src, so_dinh_co_trong_spectrum)
            # Neu n_peaks < n_src, linear_sum_assignment chi ghep min(n_src,n_peaks)
            # cap => cac nguon that con lai bi bo qua SILENTLY, lam dep gia tri Sum dR.
            # Xu ly: voi moi nguon that khong duoc ghep cap, ghi nhan dR/dZ = NaN
            # va in canh bao ro rang.
            # ------------------------------------------------------------------
            if n_found < n_src:
                print(f"      [CANH BAO] Chi tim duoc {n_found}/{n_src} dinh "
                      f"=> {n_src - n_found} nguon se khong duoc ghep cap!")

            # ------------------------------------------------------------------
            # BUG FIX 3: Dung khoang cach Euclid vat ly (don vi met) thay vi
            # chuan hoa theo span mien (R_span=2500m, Z_span=210m gay lech 12x).
            # ------------------------------------------------------------------
            row_ind, col_ind = greedy_nearest_neighbor(
                true_ranges, true_depths, est_ranges, est_depths,
            )

            matched_true_ids = set(row_ind.tolist())

            scenario_dRs = []
            scenario_dZs = []

            # Ghi nhan cac cap duoc ghep
            for i, j in zip(row_ind, col_ind):
                t_r, t_z = true_ranges[i], true_depths[i]
                e_r, e_z = float(est_ranges[j]), float(est_depths[j])
                dR = abs(t_r - e_r) * 1000.0
                dZ = abs(t_z - e_z)
                scenario_dRs.append(dR)
                scenario_dZs.append(dZ)

                all_rows.append({
                    "scenario":     name,
                    "description":  desc,
                    "n_sources":    n_src,
                    "target_id":    i + 1,
                    # BUG FIX 2: Luu dung chi so uoc luong j+1 (khong phai i+1)
                    "est_id":       j + 1,
                    "R_true_km":    t_r, "Z_true_m": t_z,
                    "R_est_km":     e_r, "Z_est_m":  e_z,
                    "dR_m":         dR,  "dZ_m":     dZ,
                    "matched":      True,
                })

                print(f"      T{i+1}=({t_r:.2f}, {t_z:5.1f}) <-> "
                      f"E{j+1}=({e_r:.2f}, {e_z:5.1f}) "
                      f"| dR={dR:6.0f} m, dZ={dZ:5.1f} m")

            # BUG FIX 1 (tiep theo): Ghi nhan cac nguon that KHONG duoc ghep cap
            for i in range(n_src):
                if i not in matched_true_ids:
                    t_r, t_z = true_ranges[i], true_depths[i]
                    scenario_dRs.append(np.nan)
                    scenario_dZs.append(np.nan)
                    all_rows.append({
                        "scenario":     name,
                        "description":  desc,
                        "n_sources":    n_src,
                        "target_id":    i + 1,
                        "est_id":       None,
                        "R_true_km":    t_r, "Z_true_m": t_z,
                        "R_est_km":     np.nan, "Z_est_m": np.nan,
                        "dR_m":         np.nan, "dZ_m":    np.nan,
                        "matched":      False,
                    })
                    print(f"      T{i+1}=({t_r:.2f}, {t_z:5.1f}) <-> "
                          f"[KHONG TIM THAY] | dR=NaN, dZ=NaN")

            valid_dRs = [x for x in scenario_dRs if not np.isnan(x)]
            valid_dZs = [x for x in scenario_dZs if not np.isnan(x)]
            sum_dR = sum(valid_dRs) if valid_dRs else np.nan
            sum_dZ = sum(valid_dZs) if valid_dZs else np.nan
            print(f"      => Sum dR = {sum_dR:.0f} m | Sum dZ = {sum_dZ:.1f} m"
                  + (f" (chi {len(valid_dRs)}/{n_src} nguon duoc ghep)"
                     if len(valid_dRs) < n_src else ""))
            summary.append({
                "scenario":    name,
                "n_sources":   n_src,
                "n_matched":   len(valid_dRs),
                "sum_dR_m":    sum_dR,
                "sum_dZ_m":    sum_dZ,
                "max_dR_m":    max(valid_dRs) if valid_dRs else np.nan,
                "max_dZ_m":    max(valid_dZs) if valid_dZs else np.nan,
                "description": desc,
            })

        except Exception as e:
            print(f"      [LOI]: {e}")
            summary.append({
                "scenario":  name,  "n_sources": n_src,
                "n_matched": 0,
                "sum_dR_m":  np.nan, "sum_dZ_m": np.nan,
                "max_dR_m":  np.nan, "max_dZ_m": np.nan,
                "description": desc,
            })

    # ----- Luu file text (ASCII) tranh loi font -----
    df_detail  = pd.DataFrame(all_rows)
    df_summary = pd.DataFrame(summary)
    txt_path   = os.path.join(RESULTS_DIR, f"{model_basename}_multi_scenarios.txt")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 75 + "\n")
        f.write(" TEST 2 - KICH BAN DA NGUON\n")
        f.write("=" * 75 + "\n")
        f.write(f" Model     : {model_basename}\n")
        f.write(f" Date      : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f" SNR       : {SNR_dB} dB    Snapshots: {SNAPSHOTS}\n")
        f.write(f" Scenarios : {len(MULTI_SCENARIOS)}\n")
        f.write("=" * 75 + "\n\n")

        # Chi tiet tung kich ban
        for sc in MULTI_SCENARIOS:
            name  = sc["name"]
            desc  = sc["description"]
            n_src = len(sc["ranges"])
            f.write(f"--- {name}  ({n_src} sources)\n")
            f.write(f"    {desc}\n")
            scen_rows = [r for r in all_rows if r["scenario"] == name]
            if not scen_rows:
                f.write("    (no result)\n\n")
                continue
            for r in scen_rows:
                tid = r["target_id"]
                if r.get("matched", True):
                    # BUG FIX 2: dung est_id (= j+1) thay vi tid (= i+1)
                    eid    = r["est_id"]
                    dR_s   = f"{r['dR_m']:6.0f}" if not np.isnan(r['dR_m']) else "   NaN"
                    dZ_s   = f"{r['dZ_m']:5.1f}" if not np.isnan(r['dZ_m']) else "  NaN"
                    f.write(f"    T{tid}=({r['R_true_km']:.2f}, {r['Z_true_m']:5.1f}) "
                            f"<-> E{eid}=({r['R_est_km']:.2f}, {r['Z_est_m']:5.1f})  "
                            f"| dR = {dR_s} m | dZ = {dZ_s} m\n")
                else:
                    f.write(f"    T{tid}=({r['R_true_km']:.2f}, {r['Z_true_m']:5.1f}) "
                            f"<-> [KHONG TIM THAY]"
                            f"  | dR =    NaN m | dZ =   NaN m\n")
            valid_rows = [r for r in scen_rows if r.get("matched", True)]
            sum_dR = sum(r["dR_m"] for r in valid_rows if not np.isnan(r["dR_m"]))
            sum_dZ = sum(r["dZ_m"] for r in valid_rows if not np.isnan(r["dZ_m"]))
            n_matched = len(valid_rows)
            note = f" (chi {n_matched}/{n_src} nguon duoc ghep)" if n_matched < n_src else ""
            f.write(f"    => Sum dR = {sum_dR:.0f} m  |  Sum dZ = {sum_dZ:.1f} m{note}\n\n")

        # Bang tom tat tat ca kich ban
        f.write("=" * 80 + "\n")
        f.write(" SUMMARY (across all scenarios)\n")
        f.write("=" * 80 + "\n")
        f.write(f"  {'Scenario':<22} {'K':>3} {'Got':>4}  {'Sum dR':>9}  {'Sum dZ':>9}  "
                f"{'Max dR':>9}  {'Max dZ':>9}\n")
        f.write(f"  {'':22} {'':3} {'':4}  {'(m)':>9}  {'(m)':>9}  {'(m)':>9}  {'(m)':>9}\n")
        f.write("  " + "-"*22 + "  " + "-"*3 + " " + "-"*4 + "  "
                + "-"*9 + "  " + "-"*9 + "  " + "-"*9 + "  " + "-"*9 + "\n")
        for s in summary:
            sumR = s["sum_dR_m"]; sumZ = s["sum_dZ_m"]
            maxR = s["max_dR_m"]; maxZ = s["max_dZ_m"]
            n_matched = s.get("n_matched", s["n_sources"])
            sumR_s = f"{sumR:.0f}" if isinstance(sumR,(int,float)) and not np.isnan(sumR) else "N/A"
            sumZ_s = f"{sumZ:.1f}" if isinstance(sumZ,(int,float)) and not np.isnan(sumZ) else "N/A"
            maxR_s = f"{maxR:.0f}" if isinstance(maxR,(int,float)) and not np.isnan(maxR) else "N/A"
            maxZ_s = f"{maxZ:.1f}" if isinstance(maxZ,(int,float)) and not np.isnan(maxZ) else "N/A"
            # Danh dau canh bao neu khong ghep du
            flag = " (!)" if n_matched < s["n_sources"] else "    "
            f.write(f"  {s['scenario']:<22} {s['n_sources']:>3} {n_matched:>3}/{s['n_sources']}"
                    f"  {sumR_s:>9}  {sumZ_s:>9}  {maxR_s:>9}  {maxZ_s:>9}{flag}\n")
        f.write("=" * 80 + "\n")

    print(f"\n  [OK] Saved TXT: {txt_path}")

    # ----- Bar chart so sanh kich ban -----
    if not df_summary.empty and df_summary['sum_dR_m'].notna().any():
        fig, ax = plt.subplots(figsize=(11, 5))
        x = np.arange(len(df_summary))
        width = 0.35
        ax.bar(x - width/2, df_summary['sum_dR_m'].fillna(0),
               width, label='Σ ΔR (m)', color='#1F4E79')
        ax.bar(x + width/2, df_summary['sum_dZ_m'].fillna(0),
               width, label='Σ ΔZ (m)', color='#C00000')
        ax.set_xticks(x)
        ax.set_xticklabels(df_summary['scenario'], rotation=20, ha='right')
        ax.set_ylabel('Tổng sai số (m)')
        ax.set_title(f'Tổng sai số theo kịch bản — Model: {model_basename}',
                     fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3, linestyle='--')
        plt.tight_layout()
        chart_path = os.path.join(RESULTS_DIR, f"{model_basename}_multi_summary.jpg")
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✅ Biểu đồ: {chart_path}")

    return df_detail, df_summary


# ============================================================
# MAIN
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(MODEL_NAME):
        print(f"❌ Không tìm thấy model: {MODEL_NAME}")
        return

    model_basename = os.path.splitext(os.path.basename(MODEL_NAME))[0]

    # Tên định danh kết quả — không chứa ngưỡng vì 1 lần chạy tính tất cả
    run_name = f"{model_basename}_snr{SNR_dB}"

    thr_str = "  |  ".join([f"dR<={dr:.0f}m,dZ<={dz:.0f}m" for dr, dz in THRESHOLD_PAIRS])
    print(f"=" * 70)
    print(f" TEST TỔNG QUÁT — Model: {model_basename}")
    print(f" SNR={SNR_dB} dB | Ngưỡng: {thr_str}")
    print(f" Run name: {run_name}")
    print(f"=" * 70)

    # ----- 1. Load model & sinh replica -----
    model, checkpoint = load_model_from_checkpoint(MODEL_NAME, device)
    gamma       = float(checkpoint.get('gamma', 1.0))
    norm_method = checkpoint.get('norm_method', 'none')

    if isinstance(norm_method, str) and norm_method.startswith("['") and norm_method.endswith("']"):
        norm_method = norm_method[2:-2]
    elif hasattr(norm_method, 'item'):
        norm_method = str(norm_method.item())

    print(f"\n[*] Norm method: '{norm_method}', gamma = {gamma:.6e}")

    replica_matrix, source_depths = generate_3d_replica(model, device, gamma)

    # ----- 2. Test 1 --- quet don nguon -----
    if RUN_SINGLE_SWEEP:
        run_single_source_sweep(replica_matrix, source_depths, run_name)

    # ----- 3. Test 2 --- da nguon -----
    if RUN_MULTI_SCENARIOS:
        run_multi_source_scenarios(replica_matrix, source_depths, run_name)

    # ----- 4. Don dep -----
    print("\nDon sach file rac KRAKEN...")
    cleanup_kraken_files()

    print("\n" + "=" * 70)
    print(f" HOAN THANH --- Ket qua luu tai: {RESULTS_DIR}/{run_name}_*")
    print("=" * 70)


if __name__ == '__main__':
    main()
