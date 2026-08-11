import os
import platform
import numpy as np
import scipy.special as sp
import subprocess
import sys
import shutil
from scipy.interpolate import CubicSpline

from pyat.readwrite import read_shd, write_env, write_fieldflp
from pyat.env import Source, Dom, Pos

from a_environment import frequency, ssp, bdy, cint, z_water, c_water, z_sed1, c_sed1, z_sed2, c_sed2, z1_bottom
from b_geomatry import field_ranges_km, vla_depths_swellex96, vla_depths_full

RECIEVE_ARRAY = vla_depths_swellex96
NORM_METHOD   = 'max_abs'  # 'max_abs' | 'none'

# ================================================================
# CẤU HÌNH LƯỚI — điều chỉnh 2 tham số này để kiểm soát số mẫu
# ================================================================
ZS_STEP_M    = 5.0    # bước nhảy source depth  (m): 5→43 depths, 10→22 depths
RANGE_STEP_M = 70.0   # bước nhảy range          (m): 10→full~227K, 70→~33K, 220→~11K

# --- Tính trước kích thước lưới để đặt tên dataset ---
_zs_grid   = np.arange(5.0, 216.0, ZS_STEP_M)
_r_grid_km = np.arange(1.0, 3.501, RANGE_STEP_M / 1000.0)
_n_zs      = len(_zs_grid)
_n_zr      = len(RECIEVE_ARRAY)
_n_r       = len(_r_grid_km)
_total_pts = _n_zs * _n_zr * _n_r

# Tên dataset tự động: norm + bước nhảy + số mẫu
DATA_NAME = (f"swellex_3D_sparse_{NORM_METHOD}"
             f"_zs{ZS_STEP_M:.0f}_r{RANGE_STEP_M:.0f}_n{_total_pts}")

# RECIEVE_ARRAY = vla_depths_full
# NORM_METHOD = 'none'

DATA_DIR = "dataset_swellex_sim"
os.makedirs(DATA_DIR, exist_ok=True)
sim_name = os.path.join(DATA_DIR, DATA_NAME)

# ---------------------------------------------------------
# TỰ ĐỘNG ĐỊNH TUYẾN MÔI TRƯỜNG THEO HỆ ĐIỀU HÀNH
# ---------------------------------------------------------
sys.path.insert(0, "pyat/")

if platform.system() == 'Windows':
    bin_dir = os.path.abspath("pyat/window_bin_at_2026_2_2")
    EXE_EXT = ".exe"
else:  # Dành cho Linux (vast.ai)
    bin_dir = os.path.abspath("pyat/linux_bin_at_2026_2_2")
    EXE_EXT = ""

os.environ["PATH"] += os.pathsep + bin_dir

# Hàm chuẩn hóa giá trị đường bao áp suất
def normalize_envelope(Envelope, method='max_abs'):
    """
    Chuẩn hóa trường hàm bao phức để bảo toàn tính thuần nhất của PDE.

    Parameters:
      Envelope (np.ndarray): Ma trận phức chứa hàm bao áp suất.
      method (str): Phương pháp chuẩn hóa. Hỗ trợ 'max_abs', 'std', hoặc 'none'.

    Returns:
      Envelope_norm (np.ndarray): Ma trận hàm bao đã chuẩn hóa.
      gamma (float): Hằng số chuẩn hóa (dùng để giải chuẩn hóa sau này).
    """
    if method == 'none':
        return Envelope, 1.0
    elif method == 'max_abs':
        gamma = np.max(np.abs(Envelope))
        return Envelope / (gamma + 1e-12), float(gamma)
    else:
        raise ValueError(f"Phương pháp chuẩn hóa '{method}' không được hỗ trợ.")


def generate_3d_pinn_dataset():
    print("1. Chạy KRAKEN sinh dữ liệu 3D...")
    print(f"   ZS_STEP_M={ZS_STEP_M}m → {_n_zs} source depths")
    print(f"   RANGE_STEP_M={RANGE_STEP_M}m → {_n_r} ranges")
    print(f"   N_ZR={_n_zr} (VLA cố định)")
    print(f"   Tổng: {_n_zs} × {_n_zr} × {_n_r} = {_total_pts:,} điểm")
    print(f"   Dataset: {DATA_NAME}.npz")

    # Lưới nguồn: điều khiển bởi ZS_STEP_M
    train_source_depths = _zs_grid

    # Lưới cự ly: điều khiển bởi RANGE_STEP_M (thay thế field_ranges_km từ b_geomatry.py)
    ranges_km_local = _r_grid_km
    RMax_train = float(max(ranges_km_local))

    s_train = Source(train_source_depths)
    dom_train = Dom(ranges_km_local, RECIEVE_ARRAY)
    pos_train = Pos(s_train, dom_train)

    write_env(f"{sim_name}.env",
              'KRAKEN',
              'SWellEx 3D',
              frequency, ssp, bdy, pos_train,
              [], cint, RMax_train)
    write_fieldflp(sim_name, 'R', pos_train)

    # Chạy KRAKEN và FIELD với cú pháp List chuẩn
    subprocess.run([f"krakenc{EXE_EXT}", sim_name], check=True)
    subprocess.run([f"field{EXE_EXT}", sim_name], check=True)

    # Di chuyển file field.prt (và krakenc.prt nếu có) vào đúng thư mục dữ liệu
    for prt_file in ["field.prt", "krakenc.prt"]:
        if os.path.exists(prt_file):
            shutil.move(prt_file, f"{sim_name}_{prt_file}")

    # Đọc dữ liệu
    [_, _, _, _, _, pressure] = read_shd(f"{sim_name}.shd")
    print(f"Shape của pressure: {pressure.shape}")

    # Cấu trúc tensor áp suất từ KRAKEN: (Nfreq, Nsd, Nrd, Nrr)
    P_complex = pressure[0, :, :, :]

    print("2. Áp dụng Envelope Smoothing 3D...")
    c_0 = 1500.0
    k_0 = 2 * np.pi * frequency / c_0
    ranges_m = pos_train.r.range * 1000.0

    Zs_grid, Zr_grid, R_grid = np.meshgrid(
        train_source_depths,
        pos_train.r.depth,
        ranges_m,
        indexing='ij'
    )

    # Sử dụng Hankel loại 1 hoặc 2 tùy thuộc vào quy ước sóng lan truyền
    # Hankel = sp.hankel2(0, k_0 * R_grid + 1e-12)
    Hankel = sp.hankel1(0, k_0 * R_grid + 1e-12)
    Envelope = P_complex / Hankel

    print("3. Thực hiện chuẩn hóa dữ liệu...")
    Envelope_norm, gamma = normalize_envelope(Envelope, method=NORM_METHOD)

    print("4. Duỗi phẳng cấu trúc Tensor...")
    # Cột 0: Range (r), Cột 1: Recv Depth (z_r), Cột 2: Source Depth (z_s)
    X_train = np.vstack((R_grid.flatten(), Zr_grid.flatten(), Zs_grid.flatten())).T
    # Dùng Envelope_norm thay cho Envelope gốc
    Y_train = np.vstack((np.real(Envelope_norm.flatten()), np.imag(Envelope_norm.flatten()))).T

    # Lưu kích thước lưới để stratified sampling trong training không cần hardcode
    n_zs = len(train_source_depths)   # số độ sâu nguồn
    n_zr = len(RECIEVE_ARRAY)         # số phần tử VLA
    n_r  = len(ranges_m)              # số điểm cự ly

    print("5. Sinh siêu lưới nội suy Cubic Spline cho vận tốc âm thanh...")
    z_full = np.concatenate([z_water, z_sed1[1:], z_sed2[1:]])
    c_full = np.concatenate([c_water, c_sed1[1:], c_sed2[1:]])

    cs = CubicSpline(z_full, c_full)
    # Lấy mẫu với độ phân giải cực cao (0.1 m) trong phạm vi cột nước
    z_dense = np.arange(0.0, z1_bottom + 0.1, 0.1)
    c_dense = cs(z_dense)

    save_filepath = f"{sim_name}.npz"

    # Lưu file nén
    np.savez_compressed(
        save_filepath,
        X_train=X_train,
        Y_train=Y_train,
        z_profile=z_dense,
        c_profile=c_dense,
        gamma=gamma,
        norm_method=NORM_METHOD,
        # Metadata kích thước lưới — dùng cho stratified sampling trong training
        n_zs=n_zs,   # số độ sâu nguồn   (axis 2 của X_train)
        n_zr=n_zr,   # số phần tử VLA    (axis 1 của X_train)
        n_r=n_r,     # số điểm cự ly     (axis 0 của X_train trong mỗi cặp)
    )

    print(f"\n✅ Hoàn thành tổng hợp dữ liệu!")
    print(f" -> Lưới: {n_zs} depths × {n_zr} receivers × {n_r} ranges = {n_zs*n_zr*n_r:,} pts")
    print(f" -> Kích thước X_train: {X_train.shape} (r, z_r, z_s)")
    print(f" -> Kích thước Y_train: {Y_train.shape} (Re_psi, Im_psi)")
    print(f" -> Tên dataset: {DATA_NAME}")
    print(f" -> File lưu tại: {os.path.abspath(save_filepath)}")


if __name__ == '__main__':
    generate_3d_pinn_dataset()