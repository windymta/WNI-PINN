
import numpy as np
import matplotlib.pyplot as plt
import shutil
import subprocess

import sys
import os
import platform

# ==========================================
# CẤU HÌNH FONT CHỮ CHUẨN BÀI BÁO KHOA HỌC (SANS-SERIF STYLE)
# ==========================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False
})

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

from pyat.readwrite import *
from a_environment import frequency, ssp, bdy, cint
from b_geomatry import pos, RMax


# -------------------------
# Hàm mô phỏng Kraken
# -------------------------

def run_kraken_simulation(file_save_path, frequency, ssp, bdy, pos, cint, RMax, title='SWellEx environment simulation'):
    """
    Hàm tạo cấu hình môi trường, chạy mô phỏng KRAKEN/FIELD
    và tính toán các đặc trưng tán sắc của trường âm.

    Tham số:
    - file_save_path: Đường dẫn và tên file (không gồm đuôi mở rộng)
    - frequency: Tần số nguồn phát (Hz)
    - ssp: Đối tượng Profile âm tốc (Sound Speed Profile)
    - bdy: Đối tượng điều kiện biên (Boundary)
    - pos: Đối tượng vị trí hình học (nguồn và thu)
    - cint: Giới hạn vận tốc pha (CInt)
    - RMax: Cự ly mô phỏng tối đa (km)
    - title: Tên/Mô tả của bài toán mô phỏng

    Trả về:
    - modes: Dữ liệu các mode sóng đã giải
    - calc_metrics: Dictionary chứa các tham số tán sắc (range cell size, bandwidth,...)
    """
    # 1. Ghi file cấu hình KRAKEN (.env) và FIELD (.flp)
    write_env(f"{file_save_path}.env", 'KRAKEN', title,
              frequency, ssp, bdy, pos, [], cint, RMax)
    write_fieldflp(file_save_path, 'R', pos)

    # 2. Chạy KRAKEN để tính toán các mode
    # subprocess.run(f"krakenc.exe {file_save_path}")
    subprocess.run([f"krakenc{EXE_EXT}", file_save_path], check=True)

    # 3. Đọc dữ liệu mode từ file .mod
    fname = f"{file_save_path}.mod"
    options = {'fname': fname, 'freq': 0}
    modes = read_modes(**options)

    print("--- Kết quả KRAKEN ---")
    print(modes)
    print("Số sóng k:", modes.k)

    # 4. Tính toán các đặc trưng vật lý của môi trường
    delta_k = np.max(modes.k.real) - np.min(modes.k.real)
    range_cell_size = 2 * np.pi / delta_k
    bandwidth = delta_k * 2.5 / (2 * np.pi)
    coh_time = 1 / bandwidth
    cell_cross_time = 2 * np.pi / delta_k / 2.5

    print(f"Range cell size : {range_cell_size:.4f}")
    print(f"Bandwidth       : {bandwidth:.4f}")
    print(f"Coherence time  : {coh_time:.4f}")
    print(f"Cell cross time : {cell_cross_time:.4f}")

    # 5. Chạy FIELD để tính toán trường áp suất
    # subprocess.run(["field.exe", file_save_path], check=True)
    subprocess.run([f"field{EXE_EXT}", file_save_path], check=True)

    # --- Thêm đoạn này để dọn dẹp ---
    if os.path.exists("field.prt"):
        # Di chuyển và đổi tên file field.prt vào trong thư mục mô phỏng
        shutil.move("field.prt", f"{file_save_path}_field.prt")

    print(f"Dữ liệu mô phỏng hoàn tất và lưu tại: {file_save_path}.shd")
    print("-" * 22)

    # Đóng gói các thông số tính toán để trả về
    calc_metrics = {
        'delta_k': delta_k,
        'range_cell_size': range_cell_size,
        'bandwidth': bandwidth,
        'coh_time': coh_time,
        'cell_cross_time': cell_cross_time
    }

    return modes, calc_metrics

if __name__ == '__main__':

    # ---------------------------------------
    # Tạo dữ liệu 2D với nhiều độ sâu nguồn
    # ---------------------------------------

    # Đặt thư mục lưu trữ mới cho Thư viện 2D để không bị lẫn với 1D
    FILE_DIR = "c_kraken_sim_2D"
    filename = FILE_DIR
    os.makedirs(FILE_DIR, exist_ok=True)
    file_save_path = os.path.join(FILE_DIR, filename)

    print(f"-> Số lượng điểm Độ sâu nguồn: {len(pos.s.depth)}")
    print(f"-> Số lượng điểm Cự ly: {len(pos.r.range)}")
    print(f"-> Số lượng điểm Độ sâu thu (toàn cột nước): {len(pos.r.depth)}")
    print("2. Bắt đầu chạy KRAKEN giải Normal Modes...")

    # Chạy hàm mô phỏng Kraken
    run_kraken_simulation(file_save_path, frequency, ssp, bdy, pos, cint, RMax, title='2D Replica Library SWellEx')

    # ==========================================
    # KIỂM TRA THƯ VIỆN ĐÃ SINH RA
    # ==========================================
    print("3. Đang kiểm tra cấu trúc Ma trận Thư viện 2D...")
    [_, _, _, _, _, pressure] = read_shd(f"{file_save_path}.shd")

    # Kích thước ma trận pressure của KRAKEN trả về luôn là 5D:
    # (Nfreq, Ntheta, Nsd, Nrd, Nrr)
    # Nsd: Số lượng Source Depths (215)
    # Nrd: Số lượng Receiver Depths (~433)
    # Nrr: Số lượng Ranges (1000)
    print(f"-> Kích thước ma trận áp suất gốc 5D: {np.shape(pressure)}")

    # ==========================================
    # VẼ KIỂM TRA MỘT LÁT CẮT BẤT KỲ
    # ==========================================
    # Chọn một độ sâu nguồn bất kỳ (ví dụ 50m) để xem KRAKEN có tính đúng không
    test_depth = 50.0
    sd_idx = np.argmin(np.abs(pos.s.depth - test_depth))

    print("-> Áp suất Max thô:", np.max(np.abs(pressure)))
    print("-> Áp suất Min thô:", np.min(np.abs(pressure)))
    print("-> Có chứa giá trị NaN không?:", np.isnan(pressure).any())

    # Rút lát cắt 2D (Độ sâu thu x Cự ly) tại đúng độ sâu nguồn test_depth
    if pressure.ndim == 5:
        p_plot = np.abs(pressure[0, 0, sd_idx, :, :])  # thêm index theta=0
    else:  # 4D: (Nfreq, Nsd, Nrd, Nrr)
        p_plot = np.abs(pressure[0, sd_idx, :, :])

    p_plot = 20 * np.log10(p_plot / np.max(p_plot))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    # Làm tròn thang giá trị TL về bước 5 dB (tránh số lẻ gây rối mắt)
    tl_step = 5
    vmax = tl_step * np.ceil(np.max(p_plot) / tl_step)
    vmin = vmax - 60
    levs = np.arange(vmin, vmax + tl_step, tl_step)
    cf = ax.contourf(pos.r.range, pos.r.depth, p_plot, levels=levs, cmap='viridis', vmin=vmin, vmax=vmax)
    ax.invert_yaxis()
    ax.tick_params(axis='both', labelsize=6, length=2, pad=2)
    ax.set_title(f"Acoustic Field for Source at Depth = {pos.s.depth[sd_idx]} m", fontsize=8)
    ax.set_xlabel('Range (km)', fontsize=7)
    ax.set_ylabel('Depth (m)', fontsize=7)
    cbar = fig.colorbar(cf, ax=ax, label='Transmission Loss (dB)')
    cbar.set_ticks(np.arange(vmin, vmax + tl_step, 10))
    cbar.ax.tick_params(labelsize=6, length=2)
    cbar.set_label('Transmission Loss (dB)', fontsize=7)
    plt.tight_layout()
    plt.show()


    # -----------------------------------------
    # Tạo dữ liệu với độ sâu nguồn cố định
    # -----------------------------------------

    # # Đặt đường dẫn để lưu file
    # FILE_DIR = "c_kraken_sim1"
    # filename = FILE_DIR
    # os.makedirs(FILE_DIR, exist_ok=True)
    # file_save_path = os.path.join(FILE_DIR, filename)
    #
    #     # chạy hàm mô phỏng Kraken
    # run_kraken_simulation(file_save_path, frequency, ssp, bdy, pos, cint, RMax)
    #
    # # Đọc và chuẩn hóa áp suất tại điểm thu
    # [_, _, _, _, _, pressure] = read_shd(f"{file_save_path}.shd")
    # # pressure = np.squeeze(pressure)
    # pressure = abs(pressure)
    # pressure = 20 * np.log10(pressure / np.max(pressure))
    #
    # # Vẽ biểu đồ
    # print(np.shape(pressure))
    # levs = np.linspace(np.max(pressure) - 60, np.max(pressure), 20)
    # plt.contourf(pos.r.range, pos.r.depth, (pressure[0, 0, :, :]), levels=levs)
    # plt.gca().invert_yaxis()
    # plt.xlabel('Range (m)')
    # plt.ylabel('Depth (m)')
    # plt.show()
