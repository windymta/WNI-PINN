# -------------------------
# Geomatry
# -------------------------
import numpy as np
import sys
import os
import platform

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

from pyat.env import Source, Dom, Pos
from a_environment import z1_bottom

# 1. Lưới cự ly (Từ 1.0 km đến 3.5 km, bước nhảy 10m giống SWellEx-96)
field_ranges_km = np.arange(1.0, 3.51, 0.005)
RMax = max(field_ranges_km)

# 2. ĐỘ SÂU NGUỒN CỐ ĐỊNH (Towing Source của SWellEx-96 ở 9m)
source_depths = np.array([9.0])

# ==========================================
# CẤU HÌNH VLA SWELLEX-96
# ==========================================

# A. Mảng VLA đầy đủ (108 chấn tử) - Dùng sinh Ground Truth và Test MUSIC
vla_depths_full = np.arange(2.0, 217.0, 2.0)
num_elements_full = len(vla_depths_full)

# B. Mảng VLA thưa thớt (21 chấn tử) - Dùng làm Dữ liệu Đo đạc huấn luyện PINN
vla_depths_swellex96 = np.array([
    94.125, 99.755, 105.38, 111.00, 116.62, 122.25, 127.88,
    139.12, 144.74, 150.38, 155.99, 161.62, 167.26, 172.88,
    178.49, 184.12, 189.76, 195.38, 200.99, 206.62, 212.25
])
num_elements_sparse = len(vla_depths_swellex96)

# Khởi tạo đối tượng hình học
s = Source(source_depths)
domain = Dom(field_ranges_km, vla_depths_full)
pos = Pos(s, domain)

# Gán giá trị vào cấu trúc pos
pos.s.depth = source_depths
pos.r.depth = vla_depths_full
pos.r.range = field_ranges_km

if __name__ == '__main__':
    print("Chương trình chạy thành công!")
    print(f"z1_bottom: {z1_bottom}")
    print(f"Source depth: {pos.s.depth}")
    print(f"Number of field depths: {len(pos.r.depth)}")
    print(f"Number of field ranges: {len(pos.r.range)}")
