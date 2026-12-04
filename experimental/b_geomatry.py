# -------------------------
# Geomatry
# -------------------------
import numpy as np
import sys
import os
import platform

# ---------------------------------------------------------
# AUTOMATIC ENVIRONMENT ROUTING BY OPERATING SYSTEM
# ---------------------------------------------------------
# pyat/ is searched for in the current folder (as in the original layout), next to this file, and then in the
# parent folder, so that the script can be run from any folder.
_here_pyat = os.path.dirname(os.path.abspath(__file__))
_PYAT = next((p for p in ("pyat", os.path.join(_here_pyat, "pyat"), os.path.join(os.path.dirname(_here_pyat), "pyat"))
              if os.path.isdir(p)), "pyat")
sys.path.insert(0, _PYAT + os.sep)

if platform.system() == 'Windows':
    bin_dir = os.path.abspath(os.path.join(_PYAT, "window_bin_at_2026_2_2"))
    EXE_EXT = ".exe"
else:  # Linux
    bin_dir = os.path.abspath(os.path.join(_PYAT, "linux_bin_at_2026_2_2"))
    EXE_EXT = ""

os.environ["PATH"] += os.pathsep + bin_dir

from pyat.env import Source, Dom, Pos
from a_environment import z1_bottom

# 1. Range grid (from 1.0 km to 3.5 km, 10 m step as in SWellEx-96)
field_ranges_km = np.arange(1.0, 3.51, 0.005)
RMax = max(field_ranges_km)

# 2. FIXED SOURCE DEPTH (the SWellEx-96 towed source at 9 m)
source_depths = np.array([9.0])

# ==========================================
# SWELLEX-96 VLA CONFIGURATION
# ==========================================

# A. Full VLA (108 elements) - used to generate the ground truth and to test MUSIC
vla_depths_full = np.arange(2.0, 217.0, 2.0)
num_elements_full = len(vla_depths_full)

# B. Sparse VLA (21 elements) - used as the measured data for PINN training
vla_depths_swellex96 = np.array([
    94.125, 99.755, 105.38, 111.00, 116.62, 122.25, 127.88,
    139.12, 144.74, 150.38, 155.99, 161.62, 167.26, 172.88,
    178.49, 184.12, 189.76, 195.38, 200.99, 206.62, 212.25
])
num_elements_sparse = len(vla_depths_swellex96)

# Create the geometry object
s = Source(source_depths)
domain = Dom(field_ranges_km, vla_depths_full)
pos = Pos(s, domain)

# Assign values to the pos structure
pos.s.depth = source_depths
pos.r.depth = vla_depths_full
pos.r.range = field_ranges_km

if __name__ == '__main__':
    print("Program finished successfully!")
    print(f"z1_bottom: {z1_bottom}")
    print(f"Source depth: {pos.s.depth}")
    print(f"Number of field depths: {len(pos.r.depth)}")
    print(f"Number of field ranges: {len(pos.r.range)}")
