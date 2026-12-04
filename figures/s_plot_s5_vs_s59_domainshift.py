"""
==============================================================================
  S5 vs S59 — BASIS FOR THE CROSS-EVENT TEST SCENARIO (train S5 → test S59)
==============================================================================
ONE single figure, IEEE two-column width (7.16 in), 3 panels IN ONE ROW:

  (a) Sound-speed profile (SSP c(z)) S5 vs S59 — whole water column 0–216.5 m,
      with the two source depths zs = 9 m and zs = 54 m marked.
  (b) Track of the towing ship (source) & receiving array within 0–3.5 km — plan view
      East–North relative to the VLA; only the pass entering the ≤3.5 km window containing the CPA.
  (c) Source–VLA range versus time — ONLY the ≤3.5 km segment, with the CPA as the
      time origin (t = 0 at the CPA) → the two curves meet at the CPA time.

DATA SOURCES (SWellEx-96 experiment, publicly available):
  - SSP        : a_environment_S5.py / a_environment_S59.py  (z_water, c_water)
  - GPS track  : dataset_Swellex-96_exp/S{5,59} event/RangeEventS*/EventS*.txt
  - Range–time : .../RangeEventS*/SproulToVLA.S{5,59}.txt  (Duration, Range)
  - VLA        : Array Parameters → 32d40.254'N, 117d21.620'W

Output: figures/output/V-fig_s5_vs_s59_domainshift.{png,svg,pdf}
==============================================================================
"""
import os
import re
import logging
import warnings
warnings.filterwarnings("ignore", message=".*tight_layout.*")
import numpy as np
import matplotlib
# ── Showing the figure in the Plot view (SciView) of PyCharm ──────────────────────
#   SHOW_PLOT = True : show the figure in PyCharm (default GUI backend)
#                      → requires "Show plots in tool window" (Settings > Tools >
#                        Python Plots / Scientific) to show it in the Plot view.
#   SHOW_PLOT = False: headless run (forces Agg) — only saves files, no window.
SHOW_PLOT = True
if not SHOW_PLOT:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

# Uses the COMMON standard of the project instead of a local copy. The old copy lacked two
# things, so the figure had two publication defects: save_all() did not export a PDF, and
# apply_ieee_style() did not set pdf.fonttype=42 / svg.fonttype='none', so the text
# in the SVG was vectorized into paths (0 <text> tags, 156 <path>).
from ieee_style import apply_ieee_style as _apply_ieee_style_shared
from ieee_style import save_all as _save_all_shared

# ============================================================================
# 0. IEEE FIGURE STANDARD (from ieee_style.py)
# ============================================================================
COL2_W = 7.16   # full text width IEEE (in)

# EVENT colour pair. #2166ac is METHOD_COLORS['proposed'], the identifying colour
# of WNI-PINN in the localization figures, so the same blue
# would carry two meanings in the paper. A neutral–hue pair is used instead:
# dark grey (reference event S5) vs red (new event S59) — no colour of the
# method palette, and different in both hue and lightness, so it remains clear in black and white.
EVENT_STYLE = {
    "S5":  dict(color="#404040", ls="-",  marker="o",
                label="S5"),
    "S59": dict(color="#b2182b", ls="--", marker="s",
                label="S59"),
}


def apply_ieee_style():
    """Common two-column standard, plus a few adjustments for this narrow 3-panel figure."""
    _apply_ieee_style_shared(columns=2)
    plt.rcParams.update({
        "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 8.5,
    })


def save_all(fig, path_stem):
    os.makedirs(os.path.dirname(path_stem), exist_ok=True)
    _save_all_shared(fig, path_stem, pdf=True)      # PNG 600 dpi + SVG + PDF
    print(f"[OK] saved: {os.path.basename(path_stem)}.png / .svg / .pdf")


# ============================================================================
# 1. DATA READING
# ============================================================================
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
EXP_DIR = os.path.join(HERE, "experimental", "dataset_Swellex-96_exp")

# VLA (receiving array, fixed) — 32d40.254'N, 117d21.620'W
VLA_LAT = 32 + 40.254 / 60.0
VLA_LON = -(117 + 21.620 / 60.0)
KM_PER_DEG = 60.0 * 1.852          # 1 degree of latitude = 60' × 1.852 km/'
COSLAT = np.cos(np.radians(VLA_LAT))
R_WIN = 3.5                         # range window of interest (km)


def parse_env_ssp(env_path):
    """Extracts z_water, c_water (water column) from a_environment_S*.py WITHOUT importing
    (avoids the pyat/KRAKEN dependency) — reads the literal np.array([...]) directly."""
    txt = open(env_path, encoding="utf-8").read()

    def grab(name):
        m = re.search(r"\b" + name + r"\s*=\s*np\.array\(\[(.*?)\]\)", txt, re.S)
        if m is None:
            raise ValueError(f"{name} not found in {env_path}")
        nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", m.group(1))
        return np.array([float(x) for x in nums])

    return grab("z_water"), grab("c_water")


def parse_gps_track(txt_path):
    """EventS*.txt → decimal (lat, lon). Data line:
    Jday HH MM lat_deg lat_min lon_deg lon_min  (lon is W → negative)."""
    lats, lons = [], []
    for line in open(txt_path, encoding="utf-8", errors="ignore"):
        tok = line.split()
        if len(tok) < 7:
            continue
        try:
            vals = [float(t) for t in tok[:7]]
        except ValueError:
            continue                       # header
        _, _, _, lat_d, lat_m, lon_d, lon_m = vals
        lats.append(lat_d + lat_m / 60.0)
        lons.append(-(lon_d + lon_m / 60.0))
    return np.array(lats), np.array(lons)


def parse_range_time(txt_path):
    """SproulToVLA.S*.txt → (duration_min, range_km). Columns: Jday Time Dur Range."""
    dur, rng = [], []
    for line in open(txt_path, encoding="utf-8", errors="ignore"):
        tok = line.split()
        if len(tok) < 4:
            continue
        try:
            d = float(tok[2]); r = float(tok[3])
        except ValueError:
            continue                       # header
        dur.append(d); rng.append(r)
    return np.array(dur), np.array(rng)


def latlon_to_en_km(lat, lon):
    north = (lat - VLA_LAT) * KM_PER_DEG
    east = (lon - VLA_LON) * KM_PER_DEG * COSLAT
    return east, north


def cpa_window_slice(rng, r_win=R_WIN):
    """Slice (i0, i1) of the CONTINUOUS segment range<=r_win CONTAINING the CPA — i.e. the pass
    entering the window, through the CPA, until the 3.5 km edge is first reached (excluding segments that go
    beyond 3.5 km and come back)."""
    inside = rng <= r_win
    icpa = int(np.argmin(rng))
    i0 = icpa
    while i0 - 1 >= 0 and inside[i0 - 1]:
        i0 -= 1
    i1 = icpa
    while i1 + 1 < len(rng) and inside[i1 + 1]:
        i1 += 1
    return i0, i1 + 1                       # slice end-exclusive


# --- SSP ---
z_s5,  c_s5 = parse_env_ssp(os.path.join(HERE, "experimental", "a_environment_S5.py"))
z_s59, c_s59 = parse_env_ssp(os.path.join(HERE, "experimental", "a_environment_S59.py"))

# --- GPS track of the towing ship (source) → East/North km + CPA window slice ---
gps_files = {
    "S5":  os.path.join(EXP_DIR, "S5 event",  "RangeEventS5",  "EventS5.txt"),
    "S59": os.path.join(EXP_DIR, "S59 event", "RangeEventS59", "EventS59.txt"),
}
trk = {}
for ev, fp in gps_files.items():
    la, lo = parse_gps_track(fp)
    e, n = latlon_to_en_km(la, lo)
    rng = np.hypot(e, n)
    i0, i1 = cpa_window_slice(rng)
    trk[ev] = dict(e=e, n=n, rng=rng, i0=i0, i1=i1)
    print(f"[{ev}] map : CPA={rng.min():.3f} km | window<=3.5km idx[{i0}:{i1}] "
          f"({i1 - i0} points)")

# --- Range–time (standard shallow source) → ≤3.5 km slice + CPA origin ---
rt_files = {
    "S5":  os.path.join(EXP_DIR, "S5 event",  "RangeEventS5",  "SproulToVLA.S5.txt"),
    "S59": os.path.join(EXP_DIR, "S59 event", "RangeEventS59", "SproulToVLA.S59.txt"),
}
rt = {}
for ev, fp in rt_files.items():
    d, r = parse_range_time(fp)
    i0, i1 = cpa_window_slice(r)
    icpa = int(np.argmin(r))
    t_rel = d - d[icpa]                     # time origin at the CPA
    rt[ev] = dict(t=t_rel, rng=r, i0=i0, i1=i1, r_cpa=float(r[icpa]))
    print(f"[{ev}] r-t : CPA {r[icpa]:.3f} km | segment<=3.5km t_rel "
          f"{t_rel[i0]:+.0f}..{t_rel[i1 - 1]:+.0f} min")

# ============================================================================
# 2. PLOTTING — ONE FIGURE, 3 PANELS IN ONE ROW  (a | b | c)
# ============================================================================
apply_ieee_style()
# fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(COL2_W, 3.05))
fig, (axA, axB, axC) = plt.subplots(
    1, 3, figsize=(COL2_W, 3.05),
    gridspec_kw={"width_ratios": [0.7, 1.30, 1.8]})   # [a, b, c]: b fixed (1.30),
#                                                       part of a moved to c; total = 4.0 so
#                                                       the overall frame is unchanged
fig.subplots_adjust(wspace=0.38)

# ---- Panel (a): SSP --------------------------------------------------------
Z_BOTTOM = 216.5
for ev, z, c in (("S5", z_s5, c_s5), ("S59", z_s59, c_s59)):
    m = z <= Z_BOTTOM + 1e-6
    st = EVENT_STYLE[ev]
    axA.plot(c[m], z[m], color=st["color"], ls=st["ls"], lw=1.4)

# for zs, tag in ((9.0, r"$z_s$=9 m"), (54.0, r"$z_s$=54 m")):
#     axA.axhline(zs, color="0.55", ls=":", lw=0.8, zorder=1)
#     axA.text(1488, zs + 2.5, tag, va="top", ha="left", fontsize=6.4, color="0.4")

c9_s5 = float(np.interp(9.0, z_s5, c_s5))
c9_s59 = float(np.interp(9.0, z_s59, c_s59))
# axA.annotate(rf"$\Delta c \approx$ {c9_s59 - c9_s5:+.1f} m/s" "\n@ 9 m",
#              xy=(0.5 * (c9_s5 + c9_s59), 9.0), xytext=(1496, 72),
#              fontsize=6.5, color="0.15", va="center", ha="left",
#              arrowprops=dict(arrowstyle="->", lw=0.7, color="0.4"))

axA.set_ylim(Z_BOTTOM, 0)
axA.set_xlim(1486, 1524)
axA.set_xticks([1490, 1520])   # narrow panel a → 2 ticks so that the labels do not overlap
axA.set_xlabel("Sound speed  $c$ (m/s)")
axA.set_ylabel("Depth  $z$ (m)")
axA.set_title("(a) Sound-speed profile")   # 3 parallel titles of 2–3 words;
                                          # details (0–3.5 km, CPA-aligned)
                                          # moved to the caption
axA.grid(True, alpha=0.3, lw=0.6)

# ---- Panel (b): plan view — only the pass entering the 0–3.5 km window ----------
for rr in (1.0, 2.0, 3.0):
    axB.add_patch(Circle((0, 0), rr, fill=False, ec="0.78", ls=":", lw=0.6, zorder=1))
axB.add_patch(Circle((0, 0), R_WIN, fill=False, ec="0.4", ls="--", lw=1.0, zorder=2))
axB.text(-2.0, -2.0, "3.5 km", color="0.45", fontsize=6.2, va="center", ha="center")

for ev in ("S5", "S59"):
    st = EVENT_STYLE[ev]
    d = trk[ev]
    e, n, rng, i0, i1 = d["e"], d["n"], d["rng"], d["i0"], d["i1"]
    es, ns = e[i0:i1], n[i0:i1]
    axB.plot(es, ns, color=st["color"], ls=st["ls"], lw=1.9, zorder=5,
             solid_capstyle="round")
    axB.plot(es[0], ns[0], marker=st["marker"], color=st["color"], ms=4.5,
             markeredgecolor="white", markeredgewidth=0.5, zorder=6)
    icpa = int(np.argmin(rng))
    axB.plot(e[icpa], n[icpa], marker="*", color=st["color"], ms=10,
             markeredgecolor="white", markeredgewidth=0.6, zorder=7)
    # 2 direction ARROWS per event: one on the SOUTH segment (before the CPA), one on the NORTH segment
    # (after the CPA). Triangle rotated along the direction of motion + white edge for visibility.
    # → adjust the positions with a tuple of 2 fractions (0 = start of the south segment, 1 = end of the north segment).
    # for _afrac in {"S5": (0.15, 0.7), "S59": (0.15, 0.7)}[ev]:
    #     k = int(np.clip(i0 + _afrac * (i1 - i0), i0 + 1, i1 - 2))
    #     _ang = np.degrees(np.arctan2(n[k + 1] - n[k - 1], e[k + 1] - e[k - 1])) - 90.0
    #     axB.plot(e[k], n[k], marker=(3, 0, _ang), color=st["color"], ms=9,
    #              markeredgecolor="white", markeredgewidth=1.1, zorder=9)

    _afrac = {"S5": 0.15, "S59": 0.15}[ev]
    k = int(np.clip(i0 + _afrac * (i1 - i0), i0 + 1, i1 - 2))
    _ang = np.degrees(np.arctan2(n[k + 1] - n[k - 1], e[k + 1] - e[k - 1])) - 90.0
    axB.plot(e[k], n[k], marker=(3, 0, _ang), color=st["color"], ms=9,
             markeredgecolor="white", markeredgewidth=1.1, zorder=9)

axB.plot(0, 0, marker="v", color="black", ms=7.5, markeredgecolor="white",
         markeredgewidth=0.6, zorder=8)
axB.text(-0.28, 0.15, "VLA", fontsize=6.6, va="bottom", ha="right",
         color="black", fontweight="bold")

# "datalim": keeps the axes filling the row height (as high as panels a & c); the data
# limits expand so that the range circles stay ROUND (no distortion). The short axis is widened.
axB.set_aspect("equal", adjustable="datalim")
axB.set_xlim(-3.9, 3.9)
axB.set_ylim(-3.9, 3.9)
axB.set_xticks([-3, 0, 3])
axB.set_yticks([-3, 0, 3])
axB.set_xlabel("East of VLA (km)")
axB.set_ylabel("North of VLA (km)")
axB.set_title("(b) Tow track")
axB.grid(True, alpha=0.3, lw=0.6)

# ---- Panel (c): range–time, ≤3.5 km only, CPA as the time origin ---------
axC.axhline(R_WIN, color="0.45", ls="--", lw=1.0, zorder=1)
axC.axvline(0.0, color="0.6", ls=":", lw=0.9, zorder=1)

t_all = []
for ev in ("S5", "S59"):
    st = EVENT_STYLE[ev]
    o = rt[ev]
    i0, i1 = o["i0"], o["i1"]
    ts, rs = o["t"][i0:i1], o["rng"][i0:i1]
    t_all.append(ts)
    axC.plot(ts, rs, color=st["color"], ls=st["ls"], lw=1.8, zorder=4)
    axC.plot(0.0, o["r_cpa"], marker="*", color=st["color"], ms=10,
             markeredgecolor="white", markeredgewidth=0.6, zorder=6)

t_all = np.concatenate(t_all)
axC.text(t_all.min() + 1.5, R_WIN - 0.06, "3.5 km", fontsize=6.4, color="0.45",
         va="top", ha="left")
axC.text(0.0, 0.60, f"CPA  {rt['S5']['r_cpa']:.2f} / {rt['S59']['r_cpa']:.2f} km",
         fontsize=6.4, color="0.2", ha="center", va="bottom",
         bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.4))
axC.set_xlim(t_all.min() - 2, t_all.max() + 2)
axC.set_ylim(0.5, 3.75)
axC.set_xlabel("Time relative to CPA (min)")
axC.set_ylabel("Range  $R$ (km)")
axC.set_title("(c) Range vs. time")
axC.grid(True, alpha=0.3, lw=0.6)

# ---- COMMON legend anchored above the panel row (S5, S59, VLA, CPA) -------------
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
top = max(a.get_tightbbox(r).transformed(inv).y1 for a in (axA, axB, axC))
leg_handles = [
    Line2D([0], [0], color=EVENT_STYLE["S5"]["color"], ls=EVENT_STYLE["S5"]["ls"],
           lw=2.0, label=EVENT_STYLE["S5"]["label"]),
    Line2D([0], [0], color=EVENT_STYLE["S59"]["color"], ls=EVENT_STYLE["S59"]["ls"],
           lw=2.0, label=EVENT_STYLE["S59"]["label"]),
    Line2D([0], [0], marker="v", color="black", ls="none", ms=7,
           markeredgecolor="white", label="VLA"),
    Line2D([0], [0], marker="*", color="0.4", ls="none", ms=10,
           markeredgecolor="white", label="CPA"),
]
fig.legend(handles=leg_handles, ncol=4, loc="lower center",
           bbox_to_anchor=(0.5, top + 0.005), frameon=False,
           columnspacing=1.4, handlelength=1.6, handletextpad=0.4)

stem = os.path.join(HERE, "figures", "output", "VI-fig_s5_vs_s59_domainshift")
save_all(fig, stem)
plt.close(fig)
if SHOW_PLOT:               # the Plot view does not use bbox tight → show the saved image again
    import matplotlib.image as _mpimg
    _img = _mpimg.imread(stem + ".png")
    _h, _w = _img.shape[:2]
    plt.figure(figsize=(COL2_W, COL2_W * _h / _w))
    plt.imshow(_img); plt.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.show()             # ← shows the figure (exactly as the file) in the Plot view / SciView
print("[DONE]")
