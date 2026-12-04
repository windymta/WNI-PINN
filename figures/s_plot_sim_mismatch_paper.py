# -*- coding: utf-8 -*-
"""
s_plot_sim_mismatch_paper.py  (v2) — Figure of the sound-speed profiles of the controlled environmental-mismatch
study (new Section 4.x; comment 2.6 of Reviewer #2).

Experiment (analysis/audit_sim_ssp_sediment_mismatch.py, water-column sweep): all replica libraries are those of Table 6
(environment a); the array data are generated with KRAKEN in environment b with c_b(z) = c_a(z)·(1 + p) at every depth of the water column,
p = −3 … +3 %.
Figure (one panel, one Ocean Engineering column wide): the seven sound-speed profiles of the water column; thick black line = environment a
(p = 0); p < 0 in blue, p > 0 in red, darker further from 0.
v2: only the sound-speed profiles are plotted — the two 𝒫₃ result panels and the sediment layer of v1 are dropped;
colour instead of black/grey.

Palette: ColorBrewer RdBu (diverging, 8 classes, the two lightest middle classes dropped) — a diverging palette common in journals,
distinguishable for red–green colour-blind readers; in black-and-white print the legend labels still distinguish the lines.
Data read directly from the repository files (nothing typed by hand):
  simulation/a_twin_environment.py — sound-speed profile of environment a (SSP 'sim') and water depth
  analysis/sim_ssp_sediment_mismatch/points_s1126.npz — the p levels of the study (design["pct"])
Output: figures/output/V-fig_sim_mismatch.{png,svg,pdf}. Figure standard: ieee_style.py (printed font size ≥ 7 pt).
Submission figures must be exported on a machine with the Arial font.

  python -u s_plot_sim_mismatch_paper.py
"""
import json
import os
import sys
import numpy as np
import matplotlib

SHOW_PLOT = False          # True: reopen the saved PNG (PyCharm Plot view); False: only save the files (Agg backend)
if not SHOW_PLOT:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from ieee_style import apply_ieee_style, save_all, OE_TEXTWIDTH, GRID_ALPHA

# ================== OPTIONS ==================
FIG_H = 2.55                 # inch; figure width = one Ocean Engineering column (not shrunk by the layout)
C_XLIM = (1435.0, 1625.0)    # sound-speed axis, m/s (the right part leaves room for the legend)
# ColorBrewer RdBu (8 classes): blue for p < 0, red for p > 0; the two lightest middle classes are not used because they are hard to see on white
COLOR_BY_P = {-3: "#2166ac", -2: "#4393c3", -1: "#92c5de", 0: "#000000", 1: "#f4a582", 2: "#d6604d", 3: "#b2182b"}
LW_A, LW_B = 1.6, 1.2        # line widths: environment a / environments b
# ==============================================

# Ocean Engineering (cas-dc): \textwidth = 494.509 pt, \columnsep = 18 pt  →  one column = 238.25 pt = 3.297 in
OE_COLWIDTH = (OE_TEXTWIDTH * 72.27 - 18.0) / 2.0 / 72.27

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
NPZ = os.path.join(BASE, "analysis", "sim_ssp_sediment_mismatch", "points_s1126.npz")
OUT = os.path.join(BASE, "figures", "output", "V-fig_sim_mismatch")
sys.path.insert(0, os.path.join(BASE, "simulation"))
import a_twin_environment as A          # noqa: E402


def minus(p):
    """Label with a proper minus sign (U+2212) and an explicit plus sign; 0 without a sign."""
    return "0" if p == 0 else f"{p:+d}".replace("-", "−")


def main():
    apply_ieee_style(columns=1)
    pct = [int(p) for p in json.loads(str(np.load(NPZ, allow_pickle=True)["design"]))["pct"]]
    assert set(pct) <= set(COLOR_BY_P), f"missing colour for level p: {sorted(set(pct) - set(COLOR_BY_P))}"
    zw, cw = A.SSP["sim"]
    depth = float(A.NOMINAL["depth"])
    assert abs(zw[-1] - depth) < 1e-6

    fig, ax = plt.subplots(figsize=(OE_COLWIDTH, FIG_H))
    for p in pct:
        ax.plot(cw * (1 + p / 100.0), zw, color=COLOR_BY_P[p], lw=LW_A if p == 0 else LW_B, zorder=4 if p == 0 else 3,
                solid_capstyle="butt")
    ax.set_xlim(*C_XLIM)
    ax.set_ylim(depth, 0.0)
    ax.xaxis.set_major_locator(MultipleLocator(50.0))
    ax.yaxis.set_major_locator(MultipleLocator(50.0))
    ax.set_xlabel("Sound speed (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.grid(alpha=GRID_ALPHA, lw=0.5)
    ax.tick_params(direction="out", length=2.5, width=0.6)
    handles = [Line2D([], [], color=COLOR_BY_P[p], lw=LW_A if p == 0 else LW_B,
                      label=(minus(p) + "%") if p else "0 (nominal)") for p in pct]
    ax.legend(handles=handles, title=r"$p$", loc="center right", frameon=False, handlelength=1.6, handletextpad=0.5,
              labelspacing=0.35, borderaxespad=0.3)
    fig.tight_layout(pad=0.3)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    save_all(fig, OUT, pdf=True, box_w=OE_COLWIDTH)
    plt.close(fig)

    print(f"[*] {OUT}.png / .svg / .pdf")
    print(f"    environment a: {len(zw)} points, 0–{depth:g} m, c = {cw.min():.2f}–{cw.max():.2f} m/s (surface {cw[0]:.2f}, bottom {cw[-1]:.2f})")
    for p in pct:
        print(f"    p = {p:+d} %: surface {cw[0] * (1 + p / 100.0):7.1f} m/s, bottom {cw[-1] * (1 + p / 100.0):7.1f} m/s, "
              f"shift {cw.min() * p / 100.0:+5.1f} … {cw.max() * p / 100.0:+5.1f} m/s   colour {COLOR_BY_P[p]}")
    if SHOW_PLOT:                                  # shows exactly the saved PNG (matches the exported file)
        import matplotlib.image as mpimg
        img = mpimg.imread(OUT + ".png")
        h, w = img.shape[:2]
        plt.figure(figsize=(OE_COLWIDTH, OE_COLWIDTH * h / w))
        plt.imshow(img)
        plt.axis("off")
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.show()


if __name__ == "__main__":
    main()
