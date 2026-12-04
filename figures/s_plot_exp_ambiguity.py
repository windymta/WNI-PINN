# -*- coding: utf-8 -*-
"""
s_plot_exp_ambiguity.py — New figure for comment 3.5 (Reviewer #3): range–depth ambiguity surfaces of MF-MUSIC on the measured data.
Columns: four representative cases (T1 success, T1 large error, T2 success, T2 large error), chosen by the fixed rule of
analysis/audit_exp_ambiguity.py. Rows 1–4: ambiguity surfaces of KRAKEN, OceanPINN, SIREN-PINN, WNI-PINN (seed 42) on the same search grid,
each surface normalized by its own maximum (dB), same colour scale; circle = true source position, cross = estimated peak. The depth axis
is logarithmic (the search grid is still uniform over 5–215 m): the source is at 9 m, and on a linear axis the main lobe is squeezed against the top edge.
Row 5: range cuts at the labeled source depth (9 m) of the five replicas (including the interpolation from the labels), zoomed around the true range;
grey band = ±55 m tolerance, dotted horizontal line = −3 dB level.
Data: analysis/exp_ambiguity.npz (produced by audit_exp_ambiguity.py). This script recomputes nothing.
Output: figures/output/V-fig_exp_ambiguity.{png,svg,pdf}. Figure standard: ieee_style.py (printed font size ≥ 7 pt; submission figures must be rendered on a machine with Arial).
  python -u s_plot_exp_ambiguity.py
"""
import os, sys
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from ieee_style import apply_ieee_style, save_all, OE_TEXTWIDTH, METHOD_COLORS, GRID_ALPHA

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
NPZ = os.path.join(HERE, "analysis", "exp_ambiguity.npz")
OUT = os.path.join(HERE, "figures", "output", "V-fig_exp_ambiguity")
if len(sys.argv) > 1: NPZ = sys.argv[1]
if len(sys.argv) > 2: OUT = sys.argv[2]
VMIN = -10.0                                                               # common colour scale (dB relative to the maximum of each surface)
HALF_KM = 0.45                                                             # half width of the zoom window in the cut row
PRINT_TICK, PRINT_LABEL, PRINT_TITLE = 7.5, 8.0, 8.5                       # printed font sizes (pt)
FIGSIZE = (OE_TEXTWIDTH, 6.5)
Z_TICKS = [5, 10, 20, 50, 100, 200]                                        # logarithmic depth axis: the source is at 9 m, close to the surface, so a linear axis squeezes the main lobe against the top edge
ROWS = {"kraken": "KRAKEN", "ocean_42": "OceanPINN", "siren_42": "SIREN-PINN", "wni_42": "WNI-PINN"}
CUT_STY = {"kraken": ("KRAKEN", METHOD_COLORS["baseline"], "-", 1.3), "interp": ("Interpolation", "#000000", ":", 1.1),
           "ocean_42": ("OceanPINN", METHOD_COLORS["reference"], "-.", 1.2), "siren_42": ("SIREN-PINN", METHOD_COLORS["third"], "--", 1.2),
           "wni_42": ("WNI-PINN", METHOD_COLORS["proposed"], "-", 1.4)}
KIND = {"success": "success", "error": "large error"}

Z = np.load(NPZ)
rg, zg = Z["rg_m"] / 1000.0, Z["zg_m"]; show, cuts = [str(x) for x in Z["show"]], [str(x) for x in Z["cuts"]]
S, PK, C = Z["surf"], Z["surf_peak"], Z["cut"]; zs, tol_r = float(Z["zs_true"]), float(Z["tol_r"]) / 1000.0
tests, kinds, rtrue = [str(x) for x in Z["case_test"]], [str(x) for x in Z["case_kind"]], Z["case_r_true"] / 1000.0
nc = len(tests); assert S.shape[:2] == (nc, len(show)) and C.shape[:2] == (nc, len(cuts))

apply_ieee_style()
plt.rcParams.update({"font.size": PRINT_LABEL, "axes.labelsize": PRINT_LABEL, "axes.titlesize": PRINT_TITLE, "xtick.labelsize": PRINT_TICK, "ytick.labelsize": PRINT_TICK,
                     "legend.fontsize": PRINT_LABEL})
fig = plt.figure(figsize=FIGSIZE, layout="constrained")
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.04)
gs = fig.add_gridspec(len(show) + 1, nc, height_ratios=[1.0] * len(show) + [1.15])
halo = [pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()]
tag = "abcdefgh"; ax0 = None; axes = np.empty((len(show) + 1, nc), object)
for c in range(nc):
    for k, rid in enumerate(show):
        ax = fig.add_subplot(gs[k, c], sharex=ax0, sharey=ax0); ax0 = ax0 or ax; axes[k, c] = ax
        im = ax.pcolormesh(rg, zg, 10 * np.log10(np.maximum(S[c, k], 1e-12)), shading="gouraud", cmap="viridis", vmin=VMIN, vmax=0, rasterized=True)
        ax.plot([rtrue[c]], [zs], ls="none", marker="o", ms=7.0, mfc="none", mec="black", mew=1.0, path_effects=halo, zorder=4, clip_on=False)
        ax.plot([PK[c, k, 0] / 1000.0], [PK[c, k, 1]], ls="none", marker="x", ms=4.5, mec="#d7191c", mew=1.3, path_effects=halo, zorder=5, clip_on=False)
        ax.tick_params(labelbottom=(k == len(show) - 1), labelleft=(c == 0))
        if k == 0: ax.set_title(f"({tag[c]}) {tests[c]}, {KIND[kinds[c]]}")
        if c == 0: ax.set_ylabel(f"{ROWS[rid]}\n$z_s$ (m)")
        if k == len(show) - 1: ax.set_xlabel("Range (km)")
    ax = fig.add_subplot(gs[len(show), c]); axes[len(show), c] = ax
    half = max(HALF_KM, float(np.max(np.abs(Z["cut_peak"][c] / 1000.0 - rtrue[c]))) + 0.10)
    ax.axvspan(rtrue[c] - tol_r, rtrue[c] + tol_r, color="#bbbbbb", alpha=0.45, lw=0, zorder=0)
    ax.axhline(-3.0, color="#666666", ls=":", lw=0.8, zorder=1)
    for k, rid in enumerate(cuts):
        name, col, ls, lw = CUT_STY[rid]
        ax.plot(rg, 10 * np.log10(np.maximum(C[c, k], 1e-12)), color=col, ls=ls, lw=lw, zorder=3 + k)
    ax.set_xlim(max(rg[0], rtrue[c] - half), min(rg[-1], rtrue[c] + half)); ax.set_ylim(-8.0, 0.4); ax.set_yticks([-8, -6, -4, -2, 0])
    ax.grid(alpha=GRID_ALPHA); ax.tick_params(labelleft=(c == 0)); ax.set_xlabel("Range (km)")
    if c == 0: ax.set_ylabel("Cut at $z_s$ = 9 m\n(dB)")
axes[0, 0].set_yscale("log"); axes[0, 0].set_ylim(zg[-1], zg[0]); axes[0, 0].set_xlim(rg[0], rg[-1])
axes[0, 0].yaxis.set_major_locator(matplotlib.ticker.FixedLocator(Z_TICKS)); axes[0, 0].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
axes[0, 0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); axes[0, 0].set_xticks([1, 2, 3])
fig.colorbar(im, ax=list(axes[:len(show), :].ravel()), orientation="vertical", fraction=0.018, pad=0.012, aspect=45, extend="min").set_label("MF-MUSIC spectrum (dB re maximum)")
h1 = [Line2D([0], [0], ls="none", marker="o", ms=7, mfc="none", mec="black", mew=1.1, label="True source position"),
      Line2D([0], [0], ls="none", marker="x", ms=5.5, mec="#d7191c", mew=1.4, label="Estimated peak")]
h2 = [Line2D([0], [0], color=CUT_STY[r][1], ls=CUT_STY[r][2], lw=CUT_STY[r][3], label=CUT_STY[r][0]) for r in cuts]
fig.legend(handles=h1 + h2, ncol=len(h1) + len(h2), loc="outside upper center", frameon=False, borderpad=0.15, columnspacing=1.0, handlelength=1.6, handletextpad=0.4)
plt.rcParams["savefig.dpi"] = 300                                         # resolution of the surfaces (rasterized colour mesh) in the svg/pdf files; png is always 600 dpi
os.makedirs(os.path.dirname(OUT), exist_ok=True)
save_all(fig, OUT)
print(f"[*] {OUT}.png / .svg / .pdf")
