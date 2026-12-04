# -*- coding: utf-8 -*-
"""
s_plot_sim_multi.py  (v3) — Two-source resolution figure on the digital twin
(replaces Fig. 7 of the original manuscript; response to R3.3).
(a) resolution probability 𝒫_res versus range separation; (b) versus depth separation —
over 300 random positions of the source pair (domain of Table 4), one noise realization per position. PINN: mean over 3 seeds, band = ± SD over seeds.
Numbers and definitions: s_sim_multi_summary.py (peaks searched by simulation/h_twin_multi.py). Figure standard: ieee_style.py.
v2: the figure shows only the six libraries of the revised Table 7 and of the new resolution table —
the SIREN-PINN curve at the common weight 10^8 is dropped; legend names and order follow the tables (KRAKEN on the search grid,
linear interpolation from the label grid, KRAKEN at the label nodes, three PINNs with individually chosen weights); short names as in Fig. 4
("KRAKEN, nodes", "Interpolation"); the weight of each network is given in the caption and in the table, not in the legend.
Numbers unchanged with respect to v1.
v3: the old panel (a) (per-source 𝒫₃ versus K — duplicates the revised Table 7) is dropped, the figure has two panels;
the resolution probability is written 𝒫_res (calligraphic P, as 𝒫ⱼ and 𝒫_exp).
Note: S.main() recomputes from simulation/results_multi and rewrites (same content) analysis/result_sim_multi.txt
and two LaTeX table drafts in analysis/. Submission figures must be exported on a machine with the Arial font.
  python -X utf8 -u s_plot_sim_multi.py
Ra: figures/output/V-fig_sim_multi.{png,svg,pdf}
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from ieee_style import apply_ieee_style, finalize_legend_top, save_all, OE_TEXTWIDTH, METHOD_COLORS, GRID_ALPHA
import s_sim_multi_summary as S

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
OUT = os.path.join(HERE, "figures", "output", "V-fig_sim_multi")
# The six libraries of the revised Table 7 and of the new resolution table, in the row order of the two tables (key, legend label, colour, line style, marker, line width)
STY = [("kraken_truth", "KRAKEN, search grid", "#000000", (0, (4, 2)), "s", 1.0),
       ("interp", "Interpolation", "#000000", "-", "x", 0.9),
       ("kraken_coarse", "KRAKEN, nodes", METHOD_COLORS["baseline"], "-", "v", 1.2),
       ("ocean", "OceanPINN", METHOD_COLORS["reference"], "-.", "^", 1.2),
       ("siren", "SIREN-PINN", METHOD_COLORS["third"], "--", "D", 1.2),
       ("wni", "WNI-PINN", METHOD_COLORS["proposed"], "-", "o", 1.4)]
LEGEND_NCOL = 6                       # six entries in one row; set to 3 for two rows
FIG_H = 2.7                           # figure height (in), two horizontal panels

T, proto, D, ACC, RES, D50, RR, RR50 = S.main()
apply_ieee_style()
fig, axes = plt.subplots(1, 2, figsize=(OE_TEXTWIDTH, FIG_H))
mk = dict(ms=3.8, mec="white", mew=0.5)
for key, lab, col, ls, m, lw in STY:
    if key not in ACC:
        continue
    kw = dict(color=col, ls=ls, lw=lw, marker=m, **(mk if m != "x" else dict(ms=4.0, mew=0.9)))
    for ax, axn in ((axes[0], "R"), (axes[1], "Z")):
        x = np.concatenate([[0], proto["res_dr" if axn == "R" else "res_dz"]])
        p = 100 * RR[key][axn].mean(2)                                                # (seed, level): rate over 300 random positions
        y, sd = np.concatenate([[0], p.mean(0)]), np.concatenate([[0], p.std(0, ddof=1) if p.shape[0] > 1 else 0 * p[0]])
        ax.plot(x, y, **kw)
        if p.shape[0] > 1:
            ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.15, lw=0)
for ax, title, xl, xm in ((axes[0], "(a) Range resolution", r"Range separation $\delta_R$ (m)", 255), (axes[1], "(b) Depth resolution", r"Depth separation $\delta_z$ (m)", 51)):
    ax.axhline(50, color="#666666", ls=":", lw=0.9, zorder=1)
    ax.set_xlim(0, xm); ax.set_ylim(0, 104); ax.set_title(title); ax.set_xlabel(xl)
axes[0].set_ylabel(r"$\mathcal{P}_{\mathrm{res}}$ (%)")
for ax in axes:
    ax.grid(alpha=GRID_ALPHA)
handles = [Line2D([0], [0], color=c, ls=l, lw=w, marker=m, label=lab, **(mk if m != "x" else dict(ms=4.0, mew=0.9))) for k, lab, c, l, m, w in STY if k in ACC]
finalize_legend_top(fig, list(axes), handles, ncol=LEGEND_NCOL, rect_top=0.83 if LEGEND_NCOL < 6 else 0.89)
save_all(fig, OUT)
