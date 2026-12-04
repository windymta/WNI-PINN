# -*- coding: utf-8 -*-
"""
s_plot_sim_noise_sweep.py — Fig. 10 (Section 4.6) redrawn with the layout of the original Fig. 10:
two one-dimensional sweeps of the initialization noise amplitude, each point an independently trained model
(seed 42), three curves P1, P2, P3. Differences from the original figure:
  1. Rates are computed on the VALIDATION SET (1000 random source positions), not on the off-grid test points
     (comment 2.2 of Reviewer #2). Numbers read directly from the official file simulation/results/<reference set>__val_L100.csv
     (SNR 0 dB, L = 100, noise seed 7); models at λ_pde = 1e8, ω0 = 5.
  2. The two sweeps pass through the selected pair (s0; s1) = (1.5; 0.2): (a) s0 sweep, s1 = 0.2 fixed; (b) s1 sweep, s0 = 1.5 fixed.
  3. The "saturation" band is not drawn (the reviewer regarded this definition as a post-hoc criterion): the selected value is the maximum of
     P2 on the validation set, which coincides with the maximum of P3. Set SHOW_SATURATION = True to draw the band as in the original figure.
Grey dotted lines: analytic bounds of Section 3.2 with ω0 = 5: s0 = ω0/(d1·√3) = 0.96; s1 = √(2/d2) = 0.088.
Purple dashed lines: selected values.
Output: figures/output/V-fig_sim_noise_sweep.{png,svg,pdf}; numbers: analysis/result_sim_noise_sweep.txt (including the rates
on the test grid of the same models, for comparison only, not plotted).
Figure standard: ieee_style.py (printed font size ≥ 7 pt; submission figures must be rendered on a machine with Arial).
  python s_plot_sim_noise_sweep.py
"""
import csv, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
from ieee_style import apply_ieee_style, save_all, OE_TEXTWIDTH, MARKER_KW, GRID_ALPHA

# ================== OPTIONS ==================
SEL = (1.5, 0.2)             # selected pair (s0, s1); both sweeps pass through this pair
LAM, OMEGA0, SEED = "1e8", 5, 42
D1, D2 = 3, 256              # number of inputs of the first and second hidden layers
FIG_H = 2.9                  # inch; width = OE_TEXTWIDTH (the figure is not shrunk by the layout)
SHOW_SATURATION = False      # P2 band within SAT_TOL points of the peak, as in the original figure (off by default)
SAT_TOL = 1.0                # percentage points
SHOW_NO_NOISE = False        # horizontal P3 line without noise, (0; 0) = SIREN-PINN at the same λ (extends the y axis)
Y_STEP, Y_BOTTOM_PAD, Y_TOP = 1.0, 0.6, 100.45
GRID_STEP = {"a": 1.0, "b": 0.1}
MARGIN_X = 0.04
ANNOT_FS = 8.5               # font size of the labels in the figure, equal to the tick-label size
# Labels of the two vertical lines: dx as a fraction of the axis width (+ to the right), y as a fraction of the axis height; rot = 90 writes the text along the line
FLOOR_LABEL = {"a": dict(text="$s_0$ = 0.96", dx=-0.012, y=0.04, ha="right", rot=90),
               "b": dict(text="$s_1$ = 0.088", dx=-0.012, y=0.04, ha="right", rot=90)}
OPT_LABEL = {"a": dict(text=r"$\mathbfit{s_0}$ = 1.5", dx=+0.012, y=0.04, ha="left", rot=90, weight="bold"),
             "b": dict(text=r"$\mathbfit{s_1}$ = 0.2", dx=+0.012, y=0.04, ha="left", rot=90, weight="bold")}
LABEL_BBOX = dict(fc="white", ec="none", alpha=0.75, pad=1.0)
P_STYLE = [dict(color="#2166ac", marker="o", ls="-"),      # P1 — colour, marker and line style as in the original Fig. 10
           dict(color="#e08214", marker="o", ls="-"),      # P2
           dict(color="#b2182b", marker="o", ls="-")]      # P3
P_LABELS = [r"$\mathcal{P}_1$", r"$\mathcal{P}_2$", r"$\mathcal{P}_3$"]
OPT_COLOR, REF_GRAY, GREEN = "#762a83", "#8c8c8c", "#1a9850"
# ==============================================

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
RES = os.path.join(HERE, "simulation", "results")
TAG = "S5twin_109hz_g110x10_r23zs22e21_TsimD216.5dc+0_NsimD216.5_ch5200F_max_abs_n10626_conjP"
OUT = os.path.join(HERE, "figures", "output", "V-fig_sim_noise_sweep")
TXT = os.path.join(HERE, "analysis", "result_sim_noise_sweep.txt")
S0_FLOOR, S1_FLOOR = OMEGA0 / (D1 * np.sqrt(3.0)), np.sqrt(2.0 / D2)


def load(split):
    """{((s0, s1), subset): (P1, P2, P3) in %} of the models λ = LAM, ω0 = OMEGA0, seed SEED; (0, 0) is SIREN-PINN."""
    G = {}
    with open(os.path.join(RES, f"{TAG}__{split}_L100.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if float(r["snr_db"]) != 0.0:
                continue
            m = re.search(rf"_wni_s0([0-9p]+)_s1([0-9p]+)_lam{LAM}_w{OMEGA0}_seed{SEED}_", r["lib"])
            if m:
                key = (float(m.group(1).replace("p", ".")), float(m.group(2).replace("p", ".")))
            elif re.search(rf"_siren_s00p0_s10p00_lam{LAM}_w{OMEGA0}_seed{SEED}_", r["lib"]):
                key = (0.0, 0.0)
            else:
                continue
            G.setdefault((key, r["subset"]), tuple(100 * float(r[k]) for k in ("P1", "P2", "P3")))   # repeated runs of the same configuration: take one
    return G


def sweep(G, subset, axis):
    """axis = 0: s0 sweep with s1 = SEL[1]; axis = 1: s1 sweep with s0 = SEL[0]. Returns x and an (n, 3) array of P1, P2, P3."""
    keys = sorted(k for (k, s) in G if s == subset and k[1 - axis] == SEL[1 - axis])
    return np.array([k[axis] for k in keys]), np.array([G[(k, subset)] for k in keys])


def saturation_band(x, y, tol=SAT_TOL):
    """Band around the peak of y where y ≥ peak − tol, both edges linearly interpolated (as in the original figure)."""
    i = int(np.argmax(y)); thr = y[i] - tol
    lo = i
    while lo > 0 and y[lo - 1] >= thr:
        lo -= 1
    hi = i
    while hi < len(x) - 1 and y[hi + 1] >= thr:
        hi += 1
    x_lo = x[lo] if lo == 0 else x[lo - 1] + (thr - y[lo - 1]) / (y[lo] - y[lo - 1]) * (x[lo] - x[lo - 1])
    x_hi = x[hi] if hi == len(x) - 1 else x[hi] + (y[hi] - thr) / (y[hi] - y[hi + 1]) * (x[hi + 1] - x[hi])
    return float(x_lo), float(x_hi)


V, T = load("val"), load("test")
SW = {"a": sweep(V, "all", 0), "b": sweep(V, "all", 1)}
NAME = {"a": f"s0 sweep (s1 = {SEL[1]:g})", "b": f"s1 sweep (s0 = {SEL[0]:g})"}
lines = [f"Fig. 10 redrawn: two one-dimensional sweeps through the selected pair (s0; s1) = ({SEL[0]:g}; {SEL[1]:g}).",
         f"Models: λ_pde = {LAM}, ω0 = {OMEGA0}, seed {SEED}. Rates in %, SNR 0 dB, L = 100, noise seed 7 (official CSV).",
         f"Analytic bounds (γ = 1): s0 = {S0_FLOOR:.3f}; s1 = {S1_FLOOR:.4f}.",
         f"Without noise, (0; 0) = SIREN-PINN at the same λ: validation P1/P2/P3 = " + " / ".join(f"{v:.1f}" for v in V[((0.0, 0.0), 'all')]), ""]
for p, axis in (("a", 0), ("b", 1)):
    x, y = SW[p]
    assert len(x) >= 4, "missing models for the sweep"
    i2, i3 = int(np.argmax(y[:, 1])), int(np.argmax(y[:, 2]))
    assert x[i2] == SEL[axis] and x[i3] == SEL[axis], "the maximum of P2 or P3 is not at the selected value"
    assert (np.sort(y[:, 1])[-2] < y[i2, 1]) and (np.sort(y[:, 2])[-2] < y[i3, 2]), "the maximum is not unique"
    lines.append(f"({p}) {NAME[p]} — VALIDATION SET (1000 positions; the plotted numbers):")
    lines.append("      x      P1     P2     P3")
    lines += [f"   {xi:5g}  {a:6.1f} {b:6.1f} {c:6.1f}" + ("   ← maximum of P2 and P3 (selected value)" if xi == SEL[axis] else "") for xi, (a, b, c) in zip(x, y)]
    for sub, lab in (("off", "test grid, 1429 off-grid points"), ("all", "test grid, all 1935 points")):
        xt, yt = sweep(T, sub, axis)
        lines.append(f"    for comparison, not plotted — {lab}:  " + "; ".join(f"{xi:g}: {b:.2f}/{c:.2f}" for xi, (a, b, c) in zip(xt, yt))
                     + f"   (P2/P3; P2 maximum at {xt[int(np.argmax(yt[:, 1]))]:g}, P3 at {xt[int(np.argmax(yt[:, 2]))]:g})")
    lines.append("")
SAT = {p: saturation_band(SW[p][0], SW[p][1][:, 1]) for p in SW}
lines.append(f"P2 band within {SAT_TOL:g} points of the peak (not drawn when SHOW_SATURATION = False): s0 {SAT['a'][0]:.2f}–{SAT['a'][1]:.2f}; s1 {SAT['b'][0]:.3f}–{SAT['b'][1]:.3f}")
print("\n".join(lines))
with open(TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

apply_ieee_style(columns=2)
ally = np.concatenate([SW[p][1].ravel() for p in SW])
ymin = V[((0.0, 0.0), "all")][2] if SHOW_NO_NOISE else float(ally.min())
YLIM = (np.floor(ymin) - Y_BOTTOM_PAD, Y_TOP)


def annot(axx, x_anchor, cfg, color):
    x0, x1 = axx.get_xlim()
    tr = mtransforms.blended_transform_factory(axx.transData, axx.transAxes)
    rot = cfg.get("rot", 0)
    axx.text(x_anchor + cfg["dx"] * (x1 - x0), cfg["y"], cfg["text"], transform=tr, ha=cfg["ha"], va="bottom" if rot else "center",
             rotation=rot, rotation_mode="anchor" if not rot else "default", fontsize=ANNOT_FS, fontweight=cfg.get("weight", "normal"),
             color=color, zorder=6, clip_on=False, bbox=LABEL_BBOX)


fig, ax = plt.subplots(1, 2, figsize=(OE_TEXTWIDTH, FIG_H))
SPEC = {"a": dict(floor=S0_FLOOR, opt=SEL[0], title="(a) Layer-1 noise", xlabel=f"$s_0$  (fixed $s_1$ = {SEL[1]:g})"),
        "b": dict(floor=S1_FLOOR, opt=SEL[1], title="(b) Layer-2 noise", xlabel=f"$s_1$  (fixed $s_0$ = {SEL[0]:g})")}
for axx, p in zip(ax, "ab"):
    x, y = SW[p]; sp = SPEC[p]
    if SHOW_SATURATION:
        axx.axvspan(*SAT[p], color=GREEN, alpha=0.12, lw=0)
    axx.axvline(sp["opt"], ls="--", color=OPT_COLOR, lw=1.5, zorder=2)
    axx.axvline(sp["floor"], ls=":", color="0.55", lw=0.9, alpha=0.9, zorder=1)
    if SHOW_NO_NOISE:
        axx.axhline(V[((0.0, 0.0), "all")][2], ls=(0, (3, 2)), color=REF_GRAY, lw=1.0, zorder=1)
    for j, (st, lab) in enumerate(zip(P_STYLE, P_LABELS)):
        axx.plot(x, y[:, j], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.3, label=lab, zorder=3, **MARKER_KW)
    axx.set_title(sp["title"]); axx.set_xlabel(sp["xlabel"]); axx.set_ylabel(r"Validation $\mathcal{P}_j$ (%)")
    axx.margins(x=MARGIN_X); axx.set_ylim(*YLIM)
    axx.xaxis.set_major_locator(MultipleLocator(GRID_STEP[p])); axx.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos=None: f"{v:g}"))
    axx.yaxis.set_major_locator(MultipleLocator(Y_STEP))
    axx.grid(alpha=GRID_ALPHA, lw=0.5); axx.tick_params(direction="out", length=2.5, width=0.8)
for axx, p in zip(ax, "ab"):                                            # labels placed last: dx needs the final axis limits
    annot(axx, SPEC[p]["floor"], FLOOR_LABEL[p], "black")
    annot(axx, SPEC[p]["opt"], OPT_LABEL[p], OPT_COLOR)

fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0, 1, 0.90))
fig.canvas.draw()
_r, _inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
_top = max(a_.get_tightbbox(_r).transformed(_inv).y1 for a_ in ax)
h_all, l_all = ax[0].get_legend_handles_labels()
handles = [h_all[l_all.index(lb)] for lb in P_LABELS]
if SHOW_SATURATION:
    handles.append(matplotlib.patches.Patch(color=GREEN, alpha=0.12, lw=0, label="Saturation"))
handles += [Line2D([], [], ls=":", color="0.55", lw=0.9, label="Analytical bound"),
            Line2D([], [], ls="--", color=OPT_COLOR, lw=1.5, label="Optimal")]
if SHOW_NO_NOISE:
    handles.append(Line2D([], [], ls=(0, (3, 2)), color=REF_GRAY, lw=1.0, label=r"No noise ($\mathcal{P}_3$)"))
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, _top + 0.012), frameon=False, ncol=len(handles),
           columnspacing=1.3, handlelength=1.6, handletextpad=0.5, borderpad=0.15)
save_all(fig, OUT)
print(f"[*] {OUT}.png / .svg / .pdf\n[*] {TXT}")
