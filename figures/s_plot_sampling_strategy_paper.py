# -*- coding: utf-8 -*-
"""
s_plot_sampling_strategy_paper.py  (v6) — Fig. 12 (Section 5.1), redrawn for the experimental design of the revision
(comment 2.4 of Reviewer #2; comment 3.4 of Reviewer #3).

The original figure (v3) illustrated the OLD design:
87 labeled snapshots spread over BOTH legs of S5 (5 %, Δr ≈ 30 m) and labels on only 11/21 elements of the array.
Design of the revision:
  * labels: 24 snapshots, ONLY on the approach leg (3.5 km → CPA), 110 m apart in source range, on all 21 elements;
  * the other snapshots of the approach leg: not used (neither training nor testing);
  * receding leg (after the CPA): withheld entirely for testing (test T1).
The new figure therefore plots the SOURCE RANGE VERSUS TIME of event S5 (one panel, one Ocean Engineering column wide):
  grey line = approach leg (unused snapshots); blue dots = the 24 labeled snapshots; orange line = receding leg (withheld).
  The horizontal "16 min" arrow (GAP_AT_KM) is OFF by default (v6).
Panel (b) "VLA split" of the original figure is dropped, since in the new design the labels cover all 21 elements.

Data read directly from the repository files (nothing typed by hand):
  experimental/dataset_Swellex-96_exp_train/stft_data/stft_raw_s5_src25.npz  — time and SOURCE RANGE of each snapshot
  experimental/dataset_Swellex-96_exp_train/swellex_3D_real_s5_..._n504.npz  — idx_train_snap: indices of the 24 labeled snapshots
Output: figures/output/V-fig_exp_sampling_strategy.{png,svg,pdf}
    (NEW name following the naming of the revised figures).
Figure standard: ieee_style.py (printed font size ≥ 7 pt). Submission figures must be exported on a machine with the Arial font.

  python -u s_plot_sampling_strategy_paper.py
"""
import os
import numpy as np
import matplotlib

SHOW_PLOT = False          # True: reopen the saved PNG (PyCharm Plot view); False: only save the files (Agg backend)
if not SHOW_PLOT:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from ieee_style import apply_ieee_style, save_all, finalize_legend_top, OE_TEXTWIDTH, GRID_ALPHA

# ================== OPTIONS ==================
R_MAX_KM = 3.5               # range limit of the experiment (the approach leg starts when the source enters this range)
K_WIN = 30                   # number of snapshots of one covariance window (only to print the number of T1 windows)
GAP_AT_KM = None             # e.g. 1.5: draws the arrow "same range, how many minutes later" at this range; None = not drawn (default)
SHOW_LEG_NAMES = True        # writes "Approach leg" / "Outbound leg" in the figure
FIG_H = 2.25                 # inch; figure width = one Ocean Engineering column (not shrunk by the layout)
X_LIM, Y_LIM = (-25.5, 17.0), (0.45, 3.72)                               # minutes relative to the CPA; km
LEG_NAME_POS = {"approach": (-17.0, 1.30), "outbound": (10.6, 1.00)}     # (minutes relative to the CPA, km)
LEGEND_LABELS = ("Labeled", "Not used", "Held out (T1)")
MS_LABEL = 2.9                # marker size of the labeled snapshots (pt)
C_TRAIN, C_TEST, C_ALL = "#2166ac", "#e08214", "#999999"   # as in the original figure: labeled / withheld for testing / unused
# ==============================================

# Ocean Engineering (cas-dc): \textwidth = 494.509 pt, \columnsep = 18 pt  →  one column = 238.25 pt = 3.297 in
OE_COLWIDTH = (OE_TEXTWIDTH * 72.27 - 18.0) / 2.0 / 72.27

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
DATA = os.path.join(BASE, "experimental", "dataset_Swellex-96_exp_train")
STFT_NPZ = os.path.join(DATA, "stft_data", "stft_raw_s5_src25.npz")
LABEL_NPZ = os.path.join(DATA, "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_dr110m"
                               "_vla21of21_src25_max_abs_n504.npz")
OUT = os.path.join(BASE, "figures", "output", "V-fig_exp_sampling_strategy")


def load_split():
    """Time relative to the CPA (min), source range (km) and indices of the three snapshot groups: approach, labeled, receding."""
    d = np.load(STFT_NPZ, allow_pickle=True)
    t = d["t_snaps_min"].astype(float)
    r = d["r_gps_km"].astype(float)                # in the *_src25 file: SOURCE range (not the ship range)
    cpa = int(d["cpa_snap_idx"])
    assert cpa == int(np.argmin(r)), "cpa_snap_idx does not coincide with the minimum of the source range"
    lab = np.sort(np.load(LABEL_NPZ, allow_pickle=True)["idx_train_snap"].astype(int))
    idx = np.arange(len(r))
    app = idx[(idx <= cpa) & (r <= R_MAX_KM)]      # approach leg, within R_MAX_KM
    out = idx[idx > cpa]                           # receding leg, until the end of the record
    assert np.all(np.diff(app) == 1) and app[-1] == cpa, "the approach leg is not contiguous"
    assert np.all(np.isin(lab, app)), "a labeled snapshot lies outside the approach leg"
    return t - t[cpa], r, cpa, app, lab, out


def time_at_range(tt, r, leg, r_km):
    """Time (min relative to the CPA) at which the source is at range r_km on one leg (the range is monotonic on each leg)."""
    o = np.argsort(r[leg])
    return float(np.interp(r_km, r[leg][o], tt[leg][o]))


def main():
    apply_ieee_style(columns=1)
    tt, r, cpa, app, lab, out = load_split()

    fig, ax = plt.subplots(figsize=(OE_COLWIDTH, FIG_H))
    ax.axvline(0.0, ls=":", color="0.45", lw=0.8, zorder=1)
    ax.plot(tt[app], r[app], color=C_ALL, lw=1.1, zorder=2)
    ax.plot(tt[out], r[out], color=C_TEST, lw=1.9, solid_capstyle="butt", zorder=3)
    ax.plot(tt[lab], r[lab], ls="none", marker="o", ms=MS_LABEL, mfc=C_TRAIN, mec="white", mew=0.4, zorder=5)
    ax.text(0.0, Y_LIM[0] + 0.07, "CPA", ha="center", va="bottom", color="0.25",
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)

    if SHOW_LEG_NAMES:
        ax.text(*LEG_NAME_POS["approach"], "Approach leg", ha="center", va="center", color="0.35")
        ax.text(*LEG_NAME_POS["outbound"], "Outbound leg", ha="center", va="center", color=C_TEST)

    gaps = {rk: time_at_range(tt, r, out, rk) - time_at_range(tt, r, app, rk) for rk in (1.0, 1.5, 2.0)}
    if GAP_AT_KM is not None:
        ta, to = time_at_range(tt, r, app, GAP_AT_KM), time_at_range(tt, r, out, GAP_AT_KM)
        ax.annotate("", xy=(ta, GAP_AT_KM), xytext=(to, GAP_AT_KM), zorder=4,
                    arrowprops=dict(arrowstyle="<->", lw=0.7, color="k", shrinkA=2.5, shrinkB=2.5, mutation_scale=7))
        ax.text(0.5 * (ta + to), GAP_AT_KM + 0.07, f"{to - ta:.0f} min", ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)

    ax.set_xlabel("Time relative to CPA (min)")
    ax.set_ylabel("Source range (km)")
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)
    ax.xaxis.set_major_locator(MultipleLocator(5.0))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(alpha=GRID_ALPHA, lw=0.5)
    ax.tick_params(direction="out", length=2.5, width=0.6)

    handles = [Line2D([], [], ls="none", marker="o", ms=MS_LABEL + 0.6, mfc=C_TRAIN, mec="white", mew=0.4, label=LEGEND_LABELS[0]),
               Line2D([], [], color=C_ALL, lw=1.1, label=LEGEND_LABELS[1]),
               Line2D([], [], color=C_TEST, lw=1.9, label=LEGEND_LABELS[2])]
    finalize_legend_top(fig, [ax], handles)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    save_all(fig, OUT, pdf=True, box_w=OE_COLWIDTH)
    plt.close(fig)

    dr = np.abs(np.diff(r[lab])) * 1000.0
    print(f"[*] {OUT}.png / .svg / .pdf")
    print(f"    approach leg (≤ {R_MAX_KM:g} km): {len(app)} snapshots (indices {app[0]}–{app[-1]}), starting "
          f"{-tt[app[0]]:.1f} min before the CPA; CPA at {r[cpa] * 1000:.0f} m (snapshot {cpa})")
    print(f"    labeled: {len(lab)} snapshots, range {r[lab].min() * 1000:.0f}–{r[lab].max() * 1000:.0f} m, "
          f"spaced {dr.min():.0f}–{dr.max():.0f} m (median {np.median(dr):.0f} m); unused: {len(app) - len(lab)}")
    print(f"    receding leg: {len(out)} snapshots, {tt[out[-1]]:.1f} min, up to {r[out[-1]]:.2f} km; "
          f"{K_WIN}-snapshot windows entirely after the CPA: {len(out) - K_WIN + 1} ({K_WIN - 1} windows straddling the CPA excluded)")
    print("    at the same range, the test window is recorded after the labeled snapshot: "
          + "; ".join(f"{rk:g} km: {g:.1f} min" for rk, g in gaps.items()))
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
