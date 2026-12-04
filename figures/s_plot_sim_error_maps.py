# -*- coding: utf-8 -*-
"""
s_plot_sim_error_maps.py — Fig. 4 redrawn: single-source localization error maps on the simulated test grid
(1935 points = 45 ranges × 43 source depths) for the libraries of the new Table 6. Top row |ΔR|, bottom row |Δz_s|;
columns: linear interpolation, KRAKEN at label nodes only, OceanPINN, SIREN-PINN, WNI-PINN. PINN columns: mean
over three training seeds (the mean of the map = the mean-error column of Table 6). KRAKEN on the search grid has
zero error at every test point and is therefore not plotted.
Per-point errors: analysis/sim_snr/test_snr+0_s7/ — current scorer (h_twin_eval.locate), SNR 0 dB,
noise seed 7 as in Table 6; produced by:  python analysis/audit_sim_snr.py run
Test-point coordinates are taken from the eval file of the reference set (as in h_twin_eval.py).
Output: figures/output/V-fig_sim_error_maps.{png,svg,pdf}; analysis/result_sim_error_maps.txt.
Figure standard: ieee_style.py (printed font size ≥ 7 pt; submission figures must be rendered on a machine with Arial).
  python s_plot_sim_error_maps.py
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_all, OE_TEXTWIDTH

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path.insert(0, os.path.join(HERE, "simulation"))
import h_twin_eval as E                                                    # noqa: E402  (only DEFAULT_TAG is used)

PTS = os.path.join(HERE, "analysis", "sim_snr", "test_snr+0_s7")
OUT = os.path.join(HERE, "figures", "output", "V-fig_sim_error_maps")
TXT = os.path.join(HERE, "analysis", "result_sim_error_maps.txt")
SEEDS = (42, 43, 44)
PANELS = [("Interpolation", ["interp"]),                                    # short panel titles; full description in the figure caption
          ("KRAKEN, nodes", ["kraken_coarse"]),
          ("OceanPINN", [f"OceanPINN 1e5__seed{k}" for k in SEEDS]),
          ("SIREN-PINN", [f"SIREN-PINN 1e7__seed{k}" for k in SEEDS]),
          ("WNI-PINN", [f"WNI-PINN 1e8__seed{k}" for k in SEEDS])]
VMAX_R, VMAX_Z = 100.0, 20.0                                               # as in the original Fig. 4
TOL_R, TOL_Z = 50.0, 4.0                                                   # P3 thresholds
PRINT_TICK, PRINT_LABEL, PRINT_TITLE = 7.5, 8.0, 8.5                       # printed font sizes (pt), as in the original Fig. 4
FIGSIZE = (OE_TEXTWIDTH, 3.15)

ev = np.load(os.path.join(HERE, "simulation", "datasets", E.DEFAULT_TAG + "_eval.npz"), allow_pickle=True)
t_iz, t_ir = ev["test_izs"], ev["test_ir"]
r_true, z_true, on = ev["r_test"][t_ir], ev["zs_grid"][t_iz], ev["test_on"].astype(bool)
r_ax, z_ax = np.unique(r_true), np.unique(z_true)
NR, NZ = len(r_ax), len(z_ax)
DR, DZ = float(np.diff(r_ax)[0]), float(np.diff(z_ax)[0])
assert (NR, NZ) == (45, 43) and len(r_true) == NR * NZ and np.allclose(np.diff(r_ax), DR) and np.allclose(np.diff(z_ax), DZ)
ri, zi = np.rint((r_true - r_ax[0]) / DR).astype(int), np.rint((z_true - z_ax[0]) / DZ).astype(int)
EXTENT = [(r_ax[0] - DR / 2) / 1000, (r_ax[-1] + DR / 2) / 1000, z_ax[-1] + DZ / 2, z_ax[0] - DZ / 2]


def grid(v):
    a = np.full((NZ, NR), np.nan)
    a[zi, ri] = v
    assert not np.isnan(a).any()
    return a


def load(members):
    z = [np.load(os.path.join(PTS, m + ".npz")) for m in members]
    return np.stack([x["dr"].astype(float) for x in z]), np.stack([x["dz"].astype(float) for x in z])   # (number of seeds, number of points)


r_mid = np.abs(((r_true - 1000.0) / 110.0) % 1 - 0.5) < 1e-6               # range halfway between two label nodes
lines = [f"ERROR MAPS (Fig. 4 redrawn) — test set of {len(r_true)} points ({int(on.sum())} on label nodes), SNR 0 dB, noise seed 7; PINN: mean of three seeds.",
         f"{'Panel':16s} {'mean ΔR (m)':>10s} {'mean ΔZ (m)':>10s} {'P3 (%)':>8s} | % of P3 misses located at: range between two label nodes / z_s < 20 m / z_s ≥ 200 m | points with mean ΔR > {VMAX_R:g} m; mean ΔZ > {VMAX_Z:g} m"]
maps = []
for title, members in PANELS:
    dr, dz = load(members)
    fail = 1.0 - ((dr <= TOL_R + 1e-6) & (dz <= TOL_Z + 1e-6)).mean(0)      # fraction of seeds missing P3 at each point
    mR, mZ = dr.mean(0), dz.mean(0)
    maps.append((title, grid(mR), grid(mZ)))
    w = fail / max(fail.sum(), 1e-12)
    lines.append(f"{title:16s} {mR.mean():10.1f} {mZ.mean():10.2f} {100 * (1 - fail.mean()):8.1f} | {100 * w[r_mid].sum():5.1f} / {100 * w[z_true < 20].sum():5.1f} / "
                 f"{100 * w[z_true >= 200].sum():5.1f} | {int((mR > VMAX_R).sum())}; {int((mZ > VMAX_Z).sum())}")
print("\n".join(lines))
open(TXT, "w", encoding="utf-8").write("\n".join(lines) + "\n")

apply_ieee_style()
plt.rcParams.update({"font.size": PRINT_LABEL, "axes.labelsize": PRINT_LABEL, "axes.titlesize": PRINT_TITLE,
                     "xtick.labelsize": PRINT_TICK, "ytick.labelsize": PRINT_TICK})
fig, axes = plt.subplots(2, len(PANELS), figsize=FIGSIZE, sharex=True, sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.04, wspace=0.05, hspace=0.08)
tag = "abcdefghij"
for i, (title, aR, aZ) in enumerate(maps):
    imR = axes[0, i].imshow(aR, aspect="auto", extent=EXTENT, origin="upper", cmap="viridis", vmin=0, vmax=VMAX_R, interpolation="nearest")
    imZ = axes[1, i].imshow(aZ, aspect="auto", extent=EXTENT, origin="upper", cmap="viridis", vmin=0, vmax=VMAX_Z, interpolation="nearest")
    axes[0, i].set_title(f"({tag[i]}) {title}")
    axes[1, i].set_title(f"({tag[len(PANELS) + i]})")
    axes[1, i].set_xlabel("Range $R$ (km)")
    axes[1, i].set_xticks([1, 2, 3])
for row in range(2):
    axes[row, 0].set_ylabel("Source depth $z_s$ (m)")
    axes[row, 0].set_yticks([50, 100, 150, 200])
fig.colorbar(imR, ax=list(axes[0, :]), orientation="vertical", fraction=0.02, pad=0.012, extend="max").set_label(r"$\Delta R$ (m)")
fig.colorbar(imZ, ax=list(axes[1, :]), orientation="vertical", fraction=0.02, pad=0.012, extend="max").set_label(r"$\Delta Z$ (m)")
save_all(fig, OUT)
print(f"[*] {OUT}.png / .svg / .pdf")
