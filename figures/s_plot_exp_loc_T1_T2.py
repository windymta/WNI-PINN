# -*- coding: utf-8 -*-
"""
s_plot_exp_loc_T1_T2.py — Fig. 14 (T1: receding leg of S5) and Fig. 16 (T2: event S59) of the revised manuscript.
Replaces V-fig_exp_loc2d_s5 / V-fig_exp_loc2d_s59 of the original submission (design of the first submission:
training on both legs of S5, one seed, whole S5 track plotted).

2 x 4 grid, two-column width:
  columns = KRAKEN replica of Table 4 and the three PINNs of the revised design (n504: OceanPINN λ = 1e5, SIREN-PINN λ = 1e7, WNI-PINN λ = 1e8);
  top row = estimated range versus time with known z_s = 9 m (main mode of Table 4), with the GPS range and the ±55 m band;
  bottom row = estimated depth with z_s searched over 5–215 m (consistency check of Section 5.1), with 9 m and the ±5 m band.
T1 contains only the receding leg (653 windows): the approach leg contains the 24 labeled snapshots and is therefore not a test. T2 is the whole of S59 (2166 windows).
For each PINN the seed with the middle P_exp (known z_s) of the three seeds of that test is plotted; the text box gives the numbers of THAT seed.
Source: the official *_track.txt files, windows T1/T2 as in h_leg_eval_exp.py.
Before plotting, the script checks the three-seed means against Table 4 (maximum difference 0.05 percentage points).

Run from the repository root:
  python -X utf8 -u s_plot_exp_loc_T1_T2.py --no-show
Output: figures/output/V-fig_exp_loc_T1_s5.(png|svg|pdf) and figures/output/V-fig_exp_loc_T2_s59.(png|svg|pdf)
"""
import os, sys, glob, argparse
sys.dont_write_bytecode = True
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--no-show', action='store_true', help='do not show the figure in SciView/PyCharm')
ap.add_argument('--root', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), help='repository root folder')
ap.add_argument('--out_dir', default=None, help='default <root>/figures/output')
A = ap.parse_args()

import matplotlib
if A.no_show:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = A.root
NEW = os.path.join(ROOT, 'experimental')
OUT = A.out_dir or os.path.join(ROOT, 'figures', 'output')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, NEW)
sys.path.insert(0, os.path.join(ROOT, 'figures'))
from ieee_style import apply_ieee_style, save_all, finalize_legend_top, METHOD_COLORS, GRID_ALPHA  # noqa: E402
import h_leg_eval_exp as H                                                                                # noqa: E402

TOL_R, TOL_Z, ZS = float(H.TOL_R), float(H.TOL_Z), float(H.ZS_TRUE)            # 55 m, 5 m, 9 m
KR_DIR = 'exp_KRAKEN_ctdmatched_nominal_cH1600_adiaD204s0-0p02_src25appn504_music'   # KRAKEN replica of Table 4
# (key, label, colour, marker, run-name tag) — colours consistent across the paper (ieee_style.METHOD_COLORS)
REPL = [('kraken', 'KRAKEN',     METHOD_COLORS['baseline'],  'D', None),
        ('ocean',  'OceanPINN',  METHOD_COLORS['reference'], '^', 'plainsine256_lam1e5'),
        ('siren',  'SIREN-PINN', METHOD_COLORS['third'],     's', 'winner_s00p0_s10p00_lam1e7_w5'),
        ('wni',    'WNI-PINN',   METHOD_COLORS['proposed'],  'o', 'winner_s01p5_s10p20_lam1e8_w5')]
SEEDS = (42, 43, 44)
# test -> (event, leg, number of windows, figure name, GPS label, position of the top-row text box)
TESTS = {'T1': ('s5',  'retreat', 653,  'V-fig_exp_loc_T1_s5',  'GPS range (S5, outbound leg)', 'lower right'),
         'T2': ('s59', 'all',     2166, 'V-fig_exp_loc_T2_s59', 'GPS range (S59)',              'upper center')}   # V-shaped track: the upper middle is empty
# Table 4 (mean of three seeds): (P_exp known z_s, P_exp z_s search)
TABLE4 = {('T1', 'kraken'): (34.6, 21.7), ('T1', 'ocean'): (71.2, 69.9), ('T1', 'siren'): (79.3, 75.2), ('T1', 'wni'): (81.5, 78.1),
          ('T2', 'kraken'): (9.6, 2.2),   ('T2', 'ocean'): (43.2, 40.2), ('T2', 'siren'): (43.6, 40.6), ('T2', 'wni'): (43.2, 41.0)}

FIG_W = 7.05                # in — after trimming, the figure is <= 6.84 in wide (text width of Ocean Engineering), so 7 pt text is not scaled down
RANGE_YLIM = (0.8, 3.6)     # km — search grid 0.90–3.50 km
DEPTH_YLIM = (215, 0)       # m  — search domain 5–215 m, axis pointing down
SCAT_S, SCAT_ALPHA = 5.0, 0.5
BAND = dict(color='0.55', alpha=0.25, lw=0, zorder=1)
STATS_ALPHA = 0.75
STATS_POS = {'upper right': (0.975, 0.95, 'right', 'top'), 'upper left': (0.025, 0.95, 'left', 'top'), 'upper center': (0.5, 0.95, 'center', 'top'),
             'lower right': (0.975, 0.04, 'right', 'bottom'), 'lower left': (0.025, 0.04, 'left', 'bottom')}


def run_dir(key, tag, seed):
    if key == 'kraken':
        d = [os.path.join(NEW, 'test_results_exp', KR_DIR)]
    else:
        d = [x for x in glob.glob(os.path.join(NEW, 'test_results_exp', '*n504*%s_seed%d_*' % (tag, seed)))
             if '_ep' not in os.path.basename(x)]
    assert len(d) == 1 and os.path.isdir(d[0]), (key, seed, d)
    return d[0]


def estimates(E, d, ev, dtag):
    f = glob.glob(os.path.join(d, '*_%s_exp_all_%s_21vla_track.txt' % (ev, dtag)))
    assert len(f) == 1, (d, ev, dtag, f)
    return H.align(E, H.read_track(f[0]))


def load_test(t):
    ev, leg, n_exp = TESTS[t][:3]
    E = H.load_event(ev, 'src25')
    w = np.where(H.test_mask(E, leg, 900.0, 3500.0))[0]
    assert len(w) == n_exp, (t, len(w))
    tm, rt = E['t_mid'][w], E['r_true'][w]
    res = {}
    for key, lab, _, _, tag in REPL:
        runs = []
        for seed in ((None,) if key == 'kraken' else SEEDS):
            d = run_dir(key, tag, seed)
            rf, _ = estimates(E, d, ev, 'zsfixed9m')
            rs, zs = estimates(E, d, ev, 'zsscan5to215m')
            rf, rs, zs = rf[w], rs[w], zs[w]
            assert np.isfinite(rf).all() and np.isfinite(rs).all() and np.isfinite(zs).all(), (t, key, seed)
            eF, eS, eZ = np.abs(rf - rt), np.abs(rs - rt), np.abs(zs - ZS)
            runs.append(dict(seed=seed, rf=rf, zs=zs,
                             pF=100 * (eF <= TOL_R + 1e-6).mean(), mR=eF.mean(),
                             pS=100 * ((eS <= TOL_R + 1e-6) & (eZ <= TOL_Z + 1e-6)).mean(), mZ=eZ.mean()))
        mF, mS = np.mean([r['pF'] for r in runs]), np.mean([r['pS'] for r in runs])
        ref = TABLE4[(t, key)]
        assert abs(round(mF, 1) - ref[0]) < 0.051 and abs(round(mS, 1) - ref[1]) < 0.051, (t, key, mF, mS, ref)
        pick = runs[int(np.argsort([r['pF'] for r in runs])[len(runs) // 2])]       # seed with the middle P_exp (known z_s)
        res[key] = pick
        print(f"{t} {lab:<11} " + " | ".join(f"seed {r['seed']}: P_exp {r['pF']:.1f}/{r['pS']:.1f} %, ΔR {r['mR']:.0f} m, Δz {r['mZ']:.1f} m"
                                              for r in runs)
              + f"  -> mean {mF:.1f}/{mS:.1f} % (Table 4: {ref[0]}/{ref[1]}) -> plotting seed {pick['seed']}")
    return tm, rt, res


def plot_test(t):
    tm, rt, res = load_test(t)
    stem, gps_label, top_loc = TESTS[t][3], TESTS[t][4], TESTS[t][5]
    apply_ieee_style()
    fig, axes = plt.subplots(2, 4, figsize=(FIG_W, 4.2), sharex=True)
    rows = [(r'Range (km)' + '\n' + r'($z_s$ known)', RANGE_YLIM, top_loc),
            (r'$\hat{z}_s$ (m)' + '\n' + r'($z_s$ scanned)', DEPTH_YLIM, 'lower left')]
    for i, (ylab, ylim, sloc) in enumerate(rows):
        for j, (key, lab, col, mk, _) in enumerate(REPL):
            ax, r = axes[i, j], res[key]
            if i == 0:
                ax.fill_between(tm, (rt - TOL_R) / 1000, (rt + TOL_R) / 1000, **BAND)
                ax.plot(tm, rt / 1000, color='black', lw=0.9, zorder=3)
                ax.scatter(tm, r['rf'] / 1000, s=SCAT_S, color=col, alpha=SCAT_ALPHA, linewidths=0, zorder=2, rasterized=True)
                txt = f"$\\mathcal{{P}}_\\mathrm{{exp}}$ = {r['pF']:.1f}%\n$\\overline{{\\Delta R}}$ = {r['mR']:.0f} m"
            else:
                ax.axhspan(ZS - TOL_Z, ZS + TOL_Z, **BAND)
                ax.axhline(ZS, color='black', lw=0.9, ls='--', zorder=3)
                ax.scatter(tm, r['zs'], s=SCAT_S, color=col, alpha=SCAT_ALPHA, linewidths=0, zorder=2, rasterized=True)
                txt = f"$\\mathcal{{P}}_\\mathrm{{exp}}$ = {r['pS']:.1f}%\n$\\overline{{\\Delta z_s}}$ = {r['mZ']:.1f} m"
            sx, sy, sha, sva = STATS_POS[sloc]
            ax.text(sx, sy, txt, transform=ax.transAxes, ha=sha, va=sva, fontsize=7, zorder=5,
                    bbox=dict(fc=(1, 1, 1, STATS_ALPHA), ec='0.7', lw=0.5, pad=1.6))
            ax.set_ylim(*ylim)
            ax.grid(alpha=GRID_ALPHA)
            ax.set_title(f'({chr(97 + 4 * i + j)}) {lab}', fontsize=8.5)
            if i == 1:
                ax.set_xlabel('Time (min)')
            if j == 0:
                ax.set_ylabel(ylab)
            else:
                ax.tick_params(labelleft=False)
    handles = [Line2D([], [], color='black', lw=0.9, label=gps_label),
               Line2D([], [], color='black', lw=0.9, ls='--', label=r'True depth $z_s$ = 9 m'),
               Patch(facecolor='0.55', alpha=0.25, edgecolor='none', label=r'Tolerance ($\pm$55 m, $\pm$5 m)')]
    finalize_legend_top(fig, axes.ravel().tolist(), handles)
    save_all(fig, os.path.join(OUT, stem))
    print('saved', os.path.join(OUT, stem) + '.(png|svg|pdf)')
    if A.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == '__main__':
    for t in ('T1', 'T2'):
        plot_test(t)
