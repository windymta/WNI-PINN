# -*- coding: utf-8 -*-
"""
s_sim_multi_summary.py — summary of multi-source localization and two-source resolution on the digital twin (shortened Sections 4.3–4.4,
response to R3.3) from the peaks stored by simulation/h_twin_multi.py. numpy only.

DEFINITIONS (fixed before the results were available):
  Source–peak matching  the K largest peaks are matched one-to-one with the K true sources so that the NUMBER of sources whose matched peak lies within the tolerance is
            maximal (maximum matching on the "within tolerance" graph; K ≤ 4, so all permutations are enumerated).
  Multi-source 𝒫ⱼ  = total number of sources localized within tolerance j / total number of sources (tolerances of Table 5: 110/10, 55/5, 50/4 m).
            "All K sources" = fraction of trials in which every source is localized.
  Resolution  a trial with two sources separated by δ along one axis is "resolved" when the two largest peaks can be matched one-to-one with the two
            sources such that for EACH source: the error along the swept axis < δ/2 (the peak is closer to its source than the midpoint) and the error lies
            within the 𝒫₁ tolerance (≤ 110 m in range, ≤ 10 m in depth). P_res(δ) = fraction of resolved trials.
  Threshold δ50  the smallest separation at which the monotone non-decreasing regression (isotonic, least squares) of P_res(δ),
            with P_res(0) = 0, reaches 0.5; linear interpolation between two adjacent tested levels. Not reached within the tested range → "> max".
PINN: 3 training seeds per network; rate = mean over seeds (± SD over seeds), δ50 computed on the seed-averaged P_res.
Paired confidence intervals: bootstrap with 4000 resamples over position configurations (all libraries scored on the same trials).

  python s_sim_multi_summary.py
Output: analysis/result_sim_multi.txt; figures/output/tbl7_sim_multi.tex,
    figures/output/tbl_sim_resolution.tex. Figure: s_plot_sim_multi.py.
"""
import glob, itertools, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
TAG = "S5twin_109hz_g110x10_r23zs22e21_TsimD216.5dc+0_NsimD216.5_ch5200F_max_abs_n10626_conjP"
DIR = os.path.join(HERE, "simulation", "results_multi", TAG)
DRAFT = os.path.join(HERE, "figures", "output")
THR = ((110.0, 10.0), (55.0, 5.0), (50.0, 4.0))                              # Table 5
LIBS = [("kraken_truth", "KRAKEN, fine search grid", "--", r"^kraken_truth$"),
        ("kraken_coarse", "KRAKEN, label nodes only", "--", r"^kraken_coarse$"),
        ("interp", "Linear interpolation of the labels", "--", r"^interp$"),
        ("interp_cubic", "Cubic interpolation of the labels", "--", r"^interp_cubic$"),
        ("ocean", "OceanPINN", "$10^{5}$", r"_oceanpinn_lam1e5_seed"),
        ("siren", "SIREN-PINN", "$10^{7}$", r"_siren_s00p0_s10p00_lam1e7_w5_seed"),
        ("siren8", "SIREN-PINN", "$10^{8}$", r"_siren_s00p0_s10p00_lam1e8_w5_seed"),
        ("wni", "WNI-PINN", "$10^{8}$", r"_wni_s01p5_s10p20_lam1e8_w5_seed")]


def load():
    T = np.load(os.path.join(DIR, "trials.npz"))
    proto = json.loads(str(T["protocol"]))
    files = sorted(glob.glob(os.path.join(DIR, "*.npz")))
    D = {}
    for key, _, _, rx in LIBS:
        fs = [f for f in files if re.search(rx, os.path.basename(f)[:-4])]
        D[key] = []
        for f in fs:                                                          # only libraries searched for every group
            d = np.load(f)
            if all("iz|" + str(nm) in d.files for nm in T["names"]):
                D[key].append(d)
            else:
                print(f"[!] search not finished, skipped: {os.path.basename(f)}")
    return T, proto, D


def errors(T, d, nm):
    """|ΔR|, |ΔZ| (n, K sources, K peaks); missing peak → infinity."""
    zg, rg = T["zs_grid"], T["r_grid"]
    sz, sr = zg[T["src_iz|" + nm]], rg[T["src_ir|" + nm]]
    iz, ir = d["iz|" + nm].astype(int), d["ir|" + nm].astype(int)
    ez, er = np.where(iz >= 0, zg[np.maximum(iz, 0)], np.inf), np.where(ir >= 0, rg[np.maximum(ir, 0)], np.inf)
    return np.abs(sr[:, :, None] - er[:, None, :]), np.abs(sz[:, :, None] - ez[:, None, :])


def max_match(ok):
    """ok (n, K, K) → largest number of sources that can be matched one-to-one with a peak within tolerance (n,)."""
    K = ok.shape[1]
    best = np.zeros(ok.shape[0], int)
    for p in itertools.permutations(range(K)):
        best = np.maximum(best, ok[:, np.arange(K), list(p)].sum(1))
    return best


def accuracy(T, d, K, snr):
    """Number of sources localized in each trial for the 3 tolerances: (3, n)."""
    dR, dZ = errors(T, d, f"acc_K{K}_snr{snr:+d}")
    return np.stack([max_match((dR <= tr + 1e-6) & (dZ <= tz + 1e-6)) for tr, tz in THR])


def resolved(T, d, nm, axis, delta):
    dR, dZ = errors(T, d, nm)
    sw = dR if axis == "R" else dZ
    ok = (sw < delta / 2 - 1e-6) & (dR <= THR[0][0] + 1e-6) & (dZ <= THR[0][1] + 1e-6)
    return max_match(ok) == 2


def isotonic(y):
    out = []
    for v in y:
        out.append([float(v), 1])
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, n2 = out.pop(); v1, n1 = out.pop()
            out.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([[v] * n for v, n in out])


def delta50(levels, p, q=0.5):
    x, f = np.concatenate([[0.0], np.asarray(levels, float)]), isotonic(np.concatenate([[0.0], p]))
    k = int(np.argmax(f >= q)) if (f >= q).any() else -1
    if k < 0:
        return np.inf
    return float(x[k - 1] + (q - f[k - 1]) / (f[k] - f[k - 1]) * (x[k] - x[k - 1]))


def fmt50(x, mx, tex=False):
    return f"{x:.0f}" if np.isfinite(x) else (f"$>${mx}" if tex else f"> {mx}")


def pm(v, dec=1):
    v = np.asarray(v, float)
    return f"{v.mean():.{dec}f}" if len(v) == 1 else f"{v.mean():.{dec}f} ± {v.std(ddof=1):.{dec}f}"


def main():
    T, proto, D = load()
    Ks, snrs, anchors = proto["K"], proto["snr"], proto["anchors"]
    lev = {"R": proto["res_dr"], "Z": proto["res_dz"]}
    have = [(k, n, lam) for k, n, lam, _ in LIBS if D[k]]
    L = [f"MULTI-SOURCE AND RESOLUTION — digital twin, reference set, L = {proto['L']}; sources on the 5 m × 1 m search grid; data seed {proto['seed']}",
         "Libraries with results: " + ", ".join(f"{k} ({len(D[k])})" for k, _, _ in have), ""]
    # ---------- accuracy ----------
    ACC = {k: {(K, s): np.stack([accuracy(T, d, K, s) for d in D[k]]) for K in Ks for s in snrs} for k, _, _ in have}   # (seed, 3, n)
    for j, nmj in enumerate(("𝒫₁", "𝒫₂", "𝒫₃")):
        L.append(f"[A{j + 1}] per-source {nmj} (%), SNR 0 dB — {proto['n_cfg']} configurations per K; PINN: mean ± SD over seeds")
        L.append(f"  {'library':14s}" + "".join(f"{'K = ' + str(K):>16s}" for K in Ks))
        for k, _, _ in have:
            L.append(f"  {k:14s}" + "".join(f"{pm(100 * ACC[k][(K, 0)][:, j].mean(1) / K):>16s}" for K in Ks))
        L.append("")
    for j, nmj in ((1, "𝒫₂"), (2, "𝒫₃")):
        L.append(f"[A4-{nmj}] Fraction of trials with ALL K sources localized within tolerance {nmj} (%), SNR 0 dB")
        L.append(f"  {'library':14s}" + "".join(f"{'K = ' + str(K):>16s}" for K in Ks))
        for k, _, _ in have:
            L.append(f"  {k:14s}" + "".join(f"{pm(100 * (ACC[k][(K, 0)][:, j] == K).mean(1)):>16s}" for K in Ks))
        L.append("")
    L.append("[A5] per-source 𝒫₃ (%) versus SNR; PINN: mean over seeds")
    for K in Ks:
        L.append(f"  K = {K}:  {'library':14s}" + "".join(f"{s:>+8d} dB" for s in snrs))
        for k, _, _ in have:
            L.append(f"          {k:14s}" + "".join(f"{100 * ACC[k][(K, s)][:, 2].mean() / K:>11.1f}" for s in snrs))
    L.append("")
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, proto["n_cfg"], (4000, proto["n_cfg"]))
    L.append("[A6] Paired differences of the per-source 𝒫₃, SNR 0 dB, % points [95 % CI, bootstrap over configurations]")
    pairs = [("wni", "siren"), ("wni", "ocean"), ("siren", "ocean"), ("wni", "siren8"), ("wni", "interp"), ("siren", "interp"),
             ("ocean", "interp"), ("wni", "kraken_truth"), ("siren", "kraken_truth"), ("ocean", "kraken_truth"), ("interp", "kraken_coarse")]
    for a, b in pairs:
        if a in ACC and b in ACC:
            s = f"  {a:7s} − {b:13s}"
            for K in Ks:
                dlt = (ACC[a][(K, 0)][:, 2].mean(0) - ACC[b][(K, 0)][:, 2].mean(0)) / K
                bs = 100 * dlt[idx].mean(1)
                s += f"  K={K}: {100 * dlt.mean():+5.1f} [{np.percentile(bs, 2.5):+5.1f}; {np.percentile(bs, 97.5):+5.1f}]"
            L.append(s)
    L.append("")
    # ---------- resolution ----------
    RES = {k: {ax: np.array([[[resolved(T, d, f"res_{ax}_a{ai}_d{dl}", ax, dl).mean() for dl in lev[ax]] for ai in range(len(anchors))] for d in D[k]])
               for ax in "RZ"} for k, _, _ in have}                                   # (seed, anchor, level)
    D50 = {k: {ax: np.array([delta50(lev[ax], RES[k][ax].mean(0)[ai]) for ai in range(len(anchors))]) for ax in "RZ"} for k, _, _ in have}
    for ax, unit, nm in (("R", "m", "range (same depth)"), ("Z", "m", "depth (same range)")):
        L.append(f"[R-{ax}] P_res (%) averaged over {len(anchors)} anchor positions versus {nm} separation; SNR {proto['res_snr']} dB, {proto['res_n']} trials per level per anchor")
        L.append(f"  {'library':14s}" + "".join(f"{dl:>7d}" for dl in lev[ax]))
        for k, _, _ in have:
            L.append(f"  {k:14s}" + "".join(f"{100 * v:>7.1f}" for v in RES[k][ax].mean((0, 1))))
        L.append(f"  δ50 ({unit}) per anchor (r km; z_s m): " + "  ".join(f"({r / 1000:g}; {z:g})" for r, z in anchors))
        for k, _, _ in have:
            v = D50[k][ax]
            L.append(f"  {k:14s}" + "".join(f"{fmt50(x, lev[ax][-1]):>10s}" for x in v)
                     + f"   | median {fmt50(np.median(v), lev[ax][-1])} [{fmt50(v.min(), lev[ax][-1])}; {fmt50(v.max(), lev[ax][-1])}]"
                     + f", not reached at {int((~np.isfinite(v)).sum())}/{len(v)} anchors; P_res at {lev[ax][-1]} m: {100 * RES[k][ax].mean((0, 1))[-1]:.1f} %")
        L.append("")
    # ---------- resolution at random positions ----------
    RR = {k: {ax: np.array([[resolved(T, d, f"rr_{ax}_d{dl}", ax, dl) for dl in lev[ax]] for d in D[k]]) for ax in "RZ"}
          for k, _, _ in have}                                                        # (seed, level, position)
    idr = rng.integers(0, proto["rr_n"], (2000, proto["rr_n"]))
    RR50 = {}
    for k, _, _ in have:
        RR50[k] = {}
        for ax in "RZ":
            q = RR[k][ax].mean(0)                                                     # (level, position): rate over seeds
            bs = np.minimum(np.array([delta50(lev[ax], q[:, i].mean(1)) for i in idr]), 1e9)
            lo, hi = np.percentile(bs, 2.5, method="lower"), np.percentile(bs, 97.5, method="higher")
            RR50[k][ax] = (delta50(lev[ax], q.mean(1)), lo if lo < 1e8 else np.inf, hi if hi < 1e8 else np.inf)
    for ax, nm in (("R", "range (same depth)"), ("Z", "depth (same range)")):
        L.append(f"[RR-{ax}] P_res (%) at {proto['rr_n']} random positions in the domain of Table 4 versus {nm} separation; SNR {proto['res_snr']} dB, one noise realization per position")
        L.append(f"  {'library':14s}" + "".join(f"{dl:>7d}" for dl in lev[ax]) + "   | δ50 (m) [95 % CI, bootstrap over positions]")
        for k, _, _ in have:
            d50, lo, hi = RR50[k][ax]
            f1 = lambda x: f"{x:.1f}" if np.isfinite(x) else f"> {lev[ax][-1]}"
            L.append(f"  {k:14s}" + "".join(f"{100 * v:>7.1f}" for v in RR[k][ax].mean((0, 2))) + f"   | {f1(d50)} [{f1(lo)}; {f1(hi)}]")
        L.append("")
    if "wni" in RES and "siren" in RES:
        L.append("[R-seed] SD over seeds of P_res averaged over anchors and levels (% points): "
                 + ", ".join(f"{k} R {100 * RES[k]['R'].mean((1, 2)).std(ddof=1):.1f} / Z {100 * RES[k]['Z'].mean((1, 2)).std(ddof=1):.1f}"
                             for k in ("ocean", "siren", "siren8", "wni") if k in RES and len(D[k]) > 1))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(HERE, "analysis", "result_sim_multi.txt"), "w", encoding="utf-8").write(txt + "\n")
    tpm = lambda v: pm(v).replace("±", "$\\pm$")
    body = [f"{n} & {lam} & " + " & ".join(tpm(100 * ACC[k][(K, 0)][:, 2].mean(1) / K) for K in Ks) + " & "
            + " & ".join(tpm(100 * (ACC[k][(K, 0)][:, 2] == K).mean(1)) for K in Ks if K > 1) + "\\\\" for k, n, lam in have]
    tex = ["% Generated automatically by s_sim_multi_summary.py from simulation/results_multi — do not edit the numbers by hand.",
           "\\begin{table*}[width=\\textwidth,cols=9,pos=ht]",
           "\\caption{Multi-source localization on the simulated data (SNR = 0~dB, $L = 100$, " + str(proto["n_cfg"]) + " random source configurations "
           "for each number of sources $K$): success rate $\\mathcal{P}_{3}$ per source (\\%) and percentage of trials in which all $K$ sources are "
           "localized within the tolerance of $\\mathcal{P}_{3}$. Sources and peaks are associated as defined in Section~\\ref{sec:sim:training-data-and-test-scenarios}. "
           "All libraries are evaluated on the same trials. PINN rows: mean $\\pm$ SD over three training seeds.}\\label{tbl:7}",
           "\\scriptsize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular*}{\\tblwidth}{@{}LCRRRRRRR@{}}", "\\toprule",
           " & & \\multicolumn{4}{c}{$\\mathcal{P}_{3}$ per source} & \\multicolumn{3}{c}{All $K$ sources localized} \\\\",
           "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}",
           "Replica library & $\\lambda_{\\text{pde}}$ & " + " & ".join(f"$K = {K}$" for K in Ks) + " & " + " & ".join(f"$K = {K}$" for K in Ks if K > 1) + "\\\\",
           "\\midrule"] + body + ["\\bottomrule", "\\end{tabular*}", "\\end{table*}", ""]
    open(os.path.join(DRAFT, "tbl7_sim_multi.tex"), "w", encoding="utf-8").write("\n".join(tex))
    body = []
    for k, n, lam in have:
        c = []
        for ax in "RZ":
            v, mx = D50[k][ax], lev[ax][-1]
            d50, lo, hi = RR50[k][ax]
            c += [fmt50(d50, mx, True), f"{fmt50(lo, mx, True)}--{fmt50(hi, mx, True)}", f"{fmt50(v.min(), mx, True)}--{fmt50(v.max(), mx, True)}",
                  f"{100 * RR[k][ax].mean((0, 2))[-1]:.1f}"]
        body.append(f"{n} & {lam} & " + " & ".join(c) + "\\\\")
    tex = ["% Generated automatically by s_sim_multi_summary.py from simulation/results_multi — do not edit the numbers by hand.",
           "\\begin{table*}[width=\\textwidth,cols=10,pos=ht]",
           "\\caption{Two-source resolution on the simulated data (SNR = 0~dB, $L = 100$). $\\delta_{50}$: separation at which the probability of "
           "resolution $P_{\\text{res}}$ reaches 50~\\%, estimated over " + str(proto["rr_n"]) + " random positions of the source pair, with the 95~\\% "
           "bootstrap confidence interval; anchors: smallest and largest $\\delta_{50}$ over the nine fixed anchor positions (" + str(proto["res_n"])
           + " noise realizations each); $P_{\\text{res}}$ at the largest tested separation over the random positions. $>$ indicates that 50~\\% is not "
           "reached within the tested separations. PINN rows use $P_{\\text{res}}$ averaged over three training seeds.}\\label{tbl:res}",
           "\\scriptsize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular*}{\\tblwidth}{@{}LCRCCRRCCR@{}}", "\\toprule",
           " & & \\multicolumn{4}{c}{Range separation} & \\multicolumn{4}{c}{Depth separation} \\\\", "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
           "Replica library & $\\lambda_{\\text{pde}}$ & $\\delta_{50}$ (m) & 95~\\% CI & Anchors & $P_{\\text{res}}$(" + str(lev["R"][-1])
           + "~m) (\\%) & $\\delta_{50}$ (m) & 95~\\% CI & Anchors & $P_{\\text{res}}$(" + str(lev["Z"][-1]) + "~m) (\\%)\\\\",
           "\\midrule"] + body + ["\\bottomrule", "\\end{tabular*}", "\\end{table*}", ""]
    open(os.path.join(DRAFT, "tbl_sim_resolution.tex"), "w", encoding="utf-8").write("\n".join(tex))
    return T, proto, D, ACC, RES, D50, RR, RR50


if __name__ == "__main__":
    main()
