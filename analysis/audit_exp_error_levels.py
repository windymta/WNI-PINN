# -*- coding: utf-8 -*-
"""
audit_exp_error_levels.py — Comment 3.6 (Reviewer #3): range-error levels on the SWellEx-96 measured data (T1 and T2).

Steps (no training, no replica rebuilding; numpy only):
  Reads the PER-WINDOW estimates stored in exp_ambiguity.npz (produced by audit_exp_ambiguity.py; those estimates have been
  checked against the official *_track.txt files) and computes, for each replica, each test and each range zone:
    - localization success rate (%): |ΔR| ≤ 55 m in the known-z_s mode; plus |Δz_s| ≤ 5 m in the z_s-search mode (𝒫exp);
    - absolute range error |ΔR|: mean, median, 90th percentile (m);
    - relative error |ΔR| / R_true: mean, median (%);
    - fraction of windows with |ΔR| ≤ 100 m, relative error ≤ 10 %, |ΔR| > 200 m and |ΔR| > 500 m (%).
  PINN rows: each statistic is computed per training seed (42–44), then mean ± standard deviation over the three seeds.
  Range zones by the true range of the window, lo ≤ R < hi, with the 1.7 and 2.1 km boundaries used in Section 5.2 of the revised manuscript.
  T1: receding leg of S5 (653 windows); T2: event S59 (2166 windows). Replicas: KRAKEN, linear interpolation from the labels (only in
  the known-z_s mode), OceanPINN (λ = 1e5), SIREN-PINN (λ = 1e7), WNI-PINN (λ = 1e8), label set n504.

Self-check: the recomputed success rates, median |ΔR| and ≤ 100 m fractions must match the reported values (hard-coded in OFFICIAL).

Run (from the repository root):
  python -X utf8 -u analysis/audit_exp_error_levels.py
Output: analysis/result_exp_error_levels.txt
Options: --npz <file> to read the npz file from elsewhere; --out_dir <folder> to write the results elsewhere.
"""
import os, sys, argparse
sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (42, 43, 44)
GROUPS = (("kraken", "KRAKEN", ("kraken",)), ("interp", "Interpolation from labels", ("interp",)),
          ("ocean", "OceanPINN", tuple(f"ocean_{s}" for s in SEEDS)), ("siren", "SIREN-PINN", tuple(f"siren_{s}" for s in SEEDS)),
          ("wni", "WNI-PINN", tuple(f"wni_{s}" for s in SEEDS)))
TESTS = (("T1", "receding leg of S5", 653), ("T2", "event S59", 2166))
ZONES = {"T1": (("all", 0.0, 9.9), ("< 1.7 km", 0.0, 1.7), ("1.7–2.1 km", 1.7, 2.1), ("< 2.1 km", 0.0, 2.1), ("≥ 2.1 km", 2.1, 9.9)),
         "T2": (("all", 0.0, 9.9), ("< 1.7 km", 0.0, 1.7), ("1.7–2.1 km", 1.7, 2.1), ("< 2.1 km", 0.0, 2.1), ("≥ 2.1 km", 2.1, 9.9),
                ("2.1–2.5 km", 2.1, 2.5), ("2.5–2.9 km", 2.5, 2.9), ("≥ 2.9 km", 2.9, 9.9))}
COLS = (("succ", "succ %"), ("mae", "mean |ΔR|"), ("med", "median"), ("p90", "P90"), ("mrel", "mean %R"), ("medrel", "med. %R"),
        ("w100", "≤100 m"), ("w10", "≤10 %R"), ("g200", ">200 m"), ("g500", ">500 m"))
# reported values (21-element array): known-z_s rate, median |ΔR| (m), ≤ 100 m fraction, 𝒫exp rate
OFFICIAL = {("T1", "ocean"): (71.2, 29.2, 87.6, 69.9), ("T1", "siren"): (79.3, 26.7, 94.9, 75.2), ("T1", "wni"): (81.5, 26.0, 94.8, 78.1),
            ("T2", "ocean"): (43.2, 89.5, 51.6, 40.2), ("T2", "siren"): (43.6, 85.7, 52.9, 40.6), ("T2", "wni"): (43.2, 89.2, 52.3, 41.0)}


def stats(e, rt, ok_z=None, tol=55.0):
    """e: signed range error (m); rt: true range (m); ok_z: depth condition (search mode) or None."""
    a = np.abs(e); rel = 100.0 * a / rt; ok = a <= tol + 1e-6
    if ok_z is not None:
        ok = ok & ok_z
    return dict(succ=100.0 * ok.mean(), mae=a.mean(), med=float(np.median(a)), p90=float(np.percentile(a, 90)), mrel=rel.mean(),
                medrel=float(np.median(rel)), w100=100.0 * np.mean(a <= 100.0), w10=100.0 * np.mean(rel <= 10.0),
                g200=100.0 * np.mean(a > 200.0), g500=100.0 * np.mean(a > 500.0))


def main():
    ap = argparse.ArgumentParser(description="Comment 3.6: range-error levels on the measured data (T1, T2)")
    ap.add_argument("--npz", default=os.path.join(HERE, "exp_ambiguity.npz"), help="file of per-window estimates")
    ap.add_argument("--out_dir", default=HERE, help="output folder (default: analysis/)")
    a = ap.parse_args()
    d = np.load(a.npz, allow_pickle=True)
    tol_r = float(d["tol_r"]); tol_z = float(d["tol_z"]); zs = float(d["zs_true"])
    lines = []

    def P(s=""):
        print(s, flush=True); lines.append(s)

    def M(rid, t, k):
        return d[f"met__{rid}__{t}__{k}"].astype(float)

    P("RANGE-ERROR LEVELS ON THE MEASURED DATA (comment 3.6)")
    P(f"Source: {os.path.basename(a.npz)} (per-window estimates; threshold {tol_r:.0f} m in range, {tol_z:.0f} m in depth; true z_s = {zs:.0f} m)")
    P("PINN rows: per-seed statistics averaged over the three seeds; the '±' line is the standard deviation between seeds. %R: relative to the true range of the window.")
    res = {}
    for mode, key, title in (("fix", "r_fix", "KNOWN z_s (range cut at 9 m)"), ("scan", "r_est", "z_s SEARCH (𝒫exp: plus |Δz_s| ≤ 5 m)")):
        P(""); P(f"=== {title} ===")
        for t, tname, n_exp in TESTS:
            for zn, lo, hi in ZONES[t]:
                head = None
                for g, gname, rids in GROUPS:
                    rows = []
                    for rid in rids:
                        if f"met__{rid}__{t}__{key}" not in d:
                            continue
                        rt = M(rid, t, "r_true"); assert len(rt) == n_exp, (rid, t, len(rt))
                        m = (rt >= lo * 1000.0) & (rt < hi * 1000.0)
                        okz = (np.abs(M(rid, t, "z_est") - zs) <= tol_z + 1e-6)[m] if mode == "scan" else None
                        s = stats((M(rid, t, key) - rt)[m], rt[m], okz, tol_r); rows.append([s[c] for c, _ in COLS]); n = int(m.sum())
                    if not rows:
                        continue
                    rows = np.array(rows); mu = rows.mean(0); sd = rows.std(0, ddof=1) if len(rows) > 1 else None
                    res[(mode, t, zn, g)] = (n, mu, sd, rows)
                    if head is None:
                        head = True; P(""); P(f"--- {t} ({tname}), {zn}: n = {n} windows ---")
                        P("  %-20s" % "replica" + "".join("%10s" % lab for _, lab in COLS))
                    P("  %-20s" % gname + "".join("%10.1f" % x for x in mu))
                    if sd is not None:
                        P("  %-20s" % "    ±" + "".join("%10.1f" % x for x in sd))

    # --- self-check against the reported values ---
    P(""); P("=== SELF-CHECK against the reported values ===")
    ci = {c: i for i, (c, _) in enumerate(COLS)}
    for (t, g), (p55, med, w100, pexp) in OFFICIAL.items():
        mu = res[("fix", t, "all", g)][1]; mus = res[("scan", t, "all", g)][1]
        got = (mu[ci["succ"]], mu[ci["med"]], mu[ci["w100"]], mus[ci["succ"]])
        ok = all(abs(x - y) < 0.051 for x, y in zip(got, (p55, med, w100, pexp)))
        P(f"  {t} {g:6s}: known z_s {got[0]:.1f} ({p55}), median {got[1]:.1f} m ({med}), ≤ 100 m {got[2]:.1f} ({w100}), 𝒫exp {got[3]:.1f} ({pexp})  ->  {'MATCH' if ok else 'MISMATCH'}")
        assert ok, (t, g, got)

    # --- windows with errors above 500 m (known z_s) ---
    P(""); P("=== WINDOWS WITH |ΔR| > 500 m (known z_s) ===")
    for t, tname, _ in TESTS:
        P(f"--- {t} ---")
        for g, gname, rids in GROUPS:
            for rid in rids:
                rt = M(rid, t, "r_true"); re_ = M(rid, t, "r_fix"); w = M(rid, t, "win"); big = np.abs(re_ - rt) > 500.0
                if not big.any():
                    P(f"  {rid:9s}: none"); continue
                runs = int(np.sum(np.diff(w[big]) > 1.5)) + 1
                P(f"  {rid:9s}: {int(big.sum()):4d} windows ({100.0 * big.mean():4.1f} %), in {runs} consecutive runs; true range {rt[big].min():.0f}–{rt[big].max():.0f} m; "
                  f"estimates {re_[big].min():.0f}–{re_[big].max():.0f} m; of which true range < 2.1 km: {int((big & (rt < 2100)).sum())}")

    # --- summary used in the letter ---
    P(""); P("=== SUMMARY (known z_s; OceanPINN / SIREN-PINN / WNI-PINN) ===")
    def trio(t, zn, c, mode="fix"):
        return " / ".join("%.1f" % res[(mode, t, zn, g)][1][ci[c]] for g in ("ocean", "siren", "wni"))
    for t, zs_ in (("T1", ("all", "< 2.1 km", "≥ 2.1 km")), ("T2", ("all", "< 1.7 km", "1.7–2.1 km", "< 2.1 km", "≥ 2.1 km"))):
        for zn in zs_:
            n = res[("fix", t, zn, "wni")][0]
            P(f"  {t}, {zn} (n = {n}): success {trio(t, zn, 'succ')} %; mean |ΔR| {trio(t, zn, 'mae')} m; median {trio(t, zn, 'med')} m; "
              f"mean relative {trio(t, zn, 'mrel')} %; ≤ 100 m {trio(t, zn, 'w100')} %; ≤ 10 %R {trio(t, zn, 'w10')} %; > 500 m {trio(t, zn, 'g500')} %")
    P("  z_s search, all: T1 mean |ΔR| " + trio("T1", "all", "mae", "scan") + " m, median " + trio("T1", "all", "med", "scan") + " m; T2 mean |ΔR| "
      + trio("T2", "all", "mae", "scan") + " m, median " + trio("T2", "all", "med", "scan") + " m")

    os.makedirs(a.out_dir, exist_ok=True)
    f_txt = os.path.join(a.out_dir, "result_exp_error_levels.txt")
    open(f_txt, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("written:", f_txt, flush=True)


if __name__ == "__main__":
    main()
