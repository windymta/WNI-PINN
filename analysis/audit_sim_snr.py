# -*- coding: utf-8 -*-
"""audit_sim_snr.py — Table 2 of the response letter (single-source localization in simulation) at lower SNR.

Scope: only the final configurations of Table 2 (kraken_truth, interp, kraken_coarse; OceanPINN 1e5, SIREN-PINN 1e7,
WNI-PINN 1e8, each network with seeds 42, 43, 44). No choice is based on these results.
Two sets: 'test'   = the 1935 points of the test grid (506 on label nodes, 1429 off-grid); noise seed 7 (rates) and 7, 8, 9 (CIs);
         'doclap' = the 1000 independent positions of audit_sim_independent_test (truth.npz); noise seed 1126 and 1126, 1127, 1128.
Array data: exactly the formula of h_twin_eval.py. For each noise seed the random sequence is the same at every SNR (equivalent to
calling h_twin_eval.py --snr <x> --seed <s>); only the noise level changes. SNR is defined by the mean signal power per element;
L = 100 snapshots; K = 1; 5 m × 1 m search grid of the eval file.

  python3 audit_sim_snr.py run [i/n]       # scores every missing (set, SNR, noise seed); i/n: only libraries i mod n
  python3 audit_sim_snr.py status
  python3 audit_sim_snr.py check           # 0 dB, seed 7, test set: must match the official CSV (all / on / off)
  python3 audit_sim_snr.py report          # → result_sim_snr.txt
  python3 audit_sim_snr.py edge            # interpolation row: effect of the degenerate columns beyond 3420 m → result_sim_snr_edge_3420.txt
Each 'run' call stops after BUDGET seconds (environment variable, default 110) and saves what is done; call again to continue.
"""
import csv, importlib, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
A = importlib.import_module("audit_sim_independent_test")     # simulate, lib_list, datasets, errors — reused verbatim
E = A.E
WORK = os.path.join(HERE, "sim_snr")
OUT_TXT = os.path.join(HERE, "result_sim_snr.txt")
BUDGET_S = float(os.environ.get("BUDGET", "110"))
SNRS = (0, -5, -10)
NOISE = {"test": (7, 8, 9), "doclap": (1126, 1127, 1128)}
# scoring order: main noise seed first (enough for the table), then the seeds for the confidence intervals
JOBS = [("test", 0, 7), ("test", -5, 7), ("test", -10, 7), ("doclap", -5, 1126), ("doclap", -10, 1126)] + \
       [(s, q, k) for q in (-5, -10) for s in ("test", "doclap") for k in NOISE[s][1:]] + [("test", 0, 8), ("test", 0, 9)]
PINNS = list(A.PINN)
NAME = dict(A.REF_NAME)
THR = ((110.0, 10.0), (55.0, 5.0), (50.0, 4.0))
fn = lambda n: n.replace("|", "__") + ".npz"


def cache_dir(setname, snr, seed):
    if setname == "doclap" and snr == 0:                      # already scored with exactly these functions
        return os.path.join(A.WORK, f"points_s{seed}")
    return os.path.join(WORK, f"{setname}_snr{snr:+d}_s{seed}")


def load_set(setname, ev):
    """→ (true field (n, 21), true range, true depth, on-grid mask or None) — the test set is taken exactly as in h_twin_eval.main."""
    if setname == "test":
        t_iz, t_ir = ev["test_izs"], ev["test_ir"]
        return ev["truth_test"][t_iz, :, t_ir], ev["r_test"][t_ir], ev["zs_grid"][t_iz], ev["test_on"].astype(bool)
    T = np.load(os.path.join(A.WORK, "truth.npz"), allow_pickle=True)
    return T["truth"], T["r"], T["zs"], None


def step_run(part):
    t0 = time.time()
    tr, ev = A.datasets()
    libs_all = A.lib_list()
    mine = libs_all if part is None else libs_all[part[0]::part[1]]
    L = int(ev["snapshots"])
    assert abs(float(ev["snr_db"])) < 1e-9 and [tuple(t) for t in ev["thresholds"]] == list(THR)
    loaded, sets = {}, {}
    for setname, snr, seed in JOBS:
        cd = cache_dir(setname, snr, seed)
        todo = [(n, src) for n, src in mine if not os.path.exists(os.path.join(cd, fn(n)))]
        if not todo:
            continue
        os.makedirs(cd, exist_ok=True)
        if setname not in sets:
            sets[setname] = load_set(setname, ev)
        V0, r_true, z_true, _ = sets[setname]
        D = A.simulate(V0, float(snr), L, seed)
        for n, src in todo:
            if time.time() - t0 > BUDGET_S:
                print("… time budget of this call used up — call again to continue"); return False
            if n not in loaded:
                loaded[n] = E.load_lib(src, tr, ev)
            dr, dz = A.errors(loaded[n], D, ev, r_true, z_true)
            np.savez_compressed(os.path.join(cd, fn(n)), dr=dr.astype(np.float32), dz=dz.astype(np.float32))
            print(f"    {setname:6s} SNR {snr:+3d} dB seed {seed:<4d} {n:24s} xong ({time.time() - t0:5.1f} s)", flush=True)
    print("✅ every (set, SNR, seed) has been scored"); return True


def n_done(setname, snr, seed):
    cd = cache_dir(setname, snr, seed)
    return sum(os.path.exists(os.path.join(cd, fn(n))) for n, _ in A.lib_list())


def step_status():
    for j in JOBS + [("doclap", 0, k) for k in NOISE["doclap"]]:
        print(f"  {j[0]:6s} SNR {j[1]:+3d} dB seed {j[2]:<4d}: {n_done(*j):2d} / {len(A.lib_list())}")


def load(setname, snr, seed):
    cd = cache_dir(setname, snr, seed)
    out = {}
    for n, _ in A.lib_list():
        z = np.load(os.path.join(cd, fn(n)))
        out[n] = (z["dr"].astype(float), z["dz"].astype(float))
    return out


def step_check():
    tr, ev = A.datasets()
    _, _, _, on = load_set("test", ev)
    sub = {"all": np.ones(len(on), bool), "on": on, "off": ~on}
    off = {}
    with open(os.path.join(A.TW, "results", A.TAG + "__test_L100.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row["mc"]) == "0" and abs(float(row["snr_db"])) < 1e-9:
                off[(row["lib"], row["subset"])] = [float(row["P1"]), float(row["P2"]), float(row["P3"]), float(row["mean_dr_m"])]
    R = load("test", 0, 7)
    bad = 0
    print("Test set, SNR 0 dB, noise seed 7 — this script against the official CSV (P1, P2, P3, mean ΔR; all / on / off):")
    for n, src in A.lib_list():
        dr, dz = R[n]
        ok, note = True, ""
        for s, m in sub.items():
            mine = [round(float(np.mean((dr[m] <= a + 1e-6) & (dz[m] <= b + 1e-6))), 4) for a, b in THR]
            ok &= max(abs(x - y) for x, y in zip(mine, off[(src, s)][:3])) < 1e-9          # P1, P2, P3: must match exactly
            ddr = round(float(np.mean(dr[m])), 1) - off[(src, s)][3]
            if abs(ddr) > 1e-9:
                note += f" [mean ΔR ({s}) differs by {ddr:+.1f} m]"
        bad += (not ok)
        print(f"  {n:24s} {'✓ P1/P2/P3 match' if ok else '✗ MISMATCH'}{note}")
    print("→", "P1/P2/P3 of the official CSV REPRODUCED for every library" if bad == 0 else f"{bad} libraries MISMATCH")
    print("  (interp: the mean ΔR may differ by 0.1 m — the interpolation library keeps the envelope constant beyond 3420 m, so the 3420–3505 m columns are nearly tied;")
    print("   the winning column among the tied ones is machine dependent, but the number of points meeting each threshold is unchanged.)")
    assert bad == 0


def step_report():
    tr, ev = A.datasets()
    _, r_t, z_t, on = load_set("test", ev)
    _, r_i, z_i, _ = load_set("doclap", ev)
    off = ~on
    sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
    members = lambda n: [n] if n in A.REFS else [f"{n}|seed{k}" for k in (42, 43, 44)]
    rows = A.REFS + PINNS
    disp = lambda n: NAME.get(n, n)
    Lines = []
    P = lambda *a: Lines.append(" ".join(str(x) for x in a))
    rng = np.random.default_rng(17)

    def ci(d):
        idx = rng.integers(0, len(d), (10000, len(d)))
        return np.percentile(100 * d[idx].mean(1), [2.5, 97.5])

    def okm(R, n, t=2):
        return ((R[n][0] <= THR[t][0] + 1e-6) & (R[n][1] <= THR[t][1] + 1e-6)).astype(float)

    def cell(vals, w=11):
        vals = np.asarray(vals, float)
        return (f"{vals.mean():5.1f} ± {sd(vals):3.1f}" if len(vals) > 1 else f"{vals[0]:5.1f}      ").rjust(w)

    P("SINGLE-SOURCE LOCALIZATION IN SIMULATION VERSUS SNR (script audit_sim_snr.py). L = 100, K = 1; 5 m × 1 m search grid.")
    P("Configurations: the rows of Table 2 in the letter (nothing is chosen from these results). SNR by the mean signal power per element.")
    P("1935-point set: 506 on label nodes (in sample), 1429 off-grid; independent set: 1000 random positions. PINN: mean ± SD over 3 training seeds.")
    for snr in SNRS:
        have_t = [k for k in NOISE["test"] if n_done("test", snr, k) == len(A.lib_list())]
        have_i = [k for k in NOISE["doclap"] if n_done("doclap", snr, k) == len(A.lib_list())]
        if not have_t or not have_i:
            P(""); P(f"===== SNR = {snr:+d} dB: not fully scored ====="); continue
        RT = {k: load("test", snr, k) for k in have_t}
        RI = {k: load("doclap", snr, k) for k in have_i}
        for title, st, si in ((f"main noise realization (1935-point set: seed {have_t[0]}; independent set: seed {have_i[0]})", have_t[:1], have_i[:1]),
                              (f"mean over noise realizations (1935-point set: {have_t}; independent set: {have_i})", have_t, have_i)):
            if len(st) == len(have_t) == 1 and "mean over" in title:
                continue
            P(""); P(f"===== SNR = {snr:+d} dB — {title} =====")
            P(f"{'Replica library':32s} {'P1':>11s} {'P2':>11s} {'P3':>11s} {'P3 on':>11s} {'P3 off':>11s} {'P3 indep.':>11s} {'ΔR (m)':>7s} {'ΔZ (m)':>7s} |"
              f" {'P1 off':>11s} {'P2 off':>11s} {'ΔR off':>8s} {'ΔZ off':>8s} | {'P1 indep.':>11s} {'P2 indep.':>11s} {'ΔR ind.':>8s} {'ΔZ ind.':>8s}")
            for n in rows:
                ms = members(n)
                rate = lambda R, seeds, m, t: [np.mean([100 * okm(R[k], x, t)[m].mean() for k in seeds]) for x in ms]
                err = lambda R, seeds, m, c: np.mean([[R[k][x][c][m].mean() for k in seeds] for x in ms])
                al, ai = np.ones(len(on), bool), np.ones(len(r_i), bool)
                P(f"{disp(n):32s} {cell(rate(RT, st, al, 0))} {cell(rate(RT, st, al, 1))} {cell(rate(RT, st, al, 2))} {cell(rate(RT, st, on, 2))} "
                  f"{cell(rate(RT, st, off, 2))} {cell(rate(RI, si, ai, 2))} {err(RT, st, al, 0):7.1f} {err(RT, st, al, 1):7.2f} | "
                  f"{cell(rate(RT, st, off, 0))} {cell(rate(RT, st, off, 1))} {err(RT, st, off, 0):8.1f} {err(RT, st, off, 1):8.2f} | "
                  f"{cell(rate(RI, si, ai, 0))} {cell(rate(RI, si, ai, 1))} {err(RI, si, ai, 0):8.1f} {err(RI, si, ai, 1):8.2f}")
        sT = {n: np.mean([[okm(RT[k], x) for k in have_t] for x in members(n)], axis=(0, 1)) for n in rows}
        sI = {n: np.mean([[okm(RI[k], x) for k in have_i] for x in members(n)], axis=(0, 1)) for n in rows}
        P(""); P(f"Paired P3 differences, SNR = {snr:+d} dB (% points; mean over training seeds and {len(have_t)} / {len(have_i)} noise realizations; 95 % CI, bootstrap 10 000 resamples over points): OFF-GRID | INDEPENDENT")
        pairs = [(n, "interp") for n in PINNS] + [(n, "kraken_truth") for n in PINNS] + [("interp", "kraken_truth")] + \
                [(PINNS[2], PINNS[1]), (PINNS[2], PINNS[0]), (PINNS[1], PINNS[0])]
        for a, b in pairs:
            d1, d2 = (sT[a] - sT[b])[off], sI[a] - sI[b]
            (l1, h1), (l2, h2) = ci(d1), ci(d2)
            P(f"   {disp(a):32s} − {disp(b):32s}: {100 * d1.mean():+6.2f} [{l1:+.2f}; {h1:+.2f}]  |  {100 * d2.mean():+6.2f} [{l2:+.2f}; {h2:+.2f}]")
        P(""); P(f"P3 FAILURE rate (%) by source depth, SNR = {snr:+d} dB (mean over seeds and noise realizations): OFF-GRID z_s < 20 m / 20–200 m / ≥ 200 m | INDEPENDENT (same three intervals)")
        zc_t = [off & (z_t < 20), off & (z_t >= 20) & (z_t < 200), off & (z_t >= 200)]
        zc_i = [z_i < 20, (z_i >= 20) & (z_i < 200), z_i >= 200]
        P(f"   {'':32s} n = " + " / ".join(str(int(m.sum())) for m in zc_t) + "  |  n = " + " / ".join(str(int(m.sum())) for m in zc_i))
        for n in rows:
            if n == "kraken_coarse":
                continue
            P(f"   {disp(n):32s} " + " / ".join(f"{100 * (1 - sT[n][m]).mean():5.1f}" for m in zc_t) + "  |  " + " / ".join(f"{100 * (1 - sI[n][m]).mean():5.1f}" for m in zc_i))
    open(OUT_TXT, "w", encoding="utf-8").write("\n".join(Lines) + "\n")
    print("\n".join(Lines)); print("→", OUT_TXT)


def step_edge():
    """Interpolation library beyond the farthest label node (3420 m): the 3425–3505 m columns of the search grid differ from the 3420 m column only by a complex factor
    (the envelope is held constant), so for a source at 3420 m the winning column is decided by float32 round-off. Measures the effect on the interpolation row."""
    tr, ev = A.datasets()
    rg, zg = ev["r_grid"], ev["zs_grid"]
    lib = E.load_lib("interp", tr, ev)
    nz, ne, nr = lib.shape
    i0 = int(np.argmin(np.abs(rg - float(np.max(ev["r_nodes"])))))
    W = lib.transpose(0, 2, 1).astype(np.complex128)
    W = W / (np.linalg.norm(W, axis=2, keepdims=True) + 1e-30)
    c = np.abs(np.einsum("zre,ze->zr", W[:, i0:, :].conj(), W[:, i0, :]))
    V0, r_t, z_t, on = load_set("test", ev)
    Vi, r_i, z_i, _ = load_set("doclap", ev)
    edge = np.isclose(r_t, rg[i0])
    ok = lambda dr, dz, m: 100 * np.mean((dr[m] <= THR[2][0] + 1e-6) & (dz[m] <= THR[2][1] + 1e-6))
    Lines = [f"INTERPOLATION LIBRARY BEYOND THE FARTHEST LABEL NODE — search grid {rg[0]:.0f}–{rg[-1]:.0f} m, farthest label node {rg[i0]:.0f} m ({nr - 1 - i0} columns beyond).",
             f"Coincidence between the {rg[i0]:.0f} m column and the farther columns (after normalization): max 1 − |<w, w'>| = {(1 - c).max():.1e} → these columns are degenerate.",
             f"Test points with the source at {rg[i0]:.0f} m: {int(edge.sum())} ({int((edge & on).sum())} on-grid, {int((edge & ~on).sum())} off-grid).",
             "P3 (%) of the interpolation row, noise seed 7 (1935-point set) and 1126 (independent set): search over the whole grid → search up to the farthest label node only"]
    al, ai = np.ones(len(r_t), bool), np.ones(len(r_i), bool)
    for snr in SNRS:
        D, Di = A.simulate(V0, float(snr), int(ev["snapshots"]), NOISE["test"][0]), A.simulate(Vi, float(snr), int(ev["snapshots"]), NOISE["doclap"][0])
        res = []
        for lb in (lib, lib[:, :, :i0 + 1]):
            iz, ir = E.locate(lb, D); a, b = E.locate(lb, Di)
            res.append((np.abs(rg[ir] - r_t), np.abs(zg[iz] - z_t), np.abs(rg[b] - r_i), np.abs(zg[a] - z_i), ir, b))
        (dr, dz, dri, dzi, ir, b), (dr2, dz2, dri2, dzi2, _, _) = res
        Lines.append(f"  SNR {snr:+3d} dB: whole set {ok(dr, dz, al):.1f} → {ok(dr2, dz2, al):.1f}; on-grid {ok(dr, dz, on):.1f} → {ok(dr2, dz2, on):.1f}; "
                     f"off-grid {ok(dr, dz, ~on):.1f} → {ok(dr2, dz2, ~on):.1f}; independent {ok(dri, dzi, ai):.1f} → {ok(dri2, dzi2, ai):.1f}; "
                     f"points at {rg[i0]:.0f} m only: {ok(dr, dz, edge):.1f} → {ok(dr2, dz2, edge):.1f}. "
                     f"Estimates beyond {rg[i0]:.0f} m: {int((ir > i0).sum())} test points ({int(((ir > i0) & edge).sum())} with the source at {rg[i0]:.0f} m), {int((b > i0).sum())} independent positions.")
    out = os.path.join(HERE, "result_sim_snr_edge_3420.txt")
    open(out, "w", encoding="utf-8").write("\n".join(Lines) + "\n")
    print("\n".join(Lines)); print("→", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        step_run(tuple(int(x) for x in a[1].split("/")) if len(a) > 1 else None)
    elif a[:1] == ["status"]:
        step_status()
    elif a[:1] == ["check"]:
        step_check()
    elif a[:1] == ["report"]:
        step_report()
    elif a[:1] == ["edge"]:
        step_edge()
    else:
        print(__doc__)
