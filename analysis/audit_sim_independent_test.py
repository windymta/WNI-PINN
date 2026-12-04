# -*- coding: utf-8 -*-
"""audit_sim_independent_test.py — INDEPENDENT test for the single-source simulation (response letter, comment 2.1).

Reason: 506 of the 1935 points of the test set coincide with label-grid nodes (in sample); the other 1429 lie exactly half a grid step away.
This test uses continuous random positions NOT used in training, validation or testing.

DESIGN — fixed before looking at any result of the new set; scored ONCE:
  • N = 1000 source positions, r ~ U[1000, 3420] m, z_s ~ U[5, 215] m, rounded to 1 cm (as in
    b_twin_geometry.val_points), position seed POS_SEED = 20261126; checked not to coincide with label nodes, test or validation points.
  • True field: KRAKEN with exactly the 'truth' parameters stored in <reference set>_eval.npz (e_twin_dataset.run_kraken).
  • Array data: exactly the formula of h_twin_eval.py (random complex source per snapshot, white noise, SNR 0 dB defined
    by the mean power per element, L = 100, K = 1). Noise seed 1126 for the rates; 1126, 1127, 1128 for
    the confidence intervals (corresponding to 7 and 7, 8, 9 of the test set).
  • Libraries (only the final configurations of Table 2 in the letter): kraken_truth (search grid), interp (linear interpolation
    from the labels), kraken_coarse (label nodes only), OceanPINN λ=1e5, SIREN-PINN ω0=5 λ=1e7, WNI-PINN (1.5; 0.2) ω0=5 λ=1e8,
    each network with seeds 42, 43, 44. 5 m × 1 m search grid of the eval file.
  • Metrics: P1/P2/P3 with the thresholds of the eval file; mean absolute errors; PINN: mean ± SD (ddof = 1) over training
    seeds. Paired differences: per-position success rate averaged over training seeds and 3 noise
    realizations; 95 % bootstrap CI over positions, 10 000 resamples.

Steps (each call stops after ~110 s and saves what is done; call again to continue):
  python3 audit_sim_independent_test.py truth          # positions + KRAKEN field; KRAKEN self-check against val_truth
  python3 audit_sim_independent_test.py check          # rescores the VALIDATION set (noise seed 7) against the official CSV
  python3 audit_sim_independent_test.py score 1126     # scores the new set (then 1127, 1128); libraries already scored are skipped
  python3 audit_sim_independent_test.py report         # → result_sim_independent_test.txt
numpy only (+ the krakenc/field binaries for the truth step).
"""
import csv, json, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TW = os.path.join(ROOT, "simulation")
sys.path.insert(0, TW)
import b_twin_geometry as B          # noqa: E402
import h_twin_eval as E              # noqa: E402

TAG = E.DEFAULT_TAG
SHORT = "g110x10e21_TsimD216.5"
N_POS, POS_SEED = 1000, 20261126
NOISE_SEEDS = (1126, 1127, 1128)
WORK = os.path.join(HERE, "sim_independent_test")
OUT_TXT = os.path.join(HERE, "result_sim_independent_test.txt")
BUDGET_S = 110.0

PINN = {"OceanPINN 1e5": "oceanpinn_lam1e5", "SIREN-PINN 1e7": "siren_s00p0_s10p00_lam1e7_w5", "WNI-PINN 1e8": "wni_s01p5_s10p20_lam1e8_w5"}
REFS = ["kraken_truth", "interp", "kraken_coarse"]
REF_NAME = {"kraken_truth": "KRAKEN - search grid", "interp": "Linear interpolation from label grid", "kraken_coarse": "KRAKEN - label grid"}


def datasets():
    tr = np.load(os.path.join(TW, "datasets", TAG + ".npz"), allow_pickle=True)
    ev = np.load(os.path.join(TW, "datasets", TAG + "_eval.npz"), allow_pickle=True)
    return tr, ev


def pinn_files():
    """The nine libraries of the final models: {(network, seed): file}; exactly 3 seeds per network."""
    out = {}
    for net, key in PINN.items():
        fs = sorted(f for f in os.listdir(os.path.join(TW, "results"))
                    if re.fullmatch(rf"tw_conjP_{re.escape(SHORT)}_{re.escape(key)}_seed(42|43|44)_\d{{8}}_\d{{6}}__{re.escape(SHORT)}_replica\.npz", f))
        seeds = [int(re.search(r"_seed(\d+)_", f).group(1)) for f in fs]
        assert seeds == [42, 43, 44], (net, fs)
        for s, f in zip(seeds, fs):
            out[(net, s)] = f
    return out


def lib_list():
    return [(n, n) for n in REFS] + [(f"{net}|seed{s}", "pinn:" + f) for (net, s), f in pinn_files().items()]


def simulate(V0, snr, L, seed):
    """Principal eigenvector of the sample covariance — exactly the random-call order of h_twin_eval.main."""
    rng = np.random.default_rng(seed)
    D = []
    for v in V0:
        v = v.astype(complex)
        s = (rng.standard_normal(L) + 1j * rng.standard_normal(L)) / np.sqrt(2)
        sig2 = np.mean(np.abs(v) ** 2) / 10 ** (snr / 10)
        Xs = np.outer(v, s) + np.sqrt(sig2 / 2) * (rng.standard_normal((len(v), L)) + 1j * rng.standard_normal((len(v), L)))
        v = np.linalg.eigh(Xs @ Xs.conj().T / L)[1][:, -1]
        D.append(v / np.linalg.norm(v))
    return np.stack(D, 1).astype(np.complex64)


def errors(lib, D, ev, r_true, z_true):
    iz, ir = E.locate(lib, D)
    return np.abs(ev["r_grid"][ir] - r_true), np.abs(ev["zs_grid"][iz] - z_true)


def rates(dr, dz, thr):
    return [float(np.mean((dr <= a + 1e-6) & (dz <= b + 1e-6))) for a, b in thr]


def positions(ev):
    rng = np.random.default_rng(POS_SEED)
    r = np.round(rng.uniform(B.R_MIN_M, B.R_MAX_M, N_POS), 2)
    zs = np.round(rng.uniform(B.ZS_MIN_M, B.ZS_MAX_M, N_POS), 2)
    rt, zt = B.test_grid()
    assert not (np.isin(r, rt) & np.isin(zs, zt)).any(), "new position coincides with a test point / label node"
    val = set(zip(np.round(ev["val_r"], 2).tolist(), np.round(ev["val_zs"], 2).tolist()))
    assert not any((a, b) in val for a, b in zip(r.tolist(), zs.tolist())), "new position coincides with a validation position"
    return r, zs


def step_truth():
    import e_twin_dataset as G
    tr, ev = datasets()
    kw = json.loads(str(ev["twin_meta"]))["truth"]
    os.makedirs(WORK, exist_ok=True)
    f = os.path.join(WORK, "truth.npz")
    print("[*] KRAKEN:", G.kraken_bin()[0], "| truth parameters:", kw)
    # self-check: regenerate the field at the first 100 validation positions and compare with val_truth of the reference set
    vr, vz = ev["val_r"][:100], ev["val_zs"][:100]
    sd, rr = np.unique(vz), np.unique(vr)
    Pc = G.run_kraken(kw, sd, B.VLA, rr)
    chk = Pc[np.searchsorted(sd, vz), :, np.searchsorted(rr, vr)].astype(np.complex64)
    ref = ev["val_truth"][:100]
    rel = float(np.max(np.abs(chk - ref)) / np.max(np.abs(ref)))
    print(f"[*] KRAKEN self-check on 100 validation positions: maximum relative deviation = {rel:.2e}")
    assert rel < 1e-5, "KRAKEN does not reproduce val_truth of the reference set"
    if os.path.exists(f):
        print("truth.npz already exists — not regenerated"); return
    r, zs = positions(ev)
    vt = np.zeros((N_POS, len(B.VLA)), complex)
    for c in range(0, N_POS, 100):
        sl = slice(c, c + 100)
        sd_c, rr_c = np.unique(zs[sl]), np.unique(r[sl])
        Pc = G.run_kraken(kw, sd_c, B.VLA, rr_c)
        vt[sl] = Pc[np.searchsorted(sd_c, zs[sl]), :, np.searchsorted(rr_c, r[sl])]
    np.savez_compressed(f, r=r, zs=zs, truth=vt.astype(np.complex64), pos_seed=POS_SEED, kraken_truth_kw=json.dumps(kw))
    print(f"✅ {f}: {N_POS} positions, r {r.min():.1f}–{r.max():.1f} m, z_s {zs.min():.2f}–{zs.max():.2f} m")


def run_libs(V0, r_true, z_true, seed, cache_dir, tr, ev):
    """Scores the libraries not yet in cache_dir; one file per library, never overwritten."""
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    D = None
    todo = [(n, src) for n, src in lib_list() if not os.path.exists(os.path.join(cache_dir, n.replace("|", "__") + ".npz"))]
    print(f"[*] noise seed {seed}: {len(todo)} / {len(lib_list())} libraries remaining")
    for n, src in todo:
        if time.time() - t0 > BUDGET_S:
            print("… time budget of this call used up — call again to continue"); return False
        if D is None:
            D = simulate(V0, float(ev["snr_db"]), int(ev["snapshots"]), seed)
        lib = E.load_lib(src if src.startswith("pinn:") else src, tr, ev)
        dr, dz = errors(lib, D, ev, r_true, z_true)
        np.savez_compressed(os.path.join(cache_dir, n.replace("|", "__") + ".npz"), dr=dr.astype(np.float32), dz=dz.astype(np.float32))
        print(f"    {n:28s} xong ({time.time() - t0:5.1f} s)")
    return True


def load_cache(cache_dir):
    out = {}
    for n, _ in lib_list():
        z = np.load(os.path.join(cache_dir, n.replace("|", "__") + ".npz"))
        out[n] = (z["dr"].astype(float), z["dz"].astype(float))
    return out


def step_check():
    tr, ev = datasets()
    cd = os.path.join(WORK, "check_val_s7")
    if not run_libs(ev["val_truth"], ev["val_r"], ev["val_zs"], 7, cd, tr, ev):
        return
    thr = [tuple(t) for t in ev["thresholds"]]
    off = {}
    with open(os.path.join(TW, "results", TAG + "__val_L100.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["subset"] == "all" and str(row["mc"]) == "0" and abs(float(row["snr_db"])) < 1e-9:
                off[row["lib"]] = [float(row["P1"]), float(row["P2"]), float(row["P3"])]
    res = load_cache(cd)
    bad = 0
    print("Check on VALIDATION (noise seed 7): this script  |  official CSV")
    for n, src in lib_list():
        mine = [round(x, 4) for x in rates(*res[n], thr)]
        ref = off[src]
        ok = max(abs(a - b) for a, b in zip(mine, ref)) < 1e-9
        bad += (not ok)
        print(f"  {n:28s} {mine}  |  {ref}  {'✓' if ok else '✗ MISMATCH'}")
    print("→", "every library REPRODUCED" if bad == 0 else f"{bad} libraries MISMATCH")
    assert bad == 0


def step_score(seed):
    assert seed in NOISE_SEEDS, f"the noise seed must be one of {NOISE_SEEDS}"
    tr, ev = datasets()
    T = np.load(os.path.join(WORK, "truth.npz"), allow_pickle=True)
    ok = run_libs(T["truth"], T["r"], T["zs"], seed, os.path.join(WORK, f"points_s{seed}"), tr, ev)
    print("✅ fully scored" if ok else "not finished")


def step_report():
    tr, ev = datasets()
    T = np.load(os.path.join(WORK, "truth.npz"), allow_pickle=True)
    r, zs = T["r"], T["zs"]
    thr = [tuple(t) for t in ev["thresholds"]]
    R = {s: load_cache(os.path.join(WORK, f"points_s{s}")) for s in NOISE_SEEDS}
    L = []
    P = lambda *a: L.append(" ".join(str(x) for x in a))
    P(f"INDEPENDENT TEST — single-source simulation, {N_POS} continuous random positions (position seed {POS_SEED}); SNR {float(ev['snr_db']):g} dB, L = {int(ev['snapshots'])}")
    P(f"Positions: r {r.min():.1f}–{r.max():.1f} m, z_s {zs.min():.2f}–{zs.max():.2f} m; no coincidence with label nodes, test points or validation positions.")
    P(f"Libraries: {len(lib_list())} (3 references + 9 final models). P1/P2/P3 thresholds: {thr}. Script: audit_sim_independent_test.py")
    ok3 = lambda s, n, t=2: ((R[s][n][0] <= thr[t][0] + 1e-6) & (R[s][n][1] <= thr[t][1] + 1e-6)).astype(float)
    sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")

    def block(seeds, title):
        P(""); P(title)
        P(f"{'Replica library':34s} {'P1':>12s} {'P2':>12s} {'P3':>12s} {'mean ΔR (m)':>10s} {'mean ΔZ (m)':>10s}   P3 per training seed")
        for n in REFS:
            v = np.mean([[100 * np.mean(ok3(s, n, t)) for t in range(3)] for s in seeds], axis=0)
            dr = np.mean([R[s][n][0].mean() for s in seeds]); dz = np.mean([R[s][n][1].mean() for s in seeds])
            P(f"{REF_NAME[n]:34s} {v[0]:12.1f} {v[1]:12.1f} {v[2]:12.1f} {dr:10.1f} {dz:10.2f}")
        for net in PINN:
            per = np.array([[np.mean([100 * np.mean(ok3(s, f"{net}|seed{k}", t)) for s in seeds]) for t in range(3)] for k in (42, 43, 44)])
            dr = np.mean([[R[s][f"{net}|seed{k}"][0].mean() for s in seeds] for k in (42, 43, 44)])
            dz = np.mean([[R[s][f"{net}|seed{k}"][1].mean() for s in seeds] for k in (42, 43, 44)])
            f = lambda c: f"{per[:, c].mean():5.1f} ± {sd(per[:, c]):3.1f}"
            P(f"{net:34s} {f(0):>12s} {f(1):>12s} {f(2):>12s} {dr:10.1f} {dz:10.2f}   " + " ".join(f"{x:.2f}" for x in per[:, 2]))

    block((NOISE_SEEDS[0],), f"1. Rates (%), noise seed {NOISE_SEEDS[0]} (main result; PINN: mean ± SD over training seeds)")
    block(NOISE_SEEDS, f"2. Rates (%), mean of the three noise realizations {NOISE_SEEDS}")

    succ = {n: np.mean([ok3(s, n) for s in NOISE_SEEDS], axis=0) for n in REFS}
    for net in PINN:
        succ[net] = np.mean([[ok3(s, f"{net}|seed{k}") for s in NOISE_SEEDS] for k in (42, 43, 44)], axis=(0, 1))
    rng = np.random.default_rng(17)

    def ci(d):
        idx = rng.integers(0, len(d), (10000, len(d)))
        return np.percentile(100 * d[idx].mean(1), [2.5, 97.5])

    P(""); P("3. Paired P3 differences on the same positions, % points [95 % CI, bootstrap 10 000 resamples over positions; mean over seeds and three noise realizations]")
    pairs = [(net, "interp") for net in PINN] + [(net, "kraken_truth") for net in PINN] + [("WNI-PINN 1e8", "SIREN-PINN 1e7"), ("WNI-PINN 1e8", "OceanPINN 1e5"), ("SIREN-PINN 1e7", "OceanPINN 1e5")]
    for a, b in pairs:
        d = succ[a] - succ[b]
        lo, hi = ci(d)
        P(f"   {a:16s} − {REF_NAME.get(b, b):32s}: {100 * d.mean():+6.2f} [{lo:+.2f}; {hi:+.2f}]")

    P(""); P("4. P3 (%) by distance to the nearest label node (mean over seeds and three noise realizations); 'near' = below 1/4 of the label step")
    rn, zn = np.unique(ev["r_nodes"]), np.unique(ev["zs_train"])
    dR = np.min(np.abs(r[:, None] - rn[None, :]), axis=1) / 110.0
    dZ = np.min(np.abs(zs[:, None] - zn[None, :]), axis=1) / 10.0
    cls = {"range near, depth near": (dR < .25) & (dZ < .25), "range mid-cell, depth near": (dR >= .25) & (dZ < .25),
           "range near, depth mid-cell": (dR < .25) & (dZ >= .25), "range mid-cell, depth mid-cell": (dR >= .25) & (dZ >= .25)}
    P(f"{'':34s} " + " ".join(f"{k + ' (n=' + str(int(m.sum())) + ')':>34s}" for k, m in cls.items()))
    for n in ["interp"] + list(PINN):
        P(f"{REF_NAME.get(n, n):34s} " + " ".join(f"{100 * succ[n][m].mean():34.1f}" for m in cls.values()))

    P(""); P("5. P3 FAILURE rate (%) by source depth (mean over seeds and three noise realizations)")
    zc = {"z_s < 20 m": zs < 20, "20–200 m": (zs >= 20) & (zs < 200), "≥ 200 m": zs >= 200}
    P(f"{'':34s} " + " ".join(f"{k + ' (n=' + str(int(m.sum())) + ')':>22s}" for k, m in zc.items()))
    for n in ["interp"] + list(PINN):
        P(f"{REF_NAME.get(n, n):34s} " + " ".join(f"{100 * (1 - succ[n][m]).mean():22.1f}" for m in zc.values()))
    open(OUT_TXT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("→", OUT_TXT)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["truth"]:
        step_truth()
    elif a[:1] == ["check"]:
        step_check()
    elif a[:1] == ["score"]:
        step_score(int(a[1]))
    elif a[:1] == ["report"]:
        step_report()
    else:
        print(__doc__)
