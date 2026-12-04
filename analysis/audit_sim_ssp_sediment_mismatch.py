# -*- coding: utf-8 -*-
"""audit_sim_ssp_sediment_mismatch.py — CONTROLLED ENVIRONMENTAL-MISMATCH STUDY: two one-factor sweeps
(response letter, comment 2.6 of Reviewer #2).

All replica libraries of Table 2 are built for ENVIRONMENT a (the environment of Fig. 2) and kept unchanged; NO network is
retrained. The array data are generated with KRAKEN in ENVIRONMENT b, which differs from a in ONE factor:
  • sweep S — sound-speed profile: c_b(z) = c_a(z)·(1 + p) at every depth of the water column; sediment as in a;
  • sweep T — sediment: the sound speed of the sediment layer (top 1572.3 and bottom 1593.0 m/s) multiplied by (1 + p); water column as in a.
  p ∈ {−3, −2, −1, 0, +1, +2, +3} %. p = 0 is the matched case, shared by both sweeps (it reuses exactly the field stored in
  truth.npz of the independent test, so it equals Table 2). All other parameters (water depth, density, attenuation, lower layers) as in a.

DESIGN — fixed before scoring the test set; each environment is scored ONCE:
  • The ±3 % range was fixed after trial runs on the VALIDATION set (±1 … ±5 %):
    at ±1 % no library is affected; at ±4 % and ±5 % most libraries have already failed.
  • Source positions: the 1000 positions of the independent test (audit_sim_independent_test.py; position seed 20261126).
    Array data: formula of h_twin_eval.py — SNR 0 dB, L = 100, K = 1; noise seed 1126 (the main noise realization of Table 2).
  • Libraries (all of environment a): KRAKEN on the search grid; linear interpolation from the labels; the 9 final models of Table 2
    (OceanPINN λ = 1e5, SIREN-PINN ω0 = 5 λ = 1e7, WNI-PINN (1.5; 0.2) ω0 = 5 λ = 1e8; training seeds 42, 43, 44).
  • Metric: P3 (|ΔR| ≤ 50 m and |Δz| ≤ 4 m); PINN: mean ± SD (ddof = 1) over the training seeds. Paired differences on
    the same positions (PINN: mean over training seeds): PINN − KRAKEN, WNI-PINN − SIREN-PINN, WNI-PINN − OceanPINN;
    95 % bootstrap CI over positions, 10 000 resamples.
  • Auxiliary (describes the mechanism, not used for ranking): NOISE-FREE MFP with the KRAKEN library of a — Bartlett correlation between the field
    of a and of b at the true position, median range bias of the peak.

Steps (each `run` call stops after a time budget; call again to continue):
  python -X utf8 -u analysis/audit_sim_ssp_sediment_mismatch.py run [seconds] [k/n]
  python -X utf8 -u analysis/audit_sim_ssp_sediment_mismatch.py pack     # → sim_ssp_sediment_mismatch/points_s1126.npz
  python -X utf8 -u analysis/audit_sim_ssp_sediment_mismatch.py report   # → result_sim_ssp_sediment_mismatch.txt
Temporary files of each environment: folder in the environment variable LECH_MT_TMP (default: sim_ssp_sediment_mismatch/tam).
numpy + the krakenc/field binaries only.
"""
import sys
sys.dont_write_bytecode = True
import importlib.util, json, os, time   # noqa: E402
import numpy as np                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "sim_ssp_sediment_mismatch")
TMP = os.environ.get("LECH_MT_TMP") or os.path.join(WORK, "tam")
PACK = os.path.join(WORK, "points_s1126.npz")
OUT_TXT = os.path.join(HERE, "result_sim_ssp_sediment_mismatch.txt")

_spec = importlib.util.spec_from_file_location("aud2611", os.path.join(HERE, "audit_sim_independent_test.py"))
AUD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AUD)            # adds simulation/ to sys.path; reuses datasets(), pinn_files(), simulate(), errors()
B, E = AUD.B, AUD.E
import e_twin_dataset as G               # noqa: E402
A = G.A

NOISE_SEED = 1126
PCT = (-3, -2, -1, 0, 1, 2, 3)
NETS = list(AUD.PINN)                    # OceanPINN 1e5, SIREN-PINN 1e7, WNI-PINN 1e8
SEEDS = (42, 43, 44)
SED0 = dict(A.SED1)
Z0, C0 = A.SSP["sim"]
for _p in PCT:
    A.SSP[f"pct{_p:+d}"] = (Z0, C0 * (1 + _p / 100.0))


def lib_list():
    return [("kraken_truth", "kraken_truth"), ("interp", "interp")] + \
           [(f"{net}|seed{s}", "pinn:" + f) for (net, s), f in AUD.pinn_files().items()]


def env_list():
    """[(name, kind, p)] — 'khop' (matched) first, then sweep S (sound-speed profile), then sweep T (sediment)."""
    return [("khop", "0", 0)] + [(f"S{p:+d}", "S", p) for p in PCT if p] + [(f"T{p:+d}", "T", p) for p in PCT if p]


def field(kind, p, kw_a, r, zs):
    """KRAKEN field of environment b at the test positions."""
    kw = dict(kw_a, ssp=f"pct{p:+d}") if kind == "S" else dict(kw_a)
    if kind == "T":
        A.SED1 = dict(SED0, c=(SED0["c"][0] * (1 + p / 100.0), SED0["c"][1] * (1 + p / 100.0)))
    try:
        vt = np.zeros((len(r), len(B.VLA)), complex)
        for c in range(0, len(r), 100):
            sl = slice(c, c + 100)
            sd_c, rr_c = np.unique(zs[sl]), np.unique(r[sl])
            Pc = G.run_kraken(kw, sd_c, B.VLA, rr_c)
            vt[sl] = Pc[np.searchsorted(sd_c, zs[sl]), :, np.searchsorted(rr_c, r[sl])]
    finally:
        A.SED1 = dict(SED0)
    return vt.astype(np.complex64)


def test_set():
    T = np.load(os.path.join(AUD.WORK, "truth.npz"), allow_pickle=True)
    return T["r"], T["zs"], T["truth"], json.loads(str(T["kraken_truth_kw"]))


def step_run(budget, part):
    tr, ev = AUD.datasets()
    r, zs, V0, kw_a = test_set()
    rg, zg = ev["r_grid"], ev["zs_grid"]
    os.makedirs(TMP, exist_ok=True)
    names = [n for n, _ in lib_list()]
    t0, libs, left, done = time.time(), None, 0, 0
    for i, (name, kind, p) in enumerate(env_list()):
        if part is not None and i % part[1] != part[0]:
            continue
        f = os.path.join(TMP, f"env_{name}.npz")
        if os.path.exists(f):
            continue
        if time.time() - t0 > budget:
            left += 1
            continue
        if libs is None:
            libs = [E.load_lib(src, tr, ev) for _, src in lib_list()]
        t1 = time.time()
        V = V0 if kind == "0" else field(kind, p, kw_a, r, zs)
        D = AUD.simulate(V, float(ev["snr_db"]), int(ev["snapshots"]), NOISE_SEED)
        dr, dz = np.zeros((len(libs), len(r)), np.float32), np.zeros((len(libs), len(r)), np.float32)
        for j, lib in enumerate(libs):
            dr[j], dz[j] = AUD.errors(lib, D, ev, r, zs)
        if kind == "0":                      # self-check: equals the stored points of Table 2
            for j, n in enumerate(names):
                ref = np.load(os.path.join(AUD.WORK, f"points_s{NOISE_SEED}", n.replace("|", "__") + ".npz"))
                assert np.array_equal(dr[j], ref["dr"]) and np.array_equal(dz[j], ref["dz"]), f"b = a does not reproduce Table 2: {n}"
            print("    b = a: the points of Table 2 are reproduced exactly ✓")
        D0 = (V / np.linalg.norm(V, axis=1, keepdims=True)).T.astype(np.complex64)      # noise-free, KRAKEN library of a
        iz, ir = E.locate(libs[0], D0)
        bart = np.abs(np.sum(np.conj(V0.astype(complex)) * V.astype(complex), 1)) ** 2 / (np.sum(np.abs(V0) ** 2, 1) * np.sum(np.abs(V) ** 2, 1))
        part_f = os.path.join(TMP, f"part_{name}.npz")
        np.savez_compressed(part_f, dr=dr, dz=dz, sr0=(rg[ir] - r).astype(np.float32), sz0=(zg[iz] - zs).astype(np.float32),
                            bart=bart.astype(np.float32), libs=np.array(names))
        os.replace(part_f, f)
        done += 1
        print(f"    {i:2d} {name:5s} xong ({time.time() - t1:5.1f} s)", flush=True)
    print(f"[*] this call scored {done} environments; remaining (in the assigned part): {left}")


def step_pack():
    envs = env_list()
    miss = [n for n, _, _ in envs if not os.path.exists(os.path.join(TMP, f"env_{n}.npz"))]
    assert not miss, f"{len(miss)} environments not yet scored: {miss}"
    names = [n for n, _ in lib_list()]
    Z = [np.load(os.path.join(TMP, f"env_{n}.npz"), allow_pickle=True) for n, _, _ in envs]
    assert all(list(z["libs"]) == names for z in Z)
    os.makedirs(WORK, exist_ok=True)
    r, zs, _, kw_a = test_set()
    design = dict(noise_seed=NOISE_SEED, pct=list(PCT), sed_c=list(SED0["c"]), kraken_a=kw_a,
                  pinn_files={f"{k[0]}|seed{k[1]}": v for k, v in AUD.pinn_files().items()})
    np.savez_compressed(PACK, envs=np.array([n for n, _, _ in envs]), libs=np.array(names), r=r, zs=zs,
                        **{k: np.stack([z[k] for z in Z]) for k in ("dr", "dz", "sr0", "sz0", "bart")}, design=json.dumps(design, ensure_ascii=False))
    print(f"✅ {PACK}: {len(envs)} environments × {len(names)} libraries × {Z[0]['dr'].shape[1]} positions ({os.path.getsize(PACK) / 1e6:.2f} MB)")


def step_report():
    Zp = np.load(PACK, allow_pickle=True)
    envs, libs = [str(x) for x in Zp["envs"]], [str(x) for x in Zp["libs"]]
    design = json.loads(str(Zp["design"]))
    r = Zp["r"]
    tr, ev = AUD.datasets()
    thr = [tuple(t) for t in ev["thresholds"]]
    ok = ((Zp["dr"] <= thr[2][0] + 1e-6) & (Zp["dz"] <= thr[2][1] + 1e-6)).astype(float)
    okr = (Zp["dr"] <= thr[2][0] + 1e-6).astype(float)
    p3 = 100 * ok.mean(-1)
    ie = {n: i for i, n in enumerate(envs)}
    il = {n: i for i, n in enumerate(libs)}
    sd = lambda x: float(np.std(x, ddof=1))
    per = lambda e, net: np.array([p3[ie[e], il[f"{net}|seed{s}"]] for s in SEEDS])
    succ = lambda e, net: np.mean([ok[ie[e], il[f"{net}|seed{s}"]] for s in SEEDS], axis=0)
    env_of = lambda kind, p: "khop" if p == 0 else f"{kind}{p:+d}"
    L = []
    P = lambda *a: L.append(" ".join(str(x) for x in a))
    P("CONTROLLED ENVIRONMENTAL-MISMATCH STUDY — two one-factor sweeps; replica libraries of Table 2 (environment a), array data generated in environment b")
    P(f"Source positions: {ok.shape[2]} positions of the independent test (position seed {AUD.POS_SEED}); SNR {float(ev['snr_db']):g} dB, L = {int(ev['snapshots'])}, noise seed {design['noise_seed']}.")
    P(f"P3: |ΔR| ≤ {thr[2][0]:g} m and |Δz| ≤ {thr[2][1]:g} m. PINN: mean ± SD over the three training seeds. Script: audit_sim_ssp_sediment_mismatch.py")
    cmin, cmax, cs = float(C0.min()), float(C0.max()), design["sed_c"]
    head = f"{'p':>5s} {'Δc (m/s)':>14s} {'KRAKEN':>8s} {'Interp.':>8s} " + " ".join(f"{n:>14s}" for n in NETS) + "   | noise-free, KRAKEN library of a: mean Bartlett at the true position; median range bias (%); P3 (%)"
    for kind, title, lo, hi in (("S", "1. Sweep S — sound-speed profile of the water column: c_b(z) = c_a(z)·(1 + p); sediment as in a", cmin, cmax),
                                ("T", "2. Sweep T — sound speed of the sediment layer multiplied by (1 + p); water column as in a", cs[0], cs[1])):
        P(""); P(title + " — P3 (%)"); P(head)
        for p in design["pct"]:
            e = env_of(kind, p)
            f = lambda net: f"{per(e, net).mean():5.1f} ± {sd(per(e, net)):3.1f}"
            sr0, sz0 = Zp["sr0"][ie[e]], Zp["sz0"][ie[e]]
            near = np.abs(sr0) <= 300
            ok0 = (np.abs(sr0) <= thr[2][0] + 1e-6) & (np.abs(sz0) <= thr[2][1] + 1e-6)
            P(f"{p:+4d}% {lo * p / 100:+6.1f}…{hi * p / 100:+6.1f} {p3[ie[e], il['kraken_truth']]:8.1f} {p3[ie[e], il['interp']]:8.1f} " + " ".join(f"{f(n):>14s}" for n in NETS)
              + f"   | {Zp['bart'][ie[e]].mean():.3f}; {100 * np.median(sr0[near] / r[near]):+.2f}; {100 * ok0.mean():.1f}")

    rng = np.random.default_rng(17)

    def ci(dv):
        idx = rng.integers(0, len(dv), (10000, len(dv)))
        return np.percentile(100 * dv[idx].mean(1), [2.5, 97.5])

    def fmt(dv):
        lo, hi = ci(dv)
        return f"{100 * dv.mean():+6.1f} [{lo:+.1f}; {hi:+.1f}]"

    P(""); P("3. Paired P3 differences on the same positions, % points [95 % CI, bootstrap 10 000 resamples over positions]: PINN − KRAKEN")
    for e in envs:
        P(f"   {e:5s} " + " | ".join(f"{n.split()[0]} − KRAKEN: {fmt(succ(e, n) - ok[ie[e], il['kraken_truth']])}" for n in NETS))
    P(""); P("4. Paired P3 differences between the PINNs, % points [95 % CI]")
    for e in envs:
        P(f"   {e:5s} WNI − SIREN: {fmt(succ(e, 'WNI-PINN 1e8') - succ(e, 'SIREN-PINN 1e7'))} | WNI − Ocean: {fmt(succ(e, 'WNI-PINN 1e8') - succ(e, 'OceanPINN 1e5'))}"
          f" | SIREN − Ocean: {fmt(succ(e, 'SIREN-PINN 1e7') - succ(e, 'OceanPINN 1e5'))}")
    P(""); P("5. P3 (%) per range band: KRAKEN / mean of the three PINNs; and the range-only rate (|ΔR| ≤ 50 m) over all ranges")
    pin = [il[f"{n}|seed{s}"] for n in NETS for s in SEEDS]
    for e in envs:
        s = []
        for lo, hi in ((1000, 1800), (1800, 2600), (2600, 3420)):
            m = (r >= lo) & (r < hi)
            s.append(f"{lo}–{hi} m: {100 * ok[ie[e], il['kraken_truth']][m].mean():5.1f} / {100 * ok[ie[e]][pin][:, m].mean():5.1f}")
        P(f"   {e:5s} " + " | ".join(s) + f" | range only: {100 * okr[ie[e], il['kraken_truth']].mean():5.1f} / {100 * okr[ie[e]][pin].mean():5.1f}")
    open(OUT_TXT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("→", OUT_TXT)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        rest = a[1:]
        budget = float(rest[0]) if rest and "/" not in rest[0] else 110.0
        part = next((tuple(int(v) for v in x.split("/")) for x in rest if "/" in x), None)
        step_run(budget, part)
    elif a[:1] == ["pack"]:
        step_pack()
    elif a[:1] == ["report"]:
        step_report()
    else:
        print(__doc__)
