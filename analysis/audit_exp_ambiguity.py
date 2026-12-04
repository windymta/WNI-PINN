# -*- coding: utf-8 -*-
"""
audit_exp_ambiguity.py — Comment 3.5 (Reviewer #3): range–depth ambiguity surfaces of MF-MUSIC on the SWellEx-96 measured data.

Steps (no training; numpy + scipy only, no torch needed):
  1. Rebuild the replica libraries of the 9 reported models (OceanPINN λ = 1e5, SIREN-PINN λ = 1e7, WNI-PINN λ = 1e8; seeds 42–44; label set n504)
     with numpy from the .pth files, and the calibrated KRAKEN replica of the reported runs (adiabatic, D1 = 204 m, s0 = 0, s1 = 0.02 km,
     CInt.High = 1600 m/s, CTD of each event), on exactly the search grid of those runs. Linear interpolation from the 24 labeled snapshots
     (reference B2 of h_leg_eval_exp.py) exists only at the labeled source depth, so it has only a range cut.
  2. For EVERY window of T1 (receding leg of S5) and T2 (S59): single-source MF-MUSIC spectrum 1 / (1 − |w^H e_1|²), with w the normalized replica and
     e_1 the dominant eigenvector of the sample covariance matrix (30 snapshots) — identical to 1 / Σ|w^H E_n|² of d_mf_subspace_lib.mf_music_2D;
     the peak is picked exactly as in mf_music_2D and CHECKED WINDOW BY WINDOW against the official *_track.txt files.
  3. Features of the ambiguity surface in each window, after normalization by its own maximum:
       - −3 dB main-lobe width in range (cut through the peak, at the estimated depth) and in depth (at the estimated range);
       - highest side-lobe level: highest local maximum OUTSIDE the tolerance box (±55 m, ±5 m) around the main peak (dB relative to the peak);
       - number of spurious peaks: local maxima outside that box and above −3 dB;
       - surface level at the true position (maximum within the tolerance box around the true position), correlation |w^H e_1|² at the peak and at the true position.
     The same quantities on the cut at z_s = 9 m ("known z_s" mode), where the interpolation from the labels is also available.
  4. Representative cases are chosen by ONE FIXED RULE (not by looking at the figures): in each test, z_s-search mode and 9 models
     (3 networks × 3 seeds); "success" = windows where all 9 models meet 𝒫exp, "large error" = windows where all 9 models fail; the
     windows of each group are sorted by the mean absolute range error of the 9 models and the middle one (lower median) is taken. The ambiguity surfaces of these
     cases are saved for KRAKEN and the three networks (seed 42), together with the 9 m cuts of all five replicas.

Output: analysis/result_exp_ambiguity.txt   (tables and checks)
     analysis/exp_ambiguity.npz           (ambiguity surfaces of the representative cases + per-window features; read by figures/s_plot_exp_ambiguity.py)

Run from the repository root (about 3 min; requires KRAKEN as h_E1_kraken_baseline_exp.py):
  python -X utf8 -u analysis/audit_exp_ambiguity.py
Options: --cache <folder> to save/reload the replica libraries (rep_*.npy, about 100 MB); --out_dir <folder> to write the results elsewhere.
"""
import os, sys, io, glob, time, zipfile, pickle, argparse, tempfile, shutil, types
sys.dont_write_bytecode = True
import numpy as np
from scipy import ndimage
from scipy.special import hankel1

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NEW = os.path.join(ROOT, "experimental")
sys.path.insert(0, NEW)
import h_leg_eval_exp as H                                                                   # noqa: E402  (load_event, test_mask, principal_vectors, baselines, read_track, align)

RG_KM = np.arange(0.90, 3.5 + 0.005, 0.01)                 # search grid of the reported runs (h_mf_subspace_pinn_test_exp.py): 0.90–3.50 km
RG = RG_KM * 1000.0                                        # m
ZG = np.arange(5.0, 216.0, 1.0)                            # m
STEP_R, STEP_Z = 10.0, 1.0
K0 = 2 * np.pi * 109.0 / 1500.0
TOL_R, TOL_Z, ZS = float(H.TOL_R), float(H.TOL_Z), float(H.ZS_TRUE)
IZS = int(np.argmin(np.abs(ZG - ZS)))
NB8 = ndimage.generate_binary_structure(2, 2)
SEEDS = (42, 43, 44)
NETS = (("ocean", "OceanPINN", "plainsine256_lam1e5"), ("siren", "SIREN-PINN", "winner_s00p0_s10p00_lam1e7_w5"), ("wni", "WNI-PINN", "winner_s01p5_s10p20_lam1e8_w5"))
KR_DIR = "exp_KRAKEN_ctdmatched_nominal_cH1600_adiaD204s0-0p02_src25appn504_music"
DATASET = "swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_dr110m_vla21of21_src25_max_abs_n504.npz"
TESTS = (("T1", "s5", "retreat"), ("T2", "s59", "all"))
SHOW = ("kraken", "ocean_42", "siren_42", "wni_42")        # ambiguity surfaces saved for plotting
CUTS = ("kraken", "interp", "ocean_42", "siren_42", "wni_42")
BANDS = {"T1": ((900, 1300), (1300, 1700), (1700, 2100), (2100, 2600)), "T2": ((900, 1300), (1300, 1700), (1700, 2100), (2100, 2500), (2500, 2900), (2900, 3500))}

# ───────────────────────── reading .pth without torch ─────────────────────────
_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16, "LongStorage": np.int64,
       "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


def load_pth(path):
    zf = zipfile.ZipFile(path)
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
    pre = pkl[:-len("data.pkl")]
    cache = {}

    def rebuild(storage, offset, size, stride, *a, **k):
        it = storage.itemsize
        return np.array(np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size), strides=tuple(s * it for s in stride)))

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.startswith("torch"):
                if name in _DT: return ("__st__", name)
                if name == "_rebuild_tensor_v2": return rebuild
                if name == "_rebuild_parameter": return lambda d, *a, **k: d
                return lambda *a, **k: None
            try:
                return super().find_class(mod, name)
            except (ImportError, AttributeError):                                    # file saved with numpy 1.x read on numpy 2.x, or vice versa
                for a, b in (("numpy.core", "numpy._core"), ("numpy._core", "numpy.core")):
                    if mod.startswith(a):
                        return super().find_class(mod.replace(a, b, 1), name)
                raise

        def persistent_load(self, pid):
            _, st, key, loc, numel = pid
            if key not in cache:
                cache[key] = np.frombuffer(zf.read(pre + "data/" + key), dtype=_DT[st[1]])
            return cache[key]
    return U(io.BytesIO(zf.read(pkl))).load()


# ───────────────────────── replica libraries ─────────────────────────
def model_path(pattern, seed):
    v = [f for f in glob.glob(os.path.join(NEW, "pinn_models_exp", "*n504*%s_seed%d_*.pth" % (pattern, seed))) if "_ep" not in os.path.basename(f)]
    if len(v) != 1:
        raise SystemExit(f"Exactly one final .pth file expected for {pattern} seed {seed}, found {len(v)}: {v}")
    return v[0]


def pinn_replica(pth, vla, batch=100000):
    """As generate_3d_replica of h_mf_subspace_pinn_test_exp.py: grid (z_s, z_r, r) 'ij', float32 inputs (r, z_r, z_s) normalized to [−1, 1],
    sine network with scale ω0 (ω0 = 1 for OceanPINN), output (Re, Im) of the envelope; replica = envelope · γ · H0^(1)(k0 r). Returns (n_zs, n_zr, n_r)."""
    ck = load_pth(pth); sd = ck["model_state"]; arch = ck.get("arch", {}) or {}
    w0 = arch.get("omega_0", 10.0); w0 = np.float32(1.0 if w0 is None else w0); nl = int(arch.get("num_layers", 5))
    W = [sd[f"net.{i}.linear.weight"].astype(np.float32) for i in range(nl)]; b = [sd[f"net.{i}.linear.bias"].astype(np.float32) for i in range(nl)]
    Wo, bo = sd[f"net.{nl}.weight"].astype(np.float32), sd[f"net.{nl}.bias"].astype(np.float32)
    lo, hi = np.asarray(ck["X_min"], np.float32), np.asarray(ck["X_max"], np.float32); gamma = float(ck.get("gamma", 1.0))
    Zs, Zr, R = np.meshgrid(ZG, vla, RG, indexing="ij")
    X = np.vstack((R.ravel(), Zr.ravel(), Zs.ravel())).T.astype(np.float32)
    out = np.empty((len(X), 2), np.float32)
    for i in range(0, len(X), batch):
        h = (np.float32(2.0) * (X[i:i + batch] - lo) / (hi - lo) - np.float32(1.0)).astype(np.float32)
        for Wi, bi in zip(W, b):
            h = np.sin(w0 * (h @ Wi.T + bi))
        out[i:i + batch] = h @ Wo.T + bo
    env = (out[:, 0].astype(np.float64) + 1j * out[:, 1].astype(np.float64)) * gamma
    return (env * hankel1(0, K0 * R.ravel())).reshape(len(ZG), len(vla), len(RG))


def kraken_replicas():
    """Calibrated KRAKEN replica of the reported run KR_DIR, for S5 and S59 (CTD of each event). KRAKEN temporary files are kept outside the repository."""
    try:
        import torch  # noqa: F401
    except ImportError:                                                              # machine without torch: h_E1 only needs the module name at import
        t = types.ModuleType("torch"); t.cuda = types.SimpleNamespace(is_available=lambda: False); t.device = lambda *a, **k: "cpu"; t.no_grad = lambda: None
        sys.modules["torch"] = t
        m = types.ModuleType("d_oceanpinn_model"); m.load_model_from_checkpoint = lambda *a, **k: None; sys.modules["d_oceanpinn_model"] = m
    cwd = os.getcwd(); sys.path.insert(0, NEW); os.chdir(NEW)
    import h_E1_kraken_baseline_exp as e1                                           # noqa: E402
    envs = {ev: e1.load_env(ev) for ev in ("S5", "S59")}                             # imported while the working folder is still the root: the environment module adds the KRAKEN binaries to PATH by relative path
    tmp = tempfile.mkdtemp(prefix="mmh_"); out = {}
    try:
        os.chdir(tmp); e1.TMP_DIR = "t"                                              # KRAKEN .env/.mod/.prt files: system temporary folder, deleted when done
        zr = np.asarray(e1.ht.RECEIVE_ARRAY, float)
        for ev in ("S5", "S59"):
            env = envs[ev]
            assert abs(float(env.frequency) - 109.0) < 0.5, env.frequency
            env.cint = type(env.cint)(Low=env.cint.Low, High=1600.0)
            rep = e1.adiabatic_library(env, e1.make_ssp, RG_KM, ZG, zr, f"amb_{ev}", 204.0, 0.0, 0.02, 0.0, 0.0, 0.0)
            assert rep.shape == (len(ZG), len(zr), len(RG)) and np.all(np.isfinite(rep))
            out[ev.lower()] = rep
    finally:
        os.chdir(cwd); shutil.rmtree(tmp, ignore_errors=True)
    return out


def unit_conj(rep):
    """(n_zs, n_zr, n_r) → conjugate of the normalized replica, (n_zs, n_r, n_zr): multiplied by e_1 gives w^H e_1."""
    W = np.transpose(rep, (0, 2, 1)).astype(np.complex128)
    n = np.linalg.norm(W, axis=2, keepdims=True)
    return np.divide(W, n, out=np.zeros_like(W), where=n > 1e-12).conj()


# ───────────────────────── features of one surface / one cut ─────────────────────────
def music(p):
    d = 1.0 - p
    return np.divide(1.0, d, out=np.full_like(d, 1e12), where=d > 1e-12)


def width3(v, i, step):
    """Width (in units of step) of the contiguous segment around index i where v ≥ v[i]/2 (−3 dB), linearly interpolated at the two crossings."""
    h = 0.5 * v[i]; n = len(v); a = i
    while a > 0 and v[a - 1] >= h: a -= 1
    left = a - (v[a] - h) / (v[a] - v[a - 1]) if a > 0 else float(a)
    b = i
    while b < n - 1 and v[b + 1] >= h: b += 1
    right = b + (v[b] - h) / (v[b] - v[b + 1]) if b < n - 1 else float(b)
    return (right - left) * step


def db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-30))


def surface_stats(p, rt):
    """p = |w^H e_1|² on the grid (n_zs, n_r); rt = true range (m). The peak is picked as in mf_music_2D (local maximum, 8-neighbourhood, not below the median)."""
    s = music(p); s = s / s.max()
    lm = (ndimage.maximum_filter(s, footprint=NB8) == s); lm[s < np.median(s)] = False
    rr, cc = np.where(lm); o = np.argsort(s[rr, cc])[::-1]; rr, cc = rr[o], cc[o]
    iz, ir = int(rr[0]), int(cc[0])
    far = (np.abs(RG[cc] - RG[ir]) > TOL_R) | (np.abs(ZG[rr] - ZG[iz]) > TOL_Z)
    lv = s[rr[far], cc[far]]
    box = np.ix_(np.abs(ZG - ZS) <= TOL_Z, np.abs(RG - rt) <= TOL_R)
    out = dict(r_est=RG[ir], z_est=ZG[iz], cmax=p.max(), ctrue=p[box].max(), ltrue=db(s[box].max()),
               w3r=width3(s[iz, :], ir, STEP_R), w3z=width3(s[:, ir], iz, STEP_Z),
               psl=db(lv[0]) if lv.size else np.nan, n3=float((lv >= 0.5).sum()),
               r_sl=RG[cc[far][0]] if lv.size else np.nan, z_sl=ZG[rr[far][0]] if lv.size else np.nan)
    return out, s


def cut_stats(p1, rt):
    """Range cut at the labeled source depth (known-z_s mode): p1 = |w^H e_1|² (n_r,), normalized by the maximum of the cut itself."""
    v = music(p1); v = v / v.max(); i = int(np.argmax(v))
    l1 = np.r_[v[0] > v[1], (v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]), v[-1] > v[-2]]
    f1 = l1 & (np.abs(RG - RG[i]) > TOL_R); near = np.abs(RG - rt) <= TOL_R
    jt = int(np.argmin(np.abs(RG - rt))); a, b = min(i, jt), max(i, jt)
    j = np.where(f1)[0]; j = j[np.argmax(v[j])] if j.size else -1
    out = dict(r_fix=RG[i], cmax_fix=p1.max(), ctrue_fix=p1[near].max(), ltrue_fix=db(v[near].max()), w3r_fix=width3(v, i, STEP_R),
               psl_fix=db(v[j]) if j >= 0 else np.nan, n3_fix=float((v[f1] >= 0.5).sum()), r_sl_fix=RG[j] if j >= 0 else np.nan,
               inlobe_fix=float(v[a:b + 1].min() >= 0.5))
    return out, v


def official(rid, ev, E, dtag):
    if rid == "kraken":
        d = [os.path.join(NEW, "test_results_exp", KR_DIR)]
    else:
        net, seed = rid.split("_"); pat = [p for k, _, p in NETS if k == net][0]
        d = [x for x in glob.glob(os.path.join(NEW, "test_results_exp", "*n504*%s_seed%s_*" % (pat, seed))) if "_ep" not in os.path.basename(x)]
    assert len(d) == 1 and os.path.isdir(d[0]), (rid, d)
    f = glob.glob(os.path.join(d[0], f"*_{ev}_exp_all_{dtag}_21vla_track.txt")); assert len(f) == 1, (rid, ev, dtag, f)
    return H.align(E, H.read_track(f[0]))


def med(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def pct(m):
    m = np.asarray(m, float)
    return 100.0 * float(np.mean(m)) if m.size else float("nan")


def main():
    ap = argparse.ArgumentParser(description="Comment 3.5: range–depth ambiguity surfaces of MF-MUSIC on the measured data")
    ap.add_argument("--cache", default="", help="folder to save/reload the replica libraries rep_*.npy (default: not saved)")
    ap.add_argument("--out_dir", default=HERE, help="output folder (default: analysis/)")
    a = ap.parse_args()
    t_all = time.time(); lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)

    def cached(rid, build):
        f = os.path.join(a.cache, f"rep_{rid}.npy") if a.cache else ""
        if f and os.path.isfile(f):
            return np.load(f)
        rep = build().astype(np.complex64)                                           # always complex64 so that runs with and without --cache give the same results
        if f:
            os.makedirs(a.cache, exist_ok=True); np.save(f, rep)
        return rep

    # ── measured data, windows, dominant eigenvectors ──
    E = {ev: H.load_event(ev, "src25") for ev in ("s5", "s59")}
    for ev in E:
        E[ev]["e1"] = H.principal_vectors(E[ev]["S"], E[ev]["idx"], np.arange(21))
    WIN = {t: np.where(H.test_mask(E[ev], leg, 900.0, 3500.0))[0] for t, ev, leg in TESTS}
    EVT = {t: ev for t, ev, _ in TESTS}
    vla = np.load(os.path.join(H.STFT, "stft_raw_s5.npz"), allow_pickle=True)["vla_depths_m"].astype(np.float64)
    assert (len(WIN["T1"]), len(WIN["T2"])) == (653, 2166), {t: len(w) for t, w in WIN.items()}
    say(f"RANGE–DEPTH AMBIGUITY SURFACES OF MF-MUSIC ON THE MEASURED DATA (comment 3.5) — {time.strftime('%d/%m/%Y %H:%M')}")
    say(f"Search grid: {len(RG)} ranges ({RG[0]:.0f}–{RG[-1]:.0f} m) × {len(ZG)} source depths ({ZG[0]:.0f}–{ZG[-1]:.0f} m); 21-element array; {H.K}-snapshot windows.")
    say(f"T1 = receding leg of S5: {len(WIN['T1'])} windows, true range {E['s5']['r_true'][WIN['T1']].min():.0f}–{E['s5']['r_true'][WIN['T1']].max():.0f} m; "
        f"T2 = S59: {len(WIN['T2'])} windows, {E['s59']['r_true'][WIN['T2']].min():.0f}–{E['s59']['r_true'][WIN['T2']].max():.0f} m.")
    say(f"Thresholds: |ΔR| ≤ {TOL_R:g} m; |Δz_s| ≤ {TOL_Z:g} m around z_s = {ZS:g} m. Side lobes/spurious peaks: local maxima outside the box ±{TOL_R:g} m, ±{TOL_Z:g} m around the main peak.")

    # ── replica libraries ──
    LIB = {}                                                                         # rid → {ev: conj(normalized replica)}
    t0 = time.time()
    if a.cache and all(os.path.isfile(os.path.join(a.cache, f"rep_kraken_{ev}.npy")) for ev in ("s5", "s59")):
        kr = {ev: np.load(os.path.join(a.cache, f"rep_kraken_{ev}.npy")) for ev in ("s5", "s59")}
    else:
        kr = {ev: r.astype(np.complex64) for ev, r in kraken_replicas().items()}
        if a.cache:
            os.makedirs(a.cache, exist_ok=True)
            for ev in kr: np.save(os.path.join(a.cache, f"rep_kraken_{ev}.npy"), kr[ev])
    LIB["kraken"] = {ev: unit_conj(kr[ev]) for ev in kr}; del kr
    for net, label, pat in NETS:
        for seed in SEEDS:
            pth = model_path(pat, seed)
            w = unit_conj(cached(f"{net}_{seed}", lambda: pinn_replica(pth, vla)))
            LIB[f"{net}_{seed}"] = {"s5": w, "s59": w}
    D5 = np.load(os.path.join(H.DSDIR, DATASET), allow_pickle=True)
    lib_idx = D5["idx_train_snap"].astype(int); assert len(lib_idx) == 24 and len(np.unique(np.asarray(D5["vla_subset"], dtype=int))) == 21
    bl = H.baselines(E["s5"], {"vla": vla}, lib_idx, np.arange(21)); assert np.allclose(bl["B2"][0], RG)
    WB = (bl["B2"][1] / np.linalg.norm(bl["B2"][1], axis=0, keepdims=True)).conj().T   # (n_r, 21): conjugate of the normalized interpolated replica
    say(f"Replica libraries: calibrated KRAKEN ({KR_DIR}), 9 PINN models (n504), linear interpolation from {len(lib_idx)} labeled snapshots — built/read in {time.time() - t0:.0f} s.")

    # ── features in every window; check against the official tracks ──
    MET = {}
    say(); say("1. CHECK OF THE ESTIMATED PEAKS AGAINST THE OFFICIAL *_track.txt FILES (matching windows / total)")
    for rid in LIB:
        for t, ev, _ in TESTS:
            idx = WIN[t]; rt = E[ev]["r_true"][idx]; e1 = E[ev]["e1"][idx]; Wc = LIB[rid][ev]
            rows = []
            for q in range(len(idx)):
                p = np.abs(Wc @ e1[q]) ** 2
                o2, _ = surface_stats(p, rt[q]); o1, _ = cut_stats(p[IZS], rt[q]); o2.update(o1); rows.append(o2)
            M = {k: np.array([r[k] for r in rows], float) for k in rows[0]}; M["r_true"] = rt; M["win"] = idx.astype(float); MET[(rid, t)] = M
            ro_s, zo_s = official(rid, ev, E[ev], "zsscan5to215m"); ro_f, _ = official(rid, ev, E[ev], "zsfixed9m")
            ms = int(np.sum((np.abs(M["r_est"] - ro_s[idx]) < 0.5) & (np.abs(M["z_est"] - zo_s[idx]) < 0.01))); mf = int(np.sum(np.abs(M["r_fix"] - ro_f[idx]) < 0.5))
            say(f"   {rid:9s} {t}: z_s search {ms}/{len(idx)}, known z_s {mf}/{len(idx)}")
            assert ms >= len(idx) - 2 and mf >= len(idx) - 2, "estimated peaks do not match the official tracks"
    for t, ev, _ in TESTS:                                                           # interpolation: range cut only
        idx = WIN[t]; rt = E[ev]["r_true"][idx]; e1 = E[ev]["e1"][idx]
        rows = [cut_stats(np.abs(WB @ e1[q]) ** 2, rt[q])[0] for q in range(len(idx))]
        M = {k: np.array([r[k] for r in rows], float) for k in rows[0]}; M["r_true"] = rt; M["win"] = idx.astype(float); MET[("interp", t)] = M
        ref = H.baseline_estimates(E[ev], {"B2": bl["B2"]}, np.arange(21))["B2"][idx]
        say(f"   {'interp':9s} {t}: known z_s {int(np.sum(np.abs(M['r_fix'] - ref) < 0.5))}/{len(idx)} (against h_leg_eval_exp.baseline_estimates)")
        assert np.allclose(M["r_fix"], ref)

    GROUPS = [("KRAKEN", ["kraken"]), ("Interpolation", ["interp"])] + [(label, [f"{net}_{s}" for s in SEEDS]) for net, label, _ in NETS]

    def cat(reps, t, k):
        return np.concatenate([MET[(r, t)][k] for r in reps])

    def ok_scan(reps, t):
        return (np.abs(cat(reps, t, "r_est") - cat(reps, t, "r_true")) <= TOL_R + 1e-6) & (np.abs(cat(reps, t, "z_est") - ZS) <= TOL_Z + 1e-6)

    def ok_fix(reps, t):
        return np.abs(cat(reps, t, "r_fix") - cat(reps, t, "r_true")) <= TOL_R + 1e-6

    say(); say("2. SUCCESS RATES (%) — must match the measured-data table of the letter (each seed; mean ± sample standard deviation)")
    for name, reps in GROUPS:
        for t, _, _ in TESTS:
            f = [pct(ok_fix([r], t)) for r in reps]; s = [pct(ok_scan([r], t)) for r in reps] if name != "Interpolation" else []
            sd = lambda x: (f" = {np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}" if len(x) > 1 else "")
            say(f"   {name:11s} {t}: known z_s " + ", ".join(f"{x:.1f}" for x in f) + sd(f) + (" | z_s search " + ", ".join(f"{x:.1f}" for x in s) + sd(s) if s else ""))

    def seedstat(reps, t, key, cls, okfun, fun=med):
        """Statistics per seed over the window class cls ('all' / 'ok' / 'bad'), then mean and sample standard deviation over the seeds (convention of the tables in the letter)."""
        v = []
        for r in reps:
            ok = okfun([r], t); m = np.ones_like(ok) if cls == "all" else (ok if cls == "ok" else ~ok)
            v.append(fun(MET[(r, t)][key][m]) if key else pct(m))
        return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

    sp_fun = lambda x: pct(x >= 1)
    CLS = (("all windows", "all"), ("success", "ok"), ("large error", "bad"))
    say(); say("3. AMBIGUITY-SURFACE FEATURES, z_s-SEARCH MODE (median over windows; PINN rows: mean ± SD over the three seeds of the per-seed medians; in brackets: three seeds pooled)")
    say("   W_r, W_z: −3 dB main-lobe width in range and in depth; PSL: highest side-lobe level relative to the peak; 'spurious': % of windows with at least one spurious peak within 3 dB;")
    say("   c_max, c_true: |w^H e_1|² at the peak and at the true position; L_true: surface level at the true position relative to the peak; 'SL other depth': % of windows whose highest side lobe lies more than 5 m from the peak in depth.")
    TAB = {}
    for t, _, _ in TESTS:
        say(f"   ── {t} ──")
        for name, reps in GROUPS:
            if name == "Interpolation": continue
            ok = ok_scan(reps, t)
            for cname, cls in CLS:
                m = np.ones_like(ok) if cls == "all" else (ok if cls == "ok" else ~ok)
                dzsl = np.abs(cat(reps, t, "z_sl") - cat(reps, t, "z_est"))
                pooled = dict(w3r=med(cat(reps, t, "w3r")[m]), w3z=med(cat(reps, t, "w3z")[m]), psl=med(cat(reps, t, "psl")[m]), sp=pct(cat(reps, t, "n3")[m] >= 1), ltrue=med(cat(reps, t, "ltrue")[m]))
                row = dict(n=int(m.sum()) // len(reps), share=seedstat(reps, t, "", cls, ok_scan), w3r=seedstat(reps, t, "w3r", cls, ok_scan), w3z=seedstat(reps, t, "w3z", cls, ok_scan),
                           psl=seedstat(reps, t, "psl", cls, ok_scan), sp=seedstat(reps, t, "n3", cls, ok_scan, sp_fun), ltrue=seedstat(reps, t, "ltrue", cls, ok_scan),
                           cmax=seedstat(reps, t, "cmax", cls, ok_scan), ctrue=seedstat(reps, t, "ctrue", cls, ok_scan), sl_other_depth=pct(dzsl[m] > TOL_Z))
                TAB[("scan", t, name, cls)] = row
                say(f"   {name:11s} {cname:10s} ({row['share'][0]:5.1f} %; n ≈ {row['n']:4d}): W_r {row['w3r'][0]:6.1f} ± {row['w3r'][1]:4.1f} m ({pooled['w3r']:.1f}) | W_z {row['w3z'][0]:5.1f} ± {row['w3z'][1]:3.1f} m ({pooled['w3z']:.1f}) | "
                    f"PSL {row['psl'][0]:6.2f} ± {row['psl'][1]:4.2f} dB ({pooled['psl']:.2f}) | spurious {row['sp'][0]:5.1f} ± {row['sp'][1]:4.1f} % ({pooled['sp']:.1f}) | "
                    f"c_max {row['cmax'][0]:.3f} | c_true {row['ctrue'][0]:.3f} | L_true {row['ltrue'][0]:6.2f} dB ({pooled['ltrue']:.2f}) | SL other depth {row['sl_other_depth']:5.1f} %")

    say(); say("4. FEATURES OF THE CUT AT z_s = 9 m, KNOWN-z_s MODE (including the interpolation from the labels; same statistics as in section 3)")
    say("   'in lobe': % of windows where the true range lies within the main lobe (−3 dB) of the peak.")
    for t, _, _ in TESTS:
        say(f"   ── {t} ──")
        for name, reps in GROUPS:
            ok = ok_fix(reps, t)
            for cname, cls in CLS:
                m = np.ones_like(ok) if cls == "all" else (ok if cls == "ok" else ~ok)
                pooled = dict(w3r=med(cat(reps, t, "w3r_fix")[m]), psl=med(cat(reps, t, "psl_fix")[m]), sp=pct(cat(reps, t, "n3_fix")[m] >= 1), ltrue=med(cat(reps, t, "ltrue_fix")[m]))
                row = dict(n=int(m.sum()) // len(reps), share=seedstat(reps, t, "", cls, ok_fix), w3r=seedstat(reps, t, "w3r_fix", cls, ok_fix), psl=seedstat(reps, t, "psl_fix", cls, ok_fix),
                           sp=seedstat(reps, t, "n3_fix", cls, ok_fix, sp_fun), ltrue=seedstat(reps, t, "ltrue_fix", cls, ok_fix), cmax=seedstat(reps, t, "cmax_fix", cls, ok_fix),
                           ctrue=seedstat(reps, t, "ctrue_fix", cls, ok_fix), inlobe=seedstat(reps, t, "inlobe_fix", cls, ok_fix, pct))
                TAB[("fix", t, name, cls)] = row
                say(f"   {name:11s} {cname:10s} ({row['share'][0]:5.1f} %; n ≈ {row['n']:4d}): W_r {row['w3r'][0]:6.1f} ± {row['w3r'][1]:4.1f} m ({pooled['w3r']:.1f}) | PSL {row['psl'][0]:6.2f} ± {row['psl'][1]:4.2f} dB ({pooled['psl']:.2f}) | "
                    f"spurious {row['sp'][0]:5.1f} ± {row['sp'][1]:4.1f} % ({pooled['sp']:.1f}) | c_max {row['cmax'][0]:.3f} | c_true {row['ctrue'][0]:.3f} | L_true {row['ltrue'][0]:6.2f} dB ({pooled['ltrue']:.2f}) | in lobe {row['inlobe'][0]:5.1f} %")

    say(); say("5. PER RANGE BAND (known z_s): success rate, signed ΔR, cut features and classification of the wrong estimates")
    say("   Unannotated quantities: mean over seeds of the per-seed statistics (median over windows, or rate); 'wrong' part: seeds pooled, over the wrong estimates of the band.")
    BAND = {}
    for t, _, _ in TESTS:
        say(f"   ── {t} ──")
        for name, reps in GROUPS:
            rt = cat(reps, t, "r_true"); dr = cat(reps, t, "r_fix") - rt; ok = np.abs(dr) <= TOL_R + 1e-6
            for lo, hi in BANDS[t]:
                b = (rt >= lo) & (rt < hi); f = b & ~ok; ad = np.abs(dr[f])
                def sm(key, fun=med):
                    v = []
                    for r in reps:
                        rr = MET[(r, t)]["r_true"]; bb = (rr >= lo) & (rr < hi)
                        x = (MET[(r, t)]["r_fix"] - rr) if key == "dr" else (np.abs(MET[(r, t)]["r_fix"] - rr) if key == "adr" else (np.abs(MET[(r, t)]["r_fix"] - rr) <= TOL_R + 1e-6 if key == "ok" else MET[(r, t)][key]))
                        v.append(fun(x[bb]))
                    return float(np.mean(v))
                row = dict(n=int(b.sum()) // len(reps), ok=sm("ok", pct), dr=sm("dr"), adr=sm("adr"), w3r=sm("w3r_fix"), psl=sm("psl_fix"), sp=sm("n3_fix", sp_fun), cmax=sm("cmax_fix"), ctrue=sm("ctrue_fix"),
                           ltrue=sm("ltrue_fix"), f110=pct(ad <= 110), f200=pct(ad > 200), fpos=pct(dr[f] > 0), finlobe=pct(cat(reps, t, "inlobe_fix")[f]), fltrue=med(cat(reps, t, "ltrue_fix")[f]))
                BAND[(t, name, lo)] = row
                say(f"   {name:11s} {lo / 1000:.1f}–{hi / 1000:.1f} km (n = {row['n']:3d}): correct {row['ok']:5.1f} % | ΔR {row['dr']:+7.1f} m (pooled {med(dr[b]):+.1f}) | |ΔR| {row['adr']:6.1f} m | W_r {row['w3r']:6.1f} m | "
                    f"PSL {row['psl']:6.2f} dB | spurious {row['sp']:5.1f} % | c_max {row['cmax']:.3f} | c_true {row['ctrue']:.3f} | L_true {row['ltrue']:6.2f} dB | "
                    f"wrong: ≤110 m {row['f110']:5.1f} %, 110–200 {pct((ad > 110) & (ad <= 200)):5.1f} %, >200 {row['f200']:5.1f} %, ΔR>0 {row['fpos']:5.1f} %, true range in main lobe {row['finlobe']:5.1f} %, L_true {row['fltrue']:6.2f} dB")
            f = ~ok; ad = np.abs(dr[f])
            say(f"   {name:11s} all ranges: wrong estimates ({pct(f):.1f} %): ≤110 m {pct(ad <= 110):5.1f} %, 110–200 {pct((ad > 110) & (ad <= 200)):5.1f} %, 200–500 {pct((ad > 200) & (ad <= 500)):5.1f} %, >500 {pct(ad > 500):5.1f} % | "
                f"median ΔR {med(dr[f]):+.1f} m, ΔR>0 {pct(dr[f] > 0):.1f} % | true range in main lobe {pct(cat(reps, t, 'inlobe_fix')[f]):.1f} %")

    say(); say("6. DEPTH (z_s search): whether the peak of the surface lies within ±5 m of 9 m")
    for t, _, _ in TESTS:
        for name, reps in GROUPS:
            if name == "Interpolation": continue
            z = cat(reps, t, "z_est"); bad = np.abs(z - ZS) > TOL_Z + 1e-6; okr = np.abs(cat(reps, t, "r_est") - cat(reps, t, "r_true")) <= TOL_R + 1e-6
            say(f"   {t} {name:11s}: correct depth {pct(~bad):5.1f} % | correct range {pct(okr):5.1f} % | both {pct(okr & ~bad):5.1f} % | when the depth is wrong ({int(bad.sum()) // len(reps)} windows): median estimated z {med(z[bad]):.0f} m, "
                f"within 15–60 m {pct((z[bad] >= 15) & (z[bad] <= 60)):.0f} %, deeper than 60 m {pct(z[bad] > 60):.0f} % | W_z {med(cat(reps, t, 'w3z')):.1f} m")

    # ── representative cases ──
    say(); say("7. REPRESENTATIVE CASES (fixed rule: 9 models, z_s-search mode; middle window by the mean absolute range error of the 9 models)")
    nine = [f"{net}_{s}" for net, _, _ in NETS for s in SEEDS]; cases = []
    for t, ev, _ in TESTS:
        rt = MET[(nine[0], t)]["r_true"]; dr = np.array([np.abs(MET[(r, t)]["r_est"] - rt) for r in nine]); dz = np.array([np.abs(MET[(r, t)]["z_est"] - ZS) for r in nine])
        ok = (dr <= TOL_R + 1e-6) & (dz <= TOL_Z + 1e-6); e = dr.mean(0)
        say(f"   {t}: all 9 models succeed in {int(ok.all(0).sum())} windows ({pct(ok.all(0)):.1f} %); all 9 fail in {int((~ok).all(0).sum())} ({pct((~ok).all(0)):.1f} %); remaining {int(len(rt) - ok.all(0).sum() - (~ok).all(0).sum())}")
        for kind, m in (("success", ok.all(0)), ("error", (~ok).all(0))):
            j = np.where(m)[0]; o = j[np.argsort(e[j], kind="stable")]; q = int(o[(len(o) - 1) // 2]); w = int(WIN[t][q])
            cases.append(dict(test=t, ev=ev, kind=kind, q=q, win=w, r_true=float(rt[q]), t_mid=float(E[ev]["t_mid"][w]), err9=float(e[q]), n_class=int(len(o))))
            say(f"      {kind:7s}: window {q} of {t} (window index {w}; snapshots {E[ev]['idx'][w]}–{E[ev]['idx'][w] + H.K - 1}), t = {E[ev]['t_mid'][w]:.2f} min, true range {rt[q]:.1f} m; "
                f"mean range error of the 9 models {e[q]:.1f} m (25/50/75 percentiles of the group: {np.percentile(e[j], 25):.1f}/{np.percentile(e[j], 50):.1f}/{np.percentile(e[j], 75):.1f} m)")
    SURF = np.zeros((len(cases), len(SHOW), len(ZG), len(RG)), np.float32); PEAK = np.zeros((len(cases), len(SHOW), 2)); CUT = np.zeros((len(cases), len(CUTS), len(RG)), np.float32); CPEAK = np.zeros((len(cases), len(CUTS)))
    for ci, c in enumerate(cases):
        e1 = E[c["ev"]]["e1"][c["win"]]
        say(f"   [{c['test']} {c['kind']}] true range {c['r_true']:.0f} m:")
        for k, rid in enumerate(SHOW):
            p = np.abs(LIB[rid][c["ev"]] @ e1) ** 2; o, s = surface_stats(p, c["r_true"]); SURF[ci, k] = s; PEAK[ci, k] = (o["r_est"], o["z_est"])
            say(f"      {rid:9s} surface: peak ({o['r_est']:.0f} m, {o['z_est']:.0f} m), ΔR {o['r_est'] - c['r_true']:+.0f} m | W_r {o['w3r']:.0f} m, W_z {o['w3z']:.1f} m | PSL {o['psl']:.2f} dB at ({o['r_sl']:.0f} m, {o['z_sl']:.0f} m) | "
                f"spurious peaks within 3 dB: {int(o['n3'])} | c_max {o['cmax']:.3f}, c_true {o['ctrue']:.3f}, L_true {o['ltrue']:.2f} dB")
        for k, rid in enumerate(CUTS):
            p1 = np.abs(WB @ e1) ** 2 if rid == "interp" else (np.abs(LIB[rid][c["ev"]] @ e1) ** 2)[IZS]
            o, v = cut_stats(p1, c["r_true"]); CUT[ci, k] = v; CPEAK[ci, k] = o["r_fix"]
            say(f"      {rid:9s} 9 m cut: peak {o['r_fix']:.0f} m, ΔR {o['r_fix'] - c['r_true']:+.0f} m | W_r {o['w3r_fix']:.0f} m | PSL {o['psl_fix']:.2f} dB at {o['r_sl_fix']:.0f} m | c_max {o['cmax_fix']:.3f}, c_true {o['ctrue_fix']:.3f}")

    # ── ghi ──
    os.makedirs(a.out_dir, exist_ok=True)
    out = dict(rg_m=RG, zg_m=ZG, zs_true=ZS, tol_r=TOL_R, tol_z=TOL_Z, show=np.array(SHOW), cuts=np.array(CUTS), surf=SURF, surf_peak=PEAK, cut=CUT, cut_peak=CPEAK,
               case_test=np.array([c["test"] for c in cases]), case_kind=np.array([c["kind"] for c in cases]), case_win=np.array([c["win"] for c in cases]),
               case_q=np.array([c["q"] for c in cases]), case_r_true=np.array([c["r_true"] for c in cases]), case_t_mid=np.array([c["t_mid"] for c in cases]))
    for (rid, t), M in MET.items():
        for k, v in M.items():
            out[f"met__{rid}__{t}__{k}"] = v.astype(np.float32)
    cn = {"all": "all", "ok": "success", "bad": "error"}; gn = {"KRAKEN": "kraken", "Interpolation": "interp", "OceanPINN": "ocean", "SIREN-PINN": "siren", "WNI-PINN": "wni"}
    for (mode, t, name, cls), row in TAB.items():                                    # table numbers: mean and standard deviation over seeds
        for k, v in row.items():
            out[f"tab__{mode}__{t}__{gn[name]}__{cn[cls]}__{k}"] = np.asarray(v, float)
    for (t, name, lo), row in BAND.items():
        for k, v in row.items():
            out[f"band__{t}__{gn[name]}__{lo}__{k}"] = np.asarray(v, float)
    f_npz = os.path.join(a.out_dir, "exp_ambiguity.npz"); f_txt = os.path.join(a.out_dir, "result_exp_ambiguity.txt")
    np.savez_compressed(f_npz, **out)
    say(); say(f"Xong trong {time.time() - t_all:.0f} s. Ghi: {os.path.relpath(f_txt, ROOT)}; {os.path.relpath(f_npz, ROOT)} ({os.path.getsize(f_npz) / 1e6:.1f} MB)")
    open(f_txt, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
