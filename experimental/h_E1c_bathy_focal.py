"""
E1c — CALIBRATION OF A RANGE-DEPENDENT SEABED (mirage) FOR THE KRAKEN REPLICA, USING TRAINING DATA ONLY
=====================================================================================================
Context: after fixing the sign convention (FIELD writes e^{-ikr}, measured = conj(STFT) ∝ e^{+ikr})
and using only the water modes (CInt.High ≈ 1600 m/s), the range-independent KRAKEN replica (D = 216.5 m) fits the
S5 data very well (Bartlett ≈ 0.75) but still has a systematic range bias of +270…+360 m at 109 Hz: the mirage effect
(D'Spain et al. JASA 1999) caused by the source track lying over water shallower than at the array (readme
SWellEx-96: "most of the track in 180–220 m, second half along the 180 m isobath").

This script searches for a simple seabed profile D(s) (D0 = 216.5 m at the array → D1 at s1 km) for the adiabatic
replica by MAXIMIZING the Bartlett power at r_GPS over EXACTLY the 87 training windows × 11 training
elements of WNI-PINN (train_snapshot_idx_s5.npy) — i.e. KRAKEN is "focalized" with the same amount of
information the PINN was trained on, without touching the test windows. It is then evaluated on the whole track
(21 elements) for reporting only. The best result is written to _kraken_tmp_E1/E1c_best.json together with the
command line for h_E1_kraken_baseline_exp.py --adiabatic D1,s0,s1 --chigh ...

Run (Windows or Linux, numpy/scipy + KRAKEN only):
    python h_E1c_bathy_focal.py                       # default grid
    python h_E1c_bathy_focal.py --D1 185,190,195,200,205,210,216.5 --s1 0.5,1,1.5,2,3 --chigh 1600
Calibration on the SOURCE range and the approach-leg labels only:
    python h_E1c_bathy_focal.py --stft_variant src25 \
        --train_idx swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_ns87_vla11of21_src25_max_abs_n957.npz
    → _kraken_tmp_E1/E1c_best_src25.json and the E1 command with --tag src25app (separate result folder, the old one is not overwritten)
Current label set (24 snapshots × 21 elements): calibration on EXACTLY the labeled snapshots, all 21 elements, D1 grid with 1 m step:
    python h_E1c_bathy_focal.py --stft_variant src25 --train_elems 21 --train_k 1 --tag n504 \
        --train_idx swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_dr110m_vla21of21_src25_max_abs_n504.npz \
        --D1 196,197,198,199,200,201,202,203,204,205,206,207,208,210
    → _kraken_tmp_E1/E1c_best_src25_n504.json and the E1 command with --tag src25appn504
"""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE); sys.path.insert(0, "pyat/")
import h_E1b_focalize_kraken as fz                       # build_env, kraken (shared TMP, ZR, RG, K)
from pyat.readwrite import read_modes
import a_environment_S5 as env
from a_environment_S5 import CInt

ZR, RG, K, TMP = fz.ZR, fz.RG, fz.K, fz.TMP
IDX11, IDX21 = fz.IDX11, fz.IDX21


def load_windows(S, r_gps, cpa, idx, elem, k=None):
    """Trace-normalized SCM + r_GPS + leg for the windows (centre = snapshot index).
    k = 1 → uses exactly snapshot j only (calibration on exactly the labeled snapshots, no neighbouring snapshots)."""
    k = K if k is None else int(k)
    Rs, rts, legs = [], [], []
    for j in idx:
        if k == 1:
            x = S[elem][:, int(j):int(j) + 1]; R = x @ x.conj().T
        else:
            w = int(j) - k // 2; w = max(0, min(w, S.shape[1] - k))
            x = S[elem][:, w:w + k]; R = x @ x.conj().T / k
        Rs.append(R / np.trace(R).real); rts.append(float(r_gps[j])); legs.append(int(j) <= cpa)
    return np.array(Rs), np.array(rts), np.array(legs)


def mode_table(freq, zs, Dset, chigh, dc1=0.0):
    """KRAKEN water modes for each water depth D: k_m, φ_m(ZR), φ_m(zs)."""
    env.frequency = float(freq); env.cint = CInt(Low=env.c_min_env - 1.0, High=float(chigh))
    tab = {}
    for D in Dset:
        ssp, bdy = fz.build_env(env, D, dc1)
        name = f"E1c_f{freq:g}_D{D:g}_cH{chigh:g}_dc{dc1:+g}".replace(".", "p")
        fz.kraken(env, ssp, bdy, [zs], RG[:3], name)              # only the .mod file is needed (FIELD is very fast)
        md = read_modes(fname=os.path.join(TMP, name) + ".mod", freq=0)
        # .mod uses the e^{-ikr} convention (Im k < 0) → use k*, φ* so that exp(+i∫k ds) attenuates correctly with range
        k = np.conj(np.asarray(md.k).ravel()); phi = np.conj(np.asarray(md.phi)); z = np.asarray(md.z).real
        tab[D] = dict(k=k,
                      phi_r=np.array([np.interp(ZR, z, phi[:, m].real) + 1j * np.interp(ZR, z, phi[:, m].imag) for m in range(len(k))]).T,
                      phi_s=np.array([np.interp([zs], z, phi[:, m].real)[0] + 1j * np.interp([zs], z, phi[:, m].imag)[0] for m in range(len(k))]))
    return tab


def adiabatic_replica(tab, D0, D1, s0, s1, ds=0.005):
    Dtab = np.array(sorted(tab))
    def interp_D(key, D):
        D = float(np.clip(D, Dtab.min(), Dtab.max()))
        hit = np.where(np.abs(Dtab - D) < 1e-9)[0]
        if hit.size:                                       # exact grid node → full mode set of the node (taking the min with the neighbouring node would lose mode 11 at D = 200 since the grid has a node at 195)
            return tab[Dtab[hit[0]]][key]
        j = int(np.clip(np.searchsorted(Dtab, D), 1, len(Dtab) - 1))
        Da, Db = Dtab[j - 1], Dtab[j]; w = (D - Da) / (Db - Da)
        a, b = tab[Da][key], tab[Db][key]; M = min(a.shape[-1], b.shape[-1])
        return (1 - w) * a[..., :M] + w * b[..., :M]
    prof = lambda s: D0 if s <= s0 else (D1 if s >= s1 else D0 + (D1 - D0) * (s - s0) / (s1 - s0))
    s_grid = np.arange(0.0, RG[-1] + ds, ds); Mmax = len(tab[D0]["k"])
    Phi = np.full((len(s_grid), Mmax), np.nan, complex); Phi[0] = 0.0
    for i in range(1, len(s_grid)):
        km = interp_D("k", prof(s_grid[i] - ds / 2)); Phi[i, :len(km)] = Phi[i - 1, :len(km)] + km * ds * 1000.0
    E = np.zeros((len(ZR), len(RG)), complex); phi_arr = tab[D0]["phi_r"]
    for l, r in enumerate(RG):
        ph = Phi[int(round(r / ds))]; M = int(np.sum(np.isfinite(ph)))
        ks = interp_D("k", prof(r)); ps = interp_D("phi_s", prof(r)); M = min(M, len(ks), len(ps))
        E[:, l] = phi_arr[:, :M] @ (ps[:M] * np.exp(1j * ph[:M]) / np.sqrt(ks[:M]))
    return E / np.linalg.norm(E, axis=0, keepdims=True)


def bartlett_scm(E, Rs):
    return np.real(np.einsum('aj,wab,bj->wj', E.conj(), Rs, E))        # (n_win, n_r)


def score_train(E, Rs, rts):
    """Mean Bartlett power at r_GPS (±10 m) — the focalization objective."""
    B = bartlett_scm(E, Rs); vals = []
    for b, rt in zip(B, rts):
        m = (RG >= rt - 0.011) & (RG <= rt + 0.011)
        if m.any(): vals.append(b[m].max())
    return float(np.mean(vals))


def eval_all(E, Rs, rts, legs):
    B = bartlett_scm(E, Rs); est = RG[np.argmax(B, 1)]; err = (est - rts) * 1000.0
    out = dict(P55=100 * np.mean(np.abs(err) <= 55), P100=100 * np.mean(np.abs(err) <= 100), P250=100 * np.mean(np.abs(err) <= 250),
               med=float(np.median(np.abs(err))), RMSE=float(np.sqrt(np.mean(err ** 2))), MAE=float(np.mean(np.abs(err))),
               bias_app=float(np.median(err[legs])) if legs.any() else np.nan, bias_ret=float(np.median(err[~legs])) if (~legs).any() else np.nan,
               Bmax=float(B.max(1).mean()))
    return out


def main():
    ap = argparse.ArgumentParser(description="E1c — seabed-profile calibration for the adiabatic KRAKEN replica (training data only)")
    ap.add_argument("--freq", type=float, default=109.0); ap.add_argument("--zs", type=float, default=9.0)
    ap.add_argument("--chigh", type=float, default=1600.0, help="CInt.High (m/s): 1600 ≈ water modes only")
    ap.add_argument("--D1", default="185,190,195,198,200,202,205,210,216.5", help="water depth far from the array (m)")
    ap.add_argument("--s0", default="0,0.3", help="start of the slope (km)")
    ap.add_argument("--s1", default="0.02,0.05,0.1,0.2,0.3,0.5,1,1.5,2,3", help="end of the slope (km)")
    ap.add_argument("--dc1", default="0", help="Δc of sediment layer 1 (m/s), several values allowed: -40,0,40")
    ap.add_argument("--stride_eval", type=int, default=4, help="window stride for the whole-track evaluation")
    ap.add_argument("--stft_variant", default="", help="source-range tag (x_source_range_correction.py), e.g. src25")
    ap.add_argument("--train_idx", default="", help="data set .npz (uses idx_train_snap) or .npy of labeled snapshot indices; default train_snapshot_idx_s5.npy")
    ap.add_argument("--train_elems", type=int, default=11, choices=[11, 21], help="number of elements used for calibration (11 = even elements; 21 = whole array, for the n504 label set)")
    ap.add_argument("--train_k", type=int, default=K, help=f"number of snapshots of the calibration SCM ({K} = window around each label; 1 = exactly the labeled snapshots)")
    ap.add_argument("--tag", default="", help="suffix for the file E1c_best_<variant>_<tag>.json and for --tag of the suggested E1 command")
    args = ap.parse_args()
    ELT = IDX21 if args.train_elems == 21 else IDX11

    S, r_gps, t, snr, cpa = fz.load_event("S5")
    if args.stft_variant:                                  # SOURCE range instead of ship range (same windows, S5 not truncated)
        dv = np.load(os.path.join("dataset_Swellex-96_exp_train", "stft_data", f"stft_raw_s5_{args.stft_variant}.npz"), allow_pickle=True)
        r_gps = dv["r_gps_km"]; cpa = int(np.argmin(r_gps))
        print(f"[*] Source range: stft_raw_s5_{args.stft_variant}.npz (CPA at snapshot {cpa})")
    if args.train_idx:                                     # labeled snapshots of the PINN training data set (e.g. approach leg only)
        f = args.train_idx if os.path.isfile(args.train_idx) else os.path.join("dataset_Swellex-96_exp_train", os.path.basename(args.train_idx))
        idx_tr = (np.load(f, allow_pickle=True)["idx_train_snap"] if f.endswith(".npz") else np.load(f)).astype(int)
        print(f"[*] Labeled snapshots: {len(idx_tr)} from {os.path.basename(f)} (approach: {int((idx_tr <= cpa).sum())}, receding: {int((idx_tr > cpa).sum())})")
    else:
        idx_tr = np.load(os.path.join(TMP, "train_snapshot_idx_s5.npy"))
    Rs_tr, rts_tr, legs_tr = load_windows(S, r_gps, cpa, idx_tr, ELT, args.train_k)
    idx_all = np.array([w + K // 2 for w in range(0, S.shape[1] - K + 1, args.stride_eval)
                        if 0.9 <= r_gps[w + K // 2] <= 3.5])
    Rs_all, rts_all, legs_all = load_windows(S, r_gps, cpa, idx_all, IDX21)
    print(f"Training windows: {len(idx_tr)} ({len(ELT)} elements, SCM {args.train_k} snapshots)   | evaluation: {len(idx_all)} windows, 21 elements, r∈[0.9,3.5] km")

    D0 = float(env.z1_bottom)
    D1s = [float(v) for v in args.D1.split(",")]; s0s = [float(v) for v in args.s0.split(",")]
    s1s = [float(v) for v in args.s1.split(",")]; dc1s = [float(v) for v in args.dc1.split(",")]
    Dset = sorted(set(D1s) | {D0} | {D for D in (210.0, 205.0, 200.0, 195.0, 190.0, 185.0, 180.0) if D >= min(D1s)})
    rows = []; t0 = time.time()
    for dc1 in dc1s:
        tab = mode_table(args.freq, args.zs, Dset, args.chigh, dc1)
        print(f"Δc_sed1={dc1:+g}: water modes per D: " + ", ".join(f"{D:g}→{len(tab[D]['k'])}" for D in Dset))
        E_flat = adiabatic_replica(tab, D0, D0, 0.0, 1.0)
        try:                                               # self-check: the flat adiabatic replica must equal conj(FIELD)
            ssp0, bdy0 = fz.build_env(env, D0, dc1)
            Pf = fz.kraken(env, ssp0, bdy0, [args.zs], RG, f"E1c_f{args.freq:g}_D{D0:g}_cH{args.chigh:g}_dc{dc1:+g}".replace(".", "p"))[0]   # fz.kraken already returns e^{+ikr}
            Pf = Pf / np.linalg.norm(Pf, axis=0, keepdims=True)
            bflat = np.abs(np.sum(E_flat.conj() * Pf, 0)) ** 2
            print(f"  self-check: Bartlett(flat adiabatic, conj(FIELD)) min/mean = {bflat.min():.4f}/{bflat.mean():.4f}  (must be ≈ 1.000)")
        except Exception as e:
            print(f"  [WARN] self-check failed: {e}")
        rows.append(dict(D1=D0, s0=0.0, s1=0.0, dc1=dc1, score=score_train(E_flat[ELT], Rs_tr, rts_tr), **eval_all(E_flat, Rs_all, rts_all, legs_all)))
        for D1 in D1s:
            if D1 >= D0 - 1e-6: continue
            for s0 in s0s:
                for s1 in s1s:
                    if s1 <= s0: continue
                    E = adiabatic_replica(tab, D0, D1, s0, s1)
                    rows.append(dict(D1=D1, s0=s0, s1=s1, dc1=dc1, score=score_train(E[ELT], Rs_tr, rts_tr), **eval_all(E, Rs_all, rts_all, legs_all)))
    rows.sort(key=lambda r: -r["score"])
    print(f"\n{'D1':>6s} {'s0':>4s} {'s1':>4s} {'Δc1':>5s} | {'score_train':>11s} | {'P55':>5s} {'P100':>5s} {'P250':>5s} {'med':>5s} {'RMSE':>5s} {'MAE':>5s} {'bias_app':>8s} {'bias_ret':>8s} {'<Bmax>':>6s}   ({time.time()-t0:.0f} s)")
    for r in rows[:15] + [x for x in rows if x["s1"] == 0.0]:
        print(f"{r['D1']:6.1f} {r['s0']:4.2f} {r['s1']:4.2f} {r['dc1']:+5.0f} | {r['score']:11.3f} | {r['P55']:5.1f} {r['P100']:5.1f} {r['P250']:5.1f} {r['med']:5.0f} {r['RMSE']:5.0f} {r['MAE']:5.0f} {r['bias_app']:+8.0f} {r['bias_ret']:+8.0f} {r['Bmax']:6.3f}" + ("   ← range-independent" if r["s1"] == 0.0 else ""))
    best = rows[0]
    out = dict(freq=args.freq, zs=args.zs, chigh=args.chigh, D0=D0, D1=best["D1"], s0=best["s0"], s1=best["s1"], dc_sed1=best["dc1"],
               score_train=best["score"], eval_all_21=dict((k, best[k]) for k in ("P55", "P100", "P250", "med", "RMSE", "MAE", "bias_app", "bias_ret", "Bmax")),
               note=f"focalized on {len(idx_tr)} labeled snapshots x {len(ELT)} elements only (Bartlett at the labeled range, SCM of {args.train_k} snapshot(s)); eval_all_21 = whole track, 21 elements",
               train_elems=int(len(ELT)), train_k=int(args.train_k), n_labels=int(len(idx_tr)))
    out["stft_variant"] = args.stft_variant; out["train_idx"] = os.path.basename(args.train_idx) if args.train_idx else "train_snapshot_idx_s5.npy"
    jpath = os.path.join(TMP, "E1c_best" + (f"_{args.stft_variant}" if args.stft_variant else "") + (f"_{args.tag}" if args.tag else "") + ".json"); json.dump(out, open(jpath, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\n→ {jpath}")
    cmd = f"python h_E1_kraken_baseline_exp.py --events S5,S59 --chigh {args.chigh:g} --adiabatic {best['D1']:g},{best['s0']:g},{best['s1']:g}"
    if best["dc1"] != 0.0: cmd += f" --seabed custom --dc_sed1 {best['dc1']:g}"
    if args.stft_variant: cmd += f" --tag {args.stft_variant}app{args.tag}"      # separate result folder; scored with h_leg_eval_exp.py
    print("Full E1 command with the best profile:\n    " + cmd)


if __name__ == "__main__":
    main()
