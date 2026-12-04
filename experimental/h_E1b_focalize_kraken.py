"""
[NOTE] The FIELD conjugation has been fixed (see kraken()). An old E1b_best.json (D 216.5, Δc1 +50, zs 13, Δ +325/+275) is a product of the wrong convention — discard it. Use h_E1c_bathy_focal.py instead (seabed profile, training data only).

E1b — FOCALIZATION of the KRAKEN environment on exactly the 87 training snapshots of the PINN (R2.3).
Idea (Collins & Kuperman 1991): the physics baseline is "trained" on exactly the data budget of the PINN — 87 snapshots,
11 training elements — by tuning a few environmental/geometric parameters, then tested on the whole track.
Parameters: D (effective water depth, shifts the whole sediment column), Δc₁ (sound speed of sediment layer 1), z_s (source depth
of the replica), Δ_app / Δ_ret (constant range offset per leg: r_acoustic = r_GPS + Δ; the PINN is immune to Δ, KRAKEN is not).
Objective: mean normalized Bartlett power  e(r_GPS+Δ)ᴴ R e / tr(R)  over 87 windows of K = 30 around the training snapshots.

Run (numpy + scipy + KRAKEN, no torch needed):
  python h_E1b_focalize_kraken.py                 # grid search, prints the ranking, writes _kraken_tmp_E1/E1b_best.json
  python h_E1b_focalize_kraken.py --quick_eval    # also: quick evaluation of S5, 21 elements (fixed & searched z_s) with 3 processors
Then run the standard pipeline:
  python h_E1_kraken_baseline_exp.py --focal _kraken_tmp_E1/E1b_best.json
"""
import os, sys, json, struct, subprocess, argparse, platform, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE); sys.path.insert(0, "pyat/")
from pyat.readwrite import SSPraw, SSP, HS, BotBndry, TopBndry, Bndry, write_env, write_fieldflp, read_shd
from pyat.env import Source, Dom, Pos
from b_geomatry import vla_depths_swellex96
from d_mf_subspace_lib import mf_music_2D, mf_bartlett_2D, mf_mvdr_2D
ZR = np.asarray(vla_depths_swellex96, float)
TMP = "_kraken_tmp_E1"; os.makedirs(TMP, exist_ok=True)
EXE = ".exe" if platform.system() == "Windows" else ""
os.environ["PATH"] += os.pathsep + os.path.abspath("pyat/window_bin_at_2026_2_2" if EXE else "pyat/linux_bin_at_2026_2_2")
K = 30
RG = np.arange(0.9, 3.5 + 0.005, 0.01)            # km, as in the PINN test
IDX11 = np.arange(0, 21, 2); IDX10 = np.arange(1, 21, 2); IDX21 = np.arange(21)


def build_env(env, D, dc1=0.0, dc2=0.0):
    """3-layer SSP with water depth D (shifts the whole sediment column) and a sediment sound-speed offset."""
    zw, cw = np.asarray(env.z_water, float), np.asarray(env.c_water, float)
    if D <= zw[-1]:
        m = zw < D; z2 = np.append(zw[m], D); c2 = np.append(cw[m], np.interp(D, zw, cw))
    else:
        z2 = np.append(zw, D); c2 = np.append(cw, cw[-1])
    water = SSPraw(z2, c2, np.zeros_like(z2), np.ones_like(z2), np.zeros_like(z2), np.zeros_like(z2))
    t1 = env.z2_bottom - env.z1_bottom; t2 = env.z3_bottom - env.z2_bottom
    sed1 = SSPraw(np.array([D, D + t1]), np.asarray(env.c_sed1, float) + dc1, np.zeros(2), np.asarray(env.rho_sed1, float), np.asarray(env.alphaI_sed1, float), np.zeros(2))
    sed2 = SSPraw(np.array([D + t1, D + t1 + t2]), np.asarray(env.c_sed2, float) + dc2, np.zeros(2), np.asarray(env.rho_sed2, float), np.asarray(env.alphaI_sed2, float), np.zeros(2))
    ssp = SSP(raw=[water, sed1, sed2], depth=[0.0, D, D + t1, D + t1 + t2], NMedia=3, Opt='SVW', N=[len(z2), 2, 2], sigma=None)
    hs = HS(alphaR=env.c_bottom, betaR=0.0, rho=env.rho_bottom, alphaI=env.alphaI_bottom, betaI=0.0)
    return ssp, Bndry(TopBndry('SVW'), BotBndry('A', hs))


def kraken(env, ssp, bdy, zs_list, rg_km, name):
    pos = Pos(Source([float(z) for z in zs_list]), Dom(np.asarray(rg_km, float), ZR))
    base = os.path.join(TMP, name)
    write_env(f"{base}.env", "KRAKEN", "E1b", env.frequency, ssp, bdy, pos, [], env.cint, float(rg_km[-1]) + 0.5)
    write_fieldflp(base, "R", pos)
    subprocess.run([f"krakenc{EXE}", base], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([f"field{EXE}", base], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    [_, _, _, _, _, pr] = read_shd(f"{base}.shd")
    # FIX: FIELD (Acoustics Toolbox 2026_2_2) writes the field with e^{-ikr}; the measured vector of the pipeline is
    # conj(STFT) ∝ e^{+ikr} → the replica must be conj(P_field). E1b/E1b_best.json results computed BEFORE this fix
    # (focalization with range offsets) used the wrong convention and are NO LONGER valid; use h_E1c_bathy_focal.py.
    return np.conj(np.asarray(pr[0], complex))        # (n_zs, 21, n_r), e^{+ikr} convention


def load_event(ev):
    d = np.load(f"dataset_Swellex-96_exp_train/stft_data/stft_raw_{ev.lower()}.npz", allow_pickle=True)
    S = np.conj(d["snaps_109hz"].astype(np.complex128)); r = d["r_gps_km"]; t = d["t_snaps_min"]; snr = d["snr1_109hz"]
    cpa = int(np.argmin(r))
    if ev.upper() == "S59":                            # drop the turning segment as in load_stft_data
        keep = cpa + int(np.argmax(r[cpa:])); S, r, t, snr = S[:, :keep + 1], r[:keep + 1], t[:keep + 1], snr[:keep + 1]
    return S, r, t, snr, cpa


def train_windows():
    idx = np.load(os.path.join(TMP, "train_snapshot_idx_s5.npy"))
    return idx


# ───────────────────────────── A. FOCALIZATION ─────────────────────────────
def focalize(args):
    import a_environment_S5 as env
    S, r_gps, t, snr, cpa = load_event("S5")
    idx = train_windows()
    Rs, legs, rts = [], [], []
    for j in idx:
        w = int(j) - K // 2; w = max(0, min(w, S.shape[1] - K))
        x = S[IDX11][:, w:w + K]; R = x @ x.conj().T / K; Rs.append(R / np.trace(R).real); legs.append(j <= cpa); rts.append(float(r_gps[j]))
    Rs = np.array(Rs); legs = np.array(legs); rts = np.array(rts)
    Ds = [float(v) for v in args.D.split(",")]; DC = [float(v) for v in args.dc1.split(",")]; ZS = [float(v) for v in args.zs.split(",")]
    offs = np.arange(args.off_min, args.off_max + 1, args.off_step)
    rows = []; t0 = time.time()
    for D in Ds:
        for dc1 in DC:
            ssp, bdy = build_env(env, D, dc1)
            P = kraken(env, ssp, bdy, ZS, RG, f"E1b_D{D:g}_dc{dc1:+g}".replace(".", "p"))
            for iz, zs in enumerate(ZS):
                E = P[iz][IDX11]; E = E / np.linalg.norm(E, axis=0, keepdims=True)        # (11, n_r)
                B = np.real(np.einsum('aj,wab,bj->wj', E.conj(), Rs, E))                   # (n_win, n_r)
                res = {}
                for leg_name, leg_mask in (("app", legs), ("ret", ~legs)):
                    best = (-1, None)
                    for off in offs:
                        g = []
                        for b, rt in zip(B[leg_mask], rts[leg_mask]):
                            m = (RG >= rt + off / 1000 - 0.011) & (RG <= rt + off / 1000 + 0.011)
                            if m.any(): g.append(b[m].max())
                        if g and np.mean(g) > best[0]: best = (float(np.mean(g)), int(off))
                    res[leg_name] = best
                score = (res["app"][0] * legs.sum() + res["ret"][0] * (~legs).sum()) / len(legs)
                rows.append(dict(D=D, dc1=dc1, zs=zs, off_app=res["app"][1], off_ret=res["ret"][1], score=round(score, 4),
                                 score_app=round(res["app"][0], 4), score_ret=round(res["ret"][0], 4)))
            print(f"  D={D:g} dc1={dc1:+g}: best over zs = {max(r['score'] for r in rows if r['D']==D and r['dc1']==dc1):.3f}   ({time.time()-t0:.0f} s)")
    rows.sort(key=lambda r: -r["score"])
    apriori = [r for r in rows if abs(r["D"] - 216.5) < 1e-6 and r["dc1"] == 0 and r["zs"] == 9.0]
    print("\n=== E1b focalization on 87 training windows (11 elements) — top 12 ===")
    print(f"{'D(m)':>6s} {'Δc1':>6s} {'z_s':>5s} {'Δ_app':>6s} {'Δ_ret':>6s} {'score':>7s} {'app':>6s} {'ret':>6s}")
    for r in rows[:12]:
        print(f"{r['D']:6.1f} {r['dc1']:+6.0f} {r['zs']:5.0f} {r['off_app']:+6d} {r['off_ret']:+6d} {r['score']:7.3f} {r['score_app']:6.3f} {r['score_ret']:6.3f}")
    if apriori:
        a = apriori[0]; print(f"a-priori (216.5, 0, 9 m): score {a['score']:.3f} with Δ_app {a['off_app']:+d}, Δ_ret {a['off_ret']:+d}; "
                              f"without Δ correction: {[r for r in rows if r is a] and 'see the table'}")
    best = rows[0]
    with open(os.path.join(TMP, "E1b_best.json"), "w", encoding="utf-8") as f:
        json.dump(dict(water_depth=best["D"], dc_sed1=best["dc1"], zs_replica=best["zs"], r_offset_app_m=best["off_app"], r_offset_ret_m=best["off_ret"],
                       score=best["score"], apriori=apriori[0] if apriori else None, grid=dict(D=Ds, dc1=DC, zs=ZS, off=[int(offs[0]), int(offs[-1]), int(args.off_step)]),
                       calibration="87 training snapshots of model 005701, 11 training elements, K=30, Bartlett normalized by trace"), f, indent=2)
    print(f"→ {os.path.join(TMP, 'E1b_best.json')}")
    return best


# ───────────────────────────── B. QUICK EVAL ─────────────────────────────
def pexp(est_r, est_z, r_gps_w, zs_true, off_app, off_ret, legs_w, lo, hi):
    off = np.where(legs_w, off_app, off_ret) / 1000.0
    dR = abs(est_r - off - r_gps_w) * 1000; dZ = abs(est_z - zs_true)
    m = (r_gps_w >= lo) & (r_gps_w <= hi)
    ok = (dR[m] <= 55) & (dZ[m] <= 5)
    return 100 * np.nanmean(ok), float(np.nanmedian(dR[m])), float(np.nanmean(dZ[m]))


def quick_eval(best, args):
    import a_environment_S5 as env
    S, r_gps, t, snr, cpa = load_event("S5")
    ssp, bdy = build_env(env, best["D"], best["dc1"])
    depth_scan = np.arange(5.0, 216.0, 1.0)
    P_scan = kraken(env, ssp, bdy, depth_scan, RG, "E1b_eval_scan")
    P_fix = kraken(env, ssp, bdy, [best["zs"]], RG, "E1b_eval_fix")
    procs = {"bartlett": lambda inc, dg, rep: mf_bartlett_2D(inc, RG, dg, rep, num_sources=1),
             "mvdr": lambda inc, dg, rep: mf_mvdr_2D(inc, RG, dg, rep, num_sources=1, epsilon=1e-2),
             "music": lambda inc, dg, rep: mf_music_2D(inc, RG, dg, rep, sources=1)}
    N = S.shape[1]; wins = [w for w in range(0, N - K + 1, args.stride) if 0.9 <= r_gps[w + K // 2] <= 3.5]
    r_w = np.array([r_gps[w + K // 2] for w in wins]); legs_w = np.array([w + K // 2 <= cpa for w in wins])
    print(f"\n=== Quick evaluation of S5, 21 elements, {len(wins)} windows (stride {args.stride}), focalized environment ===")
    for mode, Pm, dg in (("fixed z_s", P_fix, np.array([best["zs"]])), ("z_s search 5–215", P_scan, depth_scan)):
        rep = np.array(Pm, copy=True); rep /= np.linalg.norm(rep, axis=1, keepdims=True)
        for name, fn in procs.items():
            est_r, est_z = [], []
            for w in wins:
                try:
                    _, er, ez, _ = fn(S[:, w:w + K], dg, rep); est_r.append(float(er[0])); est_z.append(float(ez[0]))
                except Exception:
                    est_r.append(np.nan); est_z.append(np.nan)
            est_r, est_z = np.array(est_r), np.array(est_z)
            p0, m0, _ = pexp(est_r, est_z, r_w, 9.0, 0, 0, legs_w, 0.9, 3.5)
            p1, m1, dz1 = pexp(est_r, est_z, r_w, 9.0, best["off_app"], best["off_ret"], legs_w, 0.9, 3.5)
            print(f"  {mode:14s} {name:8s}: 𝒫exp without Δ correction = {p0:5.1f}% (median ΔR {m0:4.0f} m) | with Δ = {p1:5.1f}% (median ΔR {m1:4.0f} m, mean|Δz| {dz1:4.1f} m)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", default="200,204,208,212,216.5,220,224,228")
    ap.add_argument("--dc1", default="-100,-50,0,50,100")
    ap.add_argument("--zs", default="5,7,9,11,13,15,18")
    ap.add_argument("--off_min", type=int, default=-100); ap.add_argument("--off_max", type=int, default=600); ap.add_argument("--off_step", type=int, default=25)
    ap.add_argument("--quick_eval", action="store_true"); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--use_best", action="store_true", help="skip the search, read E1b_best.json and only run the quick evaluation")
    args = ap.parse_args()
    if args.use_best:
        b = json.load(open(os.path.join(TMP, "E1b_best.json"))); best = dict(D=b["water_depth"], dc1=b["dc_sed1"], zs=b["zs_replica"], off_app=b["r_offset_app_m"], off_ret=b["r_offset_ret_m"])
    else:
        best = focalize(args)
    if args.quick_eval or args.use_best:
        quick_eval(best, args)
