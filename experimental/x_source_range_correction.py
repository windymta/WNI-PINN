# -*- coding: utf-8 -*-
"""
x_source_range_correction.py — ACOUSTIC SOURCE RANGE for S5 and S59
=========================================================================================================
r_gps_km in stft_raw_{s5,s59}.npz is the range of the SHIP R/V Sproul (MicroMariner log, one value per minute), not
the range of the source towed behind the ship. This script writes COPIES of the two
STFT files with r_gps_km := source range, keeping the original range in the field r_ship_km. The original files are not modified.

  S5 : r_source(t) = r_file(t − τ), τ = 25 s by default — tracking of the phase (Doppler) of the 4 shallow-source tones
       (22–29 s depending on the fitting interval, mean ≈ 25 s). This method uses only
       the phase geometry over time, without comparing the fields of the two legs, so it is not calibrated on the test leg.
       31 s (the value that makes the two legs agree best) is used only to report the sensitivity: --tau_s5 31.
  S59: P-code GPS track (15 s per point, UTC; s59_pcode_track.npz in the stft_data folder) moved back by
       --lag_s59 seconds along the track (default 17 s ≈ 40 m, from phase tracking of the 4 shallow tones
       relative to the P-code: 16–18 s). The +0.6 min offset of the original preprocessing is not used.

Ra: dataset_Swellex-96_exp_train/stft_data/stft_raw_s5_src<τ>.npz, stft_raw_s59_src<τ>.npz
    (+ source_range_src<τ>.txt: deviation statistics per leg). Both files share the tag src<τ>; S59 does not depend on τ.
numpy only.
  python x_source_range_correction.py                 # τ_S5 = 25 s → tag src25
  python x_source_range_correction.py --tau_s5 31     # sensitivity → tag src31
"""
import os
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STFT = os.path.join(HERE, "dataset_Swellex-96_exp_train", "stft_data")
PCODE = os.path.join(STFT, "s59_pcode_track.npz")


def track_range(tt, e, n, tq, dt=0.0, L=0.0):
    """Range to the VLA of the point L metres back along the track and/or dt seconds behind the GPS position at tq."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(e), np.diff(n)))])
    sq = np.interp(tq - dt, tt, s) - L
    return np.hypot(np.interp(sq, s, e), np.interp(sq, s, n))


def leg_stats(r_ship_m, r_src_m, lo=900.0, hi=3500.0):
    c = int(np.argmin(r_src_m))
    n = np.arange(len(r_src_m))
    z = (r_src_m >= lo) & (r_src_m <= hi)
    out = []
    for name, m in (("approach", z & (n < c)), ("receding", z & (n > c))):
        d = r_src_m[m] - r_ship_m[m]
        out.append(f"{name}: {m.sum()} snapshots, median r_source − r_ship {np.median(d):+.0f} m "
                   f"(5–95 %: {np.percentile(d, 5):+.0f} … {np.percentile(d, 95):+.0f} m)" if m.any() else f"{name}: 0 snapshot")
    return c, out


def write_variant(ev, r_src_m, tag, info, log):
    src = os.path.join(STFT, f"stft_raw_{ev}.npz")
    d = np.load(src, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    r_ship = d["r_gps_km"].astype(np.float32)
    r_new = (np.asarray(r_src_m, dtype=np.float64) / 1000.0).astype(np.float32)
    c = int(np.argmin(r_new))
    out.update(
        r_gps_km=r_new,                                  # older scripts read this field → they receive the source range
        r_ship_km=r_ship,                                # original range of the file (ship)
        cpa_r_km=np.float32(r_new[c]),
        cpa_t_min=np.float32(d["t_snaps_min"][c]),
        cpa_snap_idx=np.int32(c),
        range_definition=np.array([info]),
        source_range_tag=np.array([tag]),
        smooth_gps_allowed=np.int32(0),                  # t_gps_min / r_gps_raw are still the ship series → GPS smoothing is not allowed
    )
    dst = os.path.join(STFT, f"stft_raw_{ev}_{tag}.npz")
    np.savez_compressed(dst, **out)
    c_ship = int(np.argmin(r_ship))
    _, legs = leg_stats(r_ship.astype(np.float64) * 1000.0, r_new.astype(np.float64) * 1000.0)
    lines = [f"[{ev.upper()}] {os.path.basename(dst)}",
             f"   {info}",
             f"   CPA: ship {r_ship[c_ship] * 1000:.0f} m at snapshot {c_ship} (t = {d['t_snaps_min'][c_ship]:.2f} min) → "
             f"source {r_new[c] * 1000:.0f} m at snapshot {c} (t = {d['t_snaps_min'][c]:.2f} min)",
             "   region 0.9–3.5 km — " + "; ".join(legs)]
    for ln in lines:
        print(ln)
    log.extend(lines)


def main():
    ap = argparse.ArgumentParser(description="Writes copies of stft_raw_{s5,s59}.npz with r_gps_km = source range")
    ap.add_argument("--tau_s5", type=float, default=25.0, help="delay of the source relative to the S5 range file (s); default 25")
    ap.add_argument("--lag_s59", type=float, default=17.0, help="delay of the source relative to the S59 P-code track (s); default 17")
    a = ap.parse_args()
    tag = "src" + f"{a.tau_s5:g}".replace(".", "p")
    log = []

    # S5 — time shift on the per-snapshot range series of the file (r_gps_km = linear interpolation of the per-minute series)
    d5 = np.load(os.path.join(STFT, "stft_raw_s5.npz"), allow_pickle=True)
    ts5 = d5["t_snaps_s"].astype(np.float64)
    r5 = d5["r_gps_km"].astype(np.float64) * 1000.0
    r5_src = np.interp(ts5 - a.tau_s5, ts5, r5)
    write_variant("s5", r5_src, tag,
                  f"S5: source range = file range (SproulToVLA.S5, ship) delayed by {a.tau_s5:g} s (phase tracking of the 4 shallow tones)", log)

    # S59 — P-code track (t_s from the start of the .sio file, 11:45:00 UTC), moved back by lag_s59 seconds along the track
    p = np.load(PCODE)
    d59 = np.load(os.path.join(STFT, "stft_raw_s59.npz"), allow_pickle=True)
    ts59 = d59["t_snaps_s"].astype(np.float64)
    r_pc0 = track_range(p["t_s"], p["E_m"], p["N_m"], ts59)
    chk = float(np.max(np.abs(r_pc0 - p["r_pcode_m"])))
    if chk > 0.5:
        raise RuntimeError(f"s59_pcode_track.npz does not match t_snaps_s of stft_raw_s59.npz (deviation {chk:.1f} m)")
    r59_src = track_range(p["t_s"], p["E_m"], p["N_m"], ts59, dt=a.lag_s59)
    write_variant("s59", r59_src, tag,
                  f"S59: source range = P-code GPS track moved back by {a.lag_s59:g} s along the track (the +0.6 min offset of the file is not used)", log)

    with open(os.path.join(STFT, f"source_range_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"\n[*] Variant tag: {tag}  →  e_pinn_dataset_real.py --stft_variant {tag} --smooth_gps 0")


if __name__ == "__main__":
    main()
