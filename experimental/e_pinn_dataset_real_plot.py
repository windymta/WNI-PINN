"""
e_pinn_dataset_real_plot.py
===========================
Diagnostic plotting functions for the SWellEx-96 experimental data set.
Kept separate from e_pinn_dataset_real.py for easier editing and reuse.

Main function:
  run_all_plots(X_train, Y_train, events_info, params, dataset_name, out_dir)
    → calls every plot and saves to out_dir/figures/

Individual functions:
  plot_track_selection  — source track versus time, coloured by sampling role
  plot_envelope_stats   — CDF of the amplitude |ψ|, mode profile, waterfall
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker


# ==============================================================================
# PLOT 1: SOURCE TRACK + SAMPLING STRATEGY
# ==============================================================================

def plot_track_selection(events_info, freq_hz, r_min_km, r_max_km, snr_min_db,
                          direction, train_range_pct, dataset_name, out_dir):
    """
    Plots the source track versus time (X axis) and the range to the VLA (Y axis),
    coloured by sampling role.

    Colours:
      Dark blue : training snapshots (on-grid range)
      Orange    : off-grid range snapshots (interleaved between the training ones)
      Light grey: whole GPS track (background)
      Light red : excluded (outside the range/SNR limits)
    """
    n_ev = len(events_info)
    fig, axes = plt.subplots(1, n_ev, figsize=(9 * n_ev, 5), squeeze=False)
    fig.suptitle(
        f"Source track & sampling strategy — {int(freq_hz)} Hz\n"
        f"r=[{r_min_km},{r_max_km}]km, direction={direction}, "
        f"train={train_range_pct:.0f}%",
        fontsize=11, fontweight='bold'
    )

    colors = {
        'track'    : '#BBBBBB',   # whole GPS track
        'excluded' : '#FFCCCC',   # excluded
        'valid'    : '#AACCFF',   # valid but not selected (other direction)
        'train'    : '#1565C0',   # training
        'offgrid'  : '#E65100',   # off-grid range
    }

    for i, ev_info in enumerate(events_info):
        ax = axes[0, i]
        ev  = ev_info['event']
        t   = ev_info['t_snaps_min']          # (N_snap,) minutes
        r   = ev_info['r_all']                # (N_snap,) km
        cpa_t = float(ev_info['cpa_t_min'])
        cpa_r = float(ev_info['cpa_r_km'])
        idx_tr  = ev_info['idx_train_r']
        idx_og  = ev_info['idx_offgrid_r']
        idx_val = ev_info['idx_valid']        # valid after the filter + direction

        # ── Background: whole track ──────────────────────────────────────────────
        ax.plot(t, r, '-', color=colors['track'], lw=0.8, zorder=1)

        # ── Region r = [r_min, r_max]: highlight ────────────────────────────────
        ax.axhspan(r_min_km, r_max_km, color='#E3F2FD', alpha=0.5, zorder=0,
                   label=f'r=[{r_min_km},{r_max_km}]km')

        # ── Excluded snapshots (outside range/SNR) within the time window of interest
        mask_filt = ev_info['mask_filter']
        mask_all  = np.ones(len(t), dtype=bool)
        idx_excluded = np.where(mask_all & ~mask_filt)[0]
        # Only plot the excluded snapshots nearby (to avoid clutter)
        idx_excl_near = idx_excluded[r[idx_excluded] < r_max_km * 2]
        if len(idx_excl_near):
            ax.scatter(t[idx_excl_near], r[idx_excl_near],
                       s=4, c=colors['excluded'], alpha=0.4, zorder=2,
                       label=f'Excluded ({len(idx_excl_near)})')

        # ── Valid snapshots not belonging to the direction in use ────────────
        mask_valid_all = mask_filt.copy()
        mask_selected  = np.zeros(len(t), dtype=bool)
        if len(idx_val):
            mask_selected[idx_val] = True
        idx_not_dir = np.where(mask_valid_all & ~mask_selected)[0]
        if len(idx_not_dir):
            ax.scatter(t[idx_not_dir], r[idx_not_dir],
                       s=6, c='#AAAAAA', alpha=0.5, zorder=3,
                       label=f'Valid (other direction, n={len(idx_not_dir)})')

        # ── Off-grid range ──────────────────────────────────────────────────
        if len(idx_og):
            ax.scatter(t[idx_og], r[idx_og],
                       s=14, c=colors['offgrid'], alpha=0.8, zorder=4,
                       label=f'Off-grid range (n={len(idx_og)})')

        # ── Training snapshots ──────────────────────────────────────────────
        if len(idx_tr):
            ax.scatter(t[idx_tr], r[idx_tr],
                       s=16, c=colors['train'], alpha=0.9, zorder=5,
                       label=f'Training (n={len(idx_tr)})')

        # ── CPA ──────────────────────────────────────────────────────────────
        ax.axvline(cpa_t, color='black', linestyle='--', lw=1.2, zorder=6)
        ax.annotate(f'CPA\n{cpa_r:.3f}km',
                    xy=(cpa_t, cpa_r), xytext=(cpa_t + 1.5, cpa_r + 0.3),
                    fontsize=8, color='black',
                    arrowprops=dict(arrowstyle='->', color='black', lw=0.8))

        # ── r_min, r_max lines ───────────────────────────────────────────────
        ax.axhline(r_min_km, color='#1565C0', linestyle='-.', lw=0.8, alpha=0.7)
        ax.axhline(r_max_km, color='#1565C0', linestyle='-.', lw=0.8, alpha=0.7)

        # ── Labels ──────────────────────────────────────────────────────────
        ax.set_xlabel('Time (min from the start of the event)', fontsize=10)
        ax.set_ylabel('Source–VLA range (km)', fontsize=10)
        ax.set_title(
            f"Event {ev}  —  {int(freq_hz)} Hz  "
            f"(SNR₁≥{snr_min_db:.0f}dB)",
            fontsize=10
        )
        ax.legend(fontsize=8, loc='upper right', framealpha=0.85)
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0)

        # ── Summary text ───────────────────────────────────────────────
        n_total = int(ev_info['n_snap'])
        pct_tr  = 100 * len(idx_tr) / max(1, len(idx_val))
        ax.text(0.02, 0.03,
                f"Training: {len(idx_tr)} snaps ({pct_tr:.0f}%)\n"
                f"Off-grid-r: {len(idx_og)} snaps",
                transform=ax.transAxes, fontsize=8,
                verticalalignment='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    fig_path = os.path.join(out_dir, f'{dataset_name}_track_selection.jpg')
    plt.savefig(fig_path, dpi=130, bbox_inches='tight')
    plt.close()
    return fig_path


# ==============================================================================
# PLOT 2: ENVELOPE STATISTICS (diagnostics)
# ==============================================================================

def plot_envelope_stats(X_train, Y_train, events_info, freq_hz, zs_m,
                         r_min_km, r_max_km, dataset_name, out_dir):
    """
    4-panel diagnosis of the quality of the normalized envelope ψ:
      1. Histogram of the snapshots by range (one colour per event)
      2. CDF of |ψ_norm| — checks the distribution after normalization
      3. Mode profile |ψ(z)| at the smallest range (near the CPA)
      4. Waterfall |ψ(z, r)| — heatmap
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Envelope Diagnostics — {dataset_name}\n"
        f"f={freq_hz:.0f} Hz, zs={zs_m:.0f}m, "
        f"r=[{r_min_km},{r_max_km}]km",
        fontsize=10
    )
    colors = ['steelblue', 'darkorange', 'green', 'red']
    amp    = np.sqrt(X_train[:, 0]**2 + X_train[:, 1]**2) \
             if False else np.sqrt(Y_train[:, 0]**2 + Y_train[:, 1]**2)

    # ── (1) Distribution of the snapshots by range ──────────────────────────────────────
    ax = axes[0, 0]
    for ci, ev_info in enumerate(events_info):
        idx_tr = ev_info['idx_train_r']
        r_tr   = ev_info['r_all'][idx_tr]
        ax.hist(r_tr, bins=40, alpha=0.65, color=colors[ci],
                label=f"{ev_info['event']} train (n={len(idx_tr)})")
    ax.set_xlabel('Range (km)', fontsize=10)
    ax.set_ylabel('Number of snapshots', fontsize=10)
    ax.set_title('Training snapshots by range')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ── (2) CDF |ψ_norm| ────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.hist(amp, bins=120, cumulative=True, density=True,
            color='teal', alpha=0.75)
    p99 = float(np.percentile(amp, 99))
    p50 = float(np.percentile(amp, 50))
    ax.axvline(amp.max(), color='red', ls='--', lw=1,
               label=f'max={amp.max():.3f}')
    ax.axvline(p99, color='darkorange', ls='--', lw=1,
               label=f'P99={p99:.3f}')
    ax.axvline(p50, color='navy', ls=':', lw=1,
               label=f'P50={p50:.3f}')
    ax.set_xlabel('|ψ_norm|', fontsize=10)
    ax.set_ylabel('CDF', fontsize=10)
    ax.set_title('Envelope amplitude distribution (after normalization)')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ── (3) Mode profile at the smallest r ─────────────────────────────────────
    ax = axes[1, 0]
    r_vals  = X_train[:, 0]   # metres
    zr_vals = X_train[:, 1]   # metres
    n_elem  = len(np.unique(zr_vals))
    r_min_idx  = np.argmin(r_vals)
    snap_start = (r_min_idx // n_elem) * n_elem
    snap_end   = snap_start + n_elem
    if snap_end <= len(X_train):
        zr_snap  = zr_vals[snap_start:snap_end]
        amp_snap = amp[snap_start:snap_end]
        r_snap   = r_vals[snap_start] / 1000.0
        sidx     = np.argsort(zr_snap)
        ax.plot(amp_snap[sidx], zr_snap[sidx],
                'o-', color='navy', ms=4, lw=1.2)
        ax.set_title(f'Mode profile at r≈{r_snap:.2f}km')
    else:
        ax.set_title('Mode profile (not enough data)')
    ax.invert_yaxis()
    ax.set_xlabel('|ψ_norm|', fontsize=10)
    ax.set_ylabel('VLA depth (m)', fontsize=10)
    ax.grid(alpha=0.3)

    # ── (4) Waterfall |ψ(z, r)| ─────────────────────────────────────────────
    ax = axes[1, 1]
    unique_r = np.unique(r_vals)
    step     = max(1, len(unique_r) // 80)
    r_sub    = unique_r[::step]
    Z_mat    = np.full((n_elem, len(r_sub)), np.nan)
    zr_ref   = None

    for ci, rv in enumerate(r_sub):
        hit = np.where(np.abs(r_vals - rv) < 1.0)[0]
        if len(hit) >= n_elem:
            hit    = hit[:n_elem]
            zr_ref = zr_vals[hit]
            Z_mat[:, ci] = amp[hit]

    if zr_ref is not None:
        sidx = np.argsort(zr_ref)
        im   = ax.imshow(
            Z_mat[sidx, :], aspect='auto',
            extent=[r_sub[0]/1000, r_sub[-1]/1000,
                    zr_ref[sidx[-1]], zr_ref[sidx[0]]],
            origin='upper', cmap='jet', vmin=0, vmax=min(1.0, amp.max())
        )
        plt.colorbar(im, ax=ax, label='|ψ_norm|')
    ax.set_xlabel('Range (km)', fontsize=10)
    ax.set_ylabel('VLA depth (m)', fontsize=10)
    ax.set_title('Waterfall |ψ_norm(z, r)|')

    plt.tight_layout()
    fig_path = os.path.join(out_dir, f'{dataset_name}_envelope.jpg')
    plt.savefig(fig_path, dpi=120, bbox_inches='tight')
    plt.close()
    return fig_path


# ==============================================================================
# PLOT 3: ON-GRID / OFF-GRID COMPARISON (after the data set is built)
# ==============================================================================

def plot_sampling_grid(events_info, r_min_km, r_max_km, dataset_name, out_dir):
    """
    Plots the 2-D sampling grid (range × depth), showing 4 regions:
      ■ dark blue   : training (on-grid r × on-grid z)
      ■ cam        : off-grid range (off-r × on-z)
      ■ light purple: off-grid depth (on-r × off-z)
      ○ grey        : off-grid in both (off-r × off-z)
    """
    n_ev = len(events_info)
    fig, axes = plt.subplots(1, n_ev, figsize=(8 * n_ev, 5), squeeze=False)

    role_colors = {
        'train'     : ('#1565C0', 'Training (on-r × on-z)'),
        'offgrid_r' : ('#E65100', 'Off-grid range (off-r × on-z)'),
        'offgrid_z' : ('#7B1FA2', 'Off-grid depth (on-r × off-z)'),
        'offgrid_rz': ('#78909C', 'Off-grid in both'),
    }

    for i, ev_info in enumerate(events_info):
        ax    = axes[0, i]
        ev    = ev_info['event']
        r_all = ev_info['r_all']

        idx_tr = ev_info['idx_train_r']
        idx_og = ev_info['idx_offgrid_r']

        # VLA depths (on-grid = training, off-grid = in between)
        # Taken from the key if present, otherwise fallback
        vla_on  = ev_info.get('vla_train_z_m',
                               [94.125 + k*11.25 for k in range(0, 21, 2)])
        vla_off = ev_info.get('vla_offgrid_z_m',
                               [94.125 + k*11.25 for k in range(1, 21, 2)])

        r_tr = r_all[idx_tr]
        r_og = r_all[idx_og]

        # Grid plotting — zorder: off-grid first, training last (so that it is not hidden)
        # off-grid range (cam) — on-grid z depths
        for zz in vla_on:
            if len(r_og):
                ax.scatter(r_og, [zz]*len(r_og),
                           s=10, c='#E65100', alpha=0.7, zorder=3)
        # off-grid depth (purple) — on-grid r ranges
        for zz in vla_off:
            ax.scatter(r_tr, [zz]*len(r_tr),
                       s=10, c='#7B1FA2', alpha=0.7, zorder=3, marker='s')
            if len(r_og):
                ax.scatter(r_og, [zz]*len(r_og),
                           s=10, c='#78909C', alpha=0.5, zorder=2, marker='s')
        # Training (blue) — drawn LAST so that it is not hidden
        for zz in vla_on:
            ax.scatter(r_tr, [zz]*len(r_tr),
                       s=14, c='#1565C0', alpha=0.85, zorder=5)

        ax.invert_yaxis()
        ax.set_xlabel('Range (km)', fontsize=10)
        ax.set_ylabel('VLA depth (m)', fontsize=10)
        ax.set_title(f'Sampling grid — Event {ev}', fontsize=10)
        ax.axvline(r_min_km, color='black', ls=':', lw=0.8)
        ax.axvline(r_max_km, color='black', ls=':', lw=0.8)
        ax.grid(alpha=0.2)

        patches = [
            mpatches.Patch(color='#1565C0', label='Training (on-r × on-z)'),
            mpatches.Patch(color='#E65100', label='Off-grid range (off-r × on-z)'),
            mpatches.Patch(color='#7B1FA2', label='Off-grid depth (on-r × off-z)'),
            mpatches.Patch(color='#78909C', label='Off-grid in both'),
        ]
        ax.legend(handles=patches, fontsize=8, loc='upper right')

    plt.tight_layout()
    fig_path = os.path.join(out_dir, f'{dataset_name}_sampling_grid.jpg')
    plt.savefig(fig_path, dpi=120, bbox_inches='tight')
    plt.close()
    return fig_path


# ==============================================================================
# OVERALL ENTRY POINT
# ==============================================================================

def run_all_plots(X_train, Y_train, events_info, params, dataset_name, out_dir):
    """
    Runs every diagnostic plot and saves them to out_dir/figures/.

    Parameters
    ----------
    X_train, Y_train : training data (after normalization)
    events_info      : list[dict] — information from build_real_pinn_dataset
    params           : dict with keys: freq_hz, zs_m, r_min_km, r_max_km,
                       snr_min_db, direction, train_range_pct
    dataset_name     : str — data-set name (used as file prefix)
    out_dir          : str — output folder (figures/ is created inside)
    """
    figures_dir = os.path.join(out_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    freq_hz        = params.get('freq_hz', 109.0)
    zs_m           = params.get('zs_m', 9.0)
    r_min_km       = params.get('r_min_km', 1.0)
    r_max_km       = params.get('r_max_km', 3.0)
    snr_min_db     = params.get('snr_min_db', 3.0)
    direction      = params.get('direction', 'approach')
    train_range_pct= params.get('train_range_pct', 50)

    saved = []

    print("  [Plot 1] Source track + sampling strategy...")
    try:
        p = plot_track_selection(
            events_info, freq_hz, r_min_km, r_max_km, snr_min_db,
            direction, train_range_pct, dataset_name, figures_dir)
        saved.append(p)
        print(f"          → {os.path.basename(p)}")
    except Exception as e:
        print(f"          [WARN] {e}")

    print("  [Plot 2] Envelope statistics (diagnostics)...")
    try:
        p = plot_envelope_stats(
            X_train, Y_train, events_info,
            freq_hz, zs_m, r_min_km, r_max_km,
            dataset_name, figures_dir)
        saved.append(p)
        print(f"          → {os.path.basename(p)}")
    except Exception as e:
        print(f"          [WARN] {e}")

    print("  [Plot 3] On-grid / off-grid sampling grid...")
    try:
        p = plot_sampling_grid(
            events_info, r_min_km, r_max_km, dataset_name, figures_dir)
        saved.append(p)
        print(f"          → {os.path.basename(p)}")
    except Exception as e:
        print(f"          [WARN] {e}")

    return saved
