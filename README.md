# WNI-PINN + MF-MUSIC: range–depth localization of underwater sources

Code, data and trained models accompanying the manuscript

> **Weight-noise-initialized physics-informed neural networks as continuous replica generators for matched-field MUSIC range–depth localization** (Ocean Engineering, manuscript OE-D-26-11179, under revision).

A physics-informed neural network (PINN) is trained on the Helmholtz equation written for the slowly varying
pressure envelope ψ(r, z_r, z_s), so that the replica field can be queried at any range, receiver depth and source
depth instead of only at the nodes of a precomputed library. The replica is fed to two-dimensional matched-field
MUSIC (MF-MUSIC) to estimate source range and depth. The proposed **WNI-PINN** is a SIREN network whose first two
hidden layers receive Gaussian weight noise at initialization (weight-noise initialization, WNI), which widens the
spatial-frequency band the network can represent. It is compared with OceanPINN, SIREN-PINN, KRAKEN replica
libraries and linear interpolation of the labels, on a KRAKEN digital twin of SWellEx-96 and on the SWellEx-96
measured data (events S5 and S59, 109 Hz, 21-element vertical line array).

## Repository layout

```
simulation/     KRAKEN digital twin of SWellEx-96 (Section 4 of the manuscript)
  a_twin_environment.py, b_twin_geometry.py   environment (Fig. 2) and label / validation / test grids
  e_twin_dataset.py, h_twin_check.py           step 1: training and evaluation sets with KRAKENC/FIELD, consistency check
  f_twin_pinn.py, f_twin_oceanpinn.py          step 2: training of WNI-PINN / SIREN-PINN and of OceanPINN
  h_twin_replica.py                            step 3: PINN replica library on the 5 m × 1 m search grid
  h_twin_eval.py, h_twin_summary.py            step 4: single-source MF-MUSIC scoring (validation / test) and tables
  h_twin_multi.py                              multi-source localization and two-source resolution
  run_train.sh                                 the whole workflow (data → λ scan → validation → seeds → test)
  datasets/  models/  results/  results_multi/ data set, the 55 trained models (+ JSON configs) and scored results
experimental/   SWellEx-96 measured data (Section 5)
  a_environment_S5.py, a_environment_S59.py    event-specific environments (CTD of each event)
  x_source_range_correction.py                 source range from the ship range (towed-source delay)
  e_pinn_dataset_real.py                       labeled data set from the STFT snapshots (24 snapshots × 21 elements = 504 labels)
  f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109_E8.py   training of WNI-PINN / SIREN-PINN on measured data
  f_oceanpinn_baseline_orig_exp.py             training of the OceanPINN baseline on measured data
  h_mf_subspace_pinn_test_exp.py               MF-MUSIC tracking with the PINN replicas
  h_E1_kraken_baseline_exp.py, h_E1c_bathy_focal.py, h_E1b_focalize_kraken.py   KRAKEN baselines (Bartlett / MVDR / MF-MUSIC)
  h_leg_eval_exp.py                            scoring of the tests T1 (receding leg of S5) and T2 (event S59)
  d_mf_subspace_lib.py, d_oceanpinn_model.py   MF-MUSIC library and network definitions
  pyat/                                        Python interface to the Acoustics Toolbox (GPLv3, see below)
  dataset_Swellex-96_exp/                      SWellEx-96 GPS / range logs of S5 and S59
  dataset_Swellex-96_exp_train/                STFT snapshots and the labeled data set
  pinn_models_exp/  test_results_exp/          the 12 trained models and the track files of all methods
analysis/       audit scripts for the response to the reviewers (independent test, SNR, environmental mismatch,
                ambiguity surfaces, error levels, calibrated KRAKEN) and their stored inputs
figures/        plotting scripts of the revised manuscript; output goes to figures/output/
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Python >= 3.10
pip install -r requirements.txt
export DDE_BACKEND=pytorch                             # Windows: set DDE_BACKEND=pytorch
```

Training uses DeepXDE with the PyTorch backend; a CUDA GPU is recommended (one 200k-iteration run takes a few hours).
Scoring, analysis and plotting run on the CPU and do not need a GPU.

### KRAKEN (Acoustics Toolbox)

Only the steps that compute fields with KRAKEN need it: `simulation/e_twin_dataset.py`, the KRAKEN libraries of
`simulation/h_twin_eval.py`, `experimental/h_E1*_*.py` and the simulation audits in `analysis/`.
The binaries are not distributed here. Build `krakenc` and `field` from the
[Acoustics Toolbox](http://oalib.hlsresearch.com/AcousticsToolbox/) (the results were produced with version 2026_2_2) and either

* set the environment variable `AT_BIN` to the folder that contains them, or
* copy them to `experimental/pyat/linux_bin_at_2026_2_2/` (Windows: `experimental/pyat/window_bin_at_2026_2_2/`) or to `simulation/bin/linux/`.

Note on conventions: FIELD writes the pressure with the e^{-ikr} convention, whereas the measured vector of the pipeline is
conj(STFT) ∝ e^{+ikr}. All KRAKEN replicas and the simulated labels are therefore conj(P_FIELD); the PINN learns the envelope
ψ = conj(P_FIELD) / H0^(1)(k0 r) and its replica is ψ·γ·H0^(1)(k0 r).

## Reproducing the results

### Simulation (Section 4)

```bash
cd simulation
bash run_train.sh data                                   # data set (KRAKEN)
GPUS="0" bash run_train.sh scan                          # λ scan, seed 42
bash run_train.sh val                                    # validation table → λ* of each method
LAM_WNI=1e8 LAM_SIREN=1e7 bash run_train.sh seeds        # seeds 43, 44 at λ*
bash run_train.sh test                                   # test set, scored once
python h_twin_multi.py --libs kraken_truth,interp        # multi-source and resolution study (see its header for PINN libraries)
```

The trained models of the manuscript are already in `simulation/models/` and the scored CSV files in
`simulation/results/`, so `python h_twin_summary.py --split test` reproduces the single-source table without retraining.

### SWellEx-96 measured data (Section 5)

```bash
cd experimental
python x_source_range_correction.py                      # stft_raw_*_src25.npz (already included)
python e_pinn_dataset_real.py --stft_variant src25 --range_step_m 110 --vla 21   # labeled set n504 (already included)
python f_sparse_oceanpinn_deepxde_3D_siren_winner_exp_109_E8.py \
       --dataset swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_dr110m_vla21of21_src25_max_abs_n504.npz \
       --lam 1e8 --s0 1.5 --s1 0.2 --omega0 5 --seed 42  # WNI-PINN (SIREN-PINN: --s0 0 --s1 0 --lam 1e7)
python f_oceanpinn_baseline_orig_exp.py --dataset <same file> --lam 1e5 --seed 42
python h_mf_subspace_pinn_test_exp.py --model pinn_models_exp/<model>.pth
python h_E1c_bathy_focal.py --stft_variant src25 --train_elems 21 --train_k 1 --tag n504 --train_idx <n504 file>
                                                         # calibrates the KRAKEN seabed profile on the labeled snapshots and
                                                         # prints the h_E1_kraken_baseline_exp.py command of the calibrated baseline
python h_leg_eval_exp.py --variant src25 --models approach_src25 n504 --kraken nominal_cH1600 \
       --dataset swellex_3D_real_s5_109hz_r0p0to3p5_snr-999db_approach_dr110m_vla21of21_src25_max_abs_n504.npz
```

The 12 trained models and all track files are included, so `h_leg_eval_exp.py` and the scripts in `analysis/` and
`figures/` run without retraining. Exact command-line options of every script are documented in its header.

### Figures

| Script (in `figures/`) | Figure |
|---|---|
| `s_plot_sim_error_maps.py` | single-source error maps on the simulated test grid |
| `s_plot_sim_noise_sweep.py` | sweeps of the initialization noise amplitudes s0, s1 |
| `s_plot_sim_mismatch_paper.py` | sound-speed profiles of the environmental-mismatch study |
| `s_plot_sim_multi.py` (with `s_sim_multi_summary.py`) | two-source resolution probability |
| `s_plot_s5_vs_s59_domainshift.py` | S5 vs S59: sound-speed profiles, tracks and ranges |
| `s_plot_sampling_strategy_paper.py` | labeled snapshots and withheld receding leg of S5 |
| `s_plot_exp_loc_T1_T2.py` | range / depth tracks on the tests T1 and T2 |
| `s_plot_exp_ambiguity.py` | range–depth ambiguity surfaces on the measured data |

`ieee_style.py` holds the shared figure standard (widths, colours, embedded fonts, a check that printed text is ≥ 7 pt).

## Data

* **SWellEx-96**: the measured data were recorded in the SWellEx-96 experiment (Murray and Ensberg, 1996,
  http://swellex96.ucsd.edu). This repository contains only derived products: the GPS/range logs of events S5 and S59,
  the STFT snapshots at 109 Hz of the 21-element VLA (`stft_raw_s5.npz`, `stft_raw_s59.npz`, and the source-range
  versions `*_src25.npz`) and the P-code GPS track of S59. The raw `.sio` recordings are available from the SWellEx-96 website.
* **Simulation**: the KRAKEN digital twin is fully regenerated by `simulation/e_twin_dataset.py`; the data set used in the
  manuscript is included in `simulation/datasets/`.
* `analysis/audit_sim_independent_test.py truth` regenerates the independent test positions and fields (`sim_independent_test/truth.npz`),
  which are needed by `audit_sim_ssp_sediment_mismatch.py run`.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The bundled `experimental/pyat/` package is
distributed under the GNU General Public License v3 (see `experimental/pyat/license.txt`).

## Citation

If you use this code, please cite the manuscript above (the reference will be updated after publication) and the SWellEx-96 data set:

> G. L. D'Spain, J. J. Murray, W. S. Hodgkiss, N. O. Booth, and P. W. Schey, "Mirages in shallow water matched field processing," *J. Acoust. Soc. Am.*, vol. 105, no. 6, pp. 3245–3265, 1999.
>
> J. J. Murray and D. Ensberg, "The SWellEx-96 Experiment," Marine Physical Laboratory, Scripps Institution of Oceanography, 1996. http://swellex96.ucsd.edu
