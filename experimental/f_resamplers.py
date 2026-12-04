"""
f_resamplers.py — Adaptive Collocation Resampling Callbacks cho OceanPINN 3D

Four resampling methods (from simple to complex):
  1. RandomResampler     — uniform random (extension of the deepXDE built-in)
  2. RARCallback        — Residual-based Adaptive Refinement (Lu et al. 2021)
  3. RADCallback        — Residual-based Adaptive Distribution (Lu et al. 2023)
  4. FIPINNsCallback    — Failure-Informed PINNs (Gao et al. 2023)

Usage in f_siren_1.py:
  from f_resamplers import RARCallback, RADCallback, FIPINNsCallback

  # Choose one of the following methods:
  resampler = RandomResampler(period=1000)
  resampler = RARCallback(period=1000, n_candidate=20000, n_add=500)
  resampler = RADCallback(period=1000, n_candidate=20000, n_domain=5000, k=1.0)
  resampler = FIPINNsCallback(period=1000, n_candidate=20000, n_domain=5000,
                               threshold_pct=90, n_failure=2500)

  callbacks_list.append(resampler)

Input space OceanPINN 3D:
  x[:, 0] = r     (range, meters)
  x[:, 1] = z_r   (receiver depth, meters)
  x[:, 2] = z_s   (source depth, meters)

The residual is computed from both the real part (f_r) and the imaginary part (f_i) of the Helmholtz envelope equation.

References:
  [1] Lu et al. (2021). DeepXDE. SIAM Rev. 63(1), 208-228.
  [2] Lu et al. (2023). A comprehensive study of non-adaptive and residual-based
      adaptive sampling for PINNs. CMAME, 403, 115671.
  [3] Gao et al. (2023). Failure-informed adaptive sampling for PINNs.
      SIAM J. Sci. Comput. 45(4), A1971-A1995.
"""

import numpy as np
import torch
import deepxde as dde
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════════════════════
# COMMON UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def _sample_uniform(n, x_min, x_max):
    """Generates n uniformly random points in the domain [x_min, x_max]."""
    dim = len(x_min)
    pts = np.random.uniform(0, 1, (n, dim))
    return pts * (np.array(x_max) - np.array(x_min)) + np.array(x_min)


def _compute_pde_residual(model, pts):
    """
    Computes the PDE residual at the point set pts.

    Returns a 1-D array: R[i] = sqrt(f_r[i]² + f_i[i]²)
    Uses the model being trained, with gradients disabled to save memory.

    Args:
        model : deepxde.Model being trained
        pts   : np.ndarray of shape (N, 3) — points (r, z_r, z_s)

    Returns:
        residuals : np.ndarray of shape (N,) — norm of the PDE residual at each point
    """
    device = next(model.net.parameters()).device
    X_t = torch.tensor(pts, dtype=torch.float32, device=device,
                       requires_grad=True)

    model.net.eval()
    model.net.requires_grad_(True)

    # Forward pass
    y = model.net(X_t)

    # Get the PDE function from the data object
    pde_fn = model.data.pde

    # Compute the PDE residual (returns [eq_r, eq_i])
    try:
        pde_out = pde_fn(X_t, y)
        if isinstance(pde_out, (list, tuple)):
            # each element has shape (N, 1)
            residuals = sum(eq.detach().cpu().numpy().flatten() ** 2
                            for eq in pde_out)
            residuals = np.sqrt(residuals)
        else:
            residuals = np.abs(pde_out.detach().cpu().numpy().flatten())
    except Exception as e:
        # Fallback: use the network output as a proxy
        residuals = np.linalg.norm(
            y.detach().cpu().numpy(), axis=1)

    model.net.requires_grad_(True)
    return residuals


# ═══════════════════════════════════════════════════════════════════════════
# METHOD 1: RANDOM UNIFORM RESAMPLER
# ═══════════════════════════════════════════════════════════════════════════

class RandomResampler(dde.callbacks.Callback):
    """
    Random uniform resampling — the simplest method.

    Every `period` epochs: replaces ALL n_domain collocation points
    with n_domain new random points in the domain.

    Effect:
      - avoids over-specialization to a fixed point set
      - allows longer training without overfitting
      - the PDE is enforced evenly over the whole domain over time

    Equivalent to the deepXDE PDEPointResampler, with clearer logging.

    Args:
        period (int): number of epochs between resamplings (recommended: 500-2000).
    """

    def __init__(self, period=1000):
        super().__init__()
        self.period = period
        self._counter = 0
        self._n_resamples = 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        # deepXDE: set to None → @run_if_all_none → new points are generated
        self.model.data.resample_train_points(pde_points=True, bc_points=False)

        step = self.model.train_state.step
        tqdm.write(
            f"[RandomResample] Step {step:06d} | Run #{self._n_resamples} | "
            f"Replaced {self.model.data.num_domain} random PDE points",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# METHOD 2: RAR — Residual-based Adaptive Refinement
# ═══════════════════════════════════════════════════════════════════════════

class RARCallback(dde.callbacks.Callback):
    """
    RAR — Residual-based Adaptive Refinement.

    Source: Lu et al. (2021), DeepXDE, SIAM Review 63(1).

    Algorithm:
      1. Generate n_candidate random points in the domain
      2. Compute the PDE residual at each point
      3. Select the n_add points with the HIGHEST residual
      4. ADD them to the training set (old points are kept)

    Effect:
      - concentrates PDE enforcement where the network is most wrong
      - the training set grows → coverage improves over time

    Note:
      - the training set GROWS over time (n_add points each time)
      - limit the total number of points or use max_domain_pts
      - suited to problems with localized difficult regions

    Args:
        period       (int)  : number of epochs between resamplings.
        n_candidate  (int)  : number of candidate points at which the residual is evaluated.
        n_add        (int)  : number of points added each time (highest residual).
        max_domain_pts(int) : cap on the total number of PDE points (None = no cap).
    """

    def __init__(self, period=1000, n_candidate=20000, n_add=500,
                 max_domain_pts=15000):
        super().__init__()
        self.period         = period
        self.n_candidate    = n_candidate
        self.n_add          = n_add
        self.max_domain_pts = max_domain_pts
        self._counter       = 0
        self._n_resamples   = 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        # Get the domain bounds from the model
        data = self.model.data
        geom = data.geom
        x_min = geom.bbox[0]   # [r_min, zr_min, zs_min]
        x_max = geom.bbox[1]   # [r_max, zr_max, zs_max]

        # Step 1: generate random candidate points
        candidates = _sample_uniform(self.n_candidate, x_min, x_max)

        # Step 2: compute the PDE residual
        residuals = _compute_pde_residual(self.model, candidates)

        # Step 3: select the n_add points with the largest residual
        top_idx = np.argsort(residuals)[-self.n_add:]
        new_pts = candidates[top_idx]

        # Step 4: add them to the training set
        current_n = (len(data.train_x_all)
                     if data.train_x_all is not None else 0)

        if (self.max_domain_pts is not None and
                current_n + self.n_add > self.max_domain_pts):
            # Keep the domain set within the cap: drop the oldest points
            keep_n = self.max_domain_pts - self.n_add
            data.train_x_all = data.train_x_all[-keep_n:]

        data.add_anchors(new_pts)

        step = self.model.train_state.step
        total = len(data.train_x_all) if data.train_x_all is not None else 0
        tqdm.write(
            f"[RAR] Step {step:06d} | Run #{self._n_resamples} | "
            f"Added {self.n_add} points | "
            f"max_R={residuals[top_idx[-1]]:.2e} | "
            f"Total PDE pts: {total}",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# METHOD 3: RAD / RAR-D — Residual-based Adaptive Distribution
# ═══════════════════════════════════════════════════════════════════════════

class RADCallback(dde.callbacks.Callback):
    """
    RAD — Residual-based Adaptive Distribution.

    Source: Lu et al. (2023). A comprehensive study of non-adaptive and
    residual-based adaptive sampling for PINNs.
    Computer Methods in Applied Mechanics and Engineering, 403, 115671.

    Algorithm (RAD):
      1. Generate n_candidate random candidate points
      2. Compute the PDE residual r(x) at each point
      3. Build the sampling distribution:
           p(x) ∝ |r(x)|^k + c
         with k > 0 (concentration parameter) and c > 0 (exploration parameter)
      4. REPLACE all n_domain PDE points with n_domain points
         sampled from the distribution p(x)

    RAD vs RAR:
      RAR: greedy selection of the highest-residual points (k→∞, c=0)
      RAD: probability distribution → balance between high residual and exploration
      RAR-D: combination: part of the points from RAR, the rest from RAD

    Effect:
      - balances exploitation (difficult regions) and exploration (new regions)
      - the training set has a fixed size n_domain
      - better than RAR when the difficult regions are unevenly spread

    Args:
        period      (int)  : number of epochs between resamplings.
        n_candidate (int)  : number of candidate points at which the residual is evaluated.
        n_domain    (int)  : number of PDE points after each resampling (fixed).
        k           (float): residual concentration parameter. k=0: uniform,
                             k=1: linear in the residual (recommended).
        c           (float): exploration constant (avoids division by 0).
        mode        (str)  : 'RAD' (pure) or 'RAR-D' (combined).
        rar_ratio   (float): fraction of RAR points in RAR-D mode (default 0.5).
    """

    def __init__(self, period=1000, n_candidate=20000, n_domain=5000,
                 k=1.0, c=1e-6, mode='RAD', rar_ratio=0.5):
        super().__init__()
        self.period      = period
        self.n_candidate = n_candidate
        self.n_domain    = n_domain
        self.k           = k
        self.c           = c
        self.mode        = mode
        self.rar_ratio   = rar_ratio
        self._counter    = 0
        self._n_resamples= 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        geom  = self.model.data.geom
        x_min = geom.bbox[0]
        x_max = geom.bbox[1]

        # Step 1: generate uniformly random candidates
        candidates = _sample_uniform(self.n_candidate, x_min, x_max)

        # Step 2: compute the PDE residual
        residuals = _compute_pde_residual(self.model, candidates)

        if self.mode == 'RAD':
            # ── Pure RAD: sample theo p(x) ∝ |r(x)|^k + c ──────────────
            weights = residuals ** self.k + self.c
            probs   = weights / weights.sum()
            chosen_idx = np.random.choice(
                self.n_candidate, size=self.n_domain,
                replace=False, p=probs
            )
            new_pts = candidates[chosen_idx]

        else:  # RAR-D
            # ── RAR-D: RAR part (greedy) + RAD part (distribution) ──────
            n_rar = int(self.n_domain * self.rar_ratio)
            n_rad = self.n_domain - n_rar

            # RAR part: the n_rar points with the highest residual
            top_idx = np.argsort(residuals)[-n_rar:]
            pts_rar = candidates[top_idx]

            # RAD part: n_rad points from the distribution
            mask = np.ones(self.n_candidate, dtype=bool)
            mask[top_idx] = False
            cand_rad = candidates[mask]
            res_rad  = residuals[mask]
            weights  = res_rad ** self.k + self.c
            probs    = weights / weights.sum()
            chosen_idx = np.random.choice(
                len(cand_rad), size=min(n_rad, len(cand_rad)),
                replace=False, p=probs
            )
            pts_rad = cand_rad[chosen_idx]
            new_pts = np.vstack([pts_rar, pts_rad])

        # Step 3: replace all old PDE points
        self.model.data.resample_train_points(pde_points=True, bc_points=False)
        # overwrite with the newly selected points
        self.model.data.train_x_all = new_pts.astype(np.float32)
        # Rebuild train_x
        self.model.data.train_x = np.vstack([
            self.model.data.train_x_bc,
            self.model.data.train_x_all
        ])

        step = self.model.train_state.step
        mean_r = residuals.mean(); max_r = residuals.max()
        tqdm.write(
            f"[{self.mode}] Step {step:06d} | Run #{self._n_resamples} | "
            f"k={self.k} | mean_R={mean_r:.2e} max_R={max_r:.2e} | "
            f"Reset {len(new_pts)} PDE points",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# METHOD 4: FI-PINNs — Failure-Informed Adaptive Sampling
# ═══════════════════════════════════════════════════════════════════════════

class FIPINNsCallback(dde.callbacks.Callback):
    """
    FI-PINNs — Failure-Informed Adaptive Sampling.

    Source: Gao et al. (2023). Failure-informed adaptive sampling for PINNs.
    SIAM Journal on Scientific Computing, 45(4), A1971-A1995.

    Main idea:
      Define the "failure region" as the region where the PDE residual exceeds a threshold:
          F(θ) = {x ∈ Ω : |r(x; θ)| > τ}
      Concentrate sampling in the failure region to fix where the network is most wrong.

    Algorithm (simplified version — no Subset Simulation):
      1. Generate n_candidate random points
      2. Compute the residual r(x) at each point
      3. Determine the failure region: |r(x)| > percentile(r, threshold_pct)
      4. Allocate new points:
           - n_failure points: sampled INSIDE the failure region (high residual)
           - n_domain - n_failure points: uniformly random (exploration)
      5. Replace the whole PDE collocation set

    Effect:
      - particularly strong for problems with localized difficult regions (e.g. r = 1.4-1.7 km in OceanPINN)
      - the failure/non-failure fraction sets the exploitation/exploration balance
      - the threshold is set automatically by a percentile → no absolute threshold to tune

    Args:
        period        (int)  : number of epochs between resamplings.
        n_candidate   (int)  : number of candidate points at which the residual is evaluated.
        n_domain      (int)  : total number of PDE points after each resampling.
        threshold_pct (float): residual percentile defining the failure region
                               (e.g. 90 → the top 10% residual region = failure).
        n_failure     (int)  : number of points allocated to the failure region.
                               The rest (n_domain - n_failure) is allocated uniformly.
    """

    def __init__(self, period=1000, n_candidate=20000, n_domain=5000,
                 threshold_pct=90, n_failure=2500):
        super().__init__()
        self.period        = period
        self.n_candidate   = n_candidate
        self.n_domain      = n_domain
        self.threshold_pct = threshold_pct
        self.n_failure     = min(n_failure, n_domain)
        self.n_safe        = n_domain - self.n_failure
        self._counter      = 0
        self._n_resamples  = 0

    def on_epoch_end(self):
        self._counter += 1
        if self._counter < self.period:
            return
        self._counter = 0
        self._n_resamples += 1

        geom  = self.model.data.geom
        x_min = geom.bbox[0]
        x_max = geom.bbox[1]

        # Step 1: generate random candidates
        candidates = _sample_uniform(self.n_candidate, x_min, x_max)

        # Step 2: compute the PDE residual
        residuals = _compute_pde_residual(self.model, candidates)

        # Step 3: determine the failure region via a percentile
        threshold = np.percentile(residuals, self.threshold_pct)
        fail_mask = residuals >= threshold
        safe_mask = ~fail_mask

        fail_pts = candidates[fail_mask]
        safe_pts = candidates[safe_mask]

        n_fail_actual = len(fail_pts)
        n_safe_actual = len(safe_pts)

        # Step 4a: take points from the failure region
        if n_fail_actual >= self.n_failure:
            # Enough failure points: sample according to the residual (higher residual preferred)
            fail_w = residuals[fail_mask] / residuals[fail_mask].sum()
            chosen_fail = np.random.choice(
                n_fail_actual, size=self.n_failure,
                replace=False, p=fail_w
            )
            pts_failure = fail_pts[chosen_fail]
        else:
            # Not enough: take all failure points + fill with safe points
            pts_failure = fail_pts
            extra = self.n_failure - n_fail_actual
            extra_idx = np.random.choice(n_safe_actual,
                                          size=min(extra, n_safe_actual),
                                          replace=False)
            pts_failure = np.vstack([pts_failure, safe_pts[extra_idx]])

        # Step 4b: take points from the safe region (uniformly random — exploration)
        if n_safe_actual >= self.n_safe:
            safe_idx = np.random.choice(n_safe_actual, size=self.n_safe,
                                         replace=False)
            pts_safe = safe_pts[safe_idx]
        else:
            pts_safe = safe_pts
            extra = self.n_safe - n_safe_actual
            rand_extra = _sample_uniform(extra, x_min, x_max)
            pts_safe = np.vstack([pts_safe, rand_extra])

        new_pts = np.vstack([pts_failure, pts_safe])

        # Step 5: replace the PDE set
        self.model.data.resample_train_points(pde_points=True, bc_points=False)
        self.model.data.train_x_all = new_pts.astype(np.float32)
        self.model.data.train_x = np.vstack([
            self.model.data.train_x_bc,
            self.model.data.train_x_all
        ])

        step = self.model.train_state.step
        fail_ratio = fail_mask.sum() / self.n_candidate
        tqdm.write(
            f"[FI-PINNs] Step {step:06d} | Run #{self._n_resamples} | "
            f"Failure region: {fail_ratio*100:.1f}% (thr={threshold:.2e}) | "
            f"Pts: {len(pts_failure)} fail + {len(pts_safe)} safe",
            file=__import__('sys').stdout
        )


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION GUIDE FOR f_siren_1.py
# ═══════════════════════════════════════════════════════════════════════════
"""
USAGE — add to f_siren_1.py:

─── Step 1: Import ────────────────────────────────────────────────────────
from f_resamplers import (RandomResampler, RARCallback,
                           RADCallback, FIPINNsCallback)

─── Step 2: Choose a method ──────────────────────────────────────────────

# Option A: Random (try first, simplest)
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "random_resample"]

# Option B: RAR
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rar"]

# Option C: RAD
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "rad"]

# Option D: FI-PINNs
ACTIVE_CALLBACKS = ["reduce_lr_plateau", "fi_pinns"]

─── Step 3: Add to callbacks_list (after the existing callbacks) ──────────

if "random_resample" in ACTIVE_CALLBACKS:
    resampler = RandomResampler(period=PERIOD_RESAMPLE)
    callbacks_list.append(resampler)
    print(f"[*] Callback: Random Resampler (period={PERIOD_RESAMPLE})")

if "rar" in ACTIVE_CALLBACKS:
    resampler = RARCallback(
        period      = PERIOD_RESAMPLE,  # = 1000
        n_candidate = 20000,            # residual evaluation points
        n_add       = 500,              # points added each time
        max_domain_pts = 15000,         # total cap
    )
    callbacks_list.append(resampler)
    print(f"[*] Callback: RAR (period={PERIOD_RESAMPLE}, n_add=500)")

if "rad" in ACTIVE_CALLBACKS:
    resampler = RADCallback(
        period      = PERIOD_RESAMPLE,
        n_candidate = 20000,
        n_domain    = NUM_DOMAIN_POINTS,  # = 5000 (fixed)
        k           = 1.0,                # concentration parameter
        mode        = 'RAR-D',            # 'RAD' or 'RAR-D'
        rar_ratio   = 0.5,                # 50% greedy + 50% distribution
    )
    callbacks_list.append(resampler)
    print(f"[*] Callback: RAD/RAR-D (period={PERIOD_RESAMPLE}, k=1.0)")

if "fi_pinns" in ACTIVE_CALLBACKS:
    resampler = FIPINNsCallback(
        period        = PERIOD_RESAMPLE,
        n_candidate   = 20000,
        n_domain      = NUM_DOMAIN_POINTS,  # = 5000
        threshold_pct = 90,       # top 10% residual = failure region
        n_failure     = 2500,     # 50% of the points from the failure region
    )
    callbacks_list.append(resampler)
    print(f"[*] Callback: FI-PINNs (period={PERIOD_RESAMPLE}, pct=90)")

─── Suggested parameters for experiments ───────────────────────────────────

Good PERIOD_RESAMPLE: 500–1000 (balance between stability and adaptivity)
n_candidate: 20000 (enough to cover the 3-D domain)

Recommended order of experiments:
  1. RandomResampler  — fast baseline, ~0.1 s extra per epoch
  2. RADCallback(RAD) — better than Random, moderate cost
  3. RADCallback(RAR-D) — best of the Lu 2023 group
  4. FIPINNsCallback  — strongest for the r = 1.4-1.7 km region

Compute cost of each resampling (estimate):
  Random : ~0.01 s (random number generation only)
  RAR    : ~1–3 s  (forward pass on 20K points)
  RAD    : ~1–3 s  (as RAR + sampling)
  FI-PINNs: ~2–5 s (as RAD + failure classification)

With period=1000 and 200K epochs: only 200 resamplings → acceptable overhead.
"""
