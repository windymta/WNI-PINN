import torch
import numpy as np


# ========================================================
# NETWORK ARCHITECTURES - STANDALONE DEFINITIONS
# This file contains 2 architectures for comparison:
#   1. Sparse_OceanPINN_3D     — SIREN (sin(ω₀·Wx+b), special initialization)
#   2. Sparse_OceanPINN_3D_Sine — original OceanPINN (sin(Wx+b), Xavier initialization)
# ========================================================

# --------------------------------------------------------
# ARCHITECTURE 1: SIREN Layer — sin(ω₀·(Wx+b))
# Special initialization of Sitzmann et al. (NeurIPS 2020)
# ω₀ controls the frequency spectrum; first layer: U(-1/n, 1/n),
# subsequent layers: U(-√(6/n)/ω₀, √(6/n)/ω₀)
# --------------------------------------------------------
class SirenLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, is_first=False, omega_0=10.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = torch.nn.Linear(in_features, out_features)
        with torch.no_grad():
            # ── Weight initialization theo Sitzmann et al. (NeurIPS 2020) ──
            bound = 1.0 / in_features if is_first else np.sqrt(6.0 / in_features) / omega_0
            self.linear.weight.uniform_(-bound, bound)
            # ── Bias: PyTorch default U(-1/√n, +1/√n) ──
            # -- A non-default bias initialization:
            if is_first:
                self.linear.bias.uniform_(-np.pi, np.pi)
            else:
                self.linear.bias.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


# --------------------------------------------------------
# ARCHITECTURE 2: PlainSine Layer — sin(Wx+b)
# Plain sine with the standard Xavier initialization.
# As described in the original OceanPINN (Park et al., ICASSP 2025):
# "We employ the sine activation function θ_{l+1} = sin(W_l θ_l + b_l)"
# No ω₀ scale → the network learns its natural frequencies from the data.
# --------------------------------------------------------
class PlainSineLayer(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        with torch.no_grad():
            # Xavier uniform — standard distribution for the sine activation
            torch.nn.init.xavier_uniform_(self.linear.weight)
            torch.nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return torch.sin(self.linear(x))


class Sparse_OceanPINN_3D(torch.nn.Module):
    """
    [Architecture 1 — SIREN] 3-D OceanPINN with sin(ω₀·Wx+b) and Sitzmann initialization.
    Activation: sin(ω₀ · (W·x + b)) — ω₀ controls the representable frequency spectrum.

    Parameters:
        X_min (list): [r_min, zr_min, zs_min] — inputs are normalized to [-1, 1].
        X_max (list): [r_max, zr_max, zs_max].
        num_layers (int): number of hidden layers.
        hidden_neurons (int): number of neurons per layer.
        omega_0 (float): SIREN frequency (recommended: 10.0).
    """
    def __init__(self, X_min, X_max, num_layers=5, hidden_neurons=160, omega_0=10.0,
                 symmetrize=False):
        super().__init__()
        self.X_min = torch.tensor(X_min, dtype=torch.float32)
        self.X_max = torch.tensor(X_max, dtype=torch.float32)
        # E10b (24/10/2026, R3.1): symmetrize=True -> u(r, z_r, z_s) = 1/2 [N(r, z_r, z_s) + N(r, z_s, z_r)]
        # (acoustic source <-> receiver reciprocity in a constant-density water column: HARD constraint).
        # Requires z_r and z_s to share the same normalization domain (X_min[1] == X_min[2], X_max[1] == X_max[2]).
        self.symmetrize = bool(symmetrize)
        if self.symmetrize:
            if not (abs(float(X_min[1]) - float(X_min[2])) < 1e-6 and abs(float(X_max[1]) - float(X_max[2])) < 1e-6):
                raise ValueError(f"symmetrize=True requires identical z_r and z_s domains, got X_min={X_min}, X_max={X_max}")
        self.regularizer = None
        self._input_transform = None
        self._output_transform = None

        layers = []
        # First layer
        layers.append(SirenLayer(3, hidden_neurons, is_first=True, omega_0=omega_0))

        # Subsequent hidden layers
        for _ in range(num_layers - 1):
            layers.append(SirenLayer(hidden_neurons, hidden_neurons, omega_0=omega_0))

        # Output layer (linear)
        out_layer = torch.nn.Linear(hidden_neurons, 2)
        with torch.no_grad():
            out_layer.weight.uniform_(-np.sqrt(6.0 / hidden_neurons) / omega_0,
                                       np.sqrt(6.0 / hidden_neurons) / omega_0)
        layers.append(out_layer)

        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        x_norm = 2.0 * (x - self.X_min.to(x.device)) / (self.X_max.to(x.device) - self.X_min.to(x.device)) - 1.0
        if self.symmetrize:
            # swap z_r <-> z_s on the normalized coordinates (valid because the two domains coincide);
            # autograd goes through the swap, so the PDE in z_r implies the PDE in z_s.
            x_swap = x_norm[:, [0, 2, 1]]
            return 0.5 * (self.net(x_norm) + self.net(x_swap))
        return self.net(x_norm)


class Sparse_OceanPINN_3D_Sine(torch.nn.Module):
    """
    [Architecture 2 — original OceanPINN] 3-D OceanPINN with sin(Wx+b) and Xavier initialization.
    Activation: sin(W·x + b) — no ω₀, the network learns its frequencies from the data.

    This is the formulation of Park et al. (ICASSP 2025):
        θ_{l+1} = sin(W_l · θ_l + b_l),  l = 0,...,L-1
        θ_{L+1} = W_L · θ_L              (linear output layer)

    Comparison with SIREN (Sparse_OceanPINN_3D):
        - SIREN:     sin(ω₀ · (W·x + b)) + Sitzmann initialization → active control of the frequency content
        - PlainSine: sin(W·x + b)         + Xavier initialization   → the network adapts its frequencies itself

    Parameters:
        X_min (list): [r_min, zr_min, zs_min].
        X_max (list): [r_max, zr_max, zs_max].
        num_layers (int): number of hidden layers (default 5).
        hidden_neurons (int): number of neurons per layer (default 160).
    """
    def __init__(self, X_min, X_max, num_layers=5, hidden_neurons=160):
        super().__init__()
        self.X_min = torch.tensor(X_min, dtype=torch.float32)
        self.X_max = torch.tensor(X_max, dtype=torch.float32)
        self.regularizer = None
        self._input_transform = None
        self._output_transform = None

        layers = []
        # First layer: 3 → hidden
        layers.append(PlainSineLayer(3, hidden_neurons))
        # Subsequent hidden layers
        for _ in range(num_layers - 1):
            layers.append(PlainSineLayer(hidden_neurons, hidden_neurons))
        # Linear output layer
        out_layer = torch.nn.Linear(hidden_neurons, 2)
        with torch.no_grad():
            torch.nn.init.xavier_uniform_(out_layer.weight)
            torch.nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        x_norm = 2.0 * (x - self.X_min.to(x.device)) / (self.X_max.to(x.device) - self.X_min.to(x.device)) - 1.0
        return self.net(x_norm)


def load_model_from_checkpoint(model_path, device=None):
    """
    Loads and rebuilds a model from a .pth checkpoint.
    Detects the SIREN or PlainSine architecture automatically from the 'arch' key.

    Parameters:
        model_path (str): path to the .pth file.
        device (torch.device, optional): device on which to load the model.

    Returns:
        model: Sparse_OceanPINN_3D (SIREN) or Sparse_OceanPINN_3D_Sine (PlainSine).
        checkpoint (dict): full content of the checkpoint.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    arch = checkpoint.get('arch', None)
    if arch is not None:
        num_layers     = arch['num_layers']
        hidden_neurons = arch['hidden_neurons']
        arch_type      = arch.get('type', 'siren')   # 'siren' or 'plainsine'
        omega_0        = arch.get('omega_0', 10.0)
    else:
        cfg_net        = checkpoint.get('config', {}).get('network', {})
        num_layers     = cfg_net.get('num_layers', 5)
        hidden_neurons = cfg_net.get('hidden_neurons', 160)
        omega_0        = cfg_net.get('omega_0', 10.0)
        arch_type      = 'siren'
        print(f"[!] Checkpoint has no 'arch' key. Falling back to SIREN: "
              f"num_layers={num_layers}, hidden_neurons={hidden_neurons}, omega_0={omega_0}")

    if arch_type == 'plainsine':
        model = Sparse_OceanPINN_3D_Sine(
            X_min          = checkpoint['X_min'],
            X_max          = checkpoint['X_max'],
            num_layers     = num_layers,
            hidden_neurons = hidden_neurons,
        ).to(device)
        print(f"[*] Model loaded [PlainSine]: num_layers={num_layers}, hidden_neurons={hidden_neurons}")
    else:
        # E10b: the symmetrization flag is stored in checkpoint['symmetrize'] (and in 'arch'); older models do not have it -> False
        symmetrize = bool(checkpoint.get('symmetrize', (arch or {}).get('symmetrize', False)))
        model = Sparse_OceanPINN_3D(
            X_min          = checkpoint['X_min'],
            X_max          = checkpoint['X_max'],
            num_layers     = num_layers,
            hidden_neurons = hidden_neurons,
            omega_0        = omega_0,
            symmetrize     = symmetrize,
        ).to(device)
        print(f"[*] Model loaded [SIREN]: num_layers={num_layers}, hidden_neurons={hidden_neurons}, omega_0={omega_0}"
              + ("  [symmetrized z_r<->z_s]" if symmetrize else ""))

    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint



# ============================================================
# WINNER: Weight Initialization with Noise for NEural Representations
# Chandravamsi et al. (2025) — "Spectral Bottleneck in Sinusoidal
# Representation Networks: Noise is All You Need"
#
# Idea: add Gaussian noise to the weights of the first 2 layers to
# broaden the initial frequency spectrum of the network, which helps it learn
# signals with high-frequency content (off-grid interpolation).
#
# Applied only to layers 1 and 2 (SirenLayer 0 and 1):
#   W_jk^(l) ← W_jk^(l) + η_jk^(l),  η ~ N(0, (s_l / ω₀)²)
# ============================================================

def compute_spectral_centroid(X_train, Y_train):
    """
    Computes the spectral centroid ψ ∈ [0, 1] from the training data.

    For every unique (z_r, z_s) pair, takes the complex acoustic field along
    range r, computes its FFT, and takes the median of the spectral centroid
    over all pairs.

    Formula (Chandravamsi et al., 2025, Eq. 10):
        ψ = Σ_k (k/K_max) × |F_k| / Σ_k |F_k|
    With K_max = N//2 (Nyquist bin), F_k is the rfft magnitude.

    NOTE ON THE CONVENTION:
        Eq. 10 of the original paper writes ψ = 2 × Σ k|ŷ(k)|/Σ|ŷ(k)| together with the sentence
        "The factor 2 normalizes ψ to the range [0, 1]" — i.e. k there is the
        normalized digital frequency ∈ [0, 0.5] (k = bin/N), and the factor 2 IS
        the normalization to Nyquist. An earlier version of this function used k/K_max (already ∈ [0,1])
        and still multiplied by 2 → normalized twice, giving ψ twice the original convention.
        Consequence: the ψ passed to winner_noise_scales() was off scale.
        Example on the simulated data: old ψ = 0.804 → s0_auto = 14.50;
                                new ψ = 0.402 → s0_auto = 10.62.
        The models trained in the paper use the WINNER_S0/S1 override,
        so they are NOT affected; only the auto mode changes.

    Parameters:
        X_train : (N, 3) ndarray — [r, z_r, z_s]
        Y_train : (N, 2) ndarray — [u_real, u_imag]

    Returns:
        psi (float) : spectral centroid ∈ [0, 1]
    """
    X = X_train.astype(np.float64)
    Y = Y_train.astype(np.float64)

    zr_unique = np.unique(X[:, 1])
    zs_unique = np.unique(X[:, 2])

    psi_list = []
    for zr in zr_unique:
        for zs in zs_unique:
            mask = (np.abs(X[:, 1] - zr) < 0.01) & (np.abs(X[:, 2] - zs) < 0.01)
            if mask.sum() < 4:
                continue
            r_sub = X[mask, 0]
            idx   = np.argsort(r_sub)
            yr    = Y[mask][idx, 0]
            yi    = Y[mask][idx, 1]

            Fr    = np.abs(np.fft.rfft(yr))
            Fi    = np.abs(np.fft.rfft(yi))
            F_mag = 0.5 * (Fr + Fi)

            K_max = float(len(F_mag) - 1)
            k     = np.arange(len(F_mag), dtype=np.float64)
            denom = F_mag.sum() + 1e-12
            psi   = np.dot(k / K_max, F_mag) / denom
            psi_list.append(psi)

    if not psi_list:
        return 0.4
    return float(np.median(psi_list))


def winner_noise_scales(psi, omega_0, N_d=3, C=2, a=5.0,
                        s0_override=None, s1_override=None):
    """
    Computes the WINNER noise scales s0, s1 from the spectral centroid ψ.

    Original formula (Chandravamsi et al., 2025):
        s0_max = 3500 / (70·N_d − 1)
        s1_max =    4 / (10·N_d − 1)
        s0 = s0_max · (1 − exp(−a·ψ/C))
        s1 = s1_max · (ψ/C)

    With N_d = 3, C = 2 (3-D OceanPINN, 2 outputs): s0_max ≈ 16.75, s1_max ≈ 0.138

    Noise actually added: η ~ N(0, (s/ω₀)²)
    → With ω₀ = 10: noise std of layer 1 = s0/10, of layer 2 = s1/10

    Parameters:
        psi        : spectral centroid from compute_spectral_centroid()
        omega_0    : SIREN frequency (usually 10.0)
        N_d        : number of input dimensions (3 for the 3-D OceanPINN)
        C          : number of output channels (2 for real + imag)
        a          : exponential coefficient (default 5.0 as in the paper)
        s0_override: if not None, the formula is skipped and this value is used
        s1_override: if not None, the formula is skipped and this value is used

    Returns:
        (s0, s1) : noise scale parameters
    """
    if s0_override is not None and s1_override is not None:
        return float(s0_override), float(s1_override)

    s0_max = 3500.0 / (70.0 * N_d - 1.0)
    s1_max =    4.0 / (10.0 * N_d - 1.0)

    s0 = s0_max * (1.0 - np.exp(-a * psi / C))
    s1 = s1_max * (psi / C)

    if s0_override is not None:
        s0 = float(s0_override)
    if s1_override is not None:
        s1 = float(s1_override)

    return float(s0), float(s1)


def apply_winner_init(net, s0, s1, omega_0, s1_layers="2"):
    """
    Applies the WINNER initialization IN-PLACE to net.

    Adds Gaussian noise η ~ N(0, (s/ω₀)²) to the weights of
    SirenLayer 0 (layer 1) and SirenLayer 1 (layer 2) in net.net.
    The other layers are NOT changed.

    TWO MEASURES OF THE NOISE LEVEL (see Section 3.2 of the paper):

    Layer 2 — WITHIN the scope of Theorem IV.1 (Chandravamsi et al., 2025). The theorem
        assumes arcsine-distributed inputs A(−1,1) (var = 1/2) and weights
        initialized with the hidden-layer rule U(−√(6/d)/ω₀, √(6/d)/ω₀). The std of
        the pre-activation then grows from 1 (Sitzmann normalization) to
            σ₂ = √(1 + d₂·s₁²/2),   d₂ = fan_in of layer 2 (= 256).

    Layer 1 — OUTSIDE the scope of Theorem IV.1: the inputs are raw coordinates on [−1,1]
        (not arcsine) and the weights follow U(−1/d₁, 1/d₁) (not the hidden-layer
        rule), so the baseline variance ≠ 1. The proper measure for this layer is
            ρ  = (s₀/ω₀)/(1/d₁) = s₀·d₁/ω₀        (noise relative to the initialization bound)
            σ₁ = √(1 + 3ρ²)                        (standard-deviation expansion factor)
        An earlier docstring applied σ = √(1+d·s₀²/2) to layer 1 with d = 3, which is OUT of scope
        (giving 3.45× instead of the correct 1.72× at s₀ = 2.7, ω₀ = 10).

    Configuration of the original manuscript: (s₀; s₁) = (2.7; 0.3); revised manuscript: (1.5; 0.2) with ω₀ = 5
        → ρ = 0.81, σ₁ = 1.72, σ₂ = 3.54.

    s1 FOR ALL HIDDEN LAYERS (optional): with s1_layers = "all" the s1 noise is added to
        the weights of EVERY hidden layer with the same number of neurons (square d × d weight matrices: layer 2, 3, …, last sine layer)
        instead of layer 2 only. Each layer draws an independent noise matrix with the same std s1/ω₀. Layer 1 (3 → d) still uses s0;
        the linear output layer (d → 2) is unchanged. By Theorem IV.1, each layer receives noise with σ = √(1 + d·s₁²/2).
        s1_layers = "2" (default) reproduces the earlier results: with the same seed the weights are bit-identical to earlier models.

    Parameters:
        net       : Sparse_OceanPINN_3D instance
        s0        : noise scale of layer 1 (SirenLayer 0)
        s1        : noise scale of layer 2 (SirenLayer 1) or of every square hidden layer (s1_layers = "all")
        omega_0   : SIREN frequency (used to normalize the noise)
        s1_layers : "2" = s1 on layer 2 only (default); "all" = s1 on every hidden layer with the same number of neurons

    Returns:
        info (dict) : information about the applied perturbation
    """
    if s1_layers not in ("2", "all"):
        raise ValueError(f"s1_layers must be '2' or 'all', got {s1_layers!r}")
    info = {}
    siren_layers_found = 0

    with torch.no_grad():
        for idx, module in enumerate(net.net):
            if not isinstance(module, SirenLayer):
                continue

            siren_layers_found += 1
            if siren_layers_found > 2:
                if s1_layers != "all":
                    break                                   # default: only layers 1 and 2
                if module.linear.weight.shape[0] != module.linear.weight.shape[1]:
                    continue                                # "all": only the square d × d hidden layers

            s = s0 if siren_layers_found == 1 else s1
            if s <= 0.0:
                info[f'layer{siren_layers_found}'] = {
                    's': s, 'eta_std': 0.0, 'skipped': True}
                continue

            eta_std = s / omega_0
            W       = module.linear.weight
            noise   = torch.randn_like(W) * eta_std
            W.add_(noise)

            fan_in    = W.shape[1]
            w_bound   = (1.0 / fan_in) if siren_layers_found == 1 else (np.sqrt(6.0 / fan_in) / omega_0)
            rho       = eta_std / w_bound
            if siren_layers_found == 1:
                # layer 1: baseline U(−1/d₁, 1/d₁), var = 1/(3d₁²)  →  σ₁ = √(1+3ρ²)
                preact_std = np.sqrt(1.0 + 3.0 * rho**2)
            else:
                # layer 2 (and layer 3… when s1_layers = "all"): Theorem IV.1 within scope  →  σ = √(1 + d·s₁²/2)
                preact_std = np.sqrt(1.0 + fan_in * s**2 / 2.0)

            info[f'layer{siren_layers_found}'] = {
                's':          s,
                'eta_std':    eta_std,
                'fan_in':     fan_in,
                'w_bound':    w_bound,
                'ratio':      rho,          # = ρ for layer 1
                'preact_std': preact_std,   # = σ₁ (layer 1) / σ₂ (layer 2)
            }

    return info
