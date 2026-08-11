import torch
import numpy as np


# ========================================================
# KIẾN TRÚC MẠNG - ĐỊNH NGHĨA ĐỘC LẬP
# File này chứa 2 kiến trúc để so sánh:
#   1. Sparse_OceanPINN_3D     — SIREN (sin(ω₀·Wx+b), khởi tạo đặc biệt)
#   2. Sparse_OceanPINN_3D_Sine — OceanPINN gốc (sin(Wx+b), khởi tạo Xavier)
# ========================================================

# --------------------------------------------------------
# KIẾN TRÚC 1: SIREN Layer — sin(ω₀·(Wx+b))
# Khởi tạo đặc biệt của Sitzmann et al. (NeurIPS 2020)
# ω₀ kiểm soát phổ tần số; lớp đầu: U(-1/n, 1/n),
# lớp sau: U(-√(6/n)/ω₀, √(6/n)/ω₀)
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
            # -- Một phương pháp Khởi tạo bias không mặc định:
            if is_first:
                self.linear.bias.uniform_(-np.pi, np.pi)
            else:
                self.linear.bias.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


# --------------------------------------------------------
# KIẾN TRÚC 2: PlainSine Layer — sin(Wx+b)
# Sine thuần túy với khởi tạo Xavier chuẩn.
# Giống mô tả trong OceanPINN gốc (Park et al., ICASSP 2025):
# "We employ the sine activation function θ_{l+1} = sin(W_l θ_l + b_l)"
# Không có ω₀ scale → mạng học tần số tự nhiên từ dữ liệu.
# --------------------------------------------------------
class PlainSineLayer(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        with torch.no_grad():
            # Xavier uniform — phân phối chuẩn cho sine activation
            torch.nn.init.xavier_uniform_(self.linear.weight)
            torch.nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return torch.sin(self.linear(x))


class Sparse_OceanPINN_3D(torch.nn.Module):
    """
    [Kiến trúc 1 — SIREN] OceanPINN 3D với sin(ω₀·Wx+b) và khởi tạo Sitzmann.
    Activation: sin(ω₀ · (W·x + b)) — ω₀ kiểm soát phổ tần số biểu diễn.

    Parameters:
        X_min (list): [r_min, zr_min, zs_min] — chuẩn hóa đầu vào về [-1, 1].
        X_max (list): [r_max, zr_max, zs_max].
        num_layers (int): Số lớp ẩn.
        hidden_neurons (int): Số nơ-ron mỗi lớp.
        omega_0 (float): Tần số SIREN (khuyến nghị: 10.0).
    """
    def __init__(self, X_min, X_max, num_layers=5, hidden_neurons=160, omega_0=10.0):
        super().__init__()
        self.X_min = torch.tensor(X_min, dtype=torch.float32)
        self.X_max = torch.tensor(X_max, dtype=torch.float32)
        self.regularizer = None
        self._input_transform = None
        self._output_transform = None

        layers = []
        # Lớp đầu tiên
        layers.append(SirenLayer(3, hidden_neurons, is_first=True, omega_0=omega_0))

        # Các lớp ẩn tiếp theo
        for _ in range(num_layers - 1):
            layers.append(SirenLayer(hidden_neurons, hidden_neurons, omega_0=omega_0))

        # Lớp đầu ra (tuyến tính)
        out_layer = torch.nn.Linear(hidden_neurons, 2)
        with torch.no_grad():
            out_layer.weight.uniform_(-np.sqrt(6.0 / hidden_neurons) / omega_0,
                                       np.sqrt(6.0 / hidden_neurons) / omega_0)
        layers.append(out_layer)

        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        x_norm = 2.0 * (x - self.X_min.to(x.device)) / (self.X_max.to(x.device) - self.X_min.to(x.device)) - 1.0
        return self.net(x_norm)


class Sparse_OceanPINN_3D_Sine(torch.nn.Module):
    """
    [Kiến trúc 2 — OceanPINN gốc] OceanPINN 3D với sin(Wx+b) và khởi tạo Xavier.
    Activation: sin(W·x + b) — không có ω₀, mạng tự học tần số từ dữ liệu.

    Đây là cách mô tả trong Park et al. (ICASSP 2025):
        θ_{l+1} = sin(W_l · θ_l + b_l),  l = 0,...,L-1
        θ_{L+1} = W_L · θ_L              (lớp đầu ra tuyến tính)

    So sánh với SIREN (Sparse_OceanPINN_3D):
        - SIREN:     sin(ω₀ · (W·x + b)) + khởi tạo Sitzmann → kiểm soát tần số chủ động
        - PlainSine: sin(W·x + b)         + khởi tạo Xavier   → mạng tự thích nghi tần số

    Parameters:
        X_min (list): [r_min, zr_min, zs_min].
        X_max (list): [r_max, zr_max, zs_max].
        num_layers (int): Số lớp ẩn (mặc định 5).
        hidden_neurons (int): Số nơ-ron mỗi lớp (mặc định 160).
    """
    def __init__(self, X_min, X_max, num_layers=5, hidden_neurons=160):
        super().__init__()
        self.X_min = torch.tensor(X_min, dtype=torch.float32)
        self.X_max = torch.tensor(X_max, dtype=torch.float32)
        self.regularizer = None
        self._input_transform = None
        self._output_transform = None

        layers = []
        # Lớp đầu tiên: 3 → hidden
        layers.append(PlainSineLayer(3, hidden_neurons))
        # Các lớp ẩn tiếp theo
        for _ in range(num_layers - 1):
            layers.append(PlainSineLayer(hidden_neurons, hidden_neurons))
        # Lớp đầu ra tuyến tính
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
    Tải và khởi tạo lại model từ file checkpoint .pth.
    Tự động nhận diện kiến trúc SIREN hoặc PlainSine dựa trên key 'arch'.

    Parameters:
        model_path (str): Đường dẫn đến file .pth.
        device (torch.device, optional): Thiết bị để tải model.

    Returns:
        model: Sparse_OceanPINN_3D (SIREN) hoặc Sparse_OceanPINN_3D_Sine (PlainSine).
        checkpoint (dict): Toàn bộ nội dung checkpoint.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    arch = checkpoint.get('arch', None)
    if arch is not None:
        num_layers     = arch['num_layers']
        hidden_neurons = arch['hidden_neurons']
        arch_type      = arch.get('type', 'siren')   # 'siren' hoặc 'plainsine'
        omega_0        = arch.get('omega_0', 10.0)
    else:
        cfg_net        = checkpoint.get('config', {}).get('network', {})
        num_layers     = cfg_net.get('num_layers', 5)
        hidden_neurons = cfg_net.get('hidden_neurons', 160)
        omega_0        = cfg_net.get('omega_0', 10.0)
        arch_type      = 'siren'
        print(f"[!] Checkpoint không có key 'arch'. Dùng fallback SIREN: "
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
        model = Sparse_OceanPINN_3D(
            X_min          = checkpoint['X_min'],
            X_max          = checkpoint['X_max'],
            num_layers     = num_layers,
            hidden_neurons = hidden_neurons,
            omega_0        = omega_0,
        ).to(device)
        print(f"[*] Model loaded [SIREN]: num_layers={num_layers}, hidden_neurons={hidden_neurons}, omega_0={omega_0}")

    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint



# ============================================================
# WINNER: Weight Initialization with Noise for NEural Representations
# Chandravamsi et al. (2025) — "Spectral Bottleneck in Sinusoidal
# Representation Networks: Noise is All You Need"
#
# Ý tưởng: Thêm nhiễu Gauss vào trọng số của 2 lớp đầu tiên để
# mở rộng phổ tần số ban đầu của mạng, giúp học tốt hơn các
# tín hiệu có nội dung tần số cao (off-grid interpolation).
#
# Chỉ áp dụng cho lớp 1 và lớp 2 (SirenLayer thứ 0 và thứ 1):
#   W_jk^(l) ← W_jk^(l) + η_jk^(l),  η ~ N(0, (s_l / ω₀)²)
# ============================================================

def compute_spectral_centroid(X_train, Y_train):
    """
    Tính spectral centroid ψ ∈ [0, 1] từ dữ liệu training.

    Với mỗi cặp (z_r, z_s) duy nhất, lấy trường âm học phức theo
    chiều range r, tính FFT, rồi lấy trung vị của spectral centroid
    trên toàn bộ các cặp.

    Công thức (Chandravamsi et al., 2025, Eq. 10):
        ψ = Σ_k (k/K_max) × |F_k| / Σ_k |F_k|
    Với K_max = N//2 (bin Nyquist), F_k là rfft magnitude.

    LƯU Ý QUY ƯỚC (sửa 28/07/2026):
        Eq. 10 của bài gốc viết ψ = 2 × Σ k|ŷ(k)|/Σ|ŷ(k)| kèm câu
        "The factor 2 normalizes ψ to the range [0, 1]" — tức k ở đó là
        tần số số hóa chuẩn hóa ∈ [0, 0.5] (k = bin/N), và hệ số 2 CHÍNH LÀ
        phép chuẩn hóa về Nyquist. Bản cũ của hàm này dùng k/K_max (đã ∈ [0,1])
        rồi vẫn nhân 2 → chuẩn hóa hai lần, cho ψ gấp đôi quy ước gốc.
        Hệ quả: giá trị ψ thay vào winner_noise_scales() bị lệch thang.
        Ví dụ dữ liệu mô phỏng: ψ_cũ = 0.804 → s0_auto = 14.50;
                                ψ_mới = 0.402 → s0_auto = 10.62.
        Các mô hình đã huấn luyện trong bài dùng WINNER_S0/S1 override
        (2.7; 0.3) nên KHÔNG bị ảnh hưởng; chỉ chế độ auto thay đổi.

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
    Tính noise scales s0, s1 cho WINNER từ spectral centroid ψ.

    Công thức gốc (Chandravamsi et al., 2025):
        s0_max = 3500 / (70·N_d − 1)
        s1_max =    4 / (10·N_d − 1)
        s0 = s0_max · (1 − exp(−a·ψ/C))
        s1 = s1_max · (ψ/C)

    Với N_d=3, C=2 (OceanPINN 3D, 2 outputs): s0_max≈16.75, s1_max≈0.138

    Noise thực tế thêm vào: η ~ N(0, (s/ω₀)²)
    → Với ω₀=10: noise std lớp 1 = s0/10, lớp 2 = s1/10

    Parameters:
        psi        : spectral centroid từ compute_spectral_centroid()
        omega_0    : SIREN frequency (thường 10.0)
        N_d        : số chiều input (3 cho OceanPINN 3D)
        C          : số kênh output (2 cho real+imag)
        a          : hệ số exponential (mặc định 5.0 theo paper)
        s0_override: nếu không None, bỏ qua công thức và dùng giá trị này
        s1_override: nếu không None, bỏ qua công thức và dùng giá trị này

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


def apply_winner_init(net, s0, s1, omega_0):
    """
    Áp dụng WINNER initialization IN-PLACE lên net.

    Thêm nhiễu Gauss η ~ N(0, (s/ω₀)²) vào trọng số của
    SirenLayer thứ 0 (lớp 1) và thứ 1 (lớp 2) trong net.net.
    Các lớp còn lại KHÔNG bị thay đổi.

    HAI THƯỚC ĐO MỨC NHIỄU (sửa 28/07/2026 — xem Mục III-B của bài báo):

    Lớp 2 — ĐÚNG phạm vi Theorem IV.1 (Chandravamsi et al., 2025). Định lý
        giả thiết đầu vào là kích hoạt arcsine A(−1,1) (var = 1/2) và trọng số
        khởi tạo theo quy tắc lớp ẩn U(−√(6/d)/ω₀, √(6/d)/ω₀). Khi đó std của
        pre-activation tăng từ 1 (chuẩn hóa Sitzmann) lên
            σ₂ = √(1 + d₂·s₁²/2),   d₂ = fan_in của lớp 2 (= 256).

    Lớp 1 — NGOÀI phạm vi Theorem IV.1: đầu vào là tọa độ thô trên [−1,1]
        (không phải arcsine) và trọng số theo U(−1/d₁, 1/d₁) (không phải quy tắc
        lớp ẩn), nên phương sai nền ≠ 1. Thước đo đúng cho lớp này là
            ρ  = (s₀/ω₀)/(1/d₁) = s₀·d₁/ω₀        (nhiễu trên biên khởi tạo)
            σ₁ = √(1 + 3ρ²)                        (hệ số giãn độ lệch chuẩn)
        Docstring cũ áp σ = √(1+d·s₀²/2) cho lớp 1 với d = 3 là SAI phạm vi
        (cho 3.45× thay vì giá trị đúng 1.72× tại s₀ = 2.7, ω₀ = 10).

    Cấu hình dùng trong bài: (s₀; s₁) = (2.7; 0.3)
        → ρ = 0.81, σ₁ = 1.72, σ₂ = 3.54.

    Parameters:
        net     : Sparse_OceanPINN_3D instance
        s0      : noise scale cho lớp 1 (SirenLayer thứ 0)
        s1      : noise scale cho lớp 2 (SirenLayer thứ 1)
        omega_0 : SIREN frequency (để chuẩn hóa noise)

    Returns:
        info (dict) : thông tin về perturbation đã áp dụng
    """
    info = {}
    siren_layers_found = 0

    with torch.no_grad():
        for idx, module in enumerate(net.net):
            if not isinstance(module, SirenLayer):
                continue

            siren_layers_found += 1
            if siren_layers_found > 2:
                break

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
                # lớp 1: nền U(−1/d₁, 1/d₁), var = 1/(3d₁²)  →  σ₁ = √(1+3ρ²)
                preact_std = np.sqrt(1.0 + 3.0 * rho**2)
            else:
                # lớp 2: Theorem IV.1 đúng phạm vi  →  σ₂ = √(1 + d₂·s₁²/2)
                preact_std = np.sqrt(1.0 + fan_in * s**2 / 2.0)

            info[f'layer{siren_layers_found}'] = {
                's':          s,
                'eta_std':    eta_std,
                'fan_in':     fan_in,
                'w_bound':    w_bound,
                'ratio':      rho,          # = ρ với lớp 1
                'preact_std': preact_std,   # = σ₁ (lớp 1) / σ₂ (lớp 2)
            }

    return info
