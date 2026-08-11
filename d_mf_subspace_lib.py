import numpy as np
import scipy.ndimage as ndimage

from scipy.signal import find_peaks
from s_number_source_estimation import MDL_estimate_num_sources

#******************************************#
#   the Matched Field 1D MUSIC algorithm   #
#******************************************#

def mf_music_1D(incident, array_positions, range_grid, replica_matrix, sources=None):
    """
    Thực hiện thuật toán Matched-Field MUSIC 1D để ước lượng cự ly nguồn (Range)
    trong môi trường ống dẫn sóng dưới nước.

    Parameters:
      incident (np.ndarray): Ma trận tín hiệu nhận thực tế (N_antennas x N_snapshots).
      array_positions (np.ndarray): Vị trí độ sâu các phần tử anten (N_antennas x 1).
      range_grid (np.ndarray): Lưới cự ly cần quét (ví dụ: np.arange(0.01, 10, 0.01) km).
      replica_matrix (np.ndarray): Ma trận thư viện áp suất (N_antennas x len(range_grid)).
                                   Được trích xuất từ mô hình truyền lan (như KRAKEN).
      sources (int, optional): Số lượng nguồn tín hiệu. Nếu None, dùng thuật toán MDL.

    Returns:
      num_sources (int): Số lượng nguồn tín hiệu được ước lượng.
      estimated_ranges (np.ndarray): Các cự ly ước lượng của mục tiêu.
      spectrum_dB (np.ndarray): Phổ MF-MUSIC (đã chuẩn hóa và chuyển sang dB).
    """
    # 1. Tính số lượng snapshot và Ma trận hiệp phương sai mẫu (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots

    # 2. Phân tích giá trị riêng (Eigendecomposition)
    # R là ma trận Hermitian nên dùng eigh để tối ưu và ổn định
    eigenvalues, eigenvectors = np.linalg.eigh(R)

    # Sắp xếp các eigenvalue theo thứ tự giảm dần
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # 3. Ước lượng số nguồn nếu chưa được chỉ định
    if sources is None:
        # Gọi hàm MDL từ thư viện của bạn (cần đảm bảo hàm này đã được import)
        num_sources, _ = MDL_estimate_num_sources(eigenvalues, snapshots)
    else:
        num_sources = sources

    # 4. Tách không gian nhiễu (Noise Subspace)
    E_n = eigenvectors[:, num_sources:]

    # 5. Quét phổ MF-MUSIC theo lưới cự ly (range_grid)
    spectrum = np.zeros(len(range_grid))

    for i in range(len(range_grid)):
        # Trích xuất vector định hướng (Replica vector) tại cự ly tương ứng
        p = replica_matrix[:, i]

        # BẮT BUỘC: Chuẩn hóa Replica vector để triệt tiêu ảnh hưởng của suy hao biên độ
        norm_p = np.linalg.norm(p)
        if norm_p > 1e-12:
            w = p / norm_p
        else:
            w = p

        # Tính mẫu số: hình chiếu của replica vector lên không gian nhiễu
        denom = np.linalg.norm(np.dot(E_n.conj().T, w)) ** 2

        # Tránh chia cho 0
        spectrum[i] = 1.0 / denom if denom > 1e-12 else 1e12

    # 6. Chuẩn hóa phổ và chuyển sang thang đo logarit (dB)
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 7. Xác định vị trí đỉnh (Cự ly ước lượng)
    # Tìm tất cả các đỉnh nhô lên khỏi mức trung vị của phổ
    peaks, _ = find_peaks(spectrum, height=np.median(spectrum))

    # Lọc lấy các đỉnh cao nhất (số lượng tương ứng với num_sources)
    if len(peaks) >= num_sources:
        sorted_peak_indices = peaks[np.argsort(spectrum[peaks])][-num_sources:]
        peak_indices = np.sort(sorted_peak_indices)
    else:
        peak_indices = np.sort(peaks)

    # Lấy giá trị cự ly tương ứng với các index tìm được
    estimated_ranges = range_grid[peak_indices]

    return num_sources, estimated_ranges, spectrum_dB


# ******************************************#
#   the Matched Field 2D MUSIC algorithm   #
# ******************************************#

def mf_music_2D(incident, range_grid, depth_grid, replica_matrix, sources=None):
    """
    Thực hiện thuật toán Matched-Field MUSIC 2D để ước lượng đồng thời
    Cự ly (Range) và Độ sâu (Depth) của nguồn.

    Parameters:
      incident (np.ndarray): Ma trận tín hiệu nhận thực tế (N_antennas x N_snapshots).
      range_grid (np.ndarray): Lưới cự ly cần quét (1D array).
      depth_grid (np.ndarray): Lưới độ sâu nguồn cần quét (1D array).
      replica_matrix (np.ndarray): Ma trận thư viện áp suất 3D kích thước
                                   (len(depth_grid), N_antennas, len(range_grid)).
      sources (int, optional): Số lượng nguồn tín hiệu. Nếu None, dùng thuật toán MDL.

    Returns:
      num_sources (int): Số lượng nguồn tín hiệu được ước lượng.
      est_range (float): Cự ly ước lượng của đỉnh cao nhất.
      est_depth (float): Độ sâu ước lượng của đỉnh cao nhất.
      spectrum_dB (np.ndarray): Ma trận phổ MF-MUSIC 2D kích thước (len(depth_grid), len(range_grid)) tính bằng dB.
    """
    # 1. Tính toán ma trận hiệp phương sai mẫu (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots

    # 2. Phân tích trị riêng (Eigendecomposition)
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # 3. Ước lượng số lượng nguồn
    if sources is None:
        num_sources, _ = MDL_estimate_num_sources(eigenvalues, snapshots)
    else:
        num_sources = sources

    if num_sources >= incident.shape[0]:
        num_sources = incident.shape[0] - 1

    # 4. Tách không gian nhiễu
    E_n = eigenvectors[:, num_sources:]

    # 5. Quét phổ 2D (Range - Depth)
    spectrum = np.zeros((len(depth_grid), len(range_grid)))

    # for j in range(len(depth_grid)):
    #     for i in range(len(range_grid)):
    #         # Trích xuất vector replica 10 chấn tử tại tọa độ (Độ sâu j, Cự ly i)
    #         p = replica_matrix[j, :, i]
    #
    #         # Chuẩn hóa vector
    #         norm_p = np.linalg.norm(p)
    #         if norm_p > 1e-12:
    #             w = p / norm_p
    #         else:
    #             w = p
    #
    #         # Chiếu lên không gian nhiễu
    #         denom = np.linalg.norm(np.dot(E_n.conj().T, w)) ** 2
    #         spectrum[j, i] = 1.0 / denom if denom > 1e-12 else 1e12

    # ---------------------------------------------------------
    # TỐI ƯU HÓA: Bước 5 - Quét phổ 2D (Vectorized)
    # Bỏ hoàn toàn vòng lặp for i và for j, tăng tốc độ 10x - 50x
    # ---------------------------------------------------------

    # replica_matrix có kích thước: (N_depths, N_antennas, N_ranges)
    # Chuyển đổi (transpose) sang dạng: (N_depths, N_ranges, N_antennas) để dễ xử lý vector w
    W = np.transpose(replica_matrix, (0, 2, 1))

    # Tính norm cho toàn bộ các vector w cùng lúc dọc theo trục antenna (axis=2)
    norms = np.linalg.norm(W, axis=2, keepdims=True)

    # Chuẩn hóa toàn bộ ma trận W (tránh chia cho 0)
    W = np.divide(W, norms, out=W, where=norms > 1e-12)

    # Tính hình chiếu W * E_n (Tích vô hướng của tất cả vector w với không gian nhiễu)
    # W shape: (N_depths, N_ranges, N_antennas)
    # E_n shape: (N_antennas, N_noise)
    # np.matmul tự động phát sóng (broadcast) nhân ma trận 3D với 2D
    projection = np.matmul(W.conj(), E_n)  # Kích thước đầu ra: (N_depths, N_ranges, N_noise)

    # Tính bình phương norm của hình chiếu (mẫu số denom)
    denom = np.sum(np.abs(projection) ** 2, axis=2)  # Kích thước: (N_depths, N_ranges)

    # Tính phổ (spectrum)
    spectrum = np.divide(1.0, denom, out=np.full_like(denom, 1e12), where=denom > 1e-12)
    # ---------------------------------------------------------


    # 6. Chuẩn hóa phổ toàn cục và chuyển sang dB
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 7. Tìm tọa độ của đỉnh cao nhất (Global Peak)
    # Lấy index dạng 1D của giá trị lớn nhất, sau đó chuyển về index 2D (row, col)
    # flat_idx = np.argmax(spectrum)
    # row_idx, col_idx = np.unravel_index(flat_idx, spectrum.shape)
    #
    # est_depth = depth_grid[row_idx]
    # est_range = range_grid[col_idx]

    # 7. TÌM NHIỀU ĐỈNH (MULTIPLE PEAKS) TRONG KHÔNG GIAN 2D
    # Sử dụng bộ lọc cực đại cục bộ (Local Maximum Filter) của SciPy
    neighborhood = ndimage.generate_binary_structure(2, 2)
    local_max = (ndimage.maximum_filter(spectrum, footprint=neighborhood) == spectrum)

    # Bỏ qua các đỉnh quá nhỏ (nằm dưới mức trung vị của phổ)
    threshold = np.median(spectrum)
    local_max[spectrum < threshold] = False

    # Lấy tọa độ của các đỉnh
    row_idx, col_idx = np.where(local_max)
    peak_values = spectrum[row_idx, col_idx]

    # Sắp xếp các đỉnh từ cao xuống thấp và lấy đúng số lượng 'num_sources'
    sorted_indices = np.argsort(peak_values)[::-1]
    n_peaks = min(num_sources, len(sorted_indices))

    top_row_idx = row_idx[sorted_indices][:n_peaks]
    top_col_idx = col_idx[sorted_indices][:n_peaks]

    est_depths = depth_grid[top_row_idx]
    est_ranges = range_grid[top_col_idx]

    return num_sources, est_ranges, est_depths, spectrum_dB


# ******************************************#
#   the Matched Field 2D BARTLETT algorithm #
# ******************************************#

def mf_bartlett_2D(incident, range_grid, depth_grid, replica_matrix, num_sources=1):
    """
    Thực hiện thuật toán Matched-Field Bartlett (Conventional) 2D.

    Parameters:
      incident (np.ndarray): Ma trận tín hiệu nhận thực tế (N_antennas x N_snapshots).
      range_grid (np.ndarray): Lưới cự ly cần quét (1D array).
      depth_grid (np.ndarray): Lưới độ sâu nguồn cần quét (1D array).
      replica_matrix (np.ndarray): Ma trận thư viện áp suất 3D kích thước
                                   (len(depth_grid), N_antennas, len(range_grid)).
      num_sources (int, optional): Số lượng nguồn đỉnh cần trích xuất (Mặc định: 1).

    Returns:
      num_sources (int): Số lượng nguồn tín hiệu được tìm thấy.
      est_ranges (np.ndarray): Cự ly ước lượng của các đỉnh.
      est_depths (np.ndarray): Độ sâu ước lượng của các đỉnh.
      spectrum_dB (np.ndarray): Ma trận phổ Bartlett 2D tính bằng dB.
    """
    # 1. Tính toán ma trận hiệp phương sai mẫu (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots

    # 2. Vector hóa và chuẩn hóa ma trận Replica
    # Đưa về dạng (N_depths, N_ranges, N_antennas) để dễ broadcast
    W = np.transpose(replica_matrix, (0, 2, 1))
    norms = np.linalg.norm(W, axis=2, keepdims=True)
    W = np.divide(W, norms, out=W, where=norms > 1e-12)

    # 3. Tính phổ Bartlett: P = w^H * R * w
    # R_W có kích thước (N_antennas, N_depths, N_ranges)
    R_W = np.tensordot(R, W, axes=([1], [2]))

    # W_conj_T có kích thước (N_antennas, N_depths, N_ranges) chứa các phần tử liên hợp phức
    W_conj_T = W.conj().transpose(2, 0, 1)

    # Tính tổng tích chập dọc theo trục antenna (axis=0)
    spectrum = np.abs(np.sum(W_conj_T * R_W, axis=0))

    # 4. Chuẩn hóa phổ toàn cục và chuyển sang dB
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 5. Tìm các đỉnh (Multiple peaks)
    neighborhood = ndimage.generate_binary_structure(2, 2)
    local_max = (ndimage.maximum_filter(spectrum, footprint=neighborhood) == spectrum)
    threshold = np.median(spectrum)
    local_max[spectrum < threshold] = False

    row_idx, col_idx = np.where(local_max)
    peak_values = spectrum[row_idx, col_idx]

    sorted_indices = np.argsort(peak_values)[::-1]
    n_peaks = min(num_sources, len(sorted_indices))

    top_row_idx = row_idx[sorted_indices][:n_peaks]
    top_col_idx = col_idx[sorted_indices][:n_peaks]

    est_depths = depth_grid[top_row_idx]
    est_ranges = range_grid[top_col_idx]

    return n_peaks, est_ranges, est_depths, spectrum_dB


# ******************************************#
#   the Matched Field 2D MVDR algorithm     #
# ******************************************#

def mf_mvdr_2D(incident, range_grid, depth_grid, replica_matrix, num_sources=1, epsilon=1e-4):
    """
    Thực hiện thuật toán Matched-Field MVDR (Capon) 2D.

    Parameters:
      incident (np.ndarray): Ma trận tín hiệu nhận thực tế (N_antennas x N_snapshots).
      range_grid (np.ndarray): Lưới cự ly cần quét (1D array).
      depth_grid (np.ndarray): Lưới độ sâu nguồn cần quét (1D array).
      replica_matrix (np.ndarray): Ma trận thư viện áp suất 3D kích thước
                                   (len(depth_grid), N_antennas, len(range_grid)).
      num_sources (int, optional): Số lượng nguồn đỉnh cần trích xuất (Mặc định: 1).
      epsilon (float, optional): Hệ số Diagonal Loading để ổn định nghịch đảo ma trận.

    Returns:
      num_sources (int): Số lượng nguồn tín hiệu được tìm thấy.
      est_ranges (np.ndarray): Cự ly ước lượng của các đỉnh.
      est_depths (np.ndarray): Độ sâu ước lượng của các đỉnh.
      spectrum_dB (np.ndarray): Ma trận phổ MVDR 2D tính bằng dB.
    """
    # 1. Tính toán ma trận hiệp phương sai mẫu (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots
    N_antennas = R.shape[0]

    # 2. Diagonal Loading và nghịch đảo ma trận SCM
    # Điều chuẩn để tránh lỗi ma trận suy biến do coherent sources hoặc ít snapshots
    R_loaded = R + epsilon * (np.trace(R).real / N_antennas) * np.eye(N_antennas)
    R_inv = np.linalg.pinv(R_loaded)

    # 3. Vector hóa và chuẩn hóa ma trận Replica
    W = np.transpose(replica_matrix, (0, 2, 1))
    norms = np.linalg.norm(W, axis=2, keepdims=True)
    W = np.divide(W, norms, out=W, where=norms > 1e-12)

    # 4. Tính mẫu số của MVDR: denom = w^H * R_inv * w
    R_inv_W = np.tensordot(R_inv, W, axes=([1], [2]))
    W_conj_T = W.conj().transpose(2, 0, 1)

    # Do ma trận R_inv là ma trận xác định dương, dạng toàn phương sẽ là số thực dương
    denom = np.abs(np.sum(W_conj_T * R_inv_W, axis=0))

    # Tính phổ MVDR (Nghịch đảo của mẫu số)
    spectrum = np.divide(1.0, denom, out=np.full_like(denom, 1e12), where=denom > 1e-12)

    # 5. Chuẩn hóa phổ toàn cục và chuyển sang dB
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 6. Tìm các đỉnh (Multiple peaks)
    neighborhood = ndimage.generate_binary_structure(2, 2)
    local_max = (ndimage.maximum_filter(spectrum, footprint=neighborhood) == spectrum)
    threshold = np.median(spectrum)
    local_max[spectrum < threshold] = False

    row_idx, col_idx = np.where(local_max)
    peak_values = spectrum[row_idx, col_idx]

    sorted_indices = np.argsort(peak_values)[::-1]
    n_peaks = min(num_sources, len(sorted_indices))

    top_row_idx = row_idx[sorted_indices][:n_peaks]
    top_col_idx = col_idx[sorted_indices][:n_peaks]

    est_depths = depth_grid[top_row_idx]
    est_ranges = range_grid[top_col_idx]

    return n_peaks, est_ranges, est_depths, spectrum_dB