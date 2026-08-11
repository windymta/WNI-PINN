import numpy as np

# def MDL_estimate_num_sources(eigenvalues, snapshots):
#     """
#     Ước lượng số nguồn dựa trên tiêu chí Minimum Description Length (MDL).
#     Parameters:
#       eigenvalues (np.ndarray): Mảng các giá trị riêng (đã được sắp xếp giảm dần) của ma trận hiệp phương sai,
#                                 với kích thước (M,).
#       snapshots (int): Số lượng snapshot (số lượng mẫu).
#     Returns:
#       num_sources (int): Số nguồn được ước lượng.
#       mdl (np.ndarray): Mảng giá trị MDL tương ứng với các giả thiết số nguồn từ 0 đến M-1.
#     """
#     # "Clip" các giá trị riêng để đảm bảo chúng là số dương, tránh lỗi toán học
#     eigenvalues = np.maximum(eigenvalues, 1e-12)
#     M = len(eigenvalues)
#     mdl = np.zeros(M)
#
#     for k in range(M):
#         # Các eigenvalue tương ứng với nhiễu trong giả thiết có k+1 nguồn
#         noise_eigs = eigenvalues[k:]
#         # Với k in [0, M-1], (M-k) luôn > 0 nên điều kiện này luôn đúng.
#         if (M - k) > 0:
#             # Trung bình hình học của các eigenvalue nhiễu
#             geo_mean = np.prod(noise_eigs) ** (1.0 / (M - k))
#             # Trung bình số học của các eigenvalue nhiễu
#             arith_mean = np.mean(noise_eigs)
#             # Công thức MDL theo từng giả thiết: k nguồn (trong code, ước lượng số nguồn = k+1)
#             mdl[k] = -snapshots * (M - k) * np.log(geo_mean / arith_mean) + 0.5 * k * (2 * M - k) * np.log(snapshots)
#
#     # Số nguồn được ước lượng là vị trí (chỉ số) của giá trị MDL nhỏ nhất cộng 1
#     # num_sources = int(np.argmin(mdl) + 1)
#     num_sources = int(np.argmin(mdl))
#     return num_sources, mdl
#
#
# def AIC_estimate_num_sources(eigenvalues, snapshots):
#     """
#     Ước lượng số nguồn dựa trên tiêu chí Akaike Information Criterion (AIC).
#     Parameters:
#       eigenvalues (np.ndarray): Mảng các giá trị riêng (đã được sắp xếp giảm dần) của ma trận hiệp phương sai,
#                                 với kích thước (M,).
#       snapshots (int): Số lượng snapshot (số mẫu).
#     Returns:
#       num_sources (int): Số nguồn được ước lượng.
#       aic (np.ndarray): Mảng giá trị AIC tương ứng với các giả thiết số nguồn từ 0 đến M-1.
#     """
#     # "Clip" các giá trị riêng để đảm bảo chúng là số dương, tránh lỗi toán học
#     eigenvalues = np.maximum(eigenvalues, 1e-12)
#     M = len(eigenvalues)
#     aic = np.zeros(M)
#
#     for k in range(M):
#         noise_eigs = eigenvalues[k:]  # Các eigenvalue sau giả thiết k nguồn
#         # Với k từ 0 đến M-1, số eigenvalue nhiễu là M-k (> 0)
#         if (M - k) > 0:
#             # Tính trung bình hình học (G) cho các eigenvalue nhiễu
#             geo_mean = np.prod(noise_eigs) ** (1.0 / (M - k))
#             # Tính trung bình số học (A)
#             arith_mean = np.mean(noise_eigs)
#             # Áp dụng công thức AIC:
#             # AIC(k) = -2 * snapshots * (M-k) * log(geo_mean/arith_mean) + 2 * k * (2*M - k)
#             aic[k] = -2 * snapshots * (M - k) * np.log(geo_mean / arith_mean) + 2 * k * (2 * M - k)
#
#     # Số nguồn được ước lượng là chỉ số của AIC nhỏ nhất cộng 1
#     num_sources = int(np.argmin(aic))
#     return num_sources, aic


def MDL_estimate_num_sources(eigenvalues, snapshots):
    """
    Ước lượng số nguồn dựa trên tiêu chí Minimum Description Length (MDL) - PHIÊN BẢN ỔN ĐỊNH.
    """
    # Bước 1: "Clip" các giá trị riêng để đảm bảo chúng là số dương
    eigenvalues = np.maximum(eigenvalues, 1e-12)

    M = len(eigenvalues)
    mdl = np.zeros(M)

    for k in range(M):
        if (M - k) == 0: continue  # Bỏ qua trường hợp không có giá trị riêng nhiễu

        noise_eigs = eigenvalues[k:]

        # Bước 2: Tính toán ổn định trong miền logarit để tránh underflow
        log_geo_mean = np.mean(np.log(noise_eigs))
        log_arith_mean = np.log(np.mean(noise_eigs))

        # Công thức MDL sử dụng hiệu của các logarit
        log_likelihood_term = -snapshots * (M - k) * (log_geo_mean - log_arith_mean)
        penalty_term = 0.5 * k * (2 * M - k) * np.log(snapshots)

        mdl[k] = log_likelihood_term + penalty_term

    num_sources = int(np.argmin(mdl))
    return num_sources, mdl


def AIC_estimate_num_sources(eigenvalues, snapshots):
    """
    Ước lượng số nguồn dựa trên tiêu chí Akaike Information Criterion (AIC) - PHIÊN BẢN ỔN ĐỊNH.
    """
    # Bước 1: "Clip" các giá trị riêng để đảm bảo chúng là số dương
    eigenvalues = np.maximum(eigenvalues, 1e-12)

    M = len(eigenvalues)
    aic = np.zeros(M)

    for k in range(M):
        if (M - k) == 0: continue  # Bỏ qua trường hợp không có giá trị riêng nhiễu

        noise_eigs = eigenvalues[k:]

        # Bước 2: Tính toán ổn định trong miền logarit để tránh underflow
        log_geo_mean = np.mean(np.log(noise_eigs))
        log_arith_mean = np.log(np.mean(noise_eigs))

        # Công thức AIC sử dụng hiệu của các logarit
        log_likelihood_term = -2 * snapshots * (M - k) * (log_geo_mean - log_arith_mean)
        penalty_term = 2 * k * (2 * M - k)

        aic[k] = log_likelihood_term + penalty_term

    num_sources = int(np.argmin(aic))
    return num_sources, aic

# Ví dụ sử dụng:
if __name__ == '__main__':
    # Giả sử bạn có M = 8 phần tử và N = 200 snapshot.
    M = 8
    N = 200
    # Ví dụ giả lập giá trị riêng (đã được sắp xếp giảm dần)
    # Giả sử ước lượng có 2 nguồn, nên 2 giá trị lớn và 6 giá trị nhỏ gần nhau (nhiễu)
    eigenvalues = np.array([10, 9, 1, 0.95, 0.9, 0.88, 0.87, 0.86])

    num_sources_MDL, mdl_values = MDL_estimate_num_sources(eigenvalues, N)
    print("Số nguồn được ước lượng (MDL):", num_sources_MDL)
    print("Các giá trị MDL:", mdl_values)

    num_sources_AIC, aic_values = AIC_estimate_num_sources(eigenvalues, N)
    print("Số nguồn được ước lượng (AIC):", num_sources_AIC)
    print("Các giá trị AIC:", aic_values)