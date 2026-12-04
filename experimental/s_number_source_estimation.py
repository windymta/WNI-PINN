import numpy as np

# def MDL_estimate_num_sources(eigenvalues, snapshots):
#     """
#     Estimates the number of sources with the Minimum Description Length (MDL) criterion.
#     Parameters:
#       eigenvalues (np.ndarray): eigenvalues (sorted in decreasing order) of the covariance matrix,
#                                 of size (M,).
#       snapshots (int): number of snapshots (samples).
#     Returns:
#       num_sources (int): estimated number of sources.
#       mdl (np.ndarray): MDL values for the hypotheses of 0 to M-1 sources.
#     """
#     # "Clip" the eigenvalues to keep them positive and avoid math errors
#     eigenvalues = np.maximum(eigenvalues, 1e-12)
#     M = len(eigenvalues)
#     mdl = np.zeros(M)
#
#     for k in range(M):
#         # eigenvalues corresponding to noise under the hypothesis of k+1 sources
#         noise_eigs = eigenvalues[k:]
#         # For k in [0, M-1], (M-k) is always > 0, so this condition always holds.
#         if (M - k) > 0:
#             # geometric mean of the noise eigenvalues
#             geo_mean = np.prod(noise_eigs) ** (1.0 / (M - k))
#             # arithmetic mean of the noise eigenvalues
#             arith_mean = np.mean(noise_eigs)
#             # MDL for each hypothesis: k sources (in the code, the estimated number of sources = k+1)
#             mdl[k] = -snapshots * (M - k) * np.log(geo_mean / arith_mean) + 0.5 * k * (2 * M - k) * np.log(snapshots)
#
#     # The estimated number of sources is the index of the smallest MDL value plus 1
#     # num_sources = int(np.argmin(mdl) + 1)
#     num_sources = int(np.argmin(mdl))
#     return num_sources, mdl
#
#
# def AIC_estimate_num_sources(eigenvalues, snapshots):
#     """
#     Estimates the number of sources with the Akaike Information Criterion (AIC).
#     Parameters:
#       eigenvalues (np.ndarray): eigenvalues (sorted in decreasing order) of the covariance matrix,
#                                 of size (M,).
#       snapshots (int): number of snapshots (samples).
#     Returns:
#       num_sources (int): estimated number of sources.
#       aic (np.ndarray): AIC values for the hypotheses of 0 to M-1 sources.
#     """
#     # "Clip" the eigenvalues to keep them positive and avoid math errors
#     eigenvalues = np.maximum(eigenvalues, 1e-12)
#     M = len(eigenvalues)
#     aic = np.zeros(M)
#
#     for k in range(M):
#         noise_eigs = eigenvalues[k:]  # eigenvalues after the hypothesis of k sources
#         # For k from 0 to M-1, the number of noise eigenvalues is M-k (> 0)
#         if (M - k) > 0:
#             # geometric mean (G) of the noise eigenvalues
#             geo_mean = np.prod(noise_eigs) ** (1.0 / (M - k))
#             # arithmetic mean (A)
#             arith_mean = np.mean(noise_eigs)
#             # AIC formula:
#             # AIC(k) = -2 * snapshots * (M-k) * log(geo_mean/arith_mean) + 2 * k * (2*M - k)
#             aic[k] = -2 * snapshots * (M - k) * np.log(geo_mean / arith_mean) + 2 * k * (2 * M - k)
#
#     # The estimated number of sources is the index of the smallest AIC plus 1
#     num_sources = int(np.argmin(aic))
#     return num_sources, aic


def MDL_estimate_num_sources(eigenvalues, snapshots):
    """
    Estimates the number of sources with the Minimum Description Length (MDL) criterion - STABLE VERSION.
    """
    # Step 1: "clip" the eigenvalues to keep them positive
    eigenvalues = np.maximum(eigenvalues, 1e-12)

    M = len(eigenvalues)
    mdl = np.zeros(M)

    for k in range(M):
        if (M - k) == 0: continue  # skip the case with no noise eigenvalue

        noise_eigs = eigenvalues[k:]

        # Step 2: stable computation in the log domain to avoid underflow
        log_geo_mean = np.mean(np.log(noise_eigs))
        log_arith_mean = np.log(np.mean(noise_eigs))

        # MDL formula using differences of logarithms
        log_likelihood_term = -snapshots * (M - k) * (log_geo_mean - log_arith_mean)
        penalty_term = 0.5 * k * (2 * M - k) * np.log(snapshots)

        mdl[k] = log_likelihood_term + penalty_term

    num_sources = int(np.argmin(mdl))
    return num_sources, mdl


def AIC_estimate_num_sources(eigenvalues, snapshots):
    """
    Estimates the number of sources with the Akaike Information Criterion (AIC) - STABLE VERSION.
    """
    # Step 1: "clip" the eigenvalues to keep them positive
    eigenvalues = np.maximum(eigenvalues, 1e-12)

    M = len(eigenvalues)
    aic = np.zeros(M)

    for k in range(M):
        if (M - k) == 0: continue  # skip the case with no noise eigenvalue

        noise_eigs = eigenvalues[k:]

        # Step 2: stable computation in the log domain to avoid underflow
        log_geo_mean = np.mean(np.log(noise_eigs))
        log_arith_mean = np.log(np.mean(noise_eigs))

        # AIC formula using differences of logarithms
        log_likelihood_term = -2 * snapshots * (M - k) * (log_geo_mean - log_arith_mean)
        penalty_term = 2 * k * (2 * M - k)

        aic[k] = log_likelihood_term + penalty_term

    num_sources = int(np.argmin(aic))
    return num_sources, aic

# Example:
if __name__ == '__main__':
    # Assume M = 8 elements and N = 200 snapshots.
    M = 8
    N = 200
    # Example of simulated eigenvalues (sorted in decreasing order)
    # Assume 2 sources: 2 large values and 6 small, nearly equal values (noise)
    eigenvalues = np.array([10, 9, 1, 0.95, 0.9, 0.88, 0.87, 0.86])

    num_sources_MDL, mdl_values = MDL_estimate_num_sources(eigenvalues, N)
    print("Estimated number of sources (MDL):", num_sources_MDL)
    print("MDL values:", mdl_values)

    num_sources_AIC, aic_values = AIC_estimate_num_sources(eigenvalues, N)
    print("Estimated number of sources (AIC):", num_sources_AIC)
    print("AIC values:", aic_values)