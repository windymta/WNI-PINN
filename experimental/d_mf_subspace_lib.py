import numpy as np
import scipy.ndimage as ndimage

from scipy.signal import find_peaks
from s_number_source_estimation import MDL_estimate_num_sources

#******************************************#
#   the Matched Field 1D MUSIC algorithm   #
#******************************************#

def mf_music_1D(incident, array_positions, range_grid, replica_matrix, sources=None):
    """
    Implements the 1-D Matched-Field MUSIC algorithm to estimate the source range
    in an underwater waveguide.

    Parameters:
      incident (np.ndarray): measured received signal matrix (N_antennas x N_snapshots).
      array_positions (np.ndarray): depths of the array elements (N_antennas x 1).
      range_grid (np.ndarray): range grid to scan (e.g. np.arange(0.01, 10, 0.01) km).
      replica_matrix (np.ndarray): pressure library matrix (N_antennas x len(range_grid)),
                                   extracted from a propagation model (such as KRAKEN).
      sources (int, optional): number of sources. If None, the MDL algorithm is used.

    Returns:
      num_sources (int): estimated number of sources.
      estimated_ranges (np.ndarray): estimated ranges of the targets.
      spectrum_dB (np.ndarray): MF-MUSIC spectrum (normalized and converted to dB).
    """
    # 1. Number of snapshots and sample covariance matrix (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots

    # 2. Eigendecomposition
    # R is Hermitian, so eigh is used for efficiency and stability
    eigenvalues, eigenvectors = np.linalg.eigh(R)

    # Sort the eigenvalues in decreasing order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # 3. Estimate the number of sources if not given
    if sources is None:
        # Call the MDL function (it must be imported)
        num_sources, _ = MDL_estimate_num_sources(eigenvalues, snapshots)
    else:
        num_sources = sources

    # 4. Noise subspace
    E_n = eigenvectors[:, num_sources:]

    # 5. MF-MUSIC spectrum scan over the range grid (range_grid)
    spectrum = np.zeros(len(range_grid))

    for i in range(len(range_grid)):
        # Extract the replica (steering) vector at the corresponding range
        p = replica_matrix[:, i]

        # REQUIRED: normalize the replica vector to remove the effect of amplitude attenuation
        norm_p = np.linalg.norm(p)
        if norm_p > 1e-12:
            w = p / norm_p
        else:
            w = p

        # Denominator: projection of the replica vector onto the noise subspace
        denom = np.linalg.norm(np.dot(E_n.conj().T, w)) ** 2

        # Avoid division by 0
        spectrum[i] = 1.0 / denom if denom > 1e-12 else 1e12

    # 6. Normalize the spectrum and convert to a logarithmic scale (dB)
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 7. Locate the peaks (estimated ranges)
    # Find all peaks rising above the median level of the spectrum
    peaks, _ = find_peaks(spectrum, height=np.median(spectrum))

    # Keep the highest peaks (as many as num_sources)
    if len(peaks) >= num_sources:
        sorted_peak_indices = peaks[np.argsort(spectrum[peaks])][-num_sources:]
        peak_indices = np.sort(sorted_peak_indices)
    else:
        peak_indices = np.sort(peaks)

    # Ranges corresponding to the indices found
    estimated_ranges = range_grid[peak_indices]

    return num_sources, estimated_ranges, spectrum_dB


# ******************************************#
#   the Matched Field 2D MUSIC algorithm   #
# ******************************************#

def mf_music_2D(incident, range_grid, depth_grid, replica_matrix, sources=None):
    """
    Implements the 2-D Matched-Field MUSIC algorithm to estimate the source
    range and depth jointly.

    Parameters:
      incident (np.ndarray): measured received signal matrix (N_antennas x N_snapshots).
      range_grid (np.ndarray): range grid to scan (1-D array).
      depth_grid (np.ndarray): source-depth grid to scan (1-D array).
      replica_matrix (np.ndarray): 3-D pressure library matrix of size
                                   (len(depth_grid), N_antennas, len(range_grid)).
      sources (int, optional): number of sources. If None, the MDL algorithm is used.

    Returns:
      num_sources (int): estimated number of sources.
      est_range (float): estimated range of the highest peak.
      est_depth (float): estimated depth of the highest peak.
      spectrum_dB (np.ndarray): 2-D MF-MUSIC spectrum of size (len(depth_grid), len(range_grid)) in dB.
    """
    # 1. Sample covariance matrix (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots

    # 2. Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # 3. Estimate the number of sources
    if sources is None:
        num_sources, _ = MDL_estimate_num_sources(eigenvalues, snapshots)
    else:
        num_sources = sources

    if num_sources >= incident.shape[0]:
        num_sources = incident.shape[0] - 1

    # 4. Noise subspace
    E_n = eigenvectors[:, num_sources:]

    # 5. 2-D spectrum scan (range - depth)
    spectrum = np.zeros((len(depth_grid), len(range_grid)))

    # for j in range(len(depth_grid)):
    #     for i in range(len(range_grid)):
    #         # Extract the 10-element replica vector at (depth j, range i)
    #         p = replica_matrix[j, :, i]
    #
    #         # Normalize the vector
    #         norm_p = np.linalg.norm(p)
    #         if norm_p > 1e-12:
    #             w = p / norm_p
    #         else:
    #             w = p
    #
    #         # Project onto the noise subspace
    #         denom = np.linalg.norm(np.dot(E_n.conj().T, w)) ** 2
    #         spectrum[j, i] = 1.0 / denom if denom > 1e-12 else 1e12

    # ---------------------------------------------------------
    # OPTIMIZATION: step 5 - 2-D spectrum scan (vectorized)
    # The for-i and for-j loops are removed entirely, 10x - 50x faster
    # ---------------------------------------------------------

    # replica_matrix has size (N_depths, N_antennas, N_ranges)
    # Transpose to (N_depths, N_ranges, N_antennas) to handle the vectors w easily
    W = np.transpose(replica_matrix, (0, 2, 1))

    # Norm of all vectors w at once along the antenna axis (axis=2)
    norms = np.linalg.norm(W, axis=2, keepdims=True)

    # Normalize the whole matrix W (avoiding division by 0)
    W = np.divide(W, norms, out=W, where=norms > 1e-12)

    # Projection W * E_n (inner products of all vectors w with the noise subspace)
    # W shape: (N_depths, N_ranges, N_antennas)
    # E_n shape: (N_antennas, N_noise)
    # np.matmul broadcasts the 3-D by 2-D matrix product automatically
    projection = np.matmul(W.conj(), E_n)  # output size: (N_depths, N_ranges, N_noise)

    # Squared norm of the projection (denominator denom)
    denom = np.sum(np.abs(projection) ** 2, axis=2)  # size: (N_depths, N_ranges)

    # Spectrum
    spectrum = np.divide(1.0, denom, out=np.full_like(denom, 1e12), where=denom > 1e-12)
    # ---------------------------------------------------------


    # 6. Global normalization of the spectrum and conversion to dB
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 7. Coordinates of the highest peak (global peak)
    # 1-D index of the maximum, then converted to a 2-D index (row, col)
    # flat_idx = np.argmax(spectrum)
    # row_idx, col_idx = np.unravel_index(flat_idx, spectrum.shape)
    #
    # est_depth = depth_grid[row_idx]
    # est_range = range_grid[col_idx]

    # 7. MULTIPLE PEAKS IN THE 2-D SPACE
    # SciPy local maximum filter
    neighborhood = ndimage.generate_binary_structure(2, 2)
    local_max = (ndimage.maximum_filter(spectrum, footprint=neighborhood) == spectrum)

    # Skip peaks that are too small (below the median level of the spectrum)
    threshold = np.median(spectrum)
    local_max[spectrum < threshold] = False

    # Peak coordinates
    row_idx, col_idx = np.where(local_max)
    peak_values = spectrum[row_idx, col_idx]

    # Sort the peaks from highest to lowest and keep exactly 'num_sources'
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
    Implements the 2-D Matched-Field Bartlett (conventional) processor.

    Parameters:
      incident (np.ndarray): measured received signal matrix (N_antennas x N_snapshots).
      range_grid (np.ndarray): range grid to scan (1-D array).
      depth_grid (np.ndarray): source-depth grid to scan (1-D array).
      replica_matrix (np.ndarray): 3-D pressure library matrix of size
                                   (len(depth_grid), N_antennas, len(range_grid)).
      num_sources (int, optional): number of peaks to extract (default: 1).

    Returns:
      num_sources (int): number of sources found.
      est_ranges (np.ndarray): estimated ranges of the peaks.
      est_depths (np.ndarray): estimated depths of the peaks.
      spectrum_dB (np.ndarray): 2-D Bartlett spectrum in dB.
    """
    # 1. Sample covariance matrix (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots

    # 2. Vectorize and normalize the replica matrix
    # Reshape to (N_depths, N_ranges, N_antennas) for easy broadcasting
    W = np.transpose(replica_matrix, (0, 2, 1))
    norms = np.linalg.norm(W, axis=2, keepdims=True)
    W = np.divide(W, norms, out=W, where=norms > 1e-12)

    # 3. Bartlett spectrum: P = w^H * R * w
    # R_W has size (N_antennas, N_depths, N_ranges)
    R_W = np.tensordot(R, W, axes=([1], [2]))

    # W_conj_T has size (N_antennas, N_depths, N_ranges) and holds the complex conjugates
    W_conj_T = W.conj().transpose(2, 0, 1)

    # Sum of the products along the antenna axis (axis=0)
    spectrum = np.abs(np.sum(W_conj_T * R_W, axis=0))

    # 4. Global normalization of the spectrum and conversion to dB
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 5. Peak search (multiple peaks)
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
    Implements the 2-D Matched-Field MVDR (Capon) processor.

    Parameters:
      incident (np.ndarray): measured received signal matrix (N_antennas x N_snapshots).
      range_grid (np.ndarray): range grid to scan (1-D array).
      depth_grid (np.ndarray): source-depth grid to scan (1-D array).
      replica_matrix (np.ndarray): 3-D pressure library matrix of size
                                   (len(depth_grid), N_antennas, len(range_grid)).
      num_sources (int, optional): number of peaks to extract (default: 1).
      epsilon (float, optional): diagonal-loading factor to stabilize the matrix inversion.

    Returns:
      num_sources (int): number of sources found.
      est_ranges (np.ndarray): estimated ranges of the peaks.
      est_depths (np.ndarray): estimated depths of the peaks.
      spectrum_dB (np.ndarray): 2-D MVDR spectrum in dB.
    """
    # 1. Sample covariance matrix (SCM)
    snapshots = incident.shape[1]
    R = np.dot(incident, incident.conj().T) / snapshots
    N_antennas = R.shape[0]

    # 2. Diagonal loading and inversion of the SCM
    # Regularization against a singular matrix caused by coherent sources or few snapshots
    R_loaded = R + epsilon * (np.trace(R).real / N_antennas) * np.eye(N_antennas)
    R_inv = np.linalg.pinv(R_loaded)

    # 3. Vectorize and normalize the replica matrix
    W = np.transpose(replica_matrix, (0, 2, 1))
    norms = np.linalg.norm(W, axis=2, keepdims=True)
    W = np.divide(W, norms, out=W, where=norms > 1e-12)

    # 4. MVDR denominator: denom = w^H * R_inv * w
    R_inv_W = np.tensordot(R_inv, W, axes=([1], [2]))
    W_conj_T = W.conj().transpose(2, 0, 1)

    # R_inv is positive definite, so the quadratic form is real and positive
    denom = np.abs(np.sum(W_conj_T * R_inv_W, axis=0))

    # MVDR spectrum (inverse of the denominator)
    spectrum = np.divide(1.0, denom, out=np.full_like(denom, 1e12), where=denom > 1e-12)

    # 5. Global normalization of the spectrum and conversion to dB
    spectrum = spectrum / np.max(spectrum)
    spectrum_dB = 10 * np.log10(spectrum)

    # 6. Peak search (multiple peaks)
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