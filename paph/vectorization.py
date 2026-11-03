"""
Barcode vectorization and persistence statistics for PAPH.

Transforms persistence diagrams (H0, H1, H2) into fixed-dimensional, interpretable
topological summary statistics. Each persistence barcode produces 38 statistics:
- Births: Mean, STD, Median, IQR, Range, P10, P25, P75, P90 (9)
- Deaths: Mean, STD, Median, IQR, Range, P10, P25, P75, P90 (9)
- Midpoints: Mean, STD, Median, IQR, Range, P10, P25, P75, P90 (9)
- Lifespans: Mean, STD, Median, IQR, Range, P10, P25, P75, P90 (9)
- Count: Number of finite topological features (1)
- Persistent Entropy: Shannon entropy of normalized lifespans (1)

Total per homology dimension: 38 features.
For H0, H1, H2: 114 features per filtration block.
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

QUANTILE_NAMES: list[str] = [
    "Mean", "STD", "Median", "IQR", "Range", "P10", "P25", "P75", "P90"
]

INTERVAL_FAMILIES: list[str] = [
    "Births", "Deaths", "Midpoints", "Lifespans"
]

PERS_STAT_NAMES: list[str] = [
    f"{fam}_{q}" for fam in INTERVAL_FAMILIES for q in QUANTILE_NAMES
] + ["Count", "Entropy"]

assert len(PERS_STAT_NAMES) == 38, "Must have exactly 38 persistence statistics per barcode"


def _summary_nine(x: np.ndarray) -> list[float]:
    """Compute 9 summary statistics for a 1D array."""
    if x.size == 0:
        return [0.0] * 9
    return [
        float(np.mean(x)),
        float(np.std(x, ddof=0)),
        float(np.median(x)),
        float(np.percentile(x, 75) - np.percentile(x, 25)),
        float(np.max(x) - np.min(x)),
        float(np.percentile(x, 10)),
        float(np.percentile(x, 25)),
        float(np.percentile(x, 75)),
        float(np.percentile(x, 90)),
    ]


def persistence_statistics(bars: np.ndarray) -> np.ndarray:
    """Extract 38 summary statistics from a single persistence barcode.

    Parameters
    ----------
    bars : (N, 2) array-like
        Persistence intervals (birth, death). Infinite bars should be dropped.

    Returns
    -------
    np.ndarray
        1D float64 array of 38 persistent statistics:
        Births(9), Deaths(9), Midpoints(9), Lifespans(9), Count(1), Entropy(1).
    """
    bars = np.asarray(bars, dtype=np.float64).reshape(-1, 2)
    if bars.size == 0:
        return np.zeros(38, dtype=np.float64)

    births = bars[:, 0]
    deaths = bars[:, 1]
    lifespans = deaths - births
    midpoints = 0.5 * (births + deaths)

    feats: list[float] = []
    feats += _summary_nine(births)
    feats += _summary_nine(deaths)
    feats += _summary_nine(midpoints)
    feats += _summary_nine(lifespans)
    feats.append(float(bars.shape[0]))

    # Persistent Entropy (Chintakunta et al.): -sum (l_i / L) log(l_i / L)
    L = float(np.sum(lifespans))
    if L > 0:
        p = lifespans / L
        nz = p[p > 0]
        feats.append(float(-np.sum(nz * np.log(nz))))
    else:
        feats.append(0.0)

    return np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def vectorize_diagrams(
    diagrams: Sequence[np.ndarray],
    max_dimension: int = 2,
) -> np.ndarray:
    """Vectorize a sequence of persistence diagrams [H0, H1, ...] into a single 1D vector.

    Parameters
    ----------
    diagrams : Sequence[np.ndarray]
        List or tuple of persistence barcodes for dimensions 0..max_dimension.
    max_dimension : int, default=2
        Highest homology dimension to include.

    Returns
    -------
    np.ndarray
        Concatenated statistics vector of shape (38 * (max_dimension + 1),).
    """
    chunks = []
    for d in range(max_dimension + 1):
        if d < len(diagrams):
            chunks.append(persistence_statistics(diagrams[d]))
        else:
            chunks.append(np.zeros(38, dtype=np.float64))
    return np.concatenate(chunks)


def feature_names(
    blocks: Sequence[str],
    max_dimension: int = 2,
) -> list[str]:
    """Generate structured feature names for PAPH feature vectors.

    Format: `{block}|H{dimension}|{statistic_name}`

    Parameters
    ----------
    blocks : Sequence[str]
        List of block names (e.g. ['alpha', 'mean', 'std']).
    max_dimension : int, default=2
        Highest homology dimension.

    Returns
    -------
    list of str
        Ordered column/feature names.
    """
    return [
        f"{blk}|H{d}|{stat}"
        for blk in blocks
        for d in range(max_dimension + 1)
        for stat in PERS_STAT_NAMES
    ]


def assemble_feature_matrix(
    diagram_dict: dict[str, Sequence[np.ndarray]],
    max_dimension: int = 2,
    as_dataframe: bool = False,
):
    """Assemble multiple diagram blocks into a structured feature vector or DataFrame.

    Parameters
    ----------
    diagram_dict : dict[str, Sequence[np.ndarray]]
        Mapping of block name -> sequence of persistence diagrams [H0, H1, ...].
    max_dimension : int, default=2
        Highest homology dimension.
    as_dataframe : bool, default=False
        If True, returns a pandas.DataFrame of shape (1, n_features).
        If False, returns a 1D numpy array of shape (n_features,).

    Returns
    -------
    np.ndarray or pandas.DataFrame
        Assembled feature vector or DataFrame.
    """
    blocks = list(diagram_dict.keys())
    cols = feature_names(blocks, max_dimension=max_dimension)

    parts = [
        vectorize_diagrams(diagram_dict[blk], max_dimension=max_dimension)
        for blk in blocks
    ]
    vec = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    if as_dataframe:
        import pandas as pd
        return pd.DataFrame([vec], columns=cols)
    return vec


def betti_curve(
    bars: np.ndarray,
    n_bins: int = 100,
    limits: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 1-D Betti curve (number of active topological features over filtration).

    Parameters
    ----------
    bars : (N, 2) array-like
        Persistence intervals [birth, death).
    n_bins : int, default=100
        Number of sampling points across the filtration range.
    limits : tuple (t_min, t_max), optional
        Filtration range. If None, computed from bars.

    Returns
    -------
    grid : (n_bins,) np.ndarray
        Filtration values at which Betti numbers are evaluated.
    betti : (n_bins,) np.ndarray
        Betti numbers beta(t) at each grid point.
    """
    bars = np.asarray(bars, dtype=np.float64).reshape(-1, 2)
    if bars.size == 0:
        t_min, t_max = (0.0, 1.0) if limits is None else limits
        grid = np.linspace(t_min, t_max, n_bins)
        return grid, np.zeros(n_bins, dtype=np.int32)

    births = bars[:, 0]
    deaths = bars[:, 1]
    if limits is None:
        t_min = float(np.min(births))
        t_max = float(np.max(deaths))
        if t_min == t_max:
            t_max += 1.0
    else:
        t_min, t_max = limits

    grid = np.linspace(t_min, t_max, n_bins)
    # Vectorized interval membership: b_i <= t < d_i
    active = (births[:, None] <= grid[None, :]) & (grid[None, :] < deaths[:, None])
    betti = np.sum(active, axis=0)
    return grid, betti


def persistence_landscape_summary(
    bars: np.ndarray,
    num_landscapes: int = 5,
    n_bins: int = 100,
    limits: tuple[float, float] | None = None,
) -> np.ndarray:
    """Compute persistence landscape profiles sampled on a uniform grid.

    Parameters
    ----------
    bars : (N, 2) array-like
        Persistence intervals [birth, death).
    num_landscapes : int, default=5
        Number of landscape layers (1st to k-th highest).
    n_bins : int, default=100
        Number of grid evaluation points.
    limits : tuple (t_min, t_max), optional
        Filtration range. If None, computed from bars.

    Returns
    -------
    np.ndarray
        Array of shape (num_landscapes, n_bins) containing landscape functions lambda_k(t).
    """
    bars = np.asarray(bars, dtype=np.float64).reshape(-1, 2)
    if bars.size == 0:
        return np.zeros((num_landscapes, n_bins), dtype=np.float64)

    births = bars[:, 0]
    deaths = bars[:, 1]
    if limits is None:
        t_min = float(np.min(births))
        t_max = float(np.max(deaths))
        if t_min == t_max:
            t_max += 1.0
    else:
        t_min, t_max = limits

    grid = np.linspace(t_min, t_max, n_bins)  # (B,)

    # Triangle function: f_i(t) = max(0, min(t - b_i, d_i - t))
    # Shape: (N, B)
    t_minus_b = grid[None, :] - births[:, None]
    d_minus_t = deaths[:, None] - grid[None, :]
    triangles = np.maximum(0.0, np.minimum(t_minus_b, d_minus_t))

    # Sort descending across features at each grid point
    # sorted_triangles shape: (N, B)
    sorted_triangles = np.sort(triangles, axis=0)[::-1, :]

    n_bars = bars.shape[0]
    out = np.zeros((num_landscapes, n_bins), dtype=np.float64)
    k_avail = min(num_landscapes, n_bars)
    out[:k_avail, :] = sorted_triangles[:k_avail, :]
    return out
