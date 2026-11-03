"""
core.py — Patch extraction and spatial-intensity summarization for PAPH.

Transforms a 3-D volumetric image (and optional ROI mask) into:
1. Patch centroids in continuous physical millimeter coordinates.
2. Local patch intensity descriptors computed strictly over valid tissue voxels.

Author: Dashti Ali
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np


@dataclass
class PatchCollection:
    """Container for extracted patch centroids and scalar descriptors.

    Attributes
    ----------
    centroids : np.ndarray
        Array of shape (n_patches, 3) with patch centre coordinates in physical mm.
    values : dict[str, np.ndarray]
        Dictionary mapping each descriptor name to a 1D array of shape (n_patches,).
    n_voxels : np.ndarray
        1D array of shape (n_patches,) indicating the number of valid voxels in each patch.
    info : dict
        Extraction diagnostics (n_total_patches, n_kept, patch_size, spacing, etc.).
    """
    centroids: np.ndarray
    values: dict[str, np.ndarray]
    n_voxels: np.ndarray
    info: dict

    def __len__(self) -> int:
        return int(self.centroids.shape[0])


def _as_triple(patch_size) -> tuple[int, int, int]:
    """Convert scalar or iterable patch size to (pz, py, px) integer tuple."""
    if np.isscalar(patch_size):
        p = int(patch_size)
        return (p, p, p)
    t = tuple(int(v) for v in patch_size)
    if len(t) != 3 or any(v < 1 for v in t):
        raise ValueError(f"patch_size must be a positive integer or length-3 tuple, got {patch_size}")
    return t


def patch_mm_to_voxels(edge_mm: float, spacing: Sequence[float]) -> tuple[int, int, int]:
    """Calculate per-axis voxel counts for a patch of ~edge_mm edge length.

    Parameters
    ----------
    edge_mm : float
        Target physical edge length in millimeters.
    spacing : Sequence[float]
        Physical voxel spacing (sz, sy, sx) in millimeters.

    Returns
    -------
    tuple[int, int, int]
        Patch size in voxels (pz, py, px), floored at 1.
    """
    sp = np.asarray(spacing, dtype=np.float64)
    n = np.maximum(np.rint(float(edge_mm) / sp), 1).astype(int)
    return (int(n[0]), int(n[1]), int(n[2]))


def _pad_to_multiple(volume: np.ndarray, patch_size: tuple[int, int, int], padding_value: float):
    """Pad volume symmetrically so dimensions are divisible by patch size."""
    pads = []
    for dim_size, p in zip(volume.shape, patch_size):
        total = (p - (dim_size % p)) % p
        left = total // 2
        pads.append((left, total - left))
    padded = np.pad(volume, pads, mode="constant", constant_values=padding_value)
    left_pad = np.array([p[0] for p in pads], dtype=np.int64)
    return padded, left_pad


def _nan_mode(b: np.ndarray) -> np.ndarray:
    """Row-wise mode over non-NaN entries; ties resolve to smallest value."""
    s = np.sort(b, axis=1)
    valid = ~np.isnan(s)
    idx = np.arange(s.shape[1])
    change = np.ones(s.shape, dtype=bool)
    change[:, 1:] = s[:, 1:] != s[:, :-1]
    run_start = np.maximum.accumulate(np.where(change, idx, 0), axis=1)
    run_len = np.where(valid, idx - run_start + 1, -1)
    best = np.argmax(run_len, axis=1)
    return s[np.arange(s.shape[0]), best]


def _nan_entropy(b: np.ndarray) -> np.ndarray:
    """Shift-and-normalize Shannon entropy over valid entries."""
    shifted = b - np.nanmin(b, axis=1, keepdims=True)
    total = np.nansum(shifted, axis=1, keepdims=True)
    safe = np.where(total > 0, total, 1.0)
    q = shifted / safe
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(np.isfinite(q) & (q > 0), q * np.log(q), 0.0)
    return np.where(total.ravel() > 0, -terms.sum(axis=1), 0.0)


def _compute_patch_descriptors(b: np.ndarray, descriptors: Sequence[str]) -> dict[str, np.ndarray]:
    """Compute requested patch descriptors sharing sorted buffers for high throughput."""
    req = set(descriptors)
    out: dict[str, np.ndarray] = {}
    rows = np.arange(b.shape[0])

    s = np.sort(b, axis=1)
    valid = ~np.isnan(s)
    counts = valid.sum(axis=1)
    counts_safe = np.maximum(counts, 1)
    last_idx = np.maximum(counts - 1, 0)

    vmin = s[:, 0]
    vmax = s[rows, last_idx]

    if "min" in req:
        out["min"] = vmin
    if "max" in req:
        out["max"] = vmax
    if "range" in req:
        out["range"] = vmax - vmin

    if "mean" in req or "std" in req:
        sum_v = np.nansum(b, axis=1)
        mean_v = sum_v / counts_safe
        if "mean" in req:
            out["mean"] = mean_v
        if "std" in req:
            sum_sq = np.nansum((b - mean_v[:, None]) ** 2, axis=1)
            out["std"] = np.sqrt(sum_sq / counts_safe)

    if "median" in req:
        idx_50 = np.clip(np.round(0.50 * (counts - 1)).astype(int), 0, counts - 1)
        out["median"] = s[rows, idx_50]

    if "iqr" in req:
        idx_25 = np.clip(np.round(0.25 * (counts - 1)).astype(int), 0, counts - 1)
        idx_75 = np.clip(np.round(0.75 * (counts - 1)).astype(int), 0, counts - 1)
        out["iqr"] = s[rows, idx_75] - s[rows, idx_25]

    if "mode" in req:
        out["mode"] = _nan_mode(b)

    if "entropy" in req:
        out["entropy"] = _nan_entropy(b)

    return out


def extract_patches(
    volume: np.ndarray,
    patch_size: int | tuple[int, int, int] = 5,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    mask: np.ndarray | None = None,
    padding_value: float = -1024.0,
    descriptors: Sequence[str] = ("mean", "std", "entropy"),
    exclude_blank: bool = True,
    blank_value: float | None = None,
    hu_window: tuple[float, float] | None = None,
    normalise_coords: bool = False,
) -> PatchCollection:
    """Extract spatial patch centroids in physical mm and local scalar descriptors.

    Parameters
    ----------
    volume : np.ndarray
        3-D input CT volume of shape (D, H, W).
    patch_size : int or tuple[int, int, int], default=5
        Patch size in voxels. A scalar produces cubic p^3 patches.
    spacing : Sequence[float], default=(1.0, 1.0, 1.0)
        Voxel spacing (sz, sy, sx) in millimeters.
    mask : np.ndarray or None, optional
        Binary ROI mask of shape (D, H, W). When provided, only patches containing
        at least one in-mask voxel are retained, and patch statistics are computed
        strictly over in-mask voxels to avoid background tissue/air contamination.
    padding_value : float, default=-1024.0
        Value used for symmetric edge padding.
    descriptors : Sequence[str], default=('mean', 'std', 'entropy')
        Scalar descriptors to compute per patch. Available options:
        'mean', 'median', 'mode', 'std', 'iqr', 'entropy', 'range', 'min', 'max'.
    exclude_blank : bool, default=True
        If True and mask is None, exclude patches where all voxels equal blank_value.
    blank_value : float or None, optional
        Value marking background when mask is None. Defaults to padding_value.
    hu_window : tuple[float, float] or None, optional
        Optional (min_hu, max_hu) range clipping for intensity summarization.
    normalise_coords : bool, default=False
        If True, z-score normalize the 3-D physical coordinates per ROI.

    Returns
    -------
    PatchCollection
        Dataclass containing centroids (mm), descriptor arrays, and metadata.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3-D volume, got shape {volume.shape}")
    if mask is not None and mask.shape != volume.shape:
        raise ValueError(f"Volume shape {volume.shape} and mask shape {mask.shape} differ")

    pz, py, px = _as_triple(patch_size)
    vol = volume.astype(np.float64, copy=False)
    padded_vol, left_pad = _pad_to_multiple(vol, (pz, py, px), padding_value)

    d, h, w = padded_vol.shape
    nz, ny, nx = d // pz, h // py, w // px
    n_total = nz * ny * nx

    blocks_v = (
        padded_vol.reshape(nz, pz, ny, py, nx, px)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(n_total, pz * py * px)
    )

    if mask is not None:
        mask_arr = (mask > 0).astype(np.uint8, copy=False)
        padded_m, _ = _pad_to_multiple(mask_arr, (pz, py, px), 0)
        blocks_m = (
            padded_m.reshape(nz, pz, ny, py, nx, px)
            .transpose(0, 2, 4, 1, 3, 5)
            .reshape(n_total, pz * py * px)
        )
        valid = blocks_m > 0
        keep = valid.any(axis=1)
    else:
        if blank_value is None:
            blank_value = padding_value
        if exclude_blank:
            keep = ~np.all(blocks_v == blank_value, axis=1)
        else:
            keep = np.ones(n_total, dtype=bool)
        valid = np.ones_like(blocks_v, dtype=bool)

    keep_idx = np.flatnonzero(keep)
    n_kept = len(keep_idx)

    if n_kept == 0:
        return PatchCollection(
            centroids=np.zeros((0, 3), dtype=np.float64),
            values={k: np.zeros(0, dtype=np.float64) for k in descriptors},
            n_voxels=np.zeros(0, dtype=np.int64),
            info={
                "n_patches_total": n_total,
                "n_kept": 0,
                "sparsity": 0.0,
                "patch_size": (pz, py, px),
                "spacing": tuple(spacing),
            },
        )

    iz = (keep_idx // (ny * nx)) * pz + (pz // 2)
    iy = ((keep_idx // nx) % ny) * py + (py // 2)
    ix = (keep_idx % nx) * px + (px // 2)
    centres_vox = np.stack([iz, iy, ix], axis=1)

    # Physical coordinates in millimeters
    centres_orig = centres_vox - left_pad[None, :]
    centres_mm = centres_orig * np.asarray(spacing, dtype=np.float64)[None, :]

    if normalise_coords:
        mu = centres_mm.mean(axis=0, keepdims=True)
        sd = centres_mm.std(axis=0, keepdims=True)
        centres_mm = (centres_mm - mu) / np.where(sd > 0, sd, 1.0)

    v_k = blocks_v[keep]
    valid_k = valid[keep]

    if hu_window is not None:
        lo, hi = float(hu_window[0]), float(hu_window[1])
        in_win = valid_k & (v_k >= lo) & (v_k <= hi)
        empty = ~in_win.any(axis=1)
        in_win[empty] = valid_k[empty]
        valid_k = in_win

    b_masked = np.where(valid_k, v_k, np.nan)
    n_voxels = valid_k.sum(axis=1)

    values = _compute_patch_descriptors(b_masked, descriptors)

    info = {
        "n_patches_total": n_total,
        "n_kept": n_kept,
        "sparsity": n_kept / max(n_total, 1),
        "patch_size": (pz, py, px),
        "spacing": tuple(spacing),
        "extent_mm": (centres_mm.max(axis=0) - centres_mm.min(axis=0)).tolist() if n_kept > 0 else [0, 0, 0],
    }

    return PatchCollection(
        centroids=centres_mm,
        values=values,
        n_voxels=n_voxels,
        info=info,
    )
