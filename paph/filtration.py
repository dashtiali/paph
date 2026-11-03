"""
Filtration and persistent homology engine for PAPH.

This module provides the decoupled topological engine:
    Space builds the complex; intensity orders the filtration.

It provides:
- ReusableComplex: constructs a 3-D Delaunay/Alpha triangulation once on physical
  patch centroids, enabling fast lower-star re-filtrations across multiple intensity
  descriptors and pure spatial alpha filtrations.
- descriptor_weights: scales scalar intensity descriptors onto the physical spatial scale
  for weighted Alpha (power distance) filtrations.
- Functional APIs: compute_alpha_barcodes, compute_lower_star_barcodes,
  and compute_weighted_alpha_barcodes.
"""

from __future__ import annotations

import numpy as np
from typing import Sequence


def _require_gudhi():
    try:
        import gudhi
    except ImportError as exc:
        raise ImportError(
            "gudhi is required for simplicial complex and persistent homology computation. "
            "Install with `pip install gudhi`."
        ) from exc
    return gudhi


def drop_infinite(bars: np.ndarray) -> np.ndarray:
    """Drop infinite persistence intervals and ensure 2D float array.

    Parameters
    ----------
    bars : array-like
        Persistence intervals with shape (N, 2) or empty.

    Returns
    -------
    np.ndarray
        Filtered finite intervals with shape (M, 2).
    """
    bars = np.asarray(bars, dtype=np.float64).reshape(-1, 2)
    if bars.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return bars[~np.isinf(bars).any(axis=1)]


def descriptor_weights(
    points_mm: np.ndarray,
    values: np.ndarray,
    lam: float = 1.0,
) -> np.ndarray:
    """Map scalar patch descriptors to weighted-alpha power filtration weights.

    Weights represent squared radii and must be on the scale of physical squared
    inter-point distances. Raw intensities (e.g. HU) are robustly z-scored
    (median / IQR) and scaled by the median squared nearest-neighbour distance.

    Parameters
    ----------
    points_mm : (n, 3) array
        Patch centroids in physical mm.
    values : (n,) array
        Scalar patch descriptors (e.g. mean, median HU).
    lam : float, default=1.0
        Dimensionless coupling strength. lam=0 recovers the unweighted alpha complex.

    Returns
    -------
    weights : (n,) np.ndarray
        Dimensionless squared radii weights for each point.
    """
    from scipy.spatial import cKDTree

    s = np.asarray(values, dtype=np.float64).ravel()
    pts = np.asarray(points_mm, dtype=np.float64)
    n = pts.shape[0]

    if n < 2 or abs(lam) < 1e-12:
        return np.zeros(n, dtype=np.float64)

    med = float(np.median(s))
    q75, q25 = np.percentile(s, [75, 25])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale <= 0:
        scale = float(s.std()) or 1.0
    z = (s - med) / scale

    d_nn, _ = cKDTree(pts).query(pts, k=2)
    r2 = float(np.median(d_nn[:, 1]) ** 2)
    if not np.isfinite(r2) or r2 <= 0:
        return np.zeros(n, dtype=np.float64)

    weights = lam * z * r2
    return np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)


def _to_affine_hull(points: np.ndarray) -> tuple[np.ndarray, int]:
    """Project points onto their affine hull to preserve isometry when degenerate."""
    P = np.asarray(points, dtype=np.float64)
    C = P - P.mean(axis=0)
    if C.shape[0] <= 1:
        return C[:, :0], 0
    _, S, Vt = np.linalg.svd(C, full_matrices=False)
    tol = max(C.shape) * np.finfo(np.float64).eps * (S[0] if S.size else 0.0)
    k = int((S > max(tol, 1e-12)).sum())
    if k == 0:
        return C[:, :0], 0
    return C @ Vt[:k].T, k


def _h0_from_line(x: np.ndarray) -> np.ndarray:
    """Exact H0 for 1-D point sets under alpha filtration."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    if x.size < 2:
        return np.zeros((0, 2), dtype=np.float64)
    gaps = np.diff(x)
    return np.column_stack([np.zeros(gaps.size), (gaps / 2.0) ** 2])


class ReusableComplex:
    """A 3-D Delaunay/Alpha simplicial complex on patch centres, re-filterable many times.

    Constructs the 3-D Delaunay triangulation once in physical space. Simplices
    are cached by dimension for fast vectorized lower-star re-filtrations.

    Parameters
    ----------
    points : (n, 3) array-like
        Patch centres in physical mm coordinates.
    max_dimension : int, default=2
        Highest homology dimension to compute (0..max_dimension).
    """

    def __init__(self, points: np.ndarray, max_dimension: int = 2):
        gudhi = _require_gudhi()
        pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"expected (n, 3) points, got {pts.shape}")

        if not np.isfinite(pts).all():
            raise ValueError("point coordinates must be finite (no NaNs or infs).")

        self.points = pts
        self.n_points = int(pts.shape[0])
        self.max_dimension = int(max_dimension)

        if self.n_points == 0:
            self._st_alpha = None
            self.n_simplices = 0
            self._batches = []
            self.complex_dimension = -1
            return

        # Build Alpha complex
        try:
            self._st_alpha = gudhi.AlphaComplex(points=pts).create_simplex_tree()
            self.complex_dimension = 3
        except Exception:
            # Degenerate point set (collinear or coplanar)
            eff, hull_dim = _to_affine_hull(pts)
            if hull_dim >= 2:
                self._st_alpha = gudhi.AlphaComplex(points=eff).create_simplex_tree()
                self.complex_dimension = hull_dim
            else:
                self._st_alpha = None
                self.complex_dimension = hull_dim
                self.n_simplices = self.n_points
                self._batches = []
                return

        self.n_simplices = int(self._st_alpha.num_simplices())

        # Group simplices by dimension once as (d+1, n_d) int32 arrays
        by_dim: dict[int, list[list[int]]] = {0: [], 1: [], 2: [], 3: []}
        for simplex, _ in self._st_alpha.get_simplices():
            d = len(simplex) - 1
            if d in by_dim:
                by_dim[d].append(simplex)
            else:
                by_dim.setdefault(d, []).append(simplex)

        self._batches = [
            (d, np.ascontiguousarray(np.asarray(by_dim[d], dtype=np.int32).T))
            for d in sorted(by_dim)
            if by_dim[d]
        ]
        self._alpha_values = None

    def simplices_by_dimension(self) -> list[tuple[int, np.ndarray]]:
        """Return cached simplices by dimension [(dim, (dim+1, n_d) int32 array)]."""
        return [(d, arr.copy()) for d, arr in self._batches]

    def alpha_values_by_dimension(self) -> list[tuple[int, np.ndarray]]:
        """Return alpha filtration values aligned with simplices_by_dimension."""
        if self._st_alpha is None:
            return []
        if self._alpha_values is None:
            alpha_by_dim: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
            for simplex, filt in self._st_alpha.get_simplices():
                d = len(simplex) - 1
                if d in alpha_by_dim:
                    alpha_by_dim[d].append(filt)
                else:
                    alpha_by_dim.setdefault(d, []).append(filt)
            self._alpha_values = [
                (d, np.asarray(alpha_by_dim[d], dtype=np.float64))
                for d in sorted(alpha_by_dim)
                if alpha_by_dim[d]
            ]
        return [(d, v.copy()) for d, v in self._alpha_values]

    def lower_star_values_by_dimension(
        self, vertex_values: np.ndarray
    ) -> list[tuple[int, np.ndarray]]:
        """Compute simplex filtration values f(sigma) = max_{v in sigma} f(v)."""
        v = np.asarray(vertex_values, dtype=np.float64)
        out = []
        for d, arr in self._batches:
            if d == 0:
                out.append((0, v[arr[0]].copy()))
            elif d == 1:
                out.append((1, np.maximum(v[arr[0]], v[arr[1]])))
            elif d == 2:
                out.append(
                    (2, np.maximum(np.maximum(v[arr[0]], v[arr[1]]), v[arr[2]]))
                )
            else:
                out.append((d, np.max(v[arr], axis=0)))
        return out

    def _intervals(self, st) -> list[np.ndarray]:
        """Extract finite persistence intervals up to max_dimension."""
        out = []
        for d in range(self.max_dimension + 1):
            if d > self.complex_dimension or st is None:
                out.append(np.zeros((0, 2), dtype=np.float64))
                continue
            out.append(drop_infinite(st.persistence_intervals_in_dimension(d)))
        return out

    def alpha_barcodes(self) -> list[np.ndarray]:
        """Barcodes of pure geometric (alpha) filtration across H0, H1, H2."""
        if self.n_points == 0:
            return [np.zeros((0, 2), dtype=np.float64) for _ in range(self.max_dimension + 1)]
        if self._st_alpha is None:
            # Fallback for 1-D collinear/coplanar sets
            eff, hull_dim = _to_affine_hull(self.points)
            bars = [_h0_from_line(eff[:, 0] if hull_dim == 1 else np.zeros(self.n_points))]
            bars += [np.zeros((0, 2), dtype=np.float64) for _ in range(self.max_dimension)]
            return bars

        self._st_alpha.compute_persistence()
        return self._intervals(self._st_alpha)

    def lower_star_barcodes(self, vertex_values: np.ndarray) -> list[np.ndarray]:
        """Barcodes of lower-star filtration induced by scalar vertex values."""
        gudhi = _require_gudhi()
        v = np.ascontiguousarray(np.asarray(vertex_values, dtype=np.float64).ravel())
        if v.shape[0] != self.n_points:
            raise ValueError(
                f"expected {self.n_points} vertex values, got {v.shape[0]}"
            )

        if self.n_points == 0:
            return [np.zeros((0, 2), dtype=np.float64) for _ in range(self.max_dimension + 1)]

        if not self._batches:
            return [np.zeros((0, 2), dtype=np.float64) for _ in range(self.max_dimension + 1)]

        st = gudhi.SimplexTree()
        for d, arr in self._batches:
            if d == 0:
                filt = np.ascontiguousarray(v[arr[0]], dtype=np.float64)
            elif d == 1:
                filt = np.ascontiguousarray(
                    np.maximum(v[arr[0]], v[arr[1]]), dtype=np.float64
                )
            elif d == 2:
                filt = np.ascontiguousarray(
                    np.maximum(np.maximum(v[arr[0]], v[arr[1]]), v[arr[2]]),
                    dtype=np.float64,
                )
            else:
                filt = np.ascontiguousarray(np.max(v[arr], axis=0), dtype=np.float64)
            st.insert_batch(arr, filt)

        st.compute_persistence()
        return self._intervals(st)

    def weighted_alpha_barcodes(
        self,
        vertex_values: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        lam: float = 1.0,
    ) -> list[np.ndarray]:
        """Barcodes of weighted-alpha power filtration.

        Parameters
        ----------
        vertex_values : (n,) array, optional
            Patch descriptor values used to compute weights if `weights` is None.
        weights : (n,) array, optional
            Precomputed weights. If None, computed from `vertex_values` via descriptor_weights.
        lam : float, default=1.0
            Coupling strength for descriptor_weights.

        Returns
        -------
        list of np.ndarray
            Persistence diagrams for H0..H_max_dimension.
        """
        gudhi = _require_gudhi()
        if self.n_points == 0:
            return [np.zeros((0, 2), dtype=np.float64) for _ in range(self.max_dimension + 1)]

        if weights is None:
            if vertex_values is None:
                raise ValueError("Either vertex_values or weights must be provided.")
            w = descriptor_weights(self.points, vertex_values, lam=lam)
        else:
            w = np.asarray(weights, dtype=np.float64)

        if not np.isfinite(w).all():
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

        pts = np.ascontiguousarray(self.points, dtype=np.float64)
        try:
            st_w = gudhi.AlphaComplex(
                points=pts, weights=w.tolist()
            ).create_simplex_tree()
            st_w.compute_persistence()
            return [
                drop_infinite(st_w.persistence_intervals_in_dimension(d))
                for d in range(self.max_dimension + 1)
            ]
        except Exception:
            eff, hull_dim = _to_affine_hull(pts)
            if hull_dim >= 2:
                st_w = gudhi.AlphaComplex(
                    points=eff, weights=w.tolist()
                ).create_simplex_tree()
                st_w.compute_persistence()
                return [
                    drop_infinite(st_w.persistence_intervals_in_dimension(d))
                    for d in range(self.max_dimension + 1)
                ]
            else:
                bars = [_h0_from_line(eff[:, 0] if hull_dim == 1 else np.zeros(self.n_points))]
                bars += [np.zeros((0, 2), dtype=np.float64) for _ in range(self.max_dimension)]
                return bars


def compute_alpha_barcodes(
    points: np.ndarray, max_dimension: int = 2
) -> list[np.ndarray]:
    """Compute pure geometric Alpha complex barcodes on 3-D patch centroids."""
    rc = ReusableComplex(points, max_dimension=max_dimension)
    return rc.alpha_barcodes()


def compute_lower_star_barcodes(
    points: np.ndarray,
    vertex_values: np.ndarray,
    max_dimension: int = 2,
) -> list[np.ndarray]:
    """Compute lower-star persistence barcodes for a scalar patch descriptor."""
    rc = ReusableComplex(points, max_dimension=max_dimension)
    return rc.lower_star_barcodes(vertex_values)


def compute_weighted_alpha_barcodes(
    points: np.ndarray,
    vertex_values: np.ndarray,
    lam: float = 1.0,
    max_dimension: int = 2,
) -> list[np.ndarray]:
    """Compute weighted alpha power filtration barcodes for patch descriptors."""
    rc = ReusableComplex(points, max_dimension=max_dimension)
    return rc.weighted_alpha_barcodes(vertex_values=vertex_values, lam=lam)
