"""
High-level Scikit-Learn API for Patch-Aware Persistent Homology (PAPH).

Provides `PAPHExtractor`, a transformer compatible with scikit-learn pipelines:
    volume(s) -> topological feature matrix (n_samples, n_features).
"""

from __future__ import annotations

from typing import Sequence, Any
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .core import extract_patches, PatchCollection
from .filtration import ReusableComplex
from .vectorization import persistence_statistics, feature_names, PERS_STAT_NAMES
from .parameters import ALL_DESCRIPTORS


class PAPHExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn compliant transformer for Patch-Aware Persistent Homology (PAPH).

    Extracts multi-scale patch centroids and intensity descriptors from 3-D CT volumes
    and computes persistent homology statistics using lower-star or weighted alpha filtrations.

    Parameters
    ----------
    patch_size : int or tuple of (int, int, int), default=4
        Patch edge lengths in voxels (pz, py, px) or isotropic edge length.
    spacing : tuple of (float, float, float), default=(1.0, 1.0, 1.0)
        Voxel spacing in mm (sz, sy, sx).
    descriptors : Sequence[str] or 'all', default=('mean', 'std')
        Patch intensity descriptors to re-filter. Supported: 'mean', 'median',
        'mode', 'std', 'iqr', 'entropy', 'range', 'min', 'max'.
        If 'all', uses all 9 descriptors.
    include_geometry : bool, default=True
        Whether to include pure geometric spatial barcodes (Alpha complex on centroids).
    filtration_method : {'lowerstar', 'walpha'}, default='lowerstar'
        Method for coupling intensity to the geometric skeleton:
        - 'lowerstar': sublevel lower-star filtration (PAPH-LS, fast & multi-descriptor).
        - 'walpha': power distance weighted alpha complex (PAPH-Walpha).
    weight_lambda : float, default=1.0
        Coupling parameter for 'walpha' filtration. lam=0 recovers unweighted alpha.
    max_dimension : int, default=2
        Highest homology dimension to compute (0..max_dimension).
    padding_value : float, default=-1024.0
        Background/air padding value for boundary patches.
    mask_descriptors : bool, default=True
        If True and mask is provided, patch descriptors are computed strictly over
        in-mask voxels, ignoring background air/padding.
    hu_window : tuple of (float, float) or None, default=None
        Optional (min_hu, max_hu) intensity window clipping before descriptor computation.
    as_dataframe : bool, default=False
        If True, `transform` returns a pandas.DataFrame with structured column names:
        `{descriptor}|H{dim}|{statistic}`.
    n_jobs : int, default=1
        Number of parallel jobs for batch volume processing (-1 uses all cores).
    """

    def __init__(
        self,
        patch_size: int | tuple[int, int, int] = 4,
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        descriptors: Sequence[str] | str = ("mean", "std"),
        include_geometry: bool = True,
        filtration_method: str = "lowerstar",
        weight_lambda: float = 1.0,
        max_dimension: int = 2,
        padding_value: float = -1024.0,
        mask_descriptors: bool = True,
        hu_window: tuple[float, float] | None = None,
        as_dataframe: bool = False,
        n_jobs: int = 1,
    ):
        self.patch_size = patch_size
        self.spacing = spacing
        self.descriptors = descriptors
        self.include_geometry = include_geometry
        self.filtration_method = filtration_method
        self.weight_lambda = weight_lambda
        self.max_dimension = max_dimension
        self.padding_value = padding_value
        self.mask_descriptors = mask_descriptors
        self.hu_window = hu_window
        self.as_dataframe = as_dataframe
        self.n_jobs = n_jobs

    @property
    def resolved_descriptors_(self) -> list[str]:
        """List of active descriptor names."""
        if isinstance(self.descriptors, str):
            if self.descriptors.lower() == "all":
                return list(ALL_DESCRIPTORS)
            return [self.descriptors.lower()]
        return [str(d).lower() for d in self.descriptors]

    @property
    def blocks_(self) -> list[str]:
        """Ordered list of filtration block names."""
        blks = []
        if bool(self.include_geometry):
            blks.append("alpha")
        blks.extend(self.resolved_descriptors_)
        return blks

    @property
    def n_features_out_(self) -> int:
        """Total number of output features."""
        return len(self.blocks_) * (int(self.max_dimension) + 1) * len(PERS_STAT_NAMES)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Get output feature names for transformation.

        Returns
        -------
        feature_names_out : ndarray of str objects
            Transformed feature names formatted as `{block}|H{dim}|{statistic}`.
        """
        names = feature_names(self.blocks_, max_dimension=int(self.max_dimension))
        return np.asarray(names, dtype=object)

    @property
    def feature_names_(self) -> list[str]:
        """List of feature names matching columns."""
        return feature_names(self.blocks_, max_dimension=int(self.max_dimension))

    def fit(self, X=None, y=None):
        """Fit transformer (stateless).

        Parameters
        ----------
        X : ignored
        y : ignored

        Returns
        -------
        self : PAPHExtractor
        """
        return self

    def _extract_single(
        self, volume: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Extract 1D feature vector for a single 3D volume."""
        n_out = self.n_features_out_
        zeros = np.zeros(n_out, dtype=np.float64)

        if volume is None or volume.ndim != 3 or volume.size == 0:
            return zeros

        active_mask = mask if bool(self.mask_descriptors) else None
        max_dim = int(self.max_dimension)
        spacing = tuple(float(s) for s in self.spacing)
        method = str(self.filtration_method).lower()
        lam = float(self.weight_lambda)

        # Extract patches
        try:
            patches = extract_patches(
                volume=volume,
                patch_size=self.patch_size,
                spacing=spacing,
                mask=active_mask,
                padding_value=float(self.padding_value),
                descriptors=self.resolved_descriptors_,
                hu_window=self.hu_window,
            )
        except Exception:
            return zeros

        if len(patches) == 0:
            return zeros

        # Build reusable complex
        try:
            cx = ReusableComplex(patches.centroids, max_dimension=max_dim)
        except Exception:
            return zeros

        # Compute barcodes for each block
        blocks: list[np.ndarray] = []

        if bool(self.include_geometry):
            for bars in cx.alpha_barcodes():
                blocks.append(persistence_statistics(bars))

        for name in self.resolved_descriptors_:
            vals = patches.values.get(name)
            if vals is None or vals.size == 0:
                blocks.extend(
                    [np.zeros(len(PERS_STAT_NAMES), dtype=np.float64)]
                    * (max_dim + 1)
                )
                continue

            if method == "lowerstar":
                for bars in cx.lower_star_barcodes(vals):
                    blocks.append(persistence_statistics(bars))
            elif method == "walpha":
                for bars in cx.weighted_alpha_barcodes(
                    vertex_values=vals, lam=lam
                ):
                    blocks.append(persistence_statistics(bars))
            else:
                raise ValueError(
                    f"Unsupported filtration_method '{method}'. Use 'lowerstar' or 'walpha'."
                )

        if not blocks:
            return zeros

        feats = np.concatenate(blocks)
        if feats.size != n_out:
            out = np.zeros(n_out, dtype=np.float64)
            copy_len = min(feats.size, n_out)
            out[:copy_len] = feats[:copy_len]
            feats = out

        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    def transform(
        self,
        X: Any,
        masks: Sequence[np.ndarray | None] | None = None,
    ) -> np.ndarray | Any:
        """Transform 3-D CT volume(s) into persistent homology feature vectors.

        Parameters
        ----------
        X : 3D np.ndarray, list of 3D np.ndarray, or list of (volume, mask) tuples
            Input CT volume data.
        masks : list of 3D np.ndarray or None, optional
            Corresponding binary segmentation masks for each volume.

        Returns
        -------
        features : np.ndarray of shape (n_samples, n_features) or pandas.DataFrame
            Fixed-dimensional topological feature matrix.
        """
        as_df = bool(self.as_dataframe)

        # Case 1: single 3D array
        if isinstance(X, np.ndarray) and X.ndim == 3:
            mask = masks if isinstance(masks, np.ndarray) else None
            vec = self._extract_single(X, mask=mask)
            if as_df:
                import pandas as pd
                return pd.DataFrame([vec], columns=self.get_feature_names_out())
            return vec.reshape(1, -1)

        # Case 2: Sequence of items
        items = list(X)
        n_samples = len(items)
        if n_samples == 0:
            out = np.zeros((0, self.n_features_out_), dtype=np.float64)
            if as_df:
                import pandas as pd
                return pd.DataFrame(out, columns=self.get_feature_names_out())
            return out

        # Check if items are (volume, mask) tuples
        first = items[0]
        if isinstance(first, (tuple, list)) and len(first) == 2:
            vols = [item[0] for item in items]
            msks = [item[1] for item in items]
        else:
            vols = items
            if masks is None:
                msks = [None] * n_samples
            else:
                msks = list(masks)
                if len(msks) != n_samples:
                    raise ValueError(
                        f"Number of masks ({len(msks)}) does not match number of volumes ({n_samples})."
                    )

        # Extraction worker
        n_j = int(self.n_jobs)
        if n_j != 1 and n_samples > 1:
            from joblib import Parallel, delayed

            results = Parallel(n_jobs=n_j)(
                delayed(self._extract_single)(vols[i], msks[i])
                for i in range(n_samples)
            )
            matrix = np.vstack(results)
        else:
            matrix = np.vstack([
                self._extract_single(vols[i], msks[i]) for i in range(n_samples)
            ])

        if as_df:
            import pandas as pd
            return pd.DataFrame(matrix, columns=self.get_feature_names_out())
        return matrix
