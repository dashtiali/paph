"""
PAPH: Patch-Aware Persistent Homology for Volumetric Computed Tomography
"""

__version__ = "0.2.0"
__author__ = "Dashti Ali"

from .parameters import (
    ALL_DESCRIPTORS,
    StatisticalMeasures,
    FiltrationMethod,
    HomologyDimension,
)
from .core import (
    PatchCollection,
    extract_patches,
    patch_mm_to_voxels,
)
from .filtration import (
    ReusableComplex,
    drop_infinite,
    descriptor_weights,
    compute_alpha_barcodes,
    compute_lower_star_barcodes,
    compute_weighted_alpha_barcodes,
)
from .vectorization import (
    PERS_STAT_NAMES,
    persistence_statistics,
    vectorize_diagrams,
    feature_names,
    assemble_feature_matrix,
    betti_curve,
    persistence_landscape_summary,
)
from .extractor import PAPHExtractor

__all__ = [
    "__version__",
    "__author__",
    "ALL_DESCRIPTORS",
    "StatisticalMeasures",
    "FiltrationMethod",
    "HomologyDimension",
    "PatchCollection",
    "extract_patches",
    "patch_mm_to_voxels",
    "ReusableComplex",
    "drop_infinite",
    "descriptor_weights",
    "compute_alpha_barcodes",
    "compute_lower_star_barcodes",
    "compute_weighted_alpha_barcodes",
    "PERS_STAT_NAMES",
    "persistence_statistics",
    "vectorize_diagrams",
    "feature_names",
    "assemble_feature_matrix",
    "betti_curve",
    "persistence_landscape_summary",
    "PAPHExtractor",
]
