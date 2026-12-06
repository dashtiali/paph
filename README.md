![PAPH](assets/images/paph.png)

# PAPH: Patch-Aware Persistent Homology for Volumetric Computed Tomography

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![TDA: GUDHI](https://img.shields.io/badge/TDA-GUDHI%20%E2%89%A5%203.7-green.svg)](https://gudhi.inria.fr/)

**PAPH** (*Patch-Aware Persistent Homology*) is a Python package for extracting topological features from 3-D volumetric Computed Tomography (CT) images.

---

## Method Overview

Rather than concatenating spatial coordinates and intensity values into a joint point cloud, PAPH separates geometric structure from intensity filtrations:

1. **Spatial Complex:** A 3-D Delaunay triangulation is constructed on physical patch centroids $\mathbf{c}_i = (z_i \cdot s_z, y_i \cdot s_y, x_i \cdot s_x)$ in $\mathbb{R}^3$.
2. **Intensity Filtrations:** Scalar intensity descriptors (mean, standard deviation, entropy, etc.) induce lower-star sublevel filtrations ($f(\sigma) = \max_{v \in \sigma} f(v)$) or power distance (weighted alpha) filtrations on the pre-built 3-D triangulation.
3. **Efficiency:** Evaluating multiple intensity descriptors on a shared simplicial complex operates in $\mathcal{O}(k \cdot n)$ time without reconstructing the underlying triangulation.

---

## Features

- **Anisotropic Voxel Support:** Maps physical millimeter dimensions to voxel grids $(p_z, p_y, p_x)$ to account for non-isotropic CT slice thicknesses.
- **Mask-Aware Patch Summarization:** Calculates intensity statistics strictly over in-mask voxels, avoiding background padding (-1024 HU) artifacts at boundaries.
- **Reusable Complex Engine:** Computes pure geometric Alpha barcodes and sublevel lower-star or weighted alpha re-filtrations with affine-hull projection guards for degenerate point sets.
- **Persistence Statistics:** Computes 38 summary statistics per homology dimension ($H_0, H_1, H_2$), yielding 114 features per filtration block (Births, Deaths, Midpoints, Lifespans, Count, and Entropy).
- **Scikit-Learn API:** `PAPHExtractor` integrates with standard `sklearn.pipeline.Pipeline` and cross-validation workflows.

---

## Installation

```bash
pip install git+https://github.com/dashtiali/paph.git
```

### Dependencies
- Python >= 3.9
- `numpy >= 1.20.0`
- `scipy >= 1.7.0`
- `scikit-learn >= 1.0.0`
- `gudhi >= 3.7.0`
- `pandas >= 1.4.0`

---

## Quickstart

### Scikit-Learn Pipeline

```python
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from paph import PAPHExtractor

# 1. Initialize extractor
extractor = PAPHExtractor(
    patch_size=4,
    spacing=(1.5, 0.8, 0.8),          # (sz, sy, sx) in mm
    descriptors=['mean', 'std'],      # Intensity descriptors
    include_geometry=True,             # Geometric Alpha barcodes
    filtration_method='lowerstar',     # 'lowerstar' or 'walpha'
    as_dataframe=True,
)

# 2. Assemble pipeline
pipeline = Pipeline([
    ('paph', extractor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# 3. Fit and predict on 3-D volumes with optional ROI masks
# pipeline.fit(list(zip(volumes, masks)), y_train)
# preds = pipeline.predict(list(zip(test_volumes, test_masks)))
```

---

## Modular Workflow

```python
import numpy as np
from paph import extract_patches, ReusableComplex, assemble_feature_matrix

# Simulated CT volume and segmentation mask
volume = np.random.normal(30, 40, size=(32, 64, 64)).astype(np.float32)
mask = np.zeros_like(volume, dtype=np.uint8)
mask[8:24, 16:48, 16:48] = 1

# 1. Extract physical patches
patches = extract_patches(
    volume=volume,
    patch_size=5,
    spacing=(2.5, 0.75, 0.75),       # CT voxel spacing (mm)
    mask=mask,
    descriptors=['mean', 'std', 'entropy'],
    hu_window=(-100.0, 200.0),        # Soft-tissue HU window
)

# 2. Build 3-D Delaunay triangulation on patch centroids
cx = ReusableComplex(patches.centroids, max_dimension=2)

# 3. Compute persistence diagrams across descriptors
diagram_dict = {
    'alpha': cx.alpha_barcodes(),
    'mean': cx.lower_star_barcodes(patches.values['mean']),
    'std': cx.lower_star_barcodes(patches.values['std']),
    'entropy': cx.lower_star_barcodes(patches.values['entropy']),
}

# 4. Vectorize into labeled DataFrame: {block}|H{dim}|{statistic}
df_features = assemble_feature_matrix(diagram_dict, max_dimension=2, as_dataframe=True)
print(f"Extracted {df_features.shape[1]} features across H0, H1, H2.")
```

---

## Citation

If you use PAPH in your research, please cite:

```bibtex
@article{ali2026paph,
  title={Patch-Aware Persistent Homology for Volumetric Computed Tomography},
  author={Ali, Dashti and others},
  journal={IEEE Transactions on Medical Imaging},
  year={2026},
  note={Manuscript submitted for publication}
}
```

## License

Distributed under the MIT License. See `LICENSE` for details.

**Author:** Dashti Ali
