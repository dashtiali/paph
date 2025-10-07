![OpenMind](assets/images/patch_based_tda.png)

![Patch-TDA](https://img.shields.io/badge/Repository-Patch%20Based%20TDA-blue)

# Patch-TDA (Patch-Based TDA) Package

A Python package for patch-based persistent homology computation of volumetric data.

## Features

- Generate point clouds from 2D or 3D images
- Compute persistent homology using:
  - Alpha complex filtration
  - Vietoris-Rips complex filtration
- Support for multiple homology dimensions (0, 1, 2)

## Installation

You can install the package via PyPI:

```bash
pip install patch-tda
```

Or install the latest development version directly from GitHub:
```bash
pip install git+https://github.com/dashtiali/patch-tda.git
```

## Usage

```python
import numpy as np
from patchtda import generate_point_cloud, compute_ph

# Create a sample volumetric data
image_data = np.random.rand(9, 9, 9)

# Generate a sample point cloud
point_cloud = generate_point_cloud(
              image_data, method='stats',
              stats=['mean', 'median', 'mode'],
              patch_size=3
            )

# Compute persistent homology
dgms = compute_ph(
    point_cloud,
    filtration_method='alpha',
    max_dimension=2
)
```

## Requirements

- Python ≥ 3.8
- NumPy ≥ 1.20.0
- SciPy ≥ 1.7.0
- scikit-learn ≥ 0.24.0
- GUDHI ≥ 3.7.0


## License

This project is licensed under the MIT License - see the LICENSE file for details.
