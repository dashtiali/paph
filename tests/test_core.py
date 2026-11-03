"""Unit tests for paph.core (patch extraction and physical coordinate mapping)."""

import unittest
import numpy as np

import paph
from paph.core import (
    patch_mm_to_voxels,
    extract_patches,
    PatchCollection,
)


class TestCore(unittest.TestCase):
    def test_patch_mm_to_voxels(self):
        # Isotropic spacing
        p = patch_mm_to_voxels(5.0, (1.0, 1.0, 1.0))
        self.assertEqual(p, (5, 5, 5))

        # Anisotropic CT spacing (e.g. 2.5 mm slice thickness, 0.8 mm in-plane)
        p = patch_mm_to_voxels(5.0, (2.5, 0.8, 0.8))
        self.assertEqual(p[0], 2)
        self.assertEqual(p[1], 6)
        self.assertEqual(p[2], 6)

    def test_patch_collection(self):
        centroids = np.zeros((10, 3))
        values = {"mean": np.zeros(10)}
        n_voxels = np.full(10, 27)
        info = {"n_kept": 10}

        pc = PatchCollection(centroids, values, n_voxels, info)
        self.assertEqual(len(pc), 10)

    def test_extract_patches_basic(self):
        rng = np.random.RandomState(42)
        vol = rng.normal(0, 50, size=(20, 24, 24)).astype(np.float32)

        pc = extract_patches(
            volume=vol,
            patch_size=4,
            spacing=(1.5, 1.0, 1.0),
            descriptors=["mean", "std", "entropy"],
        )

        self.assertGreater(len(pc), 0)
        self.assertEqual(pc.centroids.shape[1], 3)
        self.assertIn("mean", pc.values)
        self.assertIn("std", pc.values)
        self.assertIn("entropy", pc.values)
        self.assertEqual(len(pc.values["mean"]), len(pc))
        self.assertTrue(np.all(np.isfinite(pc.centroids)))
        self.assertTrue(np.all(np.isfinite(pc.values["mean"])))

    def test_extract_patches_with_mask(self):
        vol = np.zeros((20, 20, 20), dtype=np.float32)
        mask = np.zeros((20, 20, 20), dtype=np.uint8)
        # Create an 8x8x8 sphere/box of tissue
        vol[6:14, 6:14, 6:14] = 45.0
        mask[6:14, 6:14, 6:14] = 1

        pc = extract_patches(
            volume=vol,
            patch_size=4,
            spacing=(1.0, 1.0, 1.0),
            mask=mask,
            descriptors=["mean"],
        )

        self.assertGreater(len(pc), 0)
        # Inside the mask, values should reflect tissue (45.0 HU), not air padding (-1024 HU)
        self.assertTrue(np.allclose(pc.values["mean"], 45.0))

    def test_extract_patches_empty_mask(self):
        vol = np.full((16, 16, 16), -1024.0, dtype=np.float32)
        mask = np.zeros((16, 16, 16), dtype=np.uint8)

        pc = extract_patches(vol, patch_size=4, mask=mask)
        self.assertEqual(len(pc), 0)
        self.assertEqual(pc.centroids.shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
