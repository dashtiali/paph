"""Unit tests for paph.vectorization (38 summary stats, feature naming, betti, landscape)."""

import unittest
import numpy as np
import pandas as pd

from paph.vectorization import (
    PERS_STAT_NAMES,
    persistence_statistics,
    vectorize_diagrams,
    feature_names,
    assemble_feature_matrix,
    betti_curve,
    persistence_landscape_summary,
)


class TestVectorization(unittest.TestCase):
    def test_persistence_statistics_known_values(self):
        self.assertEqual(len(PERS_STAT_NAMES), 38)

        # Empty barcode yields zeros
        empty_stats = persistence_statistics(np.zeros((0, 2)))
        self.assertEqual(empty_stats.shape, (38,))
        self.assertTrue(np.all(empty_stats == 0.0))

        # Simple barcode with known features
        bars = np.array([[0.0, 2.0], [1.0, 5.0]])
        stats = persistence_statistics(bars)
        self.assertEqual(stats.shape, (38,))

        # Births mean: (0 + 1) / 2 = 0.5
        self.assertAlmostEqual(stats[0], 0.5)
        # Deaths mean: (2 + 5) / 2 = 3.5
        self.assertAlmostEqual(stats[9], 3.5)
        # Midpoints mean: (1 + 3) / 2 = 2.0
        self.assertAlmostEqual(stats[18], 2.0)
        # Lifespans mean: (2 + 4) / 2 = 3.0
        self.assertAlmostEqual(stats[27], 3.0)
        # Count = 2
        self.assertAlmostEqual(stats[36], 2.0)
        # Entropy
        p = np.array([2.0 / 6.0, 4.0 / 6.0])
        expected_entropy = -np.sum(p * np.log(p))
        self.assertAlmostEqual(stats[37], expected_entropy)

    def test_vectorize_diagrams(self):
        d0 = np.array([[0.0, 1.0], [0.0, 2.0]])
        d1 = np.array([[1.0, 3.0]])
        d2 = np.zeros((0, 2))

        vec = vectorize_diagrams([d0, d1, d2], max_dimension=2)
        self.assertEqual(vec.shape, (114,))  # 38 * 3
        self.assertEqual(vec[36], 2.0)       # H0 count
        self.assertEqual(vec[38 + 36], 1.0)  # H1 count
        self.assertEqual(vec[76 + 36], 0.0)  # H2 count

    def test_assemble_feature_matrix(self):
        diags = [np.array([[0.0, 1.0]]), np.zeros((0, 2)), np.zeros((0, 2))]
        diag_dict = {"alpha": diags, "mean": diags}

        cols = feature_names(["alpha", "mean"], max_dimension=2)
        self.assertEqual(len(cols), 228)

        # As numpy array
        vec = assemble_feature_matrix(diag_dict, max_dimension=2, as_dataframe=False)
        self.assertEqual(vec.shape, (228,))

        # As pandas DataFrame
        df = assemble_feature_matrix(diag_dict, max_dimension=2, as_dataframe=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.shape, (1, 228))
        self.assertEqual(list(df.columns), cols)

    def test_betti_and_landscape(self):
        bars = np.array([[1.0, 4.0], [2.0, 6.0], [3.0, 5.0]])

        grid, betti = betti_curve(bars, n_bins=50)
        self.assertEqual(grid.shape, (50,))
        self.assertEqual(betti.shape, (50,))
        self.assertEqual(np.max(betti), 3)

        land = persistence_landscape_summary(bars, num_landscapes=3, n_bins=50)
        self.assertEqual(land.shape, (3, 50))
        self.assertTrue(np.all(land >= 0.0))
        self.assertTrue(np.all(land[0] >= land[1] - 1e-12))


if __name__ == "__main__":
    unittest.main()
