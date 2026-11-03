"""Unit tests for paph.filtration (ReusableComplex, lower-star, weighted alpha)."""

import unittest
import numpy as np

from paph.filtration import (
    ReusableComplex,
    drop_infinite,
    descriptor_weights,
    compute_alpha_barcodes,
    compute_lower_star_barcodes,
    compute_weighted_alpha_barcodes,
)


class TestFiltration(unittest.TestCase):
    def test_reusable_complex_alpha_and_lower_star(self):
        rng = np.random.RandomState(42)
        pts = rng.uniform(0, 50, size=(60, 3))
        vals = rng.normal(0, 1, size=60)

        rc = ReusableComplex(pts, max_dimension=2)
        self.assertEqual(rc.n_points, 60)
        self.assertGreater(rc.n_simplices, 60)

        # Alpha barcodes (pure spatial geometry)
        a_bars = rc.alpha_barcodes()
        self.assertEqual(len(a_bars), 3)
        for d, b in enumerate(a_bars):
            self.assertEqual(b.ndim, 2)
            self.assertEqual(b.shape[1], 2)
            if b.size > 0:
                self.assertTrue(np.all(b[:, 1] >= b[:, 0]))

        # Lower-star barcodes
        ls_bars = rc.lower_star_barcodes(vals)
        self.assertEqual(len(ls_bars), 3)
        for d, b in enumerate(ls_bars):
            self.assertEqual(b.ndim, 2)
            self.assertEqual(b.shape[1], 2)
            if b.size > 0:
                self.assertTrue(np.all(b[:, 1] >= b[:, 0]))

    def test_descriptor_weights_and_weighted_alpha(self):
        rng = np.random.RandomState(123)
        pts = rng.uniform(0, 30, size=(40, 3))
        vals = rng.normal(20, 10, size=40)

        # lam = 0 -> zero weights
        w0 = descriptor_weights(pts, vals, lam=0.0)
        self.assertTrue(np.allclose(w0, 0.0))

        # lam = 1 -> finite non-zero weights
        w1 = descriptor_weights(pts, vals, lam=1.0)
        self.assertEqual(w1.shape, (40,))
        self.assertTrue(np.all(np.isfinite(w1)))
        self.assertFalse(np.allclose(w1, 0.0))

        # Weighted alpha barcodes
        rc = ReusableComplex(pts, max_dimension=2)
        wa_bars = rc.weighted_alpha_barcodes(vertex_values=vals, lam=1.0)
        self.assertEqual(len(wa_bars), 3)
        for b in wa_bars:
            self.assertEqual(b.ndim, 2)
            self.assertEqual(b.shape[1], 2)
            if b.size > 0:
                self.assertTrue(np.all(b[:, 1] >= b[:, 0]))

    def test_functional_helpers(self):
        rng = np.random.RandomState(99)
        pts = rng.uniform(0, 20, size=(25, 3))
        vals = rng.normal(0, 1, size=25)

        self.assertEqual(len(compute_alpha_barcodes(pts)), 3)
        self.assertEqual(len(compute_lower_star_barcodes(pts, vals)), 3)
        self.assertEqual(len(compute_weighted_alpha_barcodes(pts, vals, lam=0.5)), 3)

    def test_edge_cases(self):
        # Empty point set
        empty_pts = np.zeros((0, 3))
        rc_empty = ReusableComplex(empty_pts)
        self.assertEqual(len(rc_empty.alpha_barcodes()), 3)
        self.assertEqual(len(rc_empty.lower_star_barcodes(np.array([]))), 3)

        # Single point
        single_pt = np.array([[5.0, 5.0, 5.0]])
        rc_single = ReusableComplex(single_pt)
        self.assertEqual(len(rc_single.alpha_barcodes()), 3)

        # Collinear points
        collinear = np.array([[i * 1.5, 0.0, 0.0] for i in range(8)])
        rc_collinear = ReusableComplex(collinear)
        bars_col = rc_collinear.alpha_barcodes()
        self.assertEqual(len(bars_col), 3)
        self.assertEqual(len(bars_col[0]), 7)  # 7 gap merges in H0


if __name__ == "__main__":
    unittest.main()
