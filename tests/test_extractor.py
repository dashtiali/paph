"""Unit tests for paph.extractor (PAPHExtractor Scikit-Learn transformer)."""

import unittest
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from paph.extractor import PAPHExtractor


class TestExtractor(unittest.TestCase):
    def test_initialization_and_metadata(self):
        ext = PAPHExtractor(
            patch_size=4,
            spacing=(1.5, 1.0, 1.0),
            descriptors=["mean", "std"],
            include_geometry=True,
            max_dimension=2,
        )
        self.assertEqual(ext.n_features_out_, 342)  # 3 blocks * 3 dims * 38 stats
        names = ext.get_feature_names_out()
        self.assertEqual(len(names), 342)
        self.assertEqual(names[0], "alpha|H0|Births_Mean")
        self.assertEqual(names[-1], "std|H2|Entropy")

    def test_single_volume_transform(self):
        rng = np.random.RandomState(42)
        vol = rng.normal(0, 50, size=(16, 20, 20)).astype(np.float32)
        mask = np.zeros_like(vol, dtype=np.uint8)
        mask[4:12, 4:16, 4:16] = 1

        ext = PAPHExtractor(patch_size=4, descriptors=["mean"], include_geometry=True)
        res = ext.transform(vol, masks=mask)
        self.assertIsInstance(res, np.ndarray)
        self.assertEqual(res.shape, (1, 228))
        self.assertTrue(np.all(np.isfinite(res)))
        self.assertFalse(np.all(res == 0.0))

        # As dataframe
        ext_df = PAPHExtractor(patch_size=4, descriptors=["mean"], include_geometry=True, as_dataframe=True)
        df = ext_df.transform(vol, masks=mask)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.shape, (1, 228))
        self.assertEqual(list(df.columns), list(ext_df.get_feature_names_out()))

    def test_batch_and_parallel(self):
        rng = np.random.RandomState(7)
        vols = [rng.normal(10, 40, size=(16, 16, 16)).astype(np.float32) for _ in range(3)]
        masks = [np.ones_like(v, dtype=np.uint8) for v in vols]

        ext = PAPHExtractor(patch_size=4, descriptors=["mean"], n_jobs=2)
        res = ext.transform(vols, masks=masks)
        self.assertEqual(res.shape, (3, 228))
        self.assertTrue(np.all(np.isfinite(res)))

    def test_sklearn_pipeline_and_clone(self):
        ext = PAPHExtractor(patch_size=4, descriptors=["mean"])
        ext_cloned = clone(ext)
        self.assertEqual(ext_cloned.patch_size, ext.patch_size)

        pipe = Pipeline([
            ("paph", ext),
            ("rf", RandomForestClassifier(n_estimators=3, random_state=42)),
        ])

        rng = np.random.RandomState(42)
        vols = [rng.normal(0, 50, size=(16, 16, 16)).astype(np.float32) for _ in range(4)]
        y = np.array([0, 1, 0, 1])

        pipe.fit(vols, y)
        preds = pipe.predict(vols)
        self.assertEqual(preds.shape, (4,))

    def test_empty_volume_edge_case(self):
        vol = np.full((16, 16, 16), -1024.0, dtype=np.float32)
        mask = np.zeros((16, 16, 16), dtype=np.uint8)

        ext = PAPHExtractor(patch_size=4, descriptors=["mean"])
        res = ext.transform(vol, masks=mask)
        self.assertEqual(res.shape, (1, 228))
        self.assertTrue(np.all(res == 0.0))


if __name__ == "__main__":
    unittest.main()
