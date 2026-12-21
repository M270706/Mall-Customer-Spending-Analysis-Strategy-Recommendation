import unittest

import pandas as pd

from app.segmentation import build_cluster_analysis


class ClusterAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.customers = pd.DataFrame({
            "Age": [20, 22, 24, 45, 48, 50, 30, 32, 35, 60, 62, 65],
            "Annual Income (k$)": [18, 20, 22, 75, 78, 80, 40, 42, 44, 110, 115, 120],
            "Spending Score (1-100)": [85, 80, 90, 20, 25, 18, 50, 55, 48, 75, 80, 72],
        })

    def test_returns_diagnostics_profiles_and_personas(self):
        result = build_cluster_analysis(self.customers, k_values=range(2, 5))
        self.assertIn("Cluster", result["customers"].columns)
        self.assertEqual(result["best_k"], int(result["diagnostics"].loc[result["diagnostics"]["Silhouette score"].idxmax(), "Clusters"]))
        self.assertEqual(len(result["personas"]), result["best_k"])
        self.assertIn("Illustrative experiment", result["personas"].columns)

    def test_is_reproducible(self):
        first = build_cluster_analysis(self.customers, k_values=range(2, 5))
        second = build_cluster_analysis(self.customers, k_values=range(2, 5))
        self.assertEqual(first["customers"]["Cluster"].tolist(), second["customers"]["Cluster"].tolist())

    def test_rejects_missing_features(self):
        with self.assertRaisesRegex(ValueError, "Missing clustering features"):
            build_cluster_analysis(self.customers.drop(columns=["Age"]))

    def test_rejects_invalid_numeric_features(self):
        invalid = self.customers.copy()
        invalid.loc[0, "Age"] = None
        with self.assertRaisesRegex(ValueError, "valid numeric"):
            build_cluster_analysis(invalid)


if __name__ == "__main__":
    unittest.main()
