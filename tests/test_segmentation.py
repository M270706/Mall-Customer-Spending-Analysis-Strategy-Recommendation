import unittest

from app.households import load_households
from app.segmentation import build_cluster_analysis


class ClusterAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.households = load_households()
        cls.result = build_cluster_analysis(cls.households)

    def test_selects_highest_silhouette(self):
        table = self.result["diagnostics"].set_index("Clusters")["Silhouette score"]
        self.assertEqual(self.result["best_k"], table.idxmax())
        self.assertEqual(self.result["personas"]["Households"].sum(), len(self.households))

    def test_personas_are_distinct_and_ordered_by_spend(self):
        personas = self.result["personas"]
        self.assertTrue(personas["Persona (descriptive)"].is_unique)
        self.assertTrue(personas["Median annual spend ($)"].is_monotonic_increasing)

    def test_is_reproducible(self):
        again = build_cluster_analysis(self.households)
        self.assertTrue(again["households"]["cluster"].equals(self.result["households"]["cluster"]))

    def test_rejects_bad_features(self):
        with self.assertRaisesRegex(ValueError, "Missing clustering features"):
            build_cluster_analysis(self.households.drop(columns="trips"))
        with self.assertRaisesRegex(ValueError, "complete"):
            build_cluster_analysis(self.households.assign(trips=0))


if __name__ == "__main__":
    unittest.main()
