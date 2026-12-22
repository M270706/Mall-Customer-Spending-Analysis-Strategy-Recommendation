import itertools
import unittest

import numpy as np

from app import allocation, coupons


class AllocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        training, _ = coupons.split(coupons.load_mailings(), coupons.TEST_START)
        cls.choices = allocation.load_choices()
        cls.chances = allocation.predict_chances(coupons.fit_model(training), cls.choices)
        cls.values = allocation.expected_values(cls.chances, 10, 3.85, 0.5).to_numpy()

    def test_small_example_beats_the_simple_rule(self):
        values = [[5, 4], [4, 1]]
        self.assertAlmostEqual(allocation.best_plan(values, [1, 1])["value"], 8)
        self.assertAlmostEqual(allocation.greedy_plan(values, [1, 1])["value"], 6)

    def test_matches_trying_every_plan(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            values, slots = rng.normal(1, 2, (5, 3)), rng.integers(0, 3, 3)
            best = max(
                sum(values[i, j] for i, j in enumerate(plan) if j < 3)
                for plan in itertools.product(range(4), repeat=5)
                if all(plan.count(j) <= slots[j] for j in range(3))
            )
            self.assertAlmostEqual(allocation.best_plan(values, slots)["value"], best)

    def test_plan_respects_every_limit(self):
        slots = [100, 50, 150]
        plan = allocation.best_plan(self.values, slots)
        self.assertTrue(plan["whole"])
        self.assertLessEqual(plan["chosen"].sum(axis=1).max(), 1)
        self.assertTrue((plan["chosen"].sum(axis=0) <= slots).all())
        self.assertAlmostEqual(plan["value"], self.values[plan["chosen"]].sum())
        self.assertGreaterEqual(plan["value"], allocation.greedy_plan(self.values, slots)["value"])

    def test_shadow_price_is_the_value_of_one_more_slot(self):
        slots = np.array([100, 100, 100])
        plan = allocation.best_plan(self.values, slots)
        for campaign in range(3):
            extra = allocation.best_plan(self.values, slots + np.eye(3, dtype=int)[campaign])["value"] - plan["value"]
            self.assertAlmostEqual(extra, plan["shadow_prices"][campaign], places=2)

    def test_nothing_is_sent_when_mailings_lose_money(self):
        plan = allocation.best_plan(-np.ones((4, 3)), [2, 2, 2])
        self.assertEqual(plan["chosen"].sum(), 0)
        self.assertAlmostEqual(plan["value"], 0)

    def test_rejects_bad_slots(self):
        for slots in ([1, 1], [1, 1, -1]):
            with self.assertRaisesRegex(ValueError, "slots"):
                allocation.best_plan(np.ones((2, 3)), slots)

    def test_choices_are_complete_and_outcomes_are_not_features(self):
        self.assertEqual(self.choices.groupby("household_id").size().unique().tolist(), [3])
        self.assertFalse({"mailed", "redeemed"} & set(coupons.model_table(self.choices).columns))
        self.assertFalse(self.choices.query("redeemed == 1 and mailed == 0").size)


if __name__ == "__main__":
    unittest.main()
