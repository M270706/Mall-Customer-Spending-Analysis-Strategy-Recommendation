import unittest

import pandas as pd

from app import coupons


class CouponTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mailings = coupons.load_mailings()
        cls.results = coupons.evaluate_on_test(cls.mailings, repeats=20)

    def test_mailings_are_unique_and_labels_match_usage(self):
        self.assertFalse(self.mailings.duplicated(["household_id", "campaign_id"]).any())
        self.assertTrue(self.mailings["redeemed"].eq(self.mailings["coupons_used"].gt(0)).all())

    def test_training_campaigns_end_before_held_out_ones_start(self):
        for start, stop in ((coupons.VALIDATION_START, coupons.TEST_START), (coupons.TEST_START, None)):
            training, held_out = coupons.split(self.mailings, start, stop)
            self.assertLess(training["end_date"].max(), held_out["start_date"].min())
            if stop is not None:
                self.assertLess(held_out["end_date"].max(), stop)

    def test_outcome_columns_are_not_features(self):
        self.assertFalse({"redeemed", "coupons_used"} & set(coupons.model_table(self.mailings).columns))

    def test_model_beats_the_best_baseline(self):
        auc = self.results["metrics"]["ROC AUC"]
        self.assertGreater(auc[coupons.MODEL_NAME], auc[coupons.BEST_BASELINE])

    def test_break_even(self):
        rate = coupons.break_even_rate(0.5, 4, 9)
        self.assertAlmostEqual(rate, 0.1)
        self.assertAlmostEqual(coupons.mailing_value(rate * 100, 100, 0.5, 4, 9), 0)
        self.assertIsNone(coupons.break_even_rate(0.5, 9, 9))

    def test_nothing_is_sent_when_redemptions_lose_money(self):
        policies = coupons.compare_policies(self.results["training"], self.results["mailings"], 0.5, 10, 5).set_index("Policy")
        self.assertEqual(policies.loc["Bands above break-even", "Mailings"], 0)
        self.assertEqual(policies.loc["Model above break-even", "Mailings"], 0)
        self.assertLess(policies.loc["Everyone mailed", "Value"], 0)

    def test_band_cutoffs_come_from_the_reference(self):
        reference = pd.DataFrame({"recent_spend": [0, 10, 20, 30]})
        labelled = coupons.add_bands(pd.DataFrame({"recent_spend": [5, 15, 1000]}), reference)
        self.assertEqual(labelled["band"].tolist(), ["Low", "Medium", "High"])


if __name__ == "__main__":
    unittest.main()
