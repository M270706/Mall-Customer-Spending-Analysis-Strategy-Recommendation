import unittest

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


if __name__ == "__main__":
    unittest.main()
