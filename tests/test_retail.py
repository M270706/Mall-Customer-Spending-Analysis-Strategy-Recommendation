import unittest

import numpy as np
import pandas as pd
import shap

from app import retail


def raw_lines(rows):
    raw = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"])
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
    return raw


class CleaningTests(unittest.TestCase):
    def test_build_orders_removes_unusable_lines_and_keeps_cancellations(self):
        mug = ("536365", "85123A", "MUG", 2, "2011-01-01", 5.0, 1, "UK")
        orders = retail.build_orders(raw_lines([
            mug,
            mug,  # exact duplicate
            ("536365", "POST", "POSTAGE", 1, "2011-01-01", 18.0, 1, "UK"),
            ("536365", "22423", "FREE GIFT", 1, "2011-01-01", 0.0, 1, "UK"),
            ("536366", "22423", "NO CUSTOMER", 1, "2011-01-01", 3.0, None, "UK"),
            ("C536367", "85123A", "MUG", -1, "2011-01-02", 5.0, 1, "UK"),
        ]))
        self.assertEqual(orders["value"].tolist(), [10.0, -5.0])
        self.assertEqual(orders["cancelled"].tolist(), [False, True])


class RetailModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders = retail.load_orders()

    def test_features_ignore_everything_from_the_cutoff_onwards(self):
        cutoff = pd.Timestamp(retail.TEST_CUTOFF)
        full = retail.customer_features(self.orders, cutoff)
        past_only = retail.customer_features(self.orders[self.orders["date"] < cutoff], cutoff)
        pd.testing.assert_frame_equal(full, past_only)

    def test_label_windows_do_not_overlap_later_stages(self):
        horizon = pd.Timedelta(days=retail.HORIZON_DAYS)
        self.assertLessEqual(max(map(pd.Timestamp, retail.SELECTION_CUTOFFS)) + horizon, pd.Timestamp(retail.VALIDATION_CUTOFF))
        self.assertLessEqual(max(map(pd.Timestamp, retail.TRAINING_CUTOFFS)) + horizon, pd.Timestamp(retail.TEST_CUTOFF))

    def test_incomplete_label_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "label window"):
            retail.repeat_labels(self.orders, pd.Index([12347]), "2011-09-12")

    def test_validation_supports_the_chosen_model(self):
        self.assertEqual(retail.compare_on_validation(self.orders)["ROC AUC"].idxmax(), retail.MODEL_NAME)

    def test_model_beats_the_spend_baseline_on_the_test_period(self):
        result = retail.evaluate_on_test(self.orders, repeats=200)
        self.assertGreater(result["auc_gain_range"][0], 0)
        self.assertAlmostEqual(result["metrics"].loc[retail.MODEL_NAME, "ROC AUC"], 0.741, places=2)

    def test_regulars_who_went_quiet_score_lower_than_active_ones(self):
        model = retail.fit_model(self.orders)
        person = retail.customer_features(self.orders, retail.TEST_CUTOFF).query("orders >= 6 and recency_days < 15").iloc[[0]]
        quiet = person.assign(recency_days=250.0, orders_90d=0.0, spend_90d=0.0, tenure_days=280.0)
        quiet["lapse"] = quiet["recency_days"] * np.log1p(quiet["orders"])
        self.assertLess(model.predict_proba(quiet)[0, 1], model.predict_proba(person)[0, 1])

    def test_same_day_invoices_count_once(self):
        orders = pd.DataFrame({"customer_id": 1, "invoice": ["1", "2"], "date": pd.to_datetime(["2011-01-01 09:00", "2011-01-01 09:05"]),
                               "value": [5.0, 6.0], "products": 1, "cancelled": False, "country": "UK"})
        self.assertEqual(retail.customer_features(orders, "2011-02-01").loc[1, "orders"], 1)

    def test_explanations_match_shap(self):
        model = retail.fit_model(self.orders)
        background, _ = retail.snapshots(self.orders, retail.TRAINING_CUTOFFS)
        people = background.iloc[:50]
        prepared = model[:-1].transform(background)
        reference = shap.LinearExplainer(model[-1], shap.maskers.Independent(prepared, max_samples=len(prepared)))
        np.testing.assert_allclose(
            retail.explain(model, background, people), reference.shap_values(model[:-1].transform(people)), atol=1e-6
        )

    def test_each_customer_gets_one_segment(self):
        rfm = retail.rfm_segments(self.orders)
        summary = retail.segment_summary(rfm)
        self.assertEqual(summary["customers"].sum(), len(rfm))
        self.assertTrue(rfm[["R", "F", "M"]].isin(range(1, 6)).all().all())


if __name__ == "__main__":
    unittest.main()
