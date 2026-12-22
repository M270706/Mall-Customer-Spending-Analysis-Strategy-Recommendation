import unittest

import pandas as pd

from app.households import SPEND_BANDS, load_households, validate_households


def rows() -> pd.DataFrame:
    return pd.DataFrame({
        "household_id": ["1", "2"], "age": ["19-24", "65+"], "income": ["Under 15K", "250K+"], "household_size": ["1", "5+"],
        "annual_spend": [500.0, 900.0], "trips": [10, 20], "average_basket": [50.0, 45.0], "discount_share": [0.1, 0.2],
        "store_brand_share": [0.2, 0.3], "campaigns_received": [0, 3], "coupons_redeemed": [0, 1],
    })


class HouseholdTests(unittest.TestCase):
    def test_accepts_valid_rows(self):
        self.assertEqual(len(validate_households(rows())), 2)

    def test_rejects_problems(self):
        for column, value, message in (
            ("household_id", "2", "repeated"), ("household_id", " ", "blank"), ("age", "17", "unknown"),
            ("income", None, "missing"), ("discount_share", 1.5, "out-of-range"), ("trips", None, "missing"),
        ):
            with self.subTest(column=column, value=value):
                data = rows().astype({column: object})
                data.loc[0, column] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_households(data)
        with self.assertRaisesRegex(ValueError, "missing these columns"):
            validate_households(rows().drop(columns="age"))
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_households(rows().iloc[:0])

    def test_project_dataset_has_three_equal_bands(self):
        households = load_households()
        self.assertEqual(len(households), 801)
        self.assertEqual(households["spend_band"].value_counts().to_dict(), dict.fromkeys(SPEND_BANDS, 267))
        self.assertTrue(((households["annual_spend"] / households["trips"]) - households["average_basket"]).abs().lt(0.01).all())


if __name__ == "__main__":
    unittest.main()
