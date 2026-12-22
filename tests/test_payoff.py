import unittest

from app.payoff import (
    DEFAULT_PURCHASE_CHANCES, DISCOUNT, NO_DISCOUNT, Payoffs,
    break_even_chance, compare_policies, recommend_strategies,
)

COUNTS = {"Low": 59, "Medium": 87, "High": 54}


class PayoffTests(unittest.TestCase):
    def test_defaults_match_the_report_strategy(self):
        result = recommend_strategies(COUNTS).set_index("Segment")
        self.assertEqual(result["Recommended"].to_dict(), {"Low": DISCOUNT, "Medium": DISCOUNT, "High": NO_DISCOUNT})
        self.assertAlmostEqual(result.loc["High", NO_DISCOUNT], 64)
        self.assertAlmostEqual(result.loc["High", DISCOUNT], 41)

    def test_discount_never_wins_without_a_purchase_lift(self):
        self.assertTrue(Payoffs().no_discount_dominates)
        for chance in (0, 0.25, 0.5, 0.75, 1):
            result = recommend_strategies({"Low": 1}, chances={"Low": (chance, chance)})
            self.assertEqual(result.loc[0, "Recommended"], NO_DISCOUNT)

    def test_break_even_is_where_both_actions_are_equal(self):
        threshold = break_even_chance(24, Payoffs())
        for step, expected in ((-0.01, NO_DISCOUNT), (0, NO_DISCOUNT), (0.01, DISCOUNT)):
            result = recommend_strategies({"Medium": 1}, chances={"Medium": (0.30, threshold + step)})
            self.assertEqual(result.loc[0, "Recommended"], expected)

    def test_break_even_is_undefined_without_a_gain_from_buying(self):
        self.assertIsNone(break_even_chance(10, Payoffs(discount_buys=-10)))

    def test_targeting_is_never_worse_than_a_blanket_policy(self):
        policies = compare_policies(recommend_strategies(COUNTS))
        self.assertEqual(policies["Targeted by band"], max(policies.values()))

    def test_rejects_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            recommend_strategies({"Low": 1}, chances={"Low": (0.1, 1.2)})
        with self.assertRaisesRegex(ValueError, "No purchase chances"):
            recommend_strategies({"Other": 1}, chances=DEFAULT_PURCHASE_CHANCES)


if __name__ == "__main__":
    unittest.main()
