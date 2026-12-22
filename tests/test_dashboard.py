import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
EXPECTED_HEADINGS = {
    "At a glance": "A few quick observations",
    "Compare groups": "Compare spend groups",
    "K-means & personas": "Explore K-means groups",
    "Coupon model": "Who will redeem a mailed coupon?",
    "Coupon strategy": "Is a coupon mailing worth it?",
    "Household list": "Household list",
}


class DashboardViewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(str(DASHBOARD), default_timeout=60).run()

    def test_each_view_shows_its_own_content(self) -> None:
        self.assertEqual(list(self.app.radio[0].options), list(EXPECTED_HEADINGS))
        for view, heading in EXPECTED_HEADINGS.items():
            with self.subTest(view=view):
                self.app.radio[0].set_value(view).run()
                self.assertFalse(self.app.exception)
                self.assertEqual(self.app.subheader[0].value, heading)

    def test_filters_do_not_change_the_kmeans_groups(self) -> None:
        self.app.radio[0].set_value("K-means & personas").run()
        before = [metric.value for metric in self.app.metric]
        self.app.sidebar.multiselect[0].set_value(["65+"]).run()
        self.assertFalse(self.app.exception)
        self.assertEqual([metric.value for metric in self.app.metric], before)

    def test_empty_filters_show_a_message(self) -> None:
        self.app.sidebar.multiselect[0].set_value([]).run()
        self.assertFalse(self.app.exception)
        self.assertIn("No households match", self.app.info[0].value)

    def test_coupon_strategy_responds_to_assumptions(self) -> None:
        self.app.radio[0].set_value("Coupon strategy").run()
        self.assertTrue(self.app.info)
        self.app.number_input(key="extra_profit").set_value(1.0).run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.warning)


class RepeatPurchasePageTests(unittest.TestCase):
    def test_page_loads_and_segment_filter_works(self) -> None:
        page = DASHBOARD.parent / "pages" / "1_Repeat_purchases.py"
        app = AppTest.from_file(str(page), default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Who is likely to buy again?")
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
