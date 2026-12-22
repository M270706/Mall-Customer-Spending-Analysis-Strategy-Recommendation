import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
EXPECTED_HEADINGS = {
    "At a glance": "A few quick observations",
    "Compare groups": "Compare spending-score groups",
    "K-means & personas": "Explore K-means groups",
    "Discount strategy": "Discount or no discount?",
    "Customer list": "Customer list",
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

    def test_kmeans_view_works_with_filters(self) -> None:
        self.app.radio[0].set_value("K-means & personas").run()
        self.app.sidebar.multiselect[0].set_value(["Female"]).run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.metric[0].value, "6")

    def test_discount_strategy_responds_to_assumptions(self) -> None:
        self.app.radio[0].set_value("Discount strategy").run()
        def low_card() -> str:
            return next(m.value for m in self.app.markdown if "Low group</div>" in m.value)
        self.assertIn(">Discount<", low_card())
        self.app.slider(key="Low_with").set_value(10).run()
        self.assertFalse(self.app.exception)
        self.assertIn(">No Discount<", low_card())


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
