import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


class DashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(str(DASHBOARD), default_timeout=120).run()

    def test_each_view_shows_its_own_content(self) -> None:
        headings = {"The plan": "The best way to share the coupons", "The prediction": "Can we trust the prediction?"}
        self.assertEqual(list(self.app.radio[0].options), list(headings))
        for view, heading in headings.items():
            with self.subTest(view=view):
                self.app.radio[0].set_value(view).run()
                self.assertFalse(self.app.exception)
                self.assertEqual(self.app.subheader[0].value, heading)

    def test_fewer_slots_lower_the_value(self) -> None:
        before = float(self.app.metric[0].value.strip("$").replace(",", ""))
        self.app.slider(key="slots_18").set_value(20).run()
        self.assertFalse(self.app.exception)
        self.assertLess(float(self.app.metric[0].value.strip("$").replace(",", "")), before)

    def test_empty_plans_show_a_message(self) -> None:
        self.app.number_input(key="extra_profit").set_value(1.0).run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.warning)
        for campaign in (16, 17, 18):
            self.app.slider(key=f"slots_{campaign}").set_value(0)
        self.app.run()
        self.assertFalse(self.app.exception)


if __name__ == "__main__":
    unittest.main()
