import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
EXPECTED_HEADINGS = {
    "At a glance": "A few quick observations",
    "Compare groups": "Compare spending-score groups",
    "K-means & personas": "Explore K-means groups",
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


if __name__ == "__main__":
    unittest.main()
