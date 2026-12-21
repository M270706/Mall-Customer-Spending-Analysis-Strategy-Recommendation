from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


@pytest.mark.parametrize("view", ["Campaign results", "One customer", "Score a file", "Profit simulator", "Model evidence"])
def test_every_view_opens_without_errors(view):
    page = AppTest.from_file(APP, default_timeout=60).run()
    page.button_group[0].set_value(view).run()
    assert not page.exception
    assert page.subheader
