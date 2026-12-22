import ast
import json
import unittest
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "customer_segmentation_analysis.ipynb"


class NotebookTests(unittest.TestCase):
    def test_code_cells_parse_and_contain_statements(self) -> None:
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        for number, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                with self.subTest(cell=number):
                    self.assertTrue(ast.parse("".join(cell["source"])).body)


if __name__ == "__main__":
    unittest.main()
