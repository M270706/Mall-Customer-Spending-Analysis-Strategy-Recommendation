import ast
import json
import unittest
from pathlib import Path

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


class NotebookTests(unittest.TestCase):
    def test_code_cells_parse_and_contain_statements(self) -> None:
        self.assertTrue(NOTEBOOKS)
        for notebook in NOTEBOOKS:
            for number, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
                if cell["cell_type"] == "code":
                    with self.subTest(notebook=notebook.name, cell=number):
                        self.assertTrue(ast.parse("".join(cell["source"])).body)


if __name__ == "__main__":
    unittest.main()
