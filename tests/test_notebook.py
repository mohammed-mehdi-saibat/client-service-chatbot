"""Check the EDA notebook without loading data or running its cells."""

import json
import unittest
from pathlib import Path


class TestNotebook(unittest.TestCase):
    def test_code_cells_compile(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "notebooks" / "01_dataset_eda.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code)
        for cell in code:
            with self.subTest(cell=cell["id"]):
                compile("".join(cell["source"]), str(path), "exec")
