import ast
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nbformat

from src.config import ROOT


class TestFixedSplit(unittest.TestCase):
    def test_notebook_is_read_only(self):
        book = nbformat.read(ROOT / "notebooks/01_data_understanding.ipynb", as_version=4)
        nbformat.validate(book)
        code = [c.source for c in book.cells if c.cell_type == "code"]
        for source in code:
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func).split(".")[-1]
                    self.assertNotIn(name, {"open", "to_csv", "dump", "write_text",
                                            "write_bytes", "unlink", "rename", "to_pickle"})
        # Exercise the final check with dummy files, never real holdout data.
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("train.csv", "test.csv"):
                (base / name).write_text("sentinel", encoding="utf-8")
            (base / "split_metadata.json").write_text(json.dumps(
                {"training_records": 2, "testing_records": 1}), encoding="utf-8")
            before = {p.name: p.read_bytes() for p in base.iterdir()}
            with patch("pathlib.Path", return_value=base), redirect_stdout(StringIO()):
                exec(code[-1], {})
                self.assertEqual(before, {p.name: p.read_bytes() for p in base.iterdir()})
                (base / "test.csv").unlink()
                with self.assertRaises(FileNotFoundError):
                    exec(code[-1], {})
                self.assertFalse((base / "test.csv").exists())
