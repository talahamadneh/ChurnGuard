"""Run notebooks from the project root without rewriting the fixed split."""
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
os.chdir(root / "notebooks")
with TemporaryDirectory() as tmp:
    os.environ["JUPYTER_RUNTIME_DIR"] = tmp
    os.environ["MPLCONFIGDIR"] = tmp
    os.environ["IPYTHONDIR"] = tmp
    for path in sorted(Path(".").glob("0[2-7]_*.ipynb")):
        print(path, flush=True)
        book = nbformat.read(path, 4)
        if path.name.startswith("02"):
            # Recompute original analysis but preserve its saved cells and PNG.
            original = book.cells[:8]
            book.cells = deepcopy(book.cells)
            book.cells[7].source = book.cells[7].source.replace(
                'plots_dir / "class_distribution.png"', '__import__("io").BytesIO()')
        NotebookClient(book, kernel_name="python3", timeout=240).execute()
        if path.name.startswith("02"):
            book.cells[:8] = original
        nbformat.validate(book)
        nbformat.write(book, path)
