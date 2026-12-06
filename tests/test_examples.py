"""Autodiscovered tests for all curated JupyterLite notebooks in ``examples/*.ipynb``."""

from __future__ import annotations

import ast
import contextlib
import functools
import importlib
import io
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import pysad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
from _autodiscover import discover_example_notebooks, expand_examples_gallery  # noqa: E402

EXAMPLES_DIR = ROOT / "examples"
NOTEBOOKS = sorted(p.name for p in EXAMPLES_DIR.glob("*.ipynb"))


def _from_import_pysad_modules(node: ast.ImportFrom) -> list[str]:
    if not node.module or not node.module.startswith("pysad"):
        return []
    mod = importlib.import_module(node.module)
    modules: list[str] = []
    for alias in node.names:
        obj = getattr(mod, alias.name, mod)
        mod_name = obj.__name__ if isinstance(obj, ModuleType) else getattr(obj, "__module__", "")
        if isinstance(mod_name, str) and mod_name.startswith("pysad"):
            modules.append(mod_name)
    return modules


def _collect_code_pysad_modules(code: str) -> list[str]:
    todo: list[str] = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom):
            todo.extend(_from_import_pysad_modules(node))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("pysad"):
                    importlib.import_module(alias.name)
                    todo.append(alias.name)
    return todo


def _transitive_module_pysad_deps(module: ModuleType) -> list[str]:
    deps: list[str] = []
    for value in vars(module).values():
        name = value.__name__ if isinstance(value, ModuleType) else getattr(value, "__module__", "")
        if isinstance(name, str) and name.split(".")[0] == "pysad":
            deps.append(name)
    if module.__file__ is None:
        return deps
    for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ImportFrom):
            continue
        target = sys.modules.get(node.module)
        if (
            target is not None
            and target.__name__.split(".")[0] == "pysad"
            and target.__file__ is not None
            and not target.__file__.endswith("__init__.py")
        ):
            deps.append(target.__name__)
    return deps


def _example_pysad_files(code: str) -> set[str]:
    """Returns the repository-relative pysad source files transitively imported by `code`."""
    todo = _collect_code_pysad_modules(code)
    files: set[str] = set()
    pysad_root = Path(pysad.__file__).parents[1]
    while todo:
        module = sys.modules.get(todo.pop())
        if module is None or module.__file__ is None:
            continue
        path = Path(module.__file__).relative_to(pysad_root).as_posix()
        if path in files:
            continue
        files.add(path)
        if not path.endswith("/__init__.py"):
            todo.extend(_transitive_module_pysad_deps(module))
    return files


@functools.cache
def _changed_files_since(base: str) -> set[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-only", base],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    return set(out.split())


def notebook_code(path: str | Path) -> str:
    """Joins the code cells of a notebook, skipping shell and magic lines such as ``%pip install``."""
    with open(path, encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    lines = [
        line
        for cell in cells
        if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
        if not line.lstrip().startswith(("%", "!"))
    ]
    return "\n".join(lines)


def _should_run_example(rel_path: str, code: str, base: str | None = None) -> bool:
    if base is None:
        base = os.environ.get("PYSAD_EXAMPLES_SINCE")
    if not base:
        return True
    changed = _changed_files_since(base)
    if {
        "tests/test_examples.py",
        ".github/workflows/examples.yml",
        "docs/_autodiscover.py",
    } & changed:
        return True
    if "pyproject.toml" in changed:
        before = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{base}:pyproject.toml"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        after = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        if before.split("\ntest = [", 1)[0] != after.split("\ntest = [", 1)[0]:
            return True
    return rel_path in changed or bool(_example_pysad_files(code) & changed)


def affected_examples(base: str) -> list[str]:
    """Return example notebooks affected by changes since ``base``."""
    affected: list[str] = []
    for nb in NOTEBOOKS:
        code = notebook_code(EXAMPLES_DIR / nb)
        if _should_run_example(f"examples/{nb}", code, base=base):
            affected.append(nb)
    return affected


def _run_in_process(code: str, name: str) -> str:
    """Executes notebook code in-process with Agg backend and captures stdout."""
    prev_cwd = os.getcwd()
    prev_path = sys.path[:]
    prev_argv = sys.argv[:]
    prev_filters = warnings.filters[:]
    prev_err = np.seterr()
    prev_backend = os.environ.get("MPLBACKEND")
    os.environ["MPLBACKEND"] = "Agg"
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].switch_backend("Agg")
    elif "matplotlib" in sys.modules:
        sys.modules["matplotlib"].use("Agg")
    buf = io.StringIO()
    try:
        os.chdir(EXAMPLES_DIR)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        sys.argv = [name]
        with contextlib.redirect_stdout(buf):
            exec(compile(code, name, "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(prev_cwd)
        sys.path[:] = prev_path
        sys.argv[:] = prev_argv
        warnings.filters[:] = prev_filters
        np.seterr(**prev_err)
        if prev_backend is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = prev_backend
        if "matplotlib.pyplot" in sys.modules:
            sys.modules["matplotlib.pyplot"].close("all")
    return buf.getvalue()


def test_examples_gallery_autodiscovers_all_notebooks_and_visuals() -> None:
    assert len(NOTEBOOKS) >= 6
    discovered = discover_example_notebooks(ROOT)
    assert sorted(str(item["filename"]) for item in discovered) == NOTEBOOKS
    for item in discovered:
        assert item["visual_rel"] is not None, f"Missing visual PNG for {item['filename']}"

    raw_rst = (ROOT / "docs" / "examples.rst").read_text(encoding="utf-8")
    expanded = expand_examples_gallery(raw_rst, ROOT)
    for nb in NOTEBOOKS:
        assert f"examples/{nb}" in expanded


@pytest.mark.examples
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=NOTEBOOKS)
def test_example_notebook_runs(notebook: str) -> None:
    code = notebook_code(EXAMPLES_DIR / notebook)
    assert code.strip()
    if not _should_run_example(f"examples/{notebook}", code):
        pytest.skip(f"No changes affecting {notebook} since {os.environ['PYSAD_EXAMPLES_SINCE']}")
    output = _run_in_process(code=code, name=notebook)
    assert isinstance(output, str)
