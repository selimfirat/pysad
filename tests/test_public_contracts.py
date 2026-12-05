"""Fast static checks for public API documentation, citations, and benchmark registration."""

import ast
import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest

import pysad.models
from tests.test_dimensionality import load_benchmark

ROOT = Path(__file__).resolve().parents[1]
for _extra_dir in (ROOT / "docs", ROOT / "scripts"):
    if str(_extra_dir) not in sys.path:
        sys.path.insert(0, str(_extra_dir))

from _autodiscover import (  # noqa: E402
    _is_univariate_detector,
    collect_bibtex,
    doc_counts,
    expand_api_autosummary,
    expand_detectors_tables,
    is_detector_model,
)
from sync_exports import _discover_detectors, sync_all  # noqa: E402


def _package_exports(package: str) -> set[str]:
    init_py = ROOT.joinpath(*package.split("."), "__init__.py")
    tree = ast.parse(init_py.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            return {name for name in ast.literal_eval(node.value) if not name.startswith("_")}
    return set()


def test_subpackage_exports_are_synced():
    """Every PySAD subpackage's imports and __all__ match scripts/sync_exports.py."""
    out_of_sync = sync_all(check=True)
    assert out_of_sync == [], f"Run `python scripts/sync_exports.py`: {out_of_sync}"


def test_public_exports_match_api_reference_pages():
    """Every public name in each documented subpackage's __all__ appears on its docs/api/ page."""
    documented_by_module: dict[str, set[str]] = {}
    for rst_path in sorted((ROOT / "docs" / "api").glob("*.rst")):
        text = expand_api_autosummary(rst_path.read_text(encoding="utf-8"))
        match = re.search(r"^\.\.\s+(?:current)?module::\s+(\S+)", text, flags=re.M)
        assert match is not None, f"Missing module directive in {rst_path}"
        module = match.group(1)
        names = set(re.findall(r"^\s{3}([A-Za-z_]\w*)\s*$", text, flags=re.M))
        names |= set(
            re.findall(r"^\.\.\s+auto(?:class|function)::\s+([A-Za-z_]\w*)", text, flags=re.M)
        )
        documented_by_module.setdefault(module, set()).update(names)

    for module, documented in documented_by_module.items():
        exports = _package_exports(module)
        assert exports == documented, (
            f"API docs mismatch for {module}: "
            f"undocumented={sorted(exports - documented)}, "
            f"not_in___all__={sorted(documented - exports)}"
        )


def test_docstring_citations_exist_in_bibliography(tmp_path):
    """Every :cite: key exists in the bibliography, every entry is cited, and every detector cites its source."""
    bib_text, bib_keys = collect_bibtex(ROOT)
    assert "angelov2014anomaly" in bib_keys
    assert not re.search(r"[\x00-\x09\x0b-\x1f]", bib_text), (
        "Bibliography contains unexpected ASCII control characters"
    )

    cite_pattern = re.compile(r":cite(?::[a-z]+)?:`([^`]+)`")
    cited_keys: set[str] = set()
    for py_path in (ROOT / "pysad").rglob("*.py"):
        for group in cite_pattern.findall(py_path.read_text(encoding="utf-8")):
            cited_keys.update(key.strip() for key in group.split(","))
    for rst_path in (ROOT / "docs").rglob("*.rst"):
        if "_build" in rst_path.parts:
            continue
        for group in cite_pattern.findall(rst_path.read_text(encoding="utf-8")):
            cited_keys.update(key.strip() for key in group.split(","))

    missing = sorted(cited_keys - bib_keys)
    assert not missing, f"Citations missing from docs/refs.bib or __bibtex__: {missing}"

    unused = sorted(bib_keys - cited_keys)
    assert not unused, f"Uncited bibliography entries in docs/refs.bib or __bibtex__: {unused}"

    undocumented_detectors = [
        name
        for name in pysad.models.__all__
        if is_detector_model(name)
        and not cite_pattern.search(inspect.getdoc(getattr(pysad.models, name)) or "")
    ]
    assert not undocumented_detectors, (
        f"Streaming detectors missing :cite: in class docstring: {undocumented_detectors}"
    )

    bib = (ROOT / "docs" / "refs.bib").read_text(encoding="utf-8")
    ref_keys = re.findall(r"^@\w+\{([^,\s]+),", bib, flags=re.M)
    assert len(ref_keys) == len(set(ref_keys))
    assert ref_keys == sorted(ref_keys, key=str.lower)

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "refs.bib").write_text(
        "@article{dup2020, title={One}}\n", encoding="utf-8"
    )
    (tmp_path / "pysad").mkdir()
    (tmp_path / "pysad" / "bad.py").write_text(
        '__bibtex__ = "@article{dup2020, title={Two}}"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Conflicting BibTeX"):
        collect_bibtex(tmp_path)


def test_detectors_rst_covers_all_streaming_detectors():
    """Expanding docs/detectors.rst lists every streaming detector in pysad.models.__all__."""
    expanded = expand_detectors_tables(
        (ROOT / "docs" / "detectors.rst").read_text(encoding="utf-8")
    )
    documented = set(re.findall(r":class:`~pysad\.models\.([A-Za-z_]\w*)`", expanded))
    expected = {name for name in pysad.models.__all__ if is_detector_model(name)}
    assert {name for name in documented if is_detector_model(name)} == expected

    counts = doc_counts(ROOT)
    assert counts["num_detectors"] == len(expected)
    assert counts["num_drift_streams"] > 0


def test_autodiscover_and_sync_exports_classify_all_models():
    """AST metadata in sync_exports and docs/_autodiscover match runtime BaseModel properties."""
    discovered = _discover_detectors()
    for name in pysad.models.__all__:
        cls = getattr(pysad.models, name)
        expected_is_det = bool(cls._is_detector)
        expected_kind = cls._effective_input_kind()
        assert _is_univariate_detector(cls) == (expected_kind in ("univariate", "timestamped"))
        assert discovered[name][:2] == (expected_is_det, expected_kind)


def test_readme_detector_table_matches_models():
    """README.md detector tables cover every streaming detector in pysad.models.__all__."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    in_readme = set(re.findall(r"^\| `(\w+)` \|", readme, re.M))
    expected = {name for name in pysad.models.__all__ if is_detector_model(name)}
    assert in_readme == expected


def test_streaming_detectors_are_registered_in_benchmark():
    """Every streaming detector in pysad.models.__all__ is registered in benchmarks/benchmark.py."""
    benchmark = load_benchmark()
    benchmarked = set(benchmark.DETECTORS) | set(benchmark.UNIVARIATE)
    expected = {
        name
        for name in pysad.models.__all__
        if is_detector_model(name)
        and getattr(getattr(pysad.models, name), "_input_kind", "multivariate") != "edge"
    }
    assert expected == benchmarked


def test_model_pysad_files_isolates_detector_dependencies():
    """Incremental test selection maps each detector to its own module and shared core only."""
    from tests.models.conftest import _model_pysad_files

    sand_files = _model_pysad_files("SAND")
    assert "pysad/models/sand.py" in sand_files
    assert "pysad/core/base_model.py" in sand_files
    assert "pysad/models/loda.py" not in sand_files
    assert "pysad/models/exact_storm.py" not in sand_files


def test_subpackages_import_independently():
    """Every public subpackage imports cleanly in a fresh Python process."""
    import pysad

    assert {"core", "models", "utils", "__version__"}.issubset(dir(pysad))
    with pytest.raises(AttributeError):
        _ = pysad.nonexistent_subpackage

    for mod in (
        "pysad.core",
        "pysad.evaluation",
        "pysad.explainability",
        "pysad.integrations",
        "pysad.models",
        "pysad.statistics",
        "pysad.transform",
        "pysad.utils",
    ):
        subprocess.run([sys.executable, "-c", f"import {mod}"], check=True, cwd=ROOT)
