"""Auto-discovery helpers for Sphinx documentation, API stubs, BibTeX, and example galleries."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path

from _example_outputs import parse_documented_example_outputs as parse_documented_example_outputs

import pysad.models
from pysad.utils import Data


def is_detector_model(name: str) -> bool:
    """Returns whether `name` in `pysad.models` is a streaming anomaly detector."""
    cls = getattr(pysad.models, name, None)
    return cls is not None and bool(getattr(cls, "_is_detector", True))


_EXAMPLE_ACRONYMS = {
    "adems": "ADeMS",
    "adwin": "ADWIN",
    "aupr": "AUPR",
    "auroc": "AUROC",
    "cpod": "CPOD",
    "csv": "CSV",
    "d3": "D3",
    "damp": "DAMP",
    "ddm": "DDM",
    "ddsketch": "DDSketch",
    "dilof": "DILOF",
    "eddm": "EDDM",
    "esd": "ESD",
    "expose": "EXPoSE",
    "fhddm": "FHDDM",
    "hddm": "HDDM",
    "htm": "HTM",
    "kelos": "KELOS",
    "knn": "KNN",
    "knncad": "KNNCAD",
    "kswin": "KSWIN",
    "loda": "LODA",
    "lof": "LOF",
    "mcod": "MCOD",
    "midas": "MIDAS",
    "mstream": "MStream",
    "nets": "NETS",
    "pewma": "PEWMA",
    "pyod": "PyOD",
    "rrcf": "RRCF",
    "rshash": "RSHash",
    "sand": "SAND",
    "spot": "SPOT",
    "stl": "STL",
    "svm": "SVM",
    "teda": "TEDA",
    "xstream": "xStream",
}


def _extract_bibtex_entries(raw: str) -> list[tuple[str, str]]:
    """Parses `(key, entry_text)` pairs from a BibTeX string."""
    entries: list[tuple[str, str]] = []
    for match in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", raw):
        key = match.group(1)
        start = match.start()
        brace_start = raw.index("{", start)
        depth = 0
        end = len(raw)
        for idx in range(brace_start, len(raw)):
            ch = raw[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
        entries.append((key, raw[start:end].strip()))
    return entries


def _extract_bibtex_constant(node: ast.AST) -> str | None:
    """Return string value if ``node`` assigns ``__bibtex__`` to a constant string."""
    val: ast.AST | None = None
    if isinstance(node, ast.Assign):
        if any(isinstance(t, ast.Name) and t.id == "__bibtex__" for t in node.targets):
            val = node.value
    elif isinstance(node, ast.AnnAssign):
        if isinstance(node.target, ast.Name) and node.target.id == "__bibtex__":
            val = node.value
    if isinstance(val, ast.Constant) and isinstance(val.value, str):
        return val.value
    return None


def _iter_bibtex_Literals(tree: ast.AST) -> list[str]:
    """Extracts module-level and class-level `__bibtex__` string constants from an AST."""
    found: list[str] = []
    nodes_to_scan = list(getattr(tree, "body", ()))
    for node in list(nodes_to_scan):
        if isinstance(node, ast.ClassDef):
            nodes_to_scan.extend(node.body)
    for node in nodes_to_scan:
        value = _extract_bibtex_constant(node)
        if value is not None:
            found.append(value)
    return found


def collect_bibtex(root: Path) -> tuple[str, set[str]]:
    """Merges `docs/refs.bib` with all `__bibtex__` attributes in `pysad/`."""
    sources: list[str] = [(root / "docs" / "refs.bib").read_text(encoding="utf-8")]
    for py_path in sorted((root / "pysad").rglob("*.py")):
        text = py_path.read_text(encoding="utf-8")
        if "__bibtex__" not in text:
            continue
        sources.extend(_iter_bibtex_Literals(ast.parse(text)))

    by_key: dict[str, str] = {}
    normalized_by_key: dict[str, str] = {}
    for raw in sources:
        for key, entry in _extract_bibtex_entries(raw):
            norm = " ".join(entry.split())
            if key in by_key:
                if normalized_by_key[key] != norm:
                    raise ValueError(f"Conflicting BibTeX entries for key {key!r}.")
                continue
            by_key[key] = entry
            normalized_by_key[key] = norm

    ordered = [by_key[k] for k in sorted(by_key, key=str.lower)]
    return "\n\n".join(ordered) + "\n", set(by_key)


def _parse_autosummary_options(
    lines: list[str], start: int
) -> tuple[list[str], str | None, list[str], set[str], int]:
    kept_options: list[str] = []
    kind: str | None = None
    tail_names: list[str] = []
    exclude_names: set[str] = set()
    i = start
    while i < len(lines) and re.match(r"^\s+:[A-Za-z0-9_-]+:", lines[i]):
        opt_match = re.match(r"^\s+:([A-Za-z0-9_-]+):\s*(.*)$", lines[i])
        if opt_match is None:
            raise ValueError(f"Invalid autosummary option line: {lines[i]!r}")
        opt_name, opt_val = opt_match.group(1), opt_match.group(2).strip()
        if opt_name == "kind":
            kind = opt_val
        elif opt_name == "tail":
            tail_names = [item.strip() for item in opt_val.split(",") if item.strip()]
        elif opt_name == "exclude":
            exclude_names.update(item.strip() for item in opt_val.split(",") if item.strip())
        else:
            kept_options.append(lines[i])
        i += 1
    return kept_options, kind, tail_names, exclude_names, i


def _consume_autosummary_body(lines: list[str], start: int) -> tuple[bool, int]:
    i = start
    has_explicit_items = False
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped == "":
            i += 1
        elif lines[i].startswith("   "):
            has_explicit_items = True
            i += 1
        else:
            break
    return has_explicit_items, i


def _select_autosummary_exports(
    module: object,
    public_exports: list[str],
    kind: str | None,
    tail_names: list[str],
    exclude_names: set[str],
) -> list[str]:
    selected = [n for n in public_exports if n not in exclude_names]
    if kind == "classes":
        selected = [n for n in selected if inspect.isclass(getattr(module, n))]
    elif kind == "functions":
        selected = [n for n in selected if not inspect.isclass(getattr(module, n))]
    if not tail_names:
        return selected
    tail_set = set(tail_names)
    selected_set = set(selected)
    return [
        *(n for n in selected if n not in tail_set),
        *(n for n in tail_names if n in selected_set),
    ]


def expand_api_autosummary(text: str) -> str:
    """Populates empty `.. autosummary::` directives in an API `.rst` page from `__all__`."""
    mod_match = re.search(r"^\.\.\s+(?:current)?module::\s+(\S+)", text, flags=re.M)
    if mod_match is None:
        return text

    module = importlib.import_module(mod_match.group(1))
    public_exports = [name for name in getattr(module, "__all__", ()) if not name.startswith("_")]

    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() != ".. autosummary::":
            out.append(lines[i])
            i += 1
            continue

        out.append(lines[i])
        kept_options, kind, tail_names, exclude_names, i = _parse_autosummary_options(lines, i + 1)
        out.extend(kept_options)
        body_start = i
        has_explicit_items, i = _consume_autosummary_body(lines, i)
        if has_explicit_items:
            out.extend(lines[body_start:i])
            continue

        selected = _select_autosummary_exports(
            module, public_exports, kind, tail_names, exclude_names
        )
        out.append("")
        out.extend(f"   {name}" for name in selected)
        if i < len(lines):
            out.append("")

    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _infer_detector_doc(cls: type) -> tuple[str, str, str]:
    custom = getattr(cls, "_detector_doc", None)
    if isinstance(custom, tuple) and len(custom) == 3:
        return custom
    doc = inspect.getdoc(cls) or cls.__name__
    first_line = doc.splitlines()[0].rstrip(".")
    sig = inspect.signature(cls.__init__)
    required = [f"``{name}``" for name in cls._required_init_params()]
    needs = ", ".join(required) if required else "Nothing"
    memory = (
        "Fixed: a window of ``window_size`` points" if "window_size" in sig.parameters else "Fixed"
    )
    return (first_line, needs, memory)


def _is_univariate_detector(cls: type) -> bool:
    return bool(cls._effective_input_kind() in ("univariate", "timestamped"))


def expand_detectors_tables(text: str) -> str:
    """Appends rows to `docs/detectors.rst` for any detector in `pysad.models.__all__` not yet listed."""
    documented = set(re.findall(r":class:`~pysad\.models\.([A-Za-z_]\w*)`", text))
    missing = [
        name for name in pysad.models.__all__ if is_detector_model(name) and name not in documented
    ]
    if not missing:
        return text

    multi_rows: list[str] = []
    uni_rows: list[str] = []
    for name in missing:
        cls = getattr(pysad.models, name)
        method, needs, memory = _infer_detector_doc(cls)
        row = (
            f"   * - :class:`~pysad.models.{name}`\n"
            f"     - {method}\n"
            f"     - {needs}\n"
            f"     - {memory}"
        )
        if _is_univariate_detector(cls):
            uni_rows.append(row)
        else:
            multi_rows.append(row)

    if multi_rows:
        marker = "\nUnivariate detectors\n--------------------"
        text = text.replace(marker, "\n" + "\n".join(multi_rows) + "\n" + marker, 1)
    if uni_rows:
        marker = "\nIntegrations\n------------"
        text = text.replace(marker, "\n" + "\n".join(uni_rows) + "\n" + marker, 1)
    return text


def _extract_citation_keys(doc: str, cite_pattern: re.Pattern[str]) -> list[str]:
    keys: list[str] = []
    for group in cite_pattern.findall(doc):
        for raw_key in group.split(","):
            key = raw_key.strip()
            if key and key not in keys:
                keys.append(key)
    return keys


def expand_detector_catalog(text: str) -> str:
    """Replaces the ``.. detector-catalog-table::`` marker with a list of every detector.

    Each row links to the detector's API reference, cites its paper, and gives its input kind.
    The table is rebuilt from ``pysad.models.__all__`` so it always matches the library.
    """
    marker = ".. detector-catalog-table::"
    if marker not in text:
        return text
    cite_pattern = re.compile(r":cite(?::[a-z]+)?:`([^`]+)`")
    rows: list[str] = []
    for name in pysad.models.__all__:
        cls = getattr(pysad.models, name, None)
        if cls is None or not is_detector_model(name):
            continue
        kind = cls._effective_input_kind()
        keys = _extract_citation_keys(inspect.getdoc(cls) or "", cite_pattern)
        citation = ", ".join(f":cite:`{key}`" for key in keys) if keys else "No paper citation"
        rows.append(
            f"   * - :class:`~pysad.models.{name}`\n     - {citation}\n     - {kind.title()}"
        )
    table = (
        ".. list-table::\n"
        "   :header-rows: 1\n"
        "   :widths: 30 38 32\n\n"
        "   * - Detector\n"
        "     - Paper\n"
        "     - Input kind\n" + "\n".join(rows)
    )
    return text.replace(marker, table, 1)


def _humanize_example_stem(stem: str) -> str:
    raw_words = stem.removeprefix("example_").split("_")
    words = [_EXAMPLE_ACRONYMS.get(w.lower(), w) for w in raw_words]
    if words and words[0] not in _EXAMPLE_ACRONYMS.values():
        words[0] = words[0].capitalize()
    return " ".join(words)


def _example_start_line(source: str, tree: ast.Module, doc: str | None) -> int:
    if doc is None or not tree.body:
        return 1
    first_stmt = tree.body[0]
    if not isinstance(first_stmt, ast.Expr) or first_stmt.end_lineno is None:
        return 1
    src_lines = source.splitlines()
    start_line = first_stmt.end_lineno + 1
    while start_line <= len(src_lines) and not src_lines[start_line - 1].strip():
        start_line += 1
    return start_line


def _render_example_section(py_path: Path) -> str:
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    doc = ast.get_docstring(tree)
    start_line = _example_start_line(source, tree, doc)

    if doc and "\n\n" in doc:
        first, rest = doc.split("\n\n", 1)
        title = first.strip().rstrip(".")
        prose = rest.strip()
    else:
        title = _humanize_example_stem(py_path.stem)
        prose = (doc or "").strip()

    underline = "~" * len(title)
    section_parts = [f"{title}\n{underline}"]
    if prose:
        section_parts.append(prose)
    inc = (
        f".. literalinclude:: ../examples/{py_path.name}\n"
        f"   :language: python\n"
        f"   :caption: examples/{py_path.name}"
    )
    if start_line > 1:
        inc += f"\n   :lines: {start_line}-"
    section_parts.append(inc)
    return "\n\n".join(section_parts)


def expand_examples_gallery(text: str, root: Path) -> str:
    """Replaces `.. auto-examples::` with sections for any `examples/example_*.py` not yet included."""
    marker = ".. auto-examples::"
    if marker not in text:
        return text

    included = set(
        re.findall(r"^\.\.\s+literalinclude::\s+\.\./examples/(example_\w+\.py)", text, re.M)
    )
    blocks = [
        _render_example_section(py_path)
        for py_path in sorted((root / "examples").glob("example_*.py"))
        if py_path.name not in included
    ]
    if not blocks:
        return text.replace(marker, "")
    gallery = "More examples\n-------------\n\n" + "\n\n".join(blocks)
    return text.replace(marker, gallery)


def _extract_drift_count(bench_tree: ast.Module) -> int:
    for node in bench_tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Name)
            and target.id == "DRIFT"
            and isinstance(node.value, ast.Dict)
        ):
            return len(node.value.keys)
    return 0


def doc_counts(root: Path) -> dict[str, int]:
    """Computes live counts exposed as reStructuredText substitutions across the docs."""
    num_detectors = sum(1 for name in pysad.models.__all__ if is_detector_model(name))
    bench_tree = ast.parse((root / "benchmarks" / "benchmark.py").read_text(encoding="utf-8"))
    return {
        "num_datasets": len(Data.datasets()),
        "num_detectors": num_detectors,
        "num_drift_streams": _extract_drift_count(bench_tree),
    }
