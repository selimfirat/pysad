"""Auto-discovery helpers for Sphinx documentation, API stubs, BibTeX, and example galleries."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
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


def discover_example_notebooks(root: Path) -> list[dict[str, object]]:
    """Auto-discover curated ``examples/*.ipynb`` notebooks sorted by gallery order."""
    examples_dir = root / "examples"
    items: list[dict[str, object]] = []
    for nb_path in sorted(examples_dir.glob("*.ipynb")):
        raw = json.loads(nb_path.read_text(encoding="utf-8"))
        gallery = raw.get("metadata", {}).get("pysad_gallery", {})
        title = gallery.get("title") or _humanize_example_stem(nb_path.stem)
        summary = gallery.get("summary") or ""
        category = gallery.get("category") or "Examples"
        order = int(gallery.get("order", 999))
        modules = list(gallery.get("modules", []))
        code_cells = [
            "\n".join(
                ln
                for ln in "".join(cell.get("source", ())).splitlines()
                if not ln.lstrip().startswith(("%", "!"))
            ).strip()
            for cell in raw.get("cells", [])
            if cell.get("cell_type") == "code"
        ]
        code_cells = [c for c in code_cells if c]
        visual_rel = f"_static/examples/{nb_path.stem}.png"
        has_visual = (root / "docs" / visual_rel).is_file()
        items.append(
            {
                "filename": nb_path.name,
                "stem": nb_path.stem,
                "title": title,
                "category": category,
                "order": order,
                "summary": summary,
                "modules": modules,
                "code": "\n\n".join(code_cells),
                "visual_rel": visual_rel if has_visual else None,
            }
        )
    items.sort(key=lambda item: (int(item["order"]), str(item["filename"])))
    return items


def _render_notebook_card(item: dict[str, object]) -> str:
    filename = str(item["filename"])
    stem = str(item["stem"])
    title = str(item["title"])
    category = str(item["category"])
    summary = str(item["summary"])
    visual_rel = item["visual_rel"]
    jl_url = f"https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path={filename}"
    colab_url = (
        f"https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/{filename}"
    )

    lines = ["   .. container:: example-gallery-card", ""]
    if visual_rel:
        lines.extend(
            [
                f"      .. image:: {visual_rel}",
                f"         :alt: {title}",
                "",
            ]
        )
    lines.extend(
        [
            "      .. container:: example-gallery-card-body",
            "",
            "         .. rst-class:: example-gallery-cat",
            "",
            f"         {category}",
            "",
            "         .. rst-class:: example-gallery-title",
            "",
            f"         :ref:`{title} <example-{stem}>`",
            "",
            "         .. rst-class:: example-gallery-summary",
            "",
            f"         {summary}",
            "",
            "         .. rst-class:: example-gallery-links",
            "",
            f"         `JupyterLite <{jl_url}>`__ · `Colab <{colab_url}>`__",
        ]
    )
    return "\n".join(lines)


def _render_notebook_section(item: dict[str, object]) -> str:
    filename = str(item["filename"])
    stem = str(item["stem"])
    title = str(item["title"])
    category = str(item["category"])
    summary = str(item["summary"])
    modules = list(item["modules"])  # type: ignore[arg-type]
    code = str(item["code"])
    visual_rel = item["visual_rel"]
    jl_url = f"https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path={filename}"
    colab_url = (
        f"https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/{filename}"
    )
    gh_url = f"https://github.com/selimfirat/pysad/blob/master/examples/{filename}"

    underline = "-" * len(title)
    parts = [f".. _example-{stem}:\n\n{title}\n{underline}"]
    meta_bits = [f"**Category:** {category}"]
    if modules:
        meta_bits.append("**Modules:** " + ", ".join(f"``{m}``" for m in modules))
    parts.append(" · ".join(meta_bits))
    if summary:
        parts.append(summary)
    parts.append(
        f"`Open in JupyterLite <{jl_url}>`__ · `Open in Colab <{colab_url}>`__ · `View {filename} on GitHub <{gh_url}>`__"
    )
    if visual_rel:
        parts.append(
            f".. figure:: {visual_rel}\n   :alt: {title}\n   :class: example-figure\n   :width: 100%"
        )
    if code:
        indented = "\n".join(f"   {line}" if line else "" for line in code.splitlines())
        parts.append(f".. code-block:: python\n   :caption: examples/{filename}\n\n{indented}")
    return "\n\n".join(parts)


def expand_examples_gallery(text: str, root: Path) -> str:
    """Replaces ``.. auto-examples::`` with a visual gallery of all ``examples/*.ipynb`` notebooks."""
    marker = ".. auto-examples::"
    if marker not in text:
        return text

    notebooks = discover_example_notebooks(root)
    if not notebooks:
        return text.replace(marker, "")

    cards_block = ".. container:: example-gallery-grid\n\n" + "\n\n".join(
        _render_notebook_card(item) for item in notebooks
    )
    sections_block = "\n\n".join(_render_notebook_section(item) for item in notebooks)
    return text.replace(marker, f"{cards_block}\n\n{sections_block}")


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
