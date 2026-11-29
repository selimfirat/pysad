"""Pure-stdlib parser for documented example outputs in ``docs/examples.rst``."""

from __future__ import annotations

import re

_SECTION_SPLIT_RE = re.compile(r"\n(?=\S[^\n]*\n[-~^]{3,}\n)")
_INCLUDE_RE = re.compile(r"^\.\.\s+literalinclude::\s+\.\./examples/(example_\w+\.py)", re.M)
_OUTPUT_RE = re.compile(
    r"(It prints:|The script ends with:)\n\n\.\.\s+code-block::\s+text\n\n((?: {3}.+\n?)+)"
)


def parse_documented_example_outputs(text: str) -> dict[str, tuple[str, str]]:
    """Extracts ``{example_name: ('exact' | 'endswith', expected_stdout)}`` from ``docs/examples.rst``."""
    outputs: dict[str, tuple[str, str]] = {}
    for section in _SECTION_SPLIT_RE.split(text):
        inc = _INCLUDE_RE.search(section)
        if inc is None:
            continue
        match = _OUTPUT_RE.search(section)
        if match is None:
            continue
        mode = "endswith" if match.group(1).startswith("The script") else "exact"
        expected = "\n".join(line[3:] for line in match.group(2).rstrip("\n").splitlines())
        outputs[inc.group(1)] = (mode, expected)
    return outputs
