"""Derives user-facing keys from class names, so that registries need no hardcoded tables."""

import re


def snake_case(name: str) -> str:
    """Converts a class name such as ``HalfSpaceTrees`` or ``RSHash`` to ``half_space_trees``."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", spaced).lower()


def calibrator_alias(name: str) -> str:
    """Converts ``GaussianTailProbabilityCalibrator`` to the short key ``gaussian_tail``."""
    return snake_case(re.sub(r"(ProbabilityCalibrator|Calibrator)$", "", name))
