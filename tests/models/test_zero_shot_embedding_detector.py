"""Public-behavior tests for ZeroShotEmbeddingDetector normalization and scoring paths."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import softmax

from pysad.models import ZeroShotEmbeddingDetector

_ANCHORS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)


def test_score_partial_lazily_initializes_anchors() -> None:
    # A fresh model scores without a prior fit_partial call. Anchor
    # normalization happens on the first score_partial call.
    model = ZeroShotEmbeddingDetector(semantic_anchors=_ANCHORS)
    score = model.score_partial(np.array([1.0, 0.0, 0.0, 0.0]))
    assert isinstance(score, float)
    assert -1.0 < score < 0.0


def test_fit_score_partial_returns_python_float() -> None:
    model = ZeroShotEmbeddingDetector(semantic_anchors=_ANCHORS)
    score = model.fit_score_partial(np.array([1.0, 0.0, 0.0, 0.0]))
    assert type(score) is float
    assert -1.0 <= score <= 0.0


def test_fit_partial_then_score_matches_direct_score() -> None:
    x = np.array([1.0, 0.0, 0.0, 0.0])
    direct = ZeroShotEmbeddingDetector(semantic_anchors=_ANCHORS)
    lazy = ZeroShotEmbeddingDetector(semantic_anchors=_ANCHORS)
    lazy.fit_partial(x)
    assert direct.score_partial(x) == lazy.score_partial(x)


def test_normalize_false_skips_l2_normalization() -> None:
    anchors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    model = ZeroShotEmbeddingDetector(semantic_anchors=anchors, temperature=1.0, normalize=False)
    x = np.array([1.0, 0.0], dtype=np.float64)
    score = model.score_partial(x)
    expected = -float(np.max(softmax(np.array([1.0, 0.0]))))
    assert score == pytest.approx(expected)


def test_zero_norm_input_keeps_zero_vector() -> None:
    model = ZeroShotEmbeddingDetector(semantic_anchors=_ANCHORS, normalize=True)
    score = model.score_partial(np.zeros(4, dtype=np.float64))
    # A zero vector takes the zero-norm path, so all similarities are zero,
    # the softmax is uniform, and the score is the negative max probability.
    assert score == pytest.approx(-1.0 / _ANCHORS.shape[0])


def test_dimension_mismatch_raises_value_error() -> None:
    # Construction succeeds because anchors are initialized lazily. The
    # dimension check runs on the first score_partial call.
    model = ZeroShotEmbeddingDetector(semantic_anchors=np.zeros((2, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="does not match"):
        model.score_partial(np.zeros(4, dtype=np.float64))
