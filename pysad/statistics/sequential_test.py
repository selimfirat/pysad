from __future__ import annotations

import math
from collections.abc import Callable

from pysad.core.base_statistic import BaseStatistic

__bibtex__ = r"""
@article{wald1945sequential,
  author={Wald, Abraham},
  title={Sequential Tests of Statistical Hypotheses},
  journal={The Annals of Mathematical Statistics},
  volume={16},
  number={2},
  pages={117--186},
  year={1945},
  doi={10.1214/aoms/1177731118}
}
"""


class SPRTMeter(BaseStatistic):
    """Test two fixed distributions with Wald's sequential probability ratio.

    Follows the test for independent, identically distributed observations
    in :cite:`wald1945sequential`. Each update adds
    ``log_prob_alternative(x) - log_prob_null(x)`` to the statistic.
    The callbacks return scalar log densities or log probability masses
    under the two hypotheses, using the same measure. Use finite log
    likelihoods for observations in the common support.

    The lower threshold is ``log(beta / (1 - alpha))``.
    The upper threshold is ``log((1 - beta) / alpha)``.
    These are Wald's approximate thresholds for the requested error rates.
    If the statistic reaches the lower threshold, ``decision`` becomes 0.
    If it reaches the upper threshold, ``decision`` becomes 1.
    Between the thresholds, ``decision`` stays None.

    After a decision, updates leave the statistic and decision unchanged.
    Call ``reset`` to start a new test with the same distributions.
    This tests a stream against fixed hypotheses, without locating a change
    point or automatically restarting. The meter stores O(1) state.
    Each update adds O(1) work beyond the two callback evaluations.
    The meter does not support ``remove``.

    Args:
        log_prob_null (Callable[[float], float]): The log likelihood under
            the null hypothesis.
        log_prob_alternative (Callable[[float], float]): The log likelihood
            under the alternative hypothesis.
        alpha (float): The requested type I error rate (Default=0.05).
        beta (float): The requested type II error rate (Default=0.05).

    Attributes:
        lower_threshold (float): The log ratio limit for accepting the null.
        upper_threshold (float): The log ratio limit for accepting the alternative.
        decision (int | None): 0 for the null, 1 for the alternative, or None
            while the test continues.

    Raises:
        ValueError: If either error rate falls outside (0, 1), or their sum
            reaches or exceeds 1.

    Examples:
        Test two Bernoulli distributions with fixed success probabilities::

            from scipy.stats import bernoulli
            from pysad.statistics import SPRTMeter

            meter = SPRTMeter(bernoulli(0.2).logpmf, bernoulli(0.8).logpmf)
            for value in [1.0, 1.0, 1.0]:
                meter.update(value)
            print(meter.decision)  # 1 selects the alternative.
    """

    def __init__(
        self,
        log_prob_null: Callable[[float], float],
        log_prob_alternative: Callable[[float], float],
        alpha: float = 0.05,
        beta: float = 0.05,
    ) -> None:
        if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0 and alpha + beta < 1.0):
            raise ValueError("alpha and beta must lie in (0, 1) with a sum below 1.")
        self.log_prob_null = log_prob_null
        self.log_prob_alternative = log_prob_alternative
        self.alpha = alpha
        self.beta = beta
        self.lower_threshold = math.log(beta) - math.log1p(-alpha)
        self.upper_threshold = math.log1p(-beta) - math.log(alpha)
        self._log_ratio = 0.0
        self.decision: int | None = None

    def update(self, num: float) -> SPRTMeter:
        """Add an observation if the test still needs evidence.

        Args:
            num (float): The next observation.

        Returns:
            SPRTMeter: self.
        """
        if self.decision is not None:
            return self
        self._log_ratio += float(self.log_prob_alternative(num)) - float(self.log_prob_null(num))
        if self._log_ratio >= self.upper_threshold:
            self.decision = 1
        elif self._log_ratio <= self.lower_threshold:
            self.decision = 0
        return self

    def get(self) -> float:
        """Return the cumulative log ratio without changing state.

        Returns:
            float: The log ratio, or 0.0 before the first update.
        """
        return self._log_ratio

    def reset(self) -> SPRTMeter:
        """Clear the evidence and decision for a new test.

        Returns:
            SPRTMeter: self.
        """
        self._log_ratio = 0.0
        self.decision = None
        return self
