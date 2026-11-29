Statistics
==========

.. module:: pysad.statistics

This module holds running statistics. Call ``update`` to add a value, then call
``get`` to read the statistic. Removable meters also support ``remove`` and can use
:class:`RunningStatistic` for windowed summaries. Each meter's class documentation
describes its supported operations.

:class:`CUSUMMeter` tracks shifts from a fixed target mean. Its ``get()`` method
returns the larger cumulative deviation. Its ``drift_detected`` flag reports
when this value exceeds ``threshold``. The next update restarts both sums.
:class:`PageHinkleyMeter` tracks deviations from a running mean. Its ``get()``
method returns the two-sided Page-Hinkley statistic. Its ``drift_detected``
flag reports when this value exceeds ``threshold`` after at least
``min_instances`` observations. The next update restarts both sums and the
running mean. Use :class:`CUSUMMeter` to track shifts from a fixed target mean.

:class:`SPRTMeter` tests two fixed reference distributions with Wald's sequential
probability ratio test :cite:`wald1945sequential`. Pass log density or log mass
functions for the null and alternative hypotheses. ``get()`` returns the cumulative
log likelihood ratio. ``decision`` returns None while the test continues, 0 for the
null, or 1 for the alternative. After either threshold crossing, updates stop
changing the evidence. Call ``reset()`` to start another test. The meter does not
support removal or a :class:`RunningStatistic` window.

:class:`ExponentialMovingAverageMeter` and
:class:`ExponentialMovingVarianceMeter` use the same weights. Both accept
``alpha`` in (0, 1] or a positive ``half_life`` in points. Pass only one option.
If you omit both options, both use ``alpha=0.1``. A half-life sets
``alpha = 1 - 0.5 ** (1 / half_life)``.

The first observation seeds the mean and sets the variance to zero.
Before any update, both meters return 0.0. For a prefix of length :math:`n`,
let :math:`q = 1 - \alpha`. The first observation has weight
:math:`w_1 = q^{n-1}`. Each later observation :math:`x_i` has weight
:math:`w_i = \alpha q^{n-i}`. These weights sum to one.
Use :math:`q^0 = 1`, including when ``alpha=1``.

The mean is :math:`\mu = \sum_{i=1}^{n} w_i x_i`. The population variance is
:math:`\sum_{i=1}^{n} w_i (x_i - \mu)^2`, without a sample bias correction.
For one observation, the variance is zero. If ``alpha=1``, only the latest
observation has weight and the variance stays zero.
Both meters use constant time and memory per update. Neither supports removal
or a :class:`RunningStatistic` window.

:class:`DDSketchMeter` also supports ``merge(other)`` to combine summaries of
partitioned streams without replaying the observations. The meters must have the
same ``relative_accuracy``. The receiver retains its ``q`` and ``max_buckets``,
and the source stays unchanged. Counts remain exact; quantiles whose buckets have
been collapsed in either meter may fall outside the relative-error guarantee.

:class:`KLLMeter` supports ``merge(other)`` to combine summaries of partitioned
streams. It merges and re-compacts compactors, bounding memory by :math:`O(k)`.
See ``examples/concept_drift_and_adaptation.ipynb`` in :doc:`../examples` for a streaming quantile and drift monitoring example.

:class:`RelativeErrorQuantileMeter` tracks relative rank accuracy with randomized
compactions from :cite:`cormode2021relative`. This differs from DDSketch's relative
value accuracy. Set ``high_rank_accuracy=True`` to protect the upper tail.
Larger ``k`` improves accuracy. ``max_items`` bounds the stream count and memory.
Updates and merges reject counts above this limit. Merging requires equal ``k``,
``max_items``, and ``high_rank_accuracy``. The receiver keeps its ``q``, and the
source stays unchanged. The meter uses the paper's fixed stream limit variant.
It does not use the changing capacities for unknown stream lengths.

.. autosummary::
   :nosignatures:
   :template: class.rst
   :toctree: ../generated
   :tail: AbsStatistic, RunningStatistic
