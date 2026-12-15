from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pysad import _kernels
from pysad.core.base_metric import BaseMetric
from pysad.evaluation.metrics import AUROCMetric
from pysad.statistics.basic import AverageMeter


class WindowedMetric(BaseMetric):
    """Evaluates a metric on consecutive windows of the stream and averages the window results :cite:`xstream,gokcesu2017online`.

    The distributions of the streaming model scores often change due to model collapse (i.e. becoming closer to the always loss=0) or appearing nonstationarities. Thus, the metrics such as ROC or AUC scores may change drastically. To prevent their effect, this class creates windows of size ``window_size``. It creates a new instance of ``metric_cls`` after every ``window_size`` instances. Windows that contain only one class (no anomalies or only anomalies) are skipped and do not contribute to the average.

    Args:
        metric_cls (class): The metric class to be windowed.
        window_size (int): The window size.
        ignore_nonempty_last (bool): Whether to ignore the score of the nonempty last window. The empty last window is always ignored (Default=True).
        **kwargs: Keyword arguments passed to ``metric_cls`` for every window, e.g. ``threshold`` for :class:`pysad.evaluation.PrecisionMetric`.

    Examples:
        >>> from pysad.evaluation import AUROCMetric, WindowedMetric
        >>> metric = WindowedMetric(AUROCMetric, window_size=2)
        >>> _ = metric.update_batch([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
        >>> metric.get()
        1.0
    """

    def __init__(
        self,
        metric_cls: type[BaseMetric],
        window_size: int,
        ignore_nonempty_last: bool = True,
        **kwargs: Any,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be a positive integer.")

        super().__init__()
        self.ignore_nonempty_last = ignore_nonempty_last
        self.window_size = window_size
        self.metric_cls = metric_cls
        self.metric_kwargs = kwargs

        self.metric = self._init_metric(**kwargs)

        self.score_meter = AverageMeter()
        self.step = 0
        self.num_windows = 1
        self._rust_engine = (
            _kernels.WindowedAurocEngine(
                window_size=int(window_size),
                ignore_nonempty_last=bool(ignore_nonempty_last),
            )
            if metric_cls is AUROCMetric
            and not kwargs
            and _kernels.should_use_rust(None, _kernels.WindowedAurocEngine)
            else None
        )

    def _init_metric(self, **kwargs: Any) -> BaseMetric:
        return self.metric_cls(**kwargs)

    def _complete_window(self) -> None:
        """Average the completed window score and start a new metric.

        Windows with only one class are skipped and do not contribute to the average.
        """
        self.num_windows += 1
        if self.metric.has_both_classes():
            score = cast(float, self.metric.get())
            self.score_meter.update(score)
        self.metric = self._init_metric(**self.metric_kwargs)

    def update(self, y_true: int, y_pred: float) -> WindowedMetric:
        """Updates the score with new true label and predicted score/label.

        Args:
            y_true (int): The ground truth label for the incoming instance.
            y_pred (float): The predicted score or label for the incoming instance.

        Returns:
            object: self.
        """
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            self._rust_engine.update(int(y_true), float(y_pred))
            self.step = int(self._rust_engine.step)
            self.num_windows = int(self._rust_engine.num_windows)
            return self
        if self._rust_engine is not None:
            self._rust_engine.update(int(y_true), float(y_pred))
        self.step += 1
        self.metric.update(y_true, y_pred)

        if self.step % self.window_size == 0:
            self._complete_window()

        return self

    def update_batch(self, y_true: Iterable[int], y_pred: Iterable[float]) -> WindowedMetric:
        """Updates the windowed metric with batches of true labels and predictions."""
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            yt_arr = (
                y_true
                if isinstance(y_true, np.ndarray)
                else np.asarray(list(y_true), dtype=np.int64)
            )
            yp_arr = (
                y_pred
                if isinstance(y_pred, np.ndarray)
                else np.asarray(list(y_pred), dtype=np.float64)
            )
            if yt_arr.dtype != np.int64:
                yt_arr = np.asarray(yt_arr, dtype=np.int64)
            self._rust_engine.update_batch(yt_arr, np.asarray(yp_arr, dtype=np.float64))
            self.step = int(self._rust_engine.step)
            self.num_windows = int(self._rust_engine.num_windows)
            return self
        if self._rust_engine is not None:
            yt_arr = np.asarray(
                list(y_true) if not isinstance(y_true, np.ndarray) else y_true, dtype=np.int64
            )
            yp_arr = np.asarray(
                list(y_pred) if not isinstance(y_pred, np.ndarray) else y_pred, dtype=np.float64
            )
            self._rust_engine.update_batch(yt_arr, yp_arr)
        yt: NDArray[Any] | list[int] = y_true if isinstance(y_true, np.ndarray) else list(y_true)
        yp: NDArray[Any] | list[float] = y_pred if isinstance(y_pred, np.ndarray) else list(y_pred)
        if len(yt) != len(yp):
            raise ValueError("y_true and y_pred must have the same length.")
        pos = 0
        n = len(yt)
        while pos < n:
            rem = self.window_size - (self.step % self.window_size)
            take = min(rem, n - pos)
            end = pos + take
            self.metric.update_batch(yt[pos:end], yp[pos:end])
            self.step += take
            if self.step % self.window_size == 0:
                self._complete_window()
            pos = end
        return self

    def get(self) -> float | None:
        """Obtains the averaged score.

        Returns:
            float: The average score of the windows that contain both classes.
            Returns None if no windows with both classes have been completed.
        """
        if self._rust_engine is not None and not _kernels.is_verify_mode():
            val = self._rust_engine.get()
            return None if val is None else float(val)
        if self.num_windows == 1:
            # No completed windows yet, return current metric if it has both classes
            if self.metric.has_both_classes():
                return self.metric.get()
            return None
        elif not self.ignore_nonempty_last and self.step % self.window_size != 0:
            if self.metric.has_both_classes():
                last = cast(float, self.metric.get())
                valid_windows = self.score_meter.num_items
                return (last + self.score_meter.get() * valid_windows) / (valid_windows + 1)
            else:
                # Last window is not valid, only count completed valid windows
                return self.score_meter.get() if self.score_meter.num_items > 0 else None
        else:
            return self.score_meter.get() if self.score_meter.num_items > 0 else None
