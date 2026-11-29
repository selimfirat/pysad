"""
The :mod:`pysad.statistics` module contains methods to keep track of statistics on streaming data.
"""

from .adwin import ADWINMeter
from .basic import (
    AbsStatistic,
    AverageMeter,
    CountMeter,
    MaxMeter,
    MinMeter,
    SumMeter,
    SumSquaresMeter,
    VarianceMeter,
)
from .control_chart import EWMAControlChartMeter
from .cusum import CUSUMMeter
from .ddm import DDMMeter, EDDMMeter
from .exponential_moving_average_meter import ExponentialMovingAverageMeter
from .exponential_moving_variance_meter import ExponentialMovingVarianceMeter
from .fhddm import FHDDMMeter, FHDDMSAddMeter, FHDDMSMeter
from .geometric_moving_average_meter import GeometricMovingAverageMeter
from .hddm import HDDMAMeter, HDDMWMeter
from .kll import KLLMeter
from .kswin import KSWINMeter
from .online_periodicity_meter import OnlinePeriodicityMeter
from .page_hinkley import PageHinkleyMeter
from .quantiles import DDSketchMeter, MedianMeter, QuantileMeter
from .relative_error_quantile_meter import RelativeErrorQuantileMeter
from .running_statistic import RunningStatistic
from .sequential_test import SPRTMeter
from .sketch import CountMinSketchStatistic, HyperLogLogStatistic

__all__ = [
    "AbsStatistic",
    "ADWINMeter",
    "AverageMeter",
    "CountMeter",
    "CountMinSketchStatistic",
    "CUSUMMeter",
    "DDMMeter",
    "DDSketchMeter",
    "EDDMMeter",
    "EWMAControlChartMeter",
    "ExponentialMovingAverageMeter",
    "ExponentialMovingVarianceMeter",
    "FHDDMMeter",
    "FHDDMSAddMeter",
    "FHDDMSMeter",
    "GeometricMovingAverageMeter",
    "HDDMAMeter",
    "HDDMWMeter",
    "HyperLogLogStatistic",
    "KLLMeter",
    "KSWINMeter",
    "MaxMeter",
    "MedianMeter",
    "MinMeter",
    "OnlinePeriodicityMeter",
    "PageHinkleyMeter",
    "QuantileMeter",
    "RelativeErrorQuantileMeter",
    "RunningStatistic",
    "SPRTMeter",
    "SumMeter",
    "SumSquaresMeter",
    "VarianceMeter",
]
