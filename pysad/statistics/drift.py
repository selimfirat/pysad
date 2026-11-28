"""
Compatibility module re-exporting drift detectors from their dedicated modules.

This module preserves the public API for code that imports from
``pysad.statistics.drift``. The implementations have been moved to:
- ``pysad.statistics.adwin``
- ``pysad.statistics.ddm``
- ``pysad.statistics.fhddm``
- ``pysad.statistics.hddm``
- ``pysad.statistics.kswin``
- ``pysad.statistics.page_hinkley``
"""

from .adwin import ADWINMeter
from .ddm import DDMMeter, EDDMMeter
from .fhddm import FHDDMMeter, FHDDMSAddMeter, FHDDMSMeter
from .hddm import HDDMAMeter, HDDMWMeter
from .kswin import KSWINMeter
from .page_hinkley import PageHinkleyMeter

__all__ = [
    "ADWINMeter",
    "DDMMeter",
    "EDDMMeter",
    "FHDDMMeter",
    "FHDDMSAddMeter",
    "FHDDMSMeter",
    "HDDMAMeter",
    "HDDMWMeter",
    "KSWINMeter",
    "PageHinkleyMeter",
]
