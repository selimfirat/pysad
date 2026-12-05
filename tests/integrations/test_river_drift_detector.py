import pickle

import pytest

pytest.importorskip("river", minversion="0.26.1")


def _page_hinkley_factory():
    from pysad.statistics import PageHinkleyMeter

    return PageHinkleyMeter(threshold=5.0, min_instances=1)


def _cusum_factory():
    from pysad.statistics import CUSUMMeter

    return CUSUMMeter(mean=10.0, delta=0.5, threshold=3.0)


@pytest.mark.parametrize(
    ("factory", "baseline", "shifted"),
    [
        (_page_hinkley_factory, [1.0], [100.0]),
        (_cusum_factory, [10.0], [20.0, 20.0, 20.0]),
    ],
    ids=["PageHinkleyMeter", "CUSUMMeter"],
)
def test_river_drift_detector_wraps_drift_meter(factory, baseline, shifted):
    from pysad.integrations import RiverDriftDetector

    detector = RiverDriftDetector(factory)
    for value in baseline:
        detector.update(value)
    assert not detector.drift_detected

    for value in shifted:
        detector.update(value)
    assert detector.drift_detected


def test_river_drift_detector_pickling():
    from pysad.integrations import RiverDriftDetector

    detector = RiverDriftDetector(_page_hinkley_factory)
    detector.update(1.0)
    detector.update(100.0)
    assert detector.drift_detected

    restored = pickle.loads(pickle.dumps(detector))
    assert restored.drift_detected == detector.drift_detected
    assert restored.meter_.num_items == detector.meter_.num_items


def test_river_drift_detector_is_river_drift_detector():
    from river.base import DriftDetector

    from pysad.integrations import RiverDriftDetector
    from pysad.statistics import PageHinkleyMeter

    detector = RiverDriftDetector(PageHinkleyMeter)
    assert isinstance(detector, DriftDetector)
