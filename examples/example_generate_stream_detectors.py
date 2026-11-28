"""Compare detectors on a synthetic stream."""

import numpy as np

from pysad.evaluation import AUROCMetric
from pysad.models import LODA, HalfSpaceTrees, RSForest, xStream
from pysad.utils import ArrayStreamer, generate_stream, get_minmax_array


def evaluate_detector(model, X: np.ndarray, y: np.ndarray) -> float:
    metric = AUROCMetric()
    for x, label in ArrayStreamer().iter(X, y):
        score = model.fit_score_partial(x)
        metric.update(label, score)
    return metric.get()


if __name__ == "__main__":
    X, y = generate_stream(random_state=0)
    mins, maxes = get_minmax_array(X)

    detectors = {
        "LODA": lambda: LODA(random_state=0),
        "xStream": lambda: xStream(random_state=0),
        "HalfSpaceTrees": lambda: HalfSpaceTrees(
            feature_mins=mins, feature_maxes=maxes, random_state=0
        ),
        "RSForest": lambda: RSForest(random_state=0),
    }

    print("Comparing detectors on synthetic stream:")
    print(f"Stream: {X.shape[0]} instances, {X.shape[1]} features, {int(y.sum())} anomalies")
    for name, make_model in detectors.items():
        auroc = evaluate_detector(make_model(), X, y)
        print(f"{name:>15}: AUROC {auroc:.3f}")
