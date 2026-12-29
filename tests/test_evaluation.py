import csv
import io
import math
import pathlib

import matplotlib.pyplot as plt
import pytest
import torchvision.transforms.functional as tf

from dl_wc3_capstone.data import UnitDataSet
from dl_wc3_capstone.evaluation import (
    ClassMetrics,
    Prediction,
    accuracy,
    balanced_accuracy,
    class_metrics,
    confusion_csv,
    confusion_figure,
    confusion_matrix,
    mean_f1,
    metrics_csv,
    prediction_grid,
    read_metrics_csv,
)

EPISODES = pathlib.Path(__file__).resolve().parent.parent / "data" / "samples" / "coco_episodes"
CLASSES = ["castle", "house", "tower"]
# True and predicted class: 4 houses, 3 of them correct, and 1 castle predicted as house.
# There are no towers.
PAIRS = [(1, 1), (1, 1), (1, 1), (1, 0), (0, 1)]
MATRIX = confusion_matrix([Prediction(i, *pair) for i, pair in enumerate(PAIRS)], len(CLASSES))


def test_confusion_matrix_has_true_rows_and_predicted_columns() -> None:
    assert MATRIX.tolist() == [[0, 1, 0], [1, 3, 0], [0, 0, 0]]


def test_balanced_accuracy_is_the_mean_recall_of_classes_with_samples() -> None:
    assert accuracy(MATRIX) == pytest.approx(3 / 5)
    assert balanced_accuracy(MATRIX) == pytest.approx((0 + 3 / 4) / 2)


def test_class_metrics() -> None:
    castle, house, tower = class_metrics(MATRIX, CLASSES)
    assert castle == ("castle", 1, 0.0, 0.0)
    assert house == ("house", 4, 0.75, 0.75)
    assert tower.samples == 0
    assert math.isnan(tower.recall)
    assert math.isnan(tower.precision)


def test_metrics_csv_leaves_undefined_values_empty() -> None:
    assert metrics_csv(class_metrics(MATRIX, CLASSES)).splitlines() == [
        "class,samples,recall,precision",
        "castle,1,0.0000,0.0000",
        "house,4,0.7500,0.7500",
        "tower,0,,",
    ]


def test_f1_without_predictions_is_zero() -> None:
    assert ClassMetrics("house", 3, 0.0, math.nan).f1 == 0


def test_mean_f1_skips_other_and_classes_without_samples() -> None:
    rows = [
        ClassMetrics("castle", 2, 0.5, 1.0),
        ClassMetrics("house", 2, 1.0, 1.0),
        ClassMetrics("tower", 0, math.nan, 0.0),
        ClassMetrics("other", 5, 0.1, 0.1),
    ]
    assert mean_f1(rows) == pytest.approx((2 / 3 + 1) / 2)


def test_metrics_csv_round_trip() -> None:
    text = metrics_csv(class_metrics(MATRIX, CLASSES))
    assert metrics_csv(read_metrics_csv(text)) == text


def test_csv_keeps_class_names_with_delimiters() -> None:
    classes = ["castle", 'house, "large"', "tower"]
    rows = read_metrics_csv(metrics_csv(class_metrics(MATRIX, classes)))
    assert [r.name for r in rows] == classes
    header = next(csv.reader(io.StringIO(confusion_csv(MATRIX, classes))))
    assert header == ["true_class", *classes]


def test_confusion_csv() -> None:
    assert confusion_csv(MATRIX, CLASSES).splitlines() == [
        "true_class,castle,house,tower",
        "castle,0,1,0",
        "house,1,3,0",
        "tower,0,0,0",
    ]


def test_confusion_figure_has_no_row_for_classes_without_samples() -> None:
    fig = confusion_figure(MATRIX, CLASSES)
    ax = fig.axes[0]
    rows = [label.get_text() for label in ax.get_yticklabels()]
    columns = [label.get_text() for label in ax.get_xticklabels()]
    plt.close(fig)
    assert rows == ["castle (1)", "house (4)"]
    assert columns == CLASSES


def test_prediction_grid_limits_the_cells() -> None:
    annotations = EPISODES / "annotations" / "instances_default.json"
    dataset = UnitDataSet(annotations, EPISODES, ["episode_1", "episode_3"], tf.to_tensor)
    results = [Prediction(i, 0, 0) for i in range(len(dataset))]
    fig = prediction_grid(results, dataset, cols=2, max_cells=2)
    titles = [ax.get_title().splitlines()[0] for ax in fig.axes]
    plt.close(fig)
    assert titles == [dataset.name(0), dataset.name(2)]
