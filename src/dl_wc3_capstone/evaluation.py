"""Metrics and plots of the predictions on one dataset split."""

import csv
import io
import math
import statistics
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from dl_wc3_capstone.data import OTHER, UnitDataSet


class Prediction(NamedTuple):
    """True and predicted class id of sample `sample_index` of a `UnitDataSet`."""

    sample_index: int
    true_id: int
    pred_id: int


class ClassMetrics(NamedTuple):
    """Metrics of one class. `recall` is NaN without samples, `precision` without predictions."""

    name: str
    samples: int
    recall: float
    precision: float

    @property
    def f1(self) -> float:
        """Harmonic mean of recall and precision. NaN without samples, 0 without predictions."""
        if math.isnan(self.recall):
            return math.nan
        if math.isnan(self.precision) or self.recall + self.precision == 0:
            return 0.0
        return 2 * self.recall * self.precision / (self.recall + self.precision)


def confusion_matrix(results: Sequence[Prediction], num_classes: int) -> np.ndarray:
    """Number of samples per true class (row) and predicted class (column)."""
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for r in results:
        matrix[r.true_id, r.pred_id] += 1
    return matrix


def class_metrics(matrix: np.ndarray, classes: Sequence[str]) -> list[ClassMetrics]:
    """Metrics of each class of a confusion matrix, in class id order."""
    rows = []
    for i, name in enumerate(classes):
        samples, predicted, correct = matrix[i].sum(), matrix[:, i].sum(), matrix[i, i]
        recall = float(correct / samples) if samples else math.nan
        precision = float(correct / predicted) if predicted else math.nan
        rows.append(ClassMetrics(name, int(samples), recall, precision))
    return rows


def accuracy(matrix: np.ndarray) -> float:
    """Fraction of correct predictions."""
    return float(np.trace(matrix) / matrix.sum())


def balanced_accuracy(matrix: np.ndarray) -> float:
    """Mean recall of the classes that have samples."""
    samples = matrix.sum(axis=1)
    present = samples > 0
    return float((np.diag(matrix)[present] / samples[present]).mean())


def mean_f1(rows: Sequence[ClassMetrics]) -> float:
    """Mean F1 of the classes that have samples, without the class `OTHER`. NaN without classes."""
    values = [r.f1 for r in rows if r.samples and r.name != OTHER]
    return statistics.fmean(values) if values else math.nan


def write_csv(rows: Iterable[Iterable[object]]) -> str:
    """CSV text with one line per row. Fields with delimiters or quotes are quoted."""
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    return text.getvalue()


def metrics_csv(rows: Sequence[ClassMetrics]) -> str:
    """CSV table with one line per class. NaN is an empty field."""

    def field(value: float) -> str:
        return "" if math.isnan(value) else f"{value:.4f}"

    lines = [(r.name, r.samples, field(r.recall), field(r.precision)) for r in rows]
    return write_csv([("class", "samples", "recall", "precision"), *lines])


def read_metrics_csv(text: str) -> list[ClassMetrics]:
    """Read a table written by `metrics_csv`."""

    def value(field: str) -> float:
        return float(field) if field else math.nan

    return [
        ClassMetrics(r["class"], int(r["samples"]), value(r["recall"]), value(r["precision"]))
        for r in csv.DictReader(io.StringIO(text))
    ]


def confusion_csv(matrix: np.ndarray, classes: Sequence[str]) -> str:
    """CSV table of a confusion matrix, with one line per true class."""
    lines = [(name, *row) for name, row in zip(classes, matrix.tolist(), strict=True)]
    return write_csv([("true_class", *classes), *lines])


def confusion_figure(matrix: np.ndarray, classes: Sequence[str]) -> Figure:
    """Plot a confusion matrix.

    A cell shows its number of samples. Its color is the fraction of the samples of the true
    class. Classes without samples have no row.

    Returns:
        The figure. The caller closes it.
    """
    present = np.flatnonzero(matrix.sum(axis=1))
    counts = matrix[present]
    fractions = counts / counts.sum(axis=1, keepdims=True)
    size = 3 + 0.35 * len(classes)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), labels=classes, rotation=90)
    row_labels = [f"{classes[i]} ({matrix[i].sum()})" for i in present.tolist()]
    ax.set_yticks(range(len(present)), labels=row_labels)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class (samples)")
    for row, col in zip(*np.nonzero(counts), strict=True):
        color = "white" if fractions[row, col] > 0.5 else "black"
        ax.text(col, row, str(counts[row, col]), ha="center", va="center", color=color, fontsize=7)
    fig.tight_layout()
    return fig


def prediction_grid(
    results: list[Prediction], dataset: UnitDataSet, cols: int = 6, max_cells: int = 60
) -> Figure:
    """Plot crops of `dataset` with their true and predicted classes.

    One cell per result. More than `max_cells` results are reduced to `max_cells` results at
    even distances in the list. Each cell shows the crop, the sample name, and the true and
    predicted class. The cell title is green for a correct prediction and red for a wrong one.

    Returns:
        The figure. The caller closes it.
    """
    if len(results) > max_cells:
        results = [results[i * len(results) // max_cells] for i in range(max_cells)]
    classes = dataset.classes
    rows = max(1, (len(results) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (index, true_id, pred_id) in zip(axes.flat[: len(results)], results, strict=True):
        ax.imshow(dataset.crop(index))
        ax.set_title(
            f"{dataset.name(index)}\ntrue: {classes[true_id]}\npred: {classes[pred_id]}",
            color="green" if true_id == pred_id else "red",
            fontsize=8,
        )
    fig.tight_layout()
    return fig
