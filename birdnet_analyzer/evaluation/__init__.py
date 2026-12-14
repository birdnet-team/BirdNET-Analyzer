"""
Core script for assessing performance of prediction models against annotated data.

This script uses the `DataProcessor` and `PerformanceAssessor` classes to process
prediction and annotation data, compute metrics, and optionally generate plots. It
supports flexible configurations for columns, class mappings, and filtering based on
selected classes or recordings.
"""

import argparse
import logging
import os
import typing
from collections.abc import Sequence
from typing import Literal, NamedTuple

from birdnet_analyzer.evaluation.assessment.performance_assessor import (
    METRICS,
    PerformanceAssessor,
)
from birdnet_analyzer.evaluation.errors import EvaluationInputError
from birdnet_analyzer.evaluation.preprocessing.data_processor import DataProcessor
from birdnet_analyzer.evaluation.preprocessing.utils import (
    detect_columns,
    read_class_mapping,
    table_columns,
)
from birdnet_analyzer.utils import runtime_error_handler

if typing.TYPE_CHECKING:
    import numpy as np
    import pandas as pd

logger = logging.getLogger(__name__)

# The metrics the PerformanceAssessor understands; also the CLI's allowed choices.
VALID_METRICS = tuple(METRICS)
DEFAULT_METRICS = ("auroc", "precision", "recall", "f1", "ap")

# pandas writes a table with a block per column, as the data table, about 40 % slower
# than consolidated copies of a few rows at a time (300 classes).
_TABLE_BLOCK_CELLS = 2_000_000


class EvaluationResult(NamedTuple):
    """The outcome of :func:`process_data`.

    Besides the metrics and the tensors the assessment ran on, it carries the context
    a caller needs to explain the numbers: which recordings had predictions but no
    annotations (``unmatched_recordings``) or annotations but no predictions
    (``annotation_only_recordings``), which classes were empty (and therefore excluded
    from any aggregate score), and which files were skipped, as ``(side, path,
    reason)``. ``sample_data`` is the per-window matrix the metrics were derived
    from -- the same table the GUI offers as the "data table" download.
    """

    metrics_df: "pd.DataFrame"
    pa: PerformanceAssessor
    predictions: "np.ndarray"
    labels: "np.ndarray"
    classes: tuple[str, ...]
    unmatched_recordings: tuple[str, ...]
    empty_classes: tuple[str, ...]
    sample_data: "pd.DataFrame"
    annotation_only_recordings: tuple[str, ...] = ()
    skipped_files: tuple[tuple[str, str, str], ...] = ()


def write_data_table(table: "pd.DataFrame", path: str, sep: str = ",") -> None:
    """Writes the per-window table with the given separator and without the index."""
    if not path.lower().endswith((".csv", ".tsv")):
        # pandas compresses by the file name, which needs a single call.
        table.to_csv(path, sep=sep, index=False)
        return

    rows = max(1, _TABLE_BLOCK_CELLS // max(1, table.shape[1]))

    with open(path, "w", encoding="utf-8", newline="") as file:
        for start in range(0, max(1, len(table)), rows):
            table.iloc[start : start + rows].copy().to_csv(
                file, sep=sep, index=False, header=not start
            )


def build_assessor(
    processor: DataProcessor,
    selected_classes: Sequence[str] | None,
    selected_recordings: list[str] | None,
    threshold: float,
    metrics_list: tuple[str, ...],
) -> tuple[PerformanceAssessor, "np.ndarray", "np.ndarray", tuple[str, ...]]:
    """The assessor for the selected classes and recordings of a processor.

    Args:
        processor (DataProcessor): The processed predictions and annotations.
        selected_classes (Optional[Sequence[str]]): The classes to assess, all if
            ``None``.
        selected_recordings (Optional[List[str]]): The recordings to assess, all if
            ``None``.
        threshold (float): Confidence threshold for predictions.
        metrics_list (Tuple[str, ...]): Metrics to compute.

    Returns:
        The ``PerformanceAssessor``, the prediction and label tensors it assesses, and
        their classes.
    """
    predictions, labels, classes = processor.get_filtered_tensors(
        selected_classes, selected_recordings
    )
    pa = PerformanceAssessor(
        num_classes=len(classes),
        threshold=threshold,
        classes=classes,
        task="binary" if len(classes) == 1 else "multilabel",
        metrics_list=metrics_list,
    )

    return pa, predictions, labels, classes


def process_data(
    annotation_path: str,
    prediction_path: str,
    mapping_path: str | None = None,
    sample_duration: float = 3.0,
    min_overlap: float = 0.5,
    recording_duration: float | None = None,
    columns_annotations: dict[str, str] | None = None,
    columns_predictions: dict[str, str] | None = None,
    selected_classes: Sequence[str] | None = None,
    selected_recordings: list[str] | None = None,
    metrics_list: tuple[str, ...] = DEFAULT_METRICS,
    threshold: float = 0.1,
    class_wise: bool = False,
    averaging: Literal["macro", "micro", "weighted"] = "macro",
    score_unannotated_as_empty: bool = False,
) -> EvaluationResult:
    """
    Processes data, computes metrics, and prepares the performance assessment pipeline.

    Args:
        annotation_path (str): Path to the annotation file or folder.
        prediction_path (str): Path to the prediction file or folder.
        mapping_path (Optional[str]): Path to the class mapping JSON file,
            if applicable.
        sample_duration (float): Duration of each sample interval in seconds.
        min_overlap (float): Minimum overlap required between predictions and
            annotations.
        recording_duration (Optional[float]): Total duration of the recordings, if
            known.
        columns_annotations (Optional[Dict[str, str]]): Custom column mappings for
            annotations.
        columns_predictions (Optional[Dict[str, str]]): Custom column mappings for
            predictions.
        selected_classes (Optional[List[str]]): List of classes to include in the
            analysis.
        selected_recordings (Optional[List[str]]): List of recordings to include in the
            analysis.
        metrics_list (Tuple[str, ...]): Metrics to compute for performance assessment.
        threshold (float): Confidence threshold for predictions.
        class_wise (bool): Whether to calculate metrics on a per-class basis.
        averaging (Literal["macro", "micro", "weighted"]): How to aggregate the
            per-class metrics into the overall score. Ignored when ``class_wise`` is
            True.
        score_unannotated_as_empty (bool): Whether recordings that have predictions but
            no annotation file are kept and scored as all-negative (True) or dropped as
            unscoreable (False, the default).

    Returns:
        EvaluationResult: The metrics DataFrame, the ``PerformanceAssessor``, the
            prediction and label tensors, and the context (classes, unmatched
            recordings, empty classes, skipped files).

    Raises:
        EvaluationInputError: If an input cannot be evaluated; its ``code`` and
            ``details`` say why.
        ValueError: If a parameter is invalid.
    """
    class_mapping = read_class_mapping(mapping_path) if mapping_path else None

    annotation_dir, annotation_file = (
        (os.path.dirname(annotation_path), os.path.basename(annotation_path))
        if os.path.isfile(annotation_path)
        else (annotation_path, None)
    )
    prediction_dir, prediction_file = (
        (os.path.dirname(prediction_path), os.path.basename(prediction_path))
        if os.path.isfile(prediction_path)
        else (prediction_path, None)
    )

    processor = DataProcessor(
        prediction_directory_path=prediction_dir,
        prediction_file_name=prediction_file,
        annotation_directory_path=annotation_dir,
        annotation_file_name=annotation_file,
        class_mapping=class_mapping,
        sample_duration=sample_duration,
        min_overlap=min_overlap,
        columns_predictions=columns_predictions,
        columns_annotations=columns_annotations,
        recording_duration=recording_duration,
        score_unannotated_as_empty=score_unannotated_as_empty,
    )

    if not processor.matched_recordings:
        raise EvaluationInputError(
            "nothing-paired",
            "None of the annotation tables could be paired with a prediction table. "
            "Tables are paired by recording name: the file name without its extension "
            "and BirdNET or Raven suffixes, or the value in the Recording column.",
        )

    pa, predictions, labels, classes = build_assessor(
        processor, selected_classes, selected_recordings, threshold, metrics_list
    )

    metrics_df = pa.calculate_metrics(
        predictions,
        labels,
        per_class_metrics=class_wise,
        averaging=averaging,
        include_support=class_wise,
    )

    return EvaluationResult(
        metrics_df=metrics_df,
        pa=pa,
        predictions=predictions,
        labels=labels,
        classes=classes,
        unmatched_recordings=tuple(sorted(processor.unmatched_prediction_files)),
        empty_classes=pa.empty_classes(labels),
        # The processor ends here, so its table needs no copy.
        sample_data=processor.samples_df,
        annotation_only_recordings=tuple(sorted(processor.unmatched_annotation_files)),
        skipped_files=tuple(
            (side, path, reason)
            for side, tables in processor.tables.items()
            for path, reason in tables.skipped
        ),
    )


def _columns(kind: str, path: str, given: dict | None) -> dict[str, str | None]:
    """The columns detected in the tables at a path, with the given ones instead.

    A required field without a column keeps its default name, so the error names
    the columns that were found.
    """
    detected = {
        field: column or (None if field in ("Recording", "Duration") else field)
        for field, column in detect_columns(kind, table_columns(path)).items()
    }

    return {**detected, **(given or {})}


def _threshold_arg(value: str) -> float:
    """argparse type for ``--threshold``: a float strictly between 0 and 1.

    Fails at the parser with a clear message instead of deep inside the
    PerformanceAssessor, which requires ``0 < threshold < 1``.
    """
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"threshold must be a number between 0 and 1 (exclusive), got {value!r}"
        ) from None
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError(
            f"threshold must be between 0 and 1 (exclusive), got {value}"
        )
    return number


def evaluation_parser():
    """Build the argument parser for the evaluation CLI."""
    from birdnet_analyzer.cli import columns_arg, verbosity_args

    parser = argparse.ArgumentParser(
        description="Evaluate BirdNET predictions against annotations",
        parents=[verbosity_args()],
    )
    parser.add_argument(
        "--annotation_path",
        required=True,
        help="Path to an annotation table, or a folder searched for them (.txt, .csv)",
    )
    parser.add_argument(
        "--prediction_path",
        required=True,
        help="Path to a prediction table, or a folder searched for them (.txt, .csv)",
    )
    parser.add_argument(
        "--mapping_path",
        help="Path to a JSON file mapping predicted class names to annotated ones "
        "(optional)",
    )
    parser.add_argument(
        "--sample_duration", type=float, default=3.0, help="Sample duration in seconds"
    )
    parser.add_argument(
        "--min_overlap",
        type=float,
        default=0.5,
        help="Seconds an annotation or prediction must overlap a window to count "
        "for it",
    )
    parser.add_argument(
        "--recording_duration", type=float, help="Recording duration in seconds"
    )
    parser.add_argument(
        "--columns_annotations",
        type=columns_arg,
        help='JSON object naming the annotation tables\' column for "Start Time", '
        '"End Time", "Class", "Recording" and "Duration"; the fields it leaves out '
        "are detected from the tables' headers, null means no column",
    )
    parser.add_argument(
        "--columns_predictions",
        type=columns_arg,
        help='JSON object naming the prediction tables\' column for "Start Time", '
        '"End Time", "Class", "Confidence", "Recording" and "Duration"; the fields it '
        "leaves out are detected from the tables' headers, null means no column",
    )
    parser.add_argument(
        "--selected_classes", nargs="+", help="List of selected classes"
    )
    parser.add_argument(
        "--selected_recordings",
        nargs="+",
        help="Recordings to score, named as their files are without the extension and "
        "the BirdNET or Raven suffix (rec for rec.BirdNET.selection.table.txt)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=VALID_METRICS,
        default=list(DEFAULT_METRICS),
        help="List of metrics (accuracy is excluded by default; in this sample-based "
        "multilabel setting it is dominated by true negatives and misleadingly high)",
    )
    parser.add_argument(
        "--threshold",
        type=_threshold_arg,
        default=0.1,
        help="Threshold value, strictly between 0 and 1",
    )
    parser.add_argument(
        "--class_wise", action="store_true", help="Calculate class-wise metrics"
    )
    parser.add_argument(
        "--averaging",
        choices=["macro", "micro", "weighted"],
        default="macro",
        help="How to aggregate per-class metrics into the overall score",
    )
    parser.add_argument(
        "--score_unannotated_as_empty",
        action="store_true",
        help="Score recordings that have predictions but no annotation table as "
        "all-negative; without this option they are dropped",
    )
    parser.add_argument("--plot_metrics", action="store_true", help="Plot metrics")
    parser.add_argument(
        "--plot_confusion_matrix", action="store_true", help="Plot confusion matrix"
    )
    parser.add_argument(
        "--plot_metrics_all_thresholds",
        action="store_true",
        help="Plot metrics for all thresholds",
    )
    parser.add_argument(
        "--output_dir",
        help="Folder to write results_table.csv, data_table.csv and the requested "
        "plots to; without it the plots are shown",
    )

    return parser


@runtime_error_handler
def main():
    """
    Entry point for the script. Parses command-line arguments and orchestrates the
    performance assessment pipeline.
    """
    import matplotlib.pyplot as plt

    args = evaluation_parser().parse_args()

    result = process_data(
        annotation_path=args.annotation_path,
        prediction_path=args.prediction_path,
        mapping_path=args.mapping_path,
        sample_duration=args.sample_duration,
        min_overlap=args.min_overlap,
        recording_duration=args.recording_duration,
        columns_annotations=_columns(
            "annotation", args.annotation_path, args.columns_annotations
        ),
        columns_predictions=_columns(
            "prediction", args.prediction_path, args.columns_predictions
        ),
        selected_classes=args.selected_classes,
        selected_recordings=args.selected_recordings,
        metrics_list=args.metrics,
        threshold=args.threshold,
        class_wise=args.class_wise,
        averaging=args.averaging,
        score_unannotated_as_empty=args.score_unannotated_as_empty,
    )
    pa = result.pa
    predictions = result.predictions
    labels = result.labels

    logger.info(result.metrics_df)

    if result.empty_classes:
        logger.warning(
            "Classes with no positive annotations were excluded from the overall "
            "score: %s",
            ", ".join(result.empty_classes),
        )

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

        results_table_path = os.path.join(args.output_dir, "results_table.csv")
        result.metrics_df.to_csv(results_table_path, index=True)
        logger.info("Saved results table to %s", results_table_path)

        data_table_path = os.path.join(args.output_dir, "data_table.csv")
        write_data_table(result.sample_data, data_table_path)
        logger.info("Saved data table to %s", data_table_path)

    if args.plot_metrics:
        pa.plot_metrics(
            predictions,
            labels,
            per_class_metrics=args.class_wise,
            averaging=args.averaging,
        )
        if args.output_dir:
            plt.savefig(os.path.join(args.output_dir, "metrics_plot.png"))
        else:
            plt.show()

    if args.plot_confusion_matrix:
        pa.plot_confusion_matrix(predictions, labels)
        if args.output_dir:
            plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"))
        else:
            plt.show()

    if args.plot_metrics_all_thresholds:
        pa.plot_metrics_all_thresholds(
            predictions,
            labels,
            per_class_metrics=args.class_wise,
            averaging=args.averaging,
        )
        if args.output_dir:
            plt.savefig(os.path.join(args.output_dir, "metrics_all_thresholds.png"))
        else:
            plt.show()
