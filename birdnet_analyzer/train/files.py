"""The files of a trained classifier, as the training names them."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Collection

# The model of each format first, then its labels.
_FORMAT_FILES = {
    "tflite": (".tflite", "_Labels.txt"),
    "raven": ("", "_Labels.txt"),
    "detached": ("_detached.tflite", "_detached", "_detached_Labels.txt"),
}
_MODELS = {".tflite", "", "_detached.tflite", "_detached"}


def format_files(output: str, model_formats: Collection[str]) -> list[str]:
    """The models and label files a training to ``output`` writes in these formats,
    each a file or, for a Raven or detached model, a folder."""
    stem = output.removesuffix(".tflite")

    return list(
        dict.fromkeys(
            stem + suffix
            for model_format in model_formats
            for suffix in _FORMAT_FILES[model_format]
        )
    )


class EarlierClassifier(NamedTuple):
    """The models and label files of a classifier already at the path of a
    training: those the training writes again and those it leaves."""

    replaced: list[str]
    kept: list[str]


def earlier_classifier(
    output: str, model_formats: Collection[str]
) -> EarlierClassifier:
    """The models and label files of a classifier at ``output`` that a training in
    these formats finds; none unless a model of it is there."""
    stem = output.removesuffix(".tflite")
    found = [p for p in format_files(output, _FORMAT_FILES) if os.path.exists(p)]

    if not any(path.removeprefix(stem) in _MODELS for path in found):
        return EarlierClassifier([], [])

    written = set(format_files(output, model_formats))

    return EarlierClassifier(
        [path for path in found if path in written],
        [path for path in found if path not in written],
    )
