"""The class folders of training and test data, as the training reads them."""

from __future__ import annotations

import os
from typing import Literal, NamedTuple

from birdnet_analyzer import utils
from birdnet_analyzer.config import ALLOWED_FILETYPES, NON_EVENT_CLASSES
from birdnet_analyzer.train.errors import TrainingInputError

Kind = Literal["class", "background", "negative", "folder"]
Problem = Literal[
    "empty",
    "single",
    "no_class",
    "untested",
    "always_present",
    "unknown_folder",
    "negative_untested",
    "same_folder",
]


class ClassCount(NamedTuple):
    """A label of the data, or with ``kind`` "folder" a test folder that is not used."""

    name: str
    recordings: int
    kind: Kind
    problem: Problem | None = None


def is_class(label: str) -> bool:
    """Whether a label is a class of the classifier, not background or negative."""
    return label.lower() not in NON_EVENT_CLASSES and not label.startswith("-")


def audio_files(folder: str) -> list[str]:
    """The recordings of a class folder, sorted by name."""
    return sorted(
        entry.path
        for entry in os.scandir(folder)
        if entry.is_file()
        and not entry.name.startswith(".")
        and entry.name.rsplit(".", 1)[-1].lower() in ALLOWED_FILETYPES
    )


def recordings_per_folder(path: str, folders=None) -> dict[str, int]:
    """The number of recordings in each given subfolder of a data folder, or in all."""
    if folders is None:
        folders = utils.list_subdirectories(path)

    return {
        folder: len(audio_files(os.path.join(path, folder)))
        for folder in sorted(folders)
    }


def used_test_folders(test_folders, train_folders) -> list[str]:
    """The test folders a training evaluates: those named like a training folder."""
    return [
        folder
        for folder in test_folders
        if folder in train_folders and not folder.startswith("-")
    ]


def _classes(folders) -> set[str]:
    return {
        label
        for folder in folders
        for label in utils.parse_folder_labels(folder)
        if is_class(label)
    }


def _negates(label: str, classes: set[str]) -> bool:
    return label.startswith("-") and label[1:] in classes


def check_class_folders(path: str, train_folders) -> None:
    """Raises unless the folder names give the classes a training needs."""
    train_folders = list(train_folders)
    classes = _classes(train_folders)

    if not classes:
        raise TrainingInputError(
            "validation-no-class-folders-in-training-data",
            f"No class folders were found in {path}. Put the recordings of "
            "each class into a subfolder named after the class. Folders named Noise, "
            'Other, Background or Silence and folders whose name starts with "-" do '
            "not count as classes.",
            path,
        )

    if len(classes) == 1:
        if any(folder.startswith("-") for folder in train_folders):
            raise TrainingInputError(
                "validation-no-negative-samples-in-binary-classification",
                'Folders whose name starts with "-" can only be used with two or '
                "more classes. With a single class, put the recordings without it "
                "into a folder named Noise, Other, Background or Silence.",
            )

        if not any(folder.lower() in NON_EVENT_CLASSES for folder in train_folders):
            raise TrainingInputError(
                "validation-non-event-samples-required-in-binary-classification",
                "Training a single class also needs recordings without it. Add a "
                "folder named Noise, Other, Background or Silence with such "
                "recordings next to the class folder.",
            )


def check_audio_files(recordings: dict[str, int]) -> None:
    """Raises if a training folder holds no recording."""
    empty = ", ".join(
        sorted(folder for folder, count in recordings.items() if not count)
    )

    if empty:
        raise TrainingInputError(
            "validation-no-audio-files-in-training-folders",
            "The following training data folders do not contain any supported audio "
            f"files: {empty}",
            empty,
        )


def too_few_files_error() -> TrainingInputError:
    return TrainingInputError(
        "validation-too-few-files-to-validate",
        "Too few files to validate on. At least one class needs two or more "
        "files, and a classifier for a single class also needs two or more "
        "non-event files.",
    )


def check_files_to_validate(recordings: dict[str, int]) -> None:
    """Raises unless files with a class and files without one are left to validate on.

    Negative samples only train, and so does a file that no other file shares its
    classes with.
    """
    classes = _classes(recordings)
    files: dict[frozenset[str], int] = {}

    for folder, count in recordings.items():
        labels = utils.parse_folder_labels(folder)

        if not any(_negates(label, classes) for label in labels):
            shared = frozenset(filter(is_class, labels))
            files[shared] = files.get(shared, 0) + count

    validated = [shared for shared, count in files.items() if count > 1]

    if not (any(validated) and any(shared != classes for shared in validated)):
        raise too_few_files_error()


def training_refusal(
    path: str, recordings: dict[str, int]
) -> TrainingInputError | None:
    """Why a training would not start, as far as the folder names and the number
    of their recordings tell."""
    try:
        check_class_folders(path, recordings)
        check_audio_files(recordings)
        check_files_to_validate(recordings)
    except TrainingInputError as error:
        return error

    return None


def _per_label(recordings: dict[str, int]) -> dict[str, int]:
    counts: dict[str, int] = {}

    for folder, count in recordings.items():
        for label in set(utils.parse_folder_labels(folder)):
            counts[label] = counts.get(label, 0) + count

    return dict(sorted(counts.items()))


def _kind(label: str) -> Kind:
    if label.startswith("-"):
        return "negative"

    return "class" if is_class(label) else "background"


def training_classes(recordings: dict[str, int]) -> list[ClassCount]:
    """The labels of training data with their recordings."""
    counts = _per_label(recordings)
    classes = _classes(recordings)
    background = sum(
        count
        for folder, count in recordings.items()
        if not any(
            is_class(label) or _negates(label, classes)
            for label in utils.parse_folder_labels(folder)
        )
    )
    rows = []

    for label, count in counts.items():
        kind = _kind(label)

        if not count:
            problem = "empty"
        elif kind == "negative":
            problem = None if label[1:] in classes else "no_class"
        elif count == 1 and (kind == "class" or background == 1):
            problem = "single"
        else:
            problem = None

        rows.append(ClassCount(label, count, kind, problem))

    return rows


def classes_of_test_data(path: str, training_path: str | None) -> list[ClassCount]:
    """The labels of the training data with their recordings in a test data folder.

    A test folder is used if the training data has a folder of the same name. Without
    training data to compare with, the labels of the test folder are listed.
    """
    recordings = recordings_per_folder(path)

    if not training_path or path == training_path:
        problem = "same_folder" if training_path else None

        return [
            ClassCount(
                label,
                count,
                _kind(label),
                "negative_untested" if _kind(label) == "negative" else problem,
            )
            for label, count in _per_label(recordings).items()
        ]

    trained = set(utils.list_subdirectories(training_path))
    used = {
        folder: recordings[folder] for folder in used_test_folders(recordings, trained)
    }
    rows = [
        ClassCount(
            folder,
            count,
            "folder",
            "negative_untested" if folder in trained else "unknown_folder",
        )
        for folder, count in recordings.items()
        if folder not in used
    ]
    unused = {row.name for row in rows}
    tested = _per_label(used)
    total = sum(used.values())

    for label in _per_label(dict.fromkeys(trained, 0)):
        kind = _kind(label)

        if kind == "negative" or label in unused:
            continue

        count = tested.get(label, 0)

        if kind != "class":
            problem = None
        elif not count:
            problem = "untested"
        else:
            problem = "always_present" if count == total else None

        rows.append(ClassCount(label, count, kind, problem))

    return sorted(rows, key=lambda row: row.name)
