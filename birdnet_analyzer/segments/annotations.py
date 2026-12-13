"""Training data from annotation tables.

The annotated stretches of the recordings are cut into segments as long as a training
sample, and each segment is saved in the folder named after the classes annotated in
it, which is how the training reads its labels.
"""

import logging
import math
import os
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from typing import NamedTuple

import numpy as np

import birdnet_analyzer.config as cfg
from birdnet_analyzer import audio
from birdnet_analyzer.segments.utils import _UNSAFE_FOLDER_CHARS, CutError, _Recording

logger = logging.getLogger(__name__)

SAMPLE_LENGTH = 3.0
MIN_OVERLAP = 0.5
NON_EVENT_FOLDER = "Noise"

# The attributes of the warnings the GUI shows in its language.
SKIPPED_TABLES = "skipped_tables"
RESULTS_AS_ANNOTATIONS = "results_as_annotations"
DROPPED_ANNOTATIONS = "dropped_annotations"
RECORDINGS_WITHOUT_AUDIO = "recordings_without_audio"
RENAMED_CLASSES = "renamed_classes"
LONG_FOLDERS = "long_folders"

_EPSILON = 1e-6
# Of a folder name, in bytes on macOS and Linux, in characters on Windows.
_MAX_NAME_LENGTH = 255
_FIELD_NAMES = {"Start Time": "begin", "End Time": "end", "Class": "class"}


class Annotation(NamedTuple):
    start: float
    end: float
    label: str | None


class Segment(NamedTuple):
    start: float
    end: float
    labels: tuple[str, ...]


class AnnotationColumnError(ValueError):
    """The annotation tables have no column for the begin, the end or the class."""

    def __init__(self, field: str, available: list[str]):
        from birdnet_analyzer.evaluation.preprocessing.utils import (
            _COLUMN_CANDIDATES,
        )

        candidates = ", ".join(_COLUMN_CANDIDATES["annotation"][field][:4])
        super().__init__(
            f"The annotation tables have no {_FIELD_NAMES[field]} column, such as "
            f"{candidates}. The columns found are: {', '.join(available) or 'none'}. "
            f'Name the column in the column mapping, e.g. {{"{field}": "..."}}.'
        )
        self.field = field
        self.available = available


class TrainingDataExistsError(ValueError):
    """The output folder already holds class folders with audio files."""

    def __init__(self, output: str, count: int):
        super().__init__(
            f"{output} already holds {count} audio files in class folders. Choose an "
            "empty output folder, so that no segments of an earlier extraction are "
            "trained on with the new ones."
        )
        self.output = output
        self.count = count


def _stretches(annotations: list[Annotation], length: float) -> list[list[float]]:
    stretches: list[list[float]] = []

    for a in sorted(annotations, key=lambda a: (a.start, a.end)):
        if stretches and a.start - stretches[-1][1] < length:
            stretches[-1][1] = max(stretches[-1][1], a.end)
        else:
            stretches.append([a.start, a.end])

    return stretches


def class_segments(
    annotations: list[Annotation], duration: float, length: float, min_overlap: float
) -> list[Segment]:
    """The segments of a recording's annotated stretches, with their classes.

    Annotations that overlap or are less than ``length`` apart form a stretch. The
    fewest segments of ``length`` that cover a stretch are laid end to end, centred
    on it and cut off at the start and the end of the recording. A segment gets the
    class of each annotation it holds ``min_overlap`` or half of, so every annotation
    gives its class to at least one segment. Segments without a class are left out.
    """
    windows = []

    for begin, end in _stretches(annotations, length):
        count = max(1, math.ceil((end - begin) / length - _EPSILON))
        first = (begin + end - count * length) / 2
        windows.extend(
            (max(0.0, first + i * length), min(duration, first + (i + 1) * length))
            for i in range(count)
        )

    starts = [start for start, _ in windows]
    ends = [end for _, end in windows]
    labels: list[set[str]] = [set() for _ in windows]

    for a in annotations:
        if a.label is None:
            continue

        needed = min(min_overlap, (a.end - a.start) / 2) - _EPSILON

        for i in range(bisect_right(ends, a.start), bisect_left(starts, a.end)):
            if min(a.end, ends[i]) - max(a.start, starts[i]) >= needed:
                labels[i].add(a.label)

    return [
        Segment(start, end, tuple(sorted(found, key=str.casefold)))
        for (start, end), found in zip(windows, labels, strict=True)
        if found
    ]


def free_segments(
    annotations: list[Annotation],
    taken: list[Segment],
    duration: float,
    length: float,
) -> list[tuple[float, float]]:
    """The segments of ``length`` that tile, from its start, each part of a recording
    that overlaps no annotation and no segment taken."""
    blocked = sorted(
        [(a.start, a.end) for a in annotations] + [(s.start, s.end) for s in taken]
    )
    free = []
    position = 0.0

    for start, end in [*blocked, (duration, duration)]:
        while position + length <= start + _EPSILON:
            free.append((position, min(duration, position + length)))
            position += length

        position = max(position, end)

    return free


def folder_label(name: str) -> str:
    """A class as the training reads it from a folder name: without the characters a
    folder name cannot hold, without the commas that separate classes, and without
    the leading "-" of a negative sample."""
    label = _UNSAFE_FOLDER_CHARS.sub("_", name).replace(",", "_").rstrip(" .")

    if label.startswith("-"):
        label = "_" + label[1:]

    return label or "_"


class _AnnotatedRecording(NamedTuple):
    key: str
    folder: str
    value: str | None


def _folder_parts(folder: str) -> list[str]:
    return [part.casefold() for part in re.split(r"[\\/]", folder) if part][::-1]


def _audio_index(audio_dir: str) -> dict[str, list[str]]:
    from birdnet_analyzer.evaluation.preprocessing.utils import recording_key

    index: dict[str, list[str]] = defaultdict(list)

    for root, dirs, files in os.walk(audio_dir):
        dirs[:] = sorted(name for name in dirs if not name.startswith("."))

        for name in sorted(files):
            if (
                not name.startswith(".")
                and name.rsplit(".", 1)[-1].lower() in cfg.ALLOWED_FILETYPES
            ):
                index[recording_key(name).casefold()].append(os.path.join(root, name))

    return index


def _folder_in(path: str, audio_dir: str) -> list[str]:
    try:
        folder = os.path.relpath(os.path.dirname(path), audio_dir)
    except ValueError:  # on another drive
        folder = os.path.dirname(path)

    return _folder_parts(folder)


def _shared_folders(parts: list[str], path: str, audio_dir: str) -> int:
    return len(os.path.commonprefix([parts, _folder_in(path, audio_dir)]))


def _unique_best(items, score):
    ranked = sorted(((score(item), i) for i, item in enumerate(items)), reverse=True)

    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None

    return items[ranked[0][1]]


def _audio_file(
    recording: _AnnotatedRecording, index: dict[str, list[str]], audio_dir: str
) -> str | None:
    """The audio file of a recording: the one of its name in the audio folder, of
    several the one whose folders end like the recording's, or else the file the
    table names by its full path."""
    candidates = index.get(recording.key.casefold(), [])

    if not candidates:
        value = recording.value

        return (
            value if value and os.path.isabs(value) and os.path.isfile(value) else None
        )

    parts = _folder_parts(recording.folder)

    return _unique_best(
        candidates, lambda path: _shared_folders(parts, path, audio_dir)
    )


def _shown_recording(recording: _AnnotatedRecording) -> str:
    folder = recording.folder.replace("\\", "/").rstrip("/")

    return f"{folder}/{recording.key}" if folder else recording.key


def _annotations_by_file(
    found: dict[_AnnotatedRecording, list[Annotation]],
    unusable: set[_AnnotatedRecording],
    audio_dir: str,
) -> tuple[dict[str, list[Annotation]], set[str], list[str], int]:
    """The annotations of each audio file, the files of ``unusable`` recordings, the
    recordings without a file, and the number of audio files without annotations.

    Of recordings of one name in different folders that would get the same audio
    file, it gets only the one whose folders end like its own.
    """
    index = _audio_index(audio_dir)
    claims: dict[str, list[_AnnotatedRecording]] = defaultdict(list)
    without_audio = []

    for recording in found:
        path = _audio_file(recording, index, audio_dir)

        if path is None:
            without_audio.append(recording)
        else:
            claims[path].append(recording)

    by_file = {}
    with_unusable = set()

    for path, recordings in claims.items():
        places = list(dict.fromkeys(tuple(_folder_parts(r.folder)) for r in recordings))
        place = (
            places[0]
            if len(places) == 1
            else _unique_best(
                places,
                lambda parts, path=path: _shared_folders(list(parts), path, audio_dir),
            )
        )
        kept = [r for r in recordings if tuple(_folder_parts(r.folder)) == place]
        without_audio.extend(r for r in recordings if r not in kept)

        if kept:
            by_file[path] = [a for r in kept for a in found[r]]

        if unusable.intersection(kept):
            with_unusable.add(path)

    audio_files = {path for paths in index.values() for path in paths}

    return (
        by_file,
        with_unusable,
        sorted({_shown_recording(r) for r in without_audio}, key=str.casefold),
        len(audio_files - set(by_file)),
    )


def _columns(path: str, given) -> dict[str, str | None]:
    from birdnet_analyzer.evaluation.preprocessing.utils import (
        detect_columns,
        table_columns,
    )

    available = table_columns(path)
    columns = {**detect_columns("annotation", available), **(given or {})}

    for field in _FIELD_NAMES:
        if not columns.get(field):
            raise AnnotationColumnError(field, available)

    return columns


def _report_skipped(skipped) -> None:
    if skipped:
        listing = "\n  ".join(f"{name} ({reason})" for name, reason in skipped)
        logger.warning(
            "These files of the annotation folder are not read, as they lack the "
            f"columns of the begin, the end or the class, or are no tables:\n  "
            f"{listing}",
            extra={SKIPPED_TABLES: [name for name, _ in skipped]},
        )


def read_annotations(
    path: str, columns=None
) -> tuple[
    dict[_AnnotatedRecording, list[Annotation]], set[_AnnotatedRecording], Counter
]:
    """The annotations of each recording in the tables at a path.

    The tables are read as the evaluation reads annotation tables. A row belongs to
    the recording its recording column names, or else to the one its table is named
    after; the recordings of tables without rows have no annotations. A row without
    a class is an annotation of no class, and rows without a begin and a later end
    are left out.

    Returns:
        The annotations by recording, the recordings with rows left out, and the
        number of rows without a begin and a later end ("times") and of those
        without a class ("class").
    """
    from birdnet_analyzer.evaluation.preprocessing.data_processor import (
        _label_spellings,
        _normalized_label,
        _recording,
        shift_sequence_times,
    )
    from birdnet_analyzer.evaluation.preprocessing.utils import (
        detect_columns,
        read_tables,
    )

    columns = _columns(path, columns)
    directory, file_name = (
        (os.path.dirname(path), os.path.basename(path))
        if os.path.isfile(path)
        else (path, None)
    )
    tables = read_tables(directory, "annotation", columns, file_name)
    _report_skipped(tables.skipped)
    table = tables.table
    confidence = detect_columns("prediction", table.columns)["Confidence"]

    if confidence:
        logger.warning(
            f"The annotation tables have a {confidence!r} column, like BirdNET's "
            "results. Make sure they are annotations: detections become training "
            "data only once each of them has been checked.",
            extra={RESULTS_AS_ANNOTATIONS: confidence},
        )

    start, end, label = columns["Start Time"], columns["End Time"], columns["Class"]
    shift_sequence_times(table, [start, end])
    labels = table[label].map(_normalized_label)
    spellings = _label_spellings(labels)
    recording_column = columns.get("Recording")
    values = (
        table[recording_column]
        if recording_column in table.columns
        else [None] * len(table)
    )
    found: dict[_AnnotatedRecording, list[Annotation]] = defaultdict(list)
    unusable: set[_AnnotatedRecording] = set()
    dropped: Counter = Counter()

    for name in tables.empty_files:
        key, folder, _ = _recording(None, name)
        found[_AnnotatedRecording(key, folder, None)] = []

    for value, source, begin, finish, name in zip(
        values, table["source_file"], table[start], table[end], labels, strict=True
    ):
        key, folder, _ = _recording(value, source)
        recording = _AnnotatedRecording(
            key, folder, value.strip() if isinstance(value, str) else None
        )

        if not finish > max(begin, 0):  # also False for a missing time
            dropped["times"] += 1
            unusable.add(recording)
            found.setdefault(recording, [])
            continue

        if not isinstance(name, str):
            dropped["class"] += 1

        found[recording].append(
            Annotation(
                float(begin),
                float(finish),
                spellings.get(name.casefold(), name) if isinstance(name, str) else None,
            )
        )

    logger.info(
        f"Read {len(table)} annotations of {len(found)} recordings from "
        f"{len(tables.files)} tables."
    )

    return found, unusable, dropped


class Plan(NamedTuple):
    """The segments to cut, by recording: start, end and folder of each, and the name
    their files start with. ``unreadable`` are the recordings that cannot be read."""

    segments: dict[str, list[tuple[float, float, str]]]
    names: dict[str, str]
    unreadable: list[str]


_DROPPED_TEXTS = {
    "times": "have no begin and end time, or do not end after they begin",
    "class": "have no class",
    "past_end": "begin after the end of their recording",
}


def _report_dropped(dropped: Counter) -> None:
    for reason, text in _DROPPED_TEXTS.items():
        if dropped[reason]:
            logger.warning(
                f"{dropped[reason]} annotations {text}, so they are not used.",
                extra={DROPPED_ANNOTATIONS: (reason, dropped[reason])},
            )


def _existing_training_files(output: str) -> int:
    if not os.path.isdir(output):
        return 0

    return sum(
        1
        for folder in os.scandir(output)
        if folder.is_dir()
        for entry in os.scandir(folder.path)
        if entry.is_file()
        and not entry.name.startswith(".")
        and entry.name.rsplit(".", 1)[-1].lower() in cfg.ALLOWED_FILETYPES
    )


def _file_names(paths, audio_dir: str) -> dict[str, str]:
    """The name the files of each recording start with: its own, or its path in the
    audio folder if another recording has the same name."""
    stems = {path: os.path.splitext(os.path.basename(path))[0] for path in paths}
    counts = Counter(stem.casefold() for stem in stems.values())
    names = dict(stems)

    for path, stem in stems.items():
        if counts[stem.casefold()] > 1:
            try:
                where = os.path.relpath(path, audio_dir)
            except ValueError:  # on another drive
                where = path

            names[path] = re.sub(
                r"[\\/:]+", "_", os.path.splitext(where)[0].replace("..", "")
            ).strip("_")

    return names


def plan(
    audio_dir: str,
    annotations: str,
    output: str,
    columns=None,
    audio_speed: float = 1.0,
    non_event_segments: int = 0,
) -> Plan:
    """The segments of the annotated recordings, see `training_segments`.

    Raises:
        AnnotationColumnError: If the tables have no column for the begin, the end or
            the class.
        TrainingDataExistsError: If the output folder already holds training data.
        birdnet_analyzer.evaluation.errors.EvaluationInputError: If there are no
            tables, or a time in them is not a number.
    """
    existing = _existing_training_files(output)

    if existing:
        raise TrainingDataExistsError(output, existing)

    found, unusable, dropped = read_annotations(annotations, columns)
    by_file, no_non_event, without_audio, unannotated = _annotations_by_file(
        found, unusable, audio_dir
    )

    if without_audio:
        listing = "\n  ".join(without_audio)
        logger.warning(
            "These recordings have annotations, but the audio folder has no file of "
            "their name, more than one, or one that a recording of the same name in "
            f"another folder also has, so their annotations are not used:\n  {listing}",
            extra={RECORDINGS_WITHOUT_AUDIO: without_audio},
        )

    if unannotated:
        logger.info(
            f"{unannotated} audio files have no annotation table, so they are not used."
        )

    length = SAMPLE_LENGTH * audio_speed
    planned: dict[str, list[Segment]] = {}
    free: list[tuple[str, float, float]] = []
    unreadable = []

    for path in sorted(by_file):
        try:
            duration = audio.get_audio_info(path)["duration"]
        except Exception as error:
            logger.error(f"Error: Cannot open audio file {path}", exc_info=error)
            unreadable.append(path)
            continue

        kept = []

        for a in by_file[path]:
            if a.start >= duration:
                dropped["past_end"] += 1
                no_non_event.add(path)
            else:
                kept.append(
                    a._replace(start=max(0.0, a.start), end=min(duration, a.end))
                )

        planned[path] = class_segments(
            kept, duration, length, MIN_OVERLAP * audio_speed
        )

        if non_event_segments and path not in no_non_event:
            free.extend(
                (path, start, end)
                for start, end in free_segments(kept, planned[path], duration, length)
            )

    _report_dropped(dropped)

    classes = sorted(
        {
            label
            for segments in planned.values()
            for s in segments
            for label in s.labels
        },
        key=str.casefold,
    )
    labels = {name: folder_label(name) for name in classes}
    renamed = [(name, label) for name, label in labels.items() if label != name]

    if renamed:
        listing = "\n  ".join(f"{name} -> {label}" for name, label in renamed)
        logger.warning(
            "These classes cannot be folder names as they are and are saved as:\n  "
            f"{listing}",
            extra={RENAMED_CLASSES: renamed},
        )

    to_cut: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    too_long: Counter = Counter()

    for path, segments in planned.items():
        for s in segments:
            folder = ",".join(
                sorted({labels[name] for name in s.labels}, key=str.casefold)
            )

            if len(folder.encode("utf-8")) > _MAX_NAME_LENGTH:
                too_long[folder] += 1
            else:
                to_cut[path].append((s.start, s.end, folder))

    if too_long:
        listing = "\n  ".join(too_long)
        logger.warning(
            f"{too_long.total()} segments are not saved, as the names of their "
            "classes together are longer than a folder name can be:\n  "
            f"{listing}",
            extra={LONG_FOLDERS: (too_long.total(), list(too_long))},
        )

    counts = Counter(folder for segments in to_cut.values() for *_, folder in segments)

    if counts:
        listing = "\n  ".join(
            f"{folder}: {count}"
            for folder, count in sorted(counts.items(), key=lambda c: c[0].casefold())
        )
        logger.info(f"Segments per class folder:\n  {listing}")

    if non_event_segments:
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        chosen = (
            sorted(rng.choice(len(free), non_event_segments, replace=False))
            if len(free) > non_event_segments
            else range(len(free))
        )

        for i in chosen:
            path, start, end = free[i]
            to_cut[path].append((start, end, NON_EVENT_FOLDER))

        logger.info(
            f"{NON_EVENT_FOLDER}: {len(chosen)} of the {len(free)} segments without "
            "annotations"
        )

    return Plan(
        {path: sorted(segments) for path, segments in to_cut.items()},
        _file_names(to_cut, audio_dir),
        unreadable,
    )


def cut_training_segments(
    path: str, output: str, name: str, segments: list[tuple[float, float, str]]
) -> None:
    """Saves the segments of a recording, each between its start and end in its
    folder, mono at the recording's sample rate.

    Raises:
        CutError: If the recording cannot be read or a segment not saved.
    """
    try:
        recording = _Recording(path, None, 1.0)
    except Exception as ex:
        raise CutError(f"Error: Cannot open audio file {path}") from ex

    with closing(recording):
        for start, end, folder in segments:
            try:
                sig = recording.read(start, end)

                if len(sig):
                    target = os.path.join(output, folder)
                    os.makedirs(target, exist_ok=True)
                    audio.save_signal(
                        sig,
                        os.path.join(target, f"{name}_{start:.3f}s_{end:.3f}s.wav"),
                        recording.sample_rate,
                    )
            except Exception as ex:
                raise CutError(f"Error: Cannot extract segments from {path}.") from ex
