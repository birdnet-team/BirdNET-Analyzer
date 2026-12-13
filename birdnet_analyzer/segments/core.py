import os
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Literal


def _extract_segments_wrapper(entry, output, seg_length, audio_speed):
    from birdnet_analyzer.segments.utils import cut_segments

    cut_segments(entry[0], output, seg_length, entry[1], audio_speed=audio_speed)


def _cut_training_segments_wrapper(entry, output):
    from birdnet_analyzer.segments.annotations import cut_training_segments

    cut_training_segments(entry[0], output, *entry[1:])


def _cut_all(cut, jobs, threads, on_update) -> list[tuple[str, bool]]:
    """Runs ``cut`` on each job, whose first item is the path of its recording."""
    import concurrent.futures

    from birdnet_analyzer.segments.utils import CutError, report

    result_list: list[tuple[str, bool]] = []

    if threads < 2:
        for i, job in enumerate(jobs, start=1):
            if on_update is not None:
                on_update((i, len(jobs)))

            try:
                cut(job)
            except CutError as error:
                report(error)
                result_list.append((job[0], False))
            else:
                result_list.append((job[0], True))

        return result_list

    with concurrent.futures.ProcessPoolExecutor(max_workers=threads) as executor:
        futures = {executor.submit(cut, job): job[0] for job in jobs}

        for i, f in enumerate(concurrent.futures.as_completed(futures), start=1):
            if on_update is not None:
                on_update((i, len(jobs)))

            try:
                f.result()
            except CutError as error:
                report(error)
                result_list.append((futures[f], False))
            else:
                result_list.append((futures[f], True))

    return result_list


def _read_slist(slist: str | os.PathLike | Collection[str]) -> list[str]:
    if not isinstance(slist, str | os.PathLike):
        return list(slist)

    path = Path(slist)

    if path.is_dir():
        path /= "species_list.txt"

    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _read_species_min_conf(
    species_min_conf: str | os.PathLike | Mapping[str, float], max_conf: float
) -> dict[str, float]:
    from birdnet_analyzer.utils import read_species_min_conf

    if isinstance(species_min_conf, str | os.PathLike):
        min_confs = read_species_min_conf(species_min_conf)
    else:
        min_confs = dict(species_min_conf)

    if not min_confs:
        raise ValueError("The minimum confidences per species name no species.")

    for species, min_conf in min_confs.items():
        if not 0 <= min_conf < 1:
            raise ValueError(
                f"The minimum confidence of {species}, {min_conf:g}, is outside [0, 1)."
            )

        if min_conf >= max_conf:
            raise ValueError(
                f"The minimum confidence of {species}, {min_conf:g}, is not below "
                f"the maximum confidence {max_conf:g}."
            )

    return min_confs


def segments(
    audio_input: str,
    output: str | None = None,
    results: str | None = None,
    *,
    min_conf: float = 0.25,
    max_conf: float = 1.0,
    max_segments: int = 100,
    percent: float | None = None,
    slist: str | os.PathLike | Collection[str] | None = None,
    species_min_conf: str | os.PathLike | Mapping[str, float] | None = None,
    audio_speed: float = 1.0,
    seg_length: float = 3.0,
    threads: int = 1,
    collection_mode: Literal["random", "confidence", "balanced"] = "random",
    n_bins: int = 10,
    on_update: Callable[[tuple[int, int]], None] | None = None,
):
    """
    Processes audio files to extract segments based on detection results.
    Args:
        audio_input (str): Path to the input folder containing audio files. Audio
            files that are no longer where a combined result table names them are
            looked up here.
        output (str | None, optional): Path to the output folder where segments will be
            saved. If not provided, the input folder will be used as the output folder.
            Defaults to None.
        results (str | None, optional): Path to the folder containing detection result
            files. If not provided, the input folder will be used. Defaults to None.
        min_conf (float, optional): Minimum confidence threshold for detections to be
            considered. Defaults to 0.25.
        max_conf (float, optional): Maximum confidence threshold for detections to be
            considered. Defaults to 1.0.
        max_segments (int, optional): Maximum number of segments to extract per
            species. At least n_bins in the balanced mode. Defaults to 100.
        percent (float | None, optional): Percentage of each species' detections
            to extract instead of max_segments, rounded up so every species keeps at
            least one. Values in (0, 100]. Not available in the balanced mode.
            Defaults to None.
        slist (str | os.PathLike | Collection[str] | None, optional): The species
            to extract segments of: a species list file with one species per line,
            a folder holding "species_list.txt", or the species themselves. A
            species is named by its "Scientific name_Common name" label, its
            scientific name or its common name, which match the names in the result
            files whatever their case. Species that are not in the results are
            logged. Defaults to None, all species.
        species_min_conf (str | os.PathLike | Mapping[str, float] | None, optional):
            Minimum confidences that replace min_conf for the species they name,
            named as in slist: a file with a species and its minimum confidence on
            each line, see `birdnet_analyzer.utils.read_species_min_conf`, or a
            mapping. Each is in [0, 1) and below max_conf. Species that are not in
            the results are logged. Defaults to None.
        audio_speed (float, optional): Speed factor for audio processing.
            Defaults to 1.0.
        seg_length (float, optional): Length of each audio segment in seconds.
            Defaults to 3.0.
        threads (int, optional): Number of CPU threads to use for parallel processing.
            Defaults to 1.
        collection_mode (Literal["random", "confidence", "balanced"], optional): Mode
            for collecting segments.
            random: Collects segments randomly from the detections.
            confidence: Collects the segments with highest confidence.
            balanced: Collects segments with a balanced distribution of confidence
            levels.
            Defaults to "random".
        n_bins (int, optional): Number of bins for confidence distribution when using
            the "balanced" collection mode. Each bin gets at most max_segments
            divided by n_bins, rounded down. Defaults to 10.
        on_update (Callable[[tuple[int, int]], None] | None, optional): Called with
            ``(i, n_files)`` as the audio files are processed. Defaults to None.

    Raises:
        ValueError: If percent is outside (0, 100] or used in the balanced mode,
            max_segments is below n_bins in the balanced mode, slist or
            species_min_conf names no species or none that is in the results, or a
            minimum confidence of species_min_conf is outside [0, 1), not below
            max_conf, or one of two that name the same species in the results.
        birdnet_analyzer.utils.SpeciesFileError: If a line of a species_min_conf
            file cannot be read.

    Returns:
        list[tuple[str, bool]]: A list of tuples containing the path to an audio file
        and a boolean indicating whether its segments were extracted successfully.
    Notes:
        - The function uses multiprocessing for parallel processing if `threads` is
        greater than 1.
    """
    if percent is not None:
        if not 0 < percent <= 100:
            raise ValueError(
                f"The percentage must be above 0 and at most 100, not {percent:g}."
            )

        if collection_mode == "balanced":
            raise ValueError(
                "A percentage can't be used in the balanced mode. Use a maximum number "
                "of segments or another collection mode."
            )
    elif collection_mode == "balanced" and max_segments < n_bins:
        raise ValueError(
            f"A maximum of {max_segments} segments over {n_bins} bins leaves every "
            "bin empty: the balanced mode divides the maximum among the bins, rounded "
            f"down. Use a maximum of at least {n_bins} or fewer bins."
        )

    if slist is not None:
        slist = _read_slist(slist)

        if not slist:
            raise ValueError("The species list names no species.")

    if species_min_conf is not None:
        species_min_conf = _read_species_min_conf(species_min_conf, max_conf)

    import concurrent.futures

    from birdnet_analyzer.segments.utils import (
        CutError,
        extract_segments,
        parse_files,
        parse_folders,
        relocate_audio,
        report,
    )

    output = output or audio_input
    results = results or audio_input
    result_collection = parse_folders(audio_input, results)
    file_list = relocate_audio(
        parse_files(
            result_collection,
            max_segments=max_segments,
            collection_mode=collection_mode,
            n_bins=n_bins,
            min_conf=min_conf,
            max_conf=max_conf,
            percent=percent,
            slist=slist,
            species_min_conf=species_min_conf,
        ),
        audio_input,
    )
    result_list: list[tuple[str, bool]] = []

    if threads < 2:
        for i, (path, segments) in enumerate(file_list, start=1):
            if on_update is not None:
                on_update((i, len(file_list)))

            result_list.append(
                extract_segments(
                    path, output, seg_length, segments, audio_speed=audio_speed
                )
            )
    else:
        import functools

        bound_wrapper = functools.partial(
            _extract_segments_wrapper,
            output=output,
            seg_length=seg_length,
            audio_speed=audio_speed,
        )

        with concurrent.futures.ProcessPoolExecutor(max_workers=threads) as executor:
            futures = {executor.submit(bound_wrapper, arg): arg[0] for arg in file_list}

            for i, f in enumerate(concurrent.futures.as_completed(futures), start=1):
                if on_update is not None:
                    on_update((i, len(file_list)))

                try:
                    f.result()
                except CutError as error:
                    # Here, as a helper process may have no log handlers.
                    report(error)
                    result_list.append((futures[f], False))
                else:
                    result_list.append((futures[f], True))

    return result_list


def training_segments(
    audio_input: str,
    annotations: str,
    output: str,
    *,
    columns: Mapping[str, str | None] | None = None,
    audio_speed: float = 1.0,
    non_event_segments: int = 0,
    threads: int = 1,
    on_update: Callable[[tuple[int, int]], None] | None = None,
) -> list[tuple[str, bool]]:
    """
    Cuts training data for a custom classifier out of annotated recordings.

    The annotations of a recording that overlap or are less than one segment apart
    form a stretch. A segment is as long as a training sample, 3 seconds at the audio
    speed: 3 seconds of the recording at speed 1, 0.3 seconds at speed 0.1. The fewest
    segments that cover a stretch are laid end to end, centred on it and cut off at
    the start and the end of the recording. A segment gets the class of each
    annotation it holds half of, or a sixth of its own length of (0.5 seconds at
    speed 1). Each segment with a class is saved in the folder of its classes, sorted
    and separated by commas, as the training reads multi-label data, named after its
    recording and its start and end in seconds. The files are mono and keep the
    sample rate of the recording, so the training applies the audio speed, which has
    to be the same there.

    Args:
        audio_input (str): The folder of the recordings, searched recursively. A
            recording's annotations are matched to the audio file of its name,
            ignoring case.
        annotations (str): An annotation table, or a folder searched recursively for
            them (.txt, .csv): Raven selection tables or other tables with a begin,
            an end and a class column, read as the evaluation reads annotations. A
            row belongs to the recording its recording column names, such as Raven's
            "Begin File", or else to the one its table is named after. A table
            without rows marks a recording without calls.
        output (str): The folder of the training data. It must not hold class
            folders with audio files.
        columns (Mapping[str, str | None] | None, optional): The column of
            "Start Time", "End Time", "Class" and "Recording", for those that are not
            detected from the tables' headers. Defaults to None.
        audio_speed (float, optional): The audio speed the classifier is trained
            with. Defaults to 1.0.
        non_event_segments (int, optional): The most segments without annotations
            to save in the folder "Noise" as non-event data, picked at random from
            all those that overlap no annotation and no other segment, of the
            recordings without rows left out for their times. Only right if every
            call in the recordings is annotated. Defaults to 0.
        threads (int, optional): Number of CPU threads to cut with. Defaults to 1.
        on_update (Callable[[tuple[int, int]], None] | None, optional): Called with
            ``(i, n_files)`` as the recordings are cut. Defaults to None.

    Raises:
        ValueError: If audio_speed is not above 0 or non_event_segments is not a
            whole number of at least 0.
        birdnet_analyzer.segments.annotations.AnnotationColumnError: If the tables
            have no column for the begin, the end or the class.
        birdnet_analyzer.segments.annotations.TrainingDataExistsError: If the output
            folder already holds class folders with audio files.
        birdnet_analyzer.evaluation.errors.EvaluationInputError: If there are no
            tables, or a time in them is not a number.

    Returns:
        list[tuple[str, bool]]: Each recording with segments, and whether they were
        saved.
    """
    if not audio_speed > 0:
        raise ValueError(f"The audio speed must be above 0, not {audio_speed:g}.")

    if isinstance(non_event_segments, bool) or non_event_segments != int(
        non_event_segments
    ):
        raise ValueError(
            "The number of non-event segments must be a whole number, not "
            f"{non_event_segments}."
        )

    if non_event_segments < 0:
        raise ValueError(
            "The number of non-event segments must be at least 0, not "
            f"{non_event_segments}."
        )

    import functools

    from birdnet_analyzer.segments.annotations import plan

    planned = plan(
        audio_input,
        annotations,
        output,
        columns=columns,
        audio_speed=audio_speed,
        non_event_segments=int(non_event_segments),
    )

    return [(path, False) for path in planned.unreadable] + _cut_all(
        functools.partial(_cut_training_segments_wrapper, output=output),
        [
            (path, planned.names[path], segments)
            for path, segments in planned.segments.items()
        ],
        threads,
        on_update,
    )
