from __future__ import annotations

import contextlib
import errno
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import birdnet_analyzer.config as cfg

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    import pandas as pd
    from birdnet.acoustic.inference.core.perf_tracker import (
        AcousticProgressStats,
    )
    from birdnet.globals import ACOUSTIC_MODEL_VERSIONS, MODEL_LANGUAGES

    from birdnet_analyzer.analyze.resume import RunMetadata
    from birdnet_analyzer.config import ADDITIONAL_COLUMNS, RESULT_TYPES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WrittenResults:
    """What an analysis wrote: its detections and their species, of the audio files
    it could read, and the folder of the result files."""

    detections: int
    species: int
    files: int
    folder: str


_RESULT_FILES = {
    "table": (cfg.OUTPUT_RAVEN_FILENAME, ".BirdNET.selection.table.txt"),
    "csv": (cfg.OUTPUT_CSV_FILENAME, ".BirdNET.results.csv"),
    "kaleidoscope": (
        cfg.OUTPUT_KALEIDOSCOPE_FILENAME,
        ".BirdNET.results.kaleidoscope.csv",
    ),
    "audacity": (cfg.OUTPUT_AUDACITY_FILENAME, ".BirdNET.results.txt"),
    "parquet": (cfg.OUTPUT_PARQUET_FILENAME, ".BirdNET.results.parquet"),
}

# The columns of the csv and parquet results, with the types that keep the schema
# of a parquet file independent of its detections.
_TABULAR_COLUMNS = {
    "Start (s)": "float32",
    "End (s)": "float32",
    "Scientific name": "string",
    "Common name": "string",
    "Confidence": "float32",
    "File": "string",
}
_ADDITIONAL_COLUMN_TYPES = {
    "lat": "float64",
    "lon": "float64",
    "week": "int64",
    "overlap": "float64",
    "sensitivity": "float64",
    "min_conf": "float64",
    "species_list": "string",
    "model": "string",
}

_TEXT_OPTIONS = {
    "table": {"sep": "\t"},
    "csv": {},
    "kaleidoscope": {},
    "audacity": {"sep": "\t", "header": False},
}

# A detection takes about 0.8 KB while a selection table is built from it.
_ROWS_PER_PIECE = 100_000
# About 160 audio files a second get a result table of their own.
_FILES_PER_PIECE = 500


def analyze(
    audio_input: str,
    output: str | None = None,
    *,
    model: str = "birdnet",
    birdnet: ACOUSTIC_MODEL_VERSIONS = "3.0",
    min_conf: float = 0.25,
    classifier: str | None = None,
    cc_species_list: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    week: int | None = None,
    slist: str | Path | Collection[str] | None = None,
    species_min_conf: str | Path | Mapping[str, float] | None = None,
    sensitivity: float = 1.0,
    overlap: float = 0,
    fmin: int = 0,
    fmax: int = 15000,
    audio_speed: float = 1.0,
    batch_size: int = 1,
    n_workers: int | None = None,
    n_producers: int = 1,
    device: str = "CPU",
    rtype: RESULT_TYPES | list[RESULT_TYPES] = "table",
    sf_thresh: float = 0.03,
    top_n: int | None = None,
    merge_consecutive: int = 1,
    locale: MODEL_LANGUAGES = "en_us",
    additional_columns: list[ADDITIONAL_COLUMNS] | None = None,
    on_update: Callable[[AcousticProgressStats], None] | None = None,
    on_write: Callable[[int, int], None] | None = None,
    on_finish: Callable[[WrittenResults], None] | None = None,
    split_tables: bool = False,
    strict_species_list: bool = False,
    save_params: bool = False,
    _return_only=False,
):
    """
    Analyzes audio files for bird species detection using the BirdNET-Analyzer.
    Args:
        audio_input (str): Path to an audio file, or to a folder that is searched
            recursively for audio files.
        output (str | None, optional): Folder for the result files. Defaults to None,
            which is the folder of an input file or the input folder itself.
        model (str, optional): "birdnet" or "perch". Defaults to "birdnet".
        birdnet (Literal["2.4", "3.0"], optional): BirdNET version used when
            ``model`` is "birdnet". Defaults to "3.0".
        min_conf (float, optional): Minimum confidence of a detection, in [0, 1).
            Defaults to 0.25.
        classifier (str | None, optional): Path to a custom classifier (.tflite),
            loaded instead of the BirdNET model; its BirdNET version is read from the
            file. Cannot be combined with ``model`` "perch". Defaults to None.
        cc_species_list (str | None, optional): Labels file of ``classifier``.
            Defaults to None, which is the classifier path with ".tflite" replaced
            by "_Labels.txt".
        lat (float | None, optional): Latitude of the recording location. Together
            with ``lon``, the detections are limited to the species the geo model
            predicts there and to the model's non-event classes, such as Engine.
            Defaults to None.
        lon (float | None, optional): Longitude of the recording location.
            Defaults to None.
        week (int | None, optional): Week of the year (1-48) for the geo model.
            Defaults to None, the year-round list.
        slist (str | Path | Collection[str] | None, optional): Species to limit the
            detections to: a species list file, a folder holding "species_list.txt",
            or the labels themselves. Defaults to None.
        species_min_conf (str | Path | Mapping[str, float] | None, optional): Minimum
            confidences that replace ``min_conf`` for the species they name: a file
            with a species and its minimum confidence on each line, separated by a
            comma, semicolon or tab (e.g. "Turdus merula,0.7"), or the species and
            their minimum confidences themselves. A species is named as in ``slist``.
            Values in [0, 1). Defaults to None.
        sensitivity (float, optional): Sensitivity of the detection algorithm;
            applies to every BirdNET model and custom classifier, ignored (with a
            warning) for Perch. Defaults to 1.0.
        overlap (float, optional): Overlap of consecutive segments in seconds.
            Defaults to 0.
        fmin (int, optional): Lower bandpass frequency in Hz. Defaults to 0.
        fmax (int, optional): Upper bandpass frequency in Hz. Defaults to 15000.
        audio_speed (float, optional): Speed factor applied to the audio before the
            analysis. Defaults to 1.0.
        batch_size (int, optional): Segments per inference batch; a classifier
            trained on BirdNET 3.0 always takes 1. Defaults to 1.
        n_workers (int | None, optional): Number of inference worker processes.
            Defaults to None: on the CPU a number chosen from the available memory,
            the CPU cores and the batch size, at most one per core; on a GPU one.
        n_producers (int, optional): Number of processes reading the audio files.
            Defaults to 1.
        device (str, optional): "CPU", "GPU", or "GPU:<index>" for one of several
            NVIDIA cards. Only BirdNET 3.0 analyzes on a GPU, and only with the GPU
            build of ONNX Runtime installed. On a GPU, set batch_size to 16 or more.
            Defaults to "CPU".
        rtype (str | list[str], optional): Result file format(s): "table" (Raven
            selection table), "audacity", "kaleidoscope", "csv" or "parquet".
            Defaults to "table".
        sf_thresh (float, optional): Minimum occurrence frequency of a species in the
            geo model's prediction. Defaults to 0.03.
        top_n (int | None, optional): Keep at most this many detections per segment,
            the highest-scoring ones; ``min_conf`` still applies. Defaults to None.
        merge_consecutive (int, optional): Maximum number of consecutive detections
            of a species merged into one; 0 or 1 disables merging. Defaults to 1.
        locale (str, optional): Language of the species names of a BirdNET model;
            one its version lacks falls back to "en_us" with a warning.
            Defaults to "en_us".
        additional_columns (list[str] | None, optional): Extra columns of the "csv"
            and "parquet" results, any of "lat", "lon", "week", "overlap",
            "sensitivity", "min_conf", "species_list" and "model". Defaults to None.
        on_update (Callable[[AcousticProgressStats], None] | None, optional): Called
            with the progress of the inference. Defaults to None.
        on_write (Callable[[int, int], None] | None, optional): Called while the
            result files are written, with the number of audio files whose results
            are written and the number of all audio files. Defaults to None.
        on_finish (Callable[[WrittenResults], None] | None, optional): Called with
            what was written, once the result files are complete. Not called with
            ``_return_only``. Defaults to None.
        split_tables (bool, optional): Write the results of each input file to files
            of their own. Defaults to False.
        strict_species_list (bool, optional): If True, raise when a species in ``slist``
            is not in the model. If False (default), such species are matched to the
            model by scientific/common name where possible and any that remain unknown
            are skipped with a warning. Only affects an ``slist`` file.
        save_params (bool, optional): Write the parameters to
            "birdnet.analyze-params.csv" in ``output``. Defaults to False.
        _return_only (bool, optional): Only return the predictions, without writing
            result files or a resume journal. Defaults to False.
    Returns:
        The predictions, a birdnet ``AcousticFilePredictionResult``. For a folder it
        names the files of the run and those that could not be read, but holds no
        detections: these are in the result files. A resumed run returns that of
        the files it analyzed, or None if none were left.
    Raises:
        ValueError: If only one of ``lat`` and ``lon`` is given, they are combined
            with ``slist``, ``classifier`` is a folder or combined with ``model``
            "perch", ``lat``, ``lon``, ``week`` or ``min_conf`` is out of range,
            ``model`` is unknown, ``audio_input`` does not exist or holds no supported
            audio file, no input could be read when writing results,
            ``device`` is unknown, a model other than BirdNET 3.0 is to
            run on a GPU, BirdNET 3.0 is to run on a GPU that the installed ONNX
            Runtime cannot use, none of the species in an ``slist`` file (with
            ``strict_species_list``, not all of them) are in the model, or
            ``species_min_conf`` names no species, a species the model does not have
            or one class of the model with different values, or holds a value
            outside [0, 1).
        FileNotFoundError: If the ``slist`` file or ``classifier`` does not exist.
        NotADirectoryError: If ``output`` or a folder above it is a file.
        PermissionError: If no file may be created in ``output``, or in the folder it
            would be created in.
        RuntimeError: If the resume state in ``output`` is incomplete, or the
            analysis is cancelled or one of its processes dies.
    Notes:
        Directory analyses are resumable: per-file results are journaled to
        ``<output>/.birdnet-resume/`` as they complete, an interrupted run picks up
        where it left off (if the analysis parameters match), and the journal is
        removed after the outputs are written from it.
    """
    from birdnet_analyzer.analyze.resume import ResumeJournal, RunMetadata
    from birdnet_analyzer.model_utils import (
        classifier_version,
        effective_device,
        effective_sensitivity,
        run_geomodel,
        run_inference,
        validate_min_conf,
    )
    from birdnet_analyzer.params import ANALYSIS_PARAMS, by_header
    from birdnet_analyzer.utils import save_params_file

    if classifier and model == "perch":
        raise ValueError("Select either Perch or a custom classifier, not both.")

    if classifier and os.path.isdir(classifier):
        raise ValueError(
            f"{classifier} is a folder, such as the Raven model of a classifier. "
            "Pass the classifier's .tflite file instead; training writes one with "
            "the tflite model format."
        )

    if (lat is None) != (lon is None):
        raise ValueError(
            "Set both lat and lon to limit the species to a location, or neither."
        )

    _check_audio_format(audio_input)

    # Settled before the params file, result columns and resume fingerprint see it.
    sensitivity = effective_sensitivity(sensitivity, model)
    device = effective_device(device, model, birdnet, classifier)
    validate_min_conf(min_conf)
    min_confs = _read_species_min_conf(species_min_conf)

    species_from_location = lat is not None and lon is not None
    geo_version = None

    if species_from_location:
        # BirdNET 2.4 and the classifiers trained on it share their labels with the
        # geo 2.4 model.
        labels_version = classifier_version(classifier) if classifier else birdnet
        own_geo_model = model == "birdnet" and labels_version == "2.4"
        geo_version = "2.4" if own_geo_model else cfg.DEFAULT_GEO_MODEL_VERSION

    species_list_file = slist if isinstance(slist, (str, Path)) else ""
    rtypes: list[RESULT_TYPES] = [rtype] if isinstance(rtype, str) else rtype
    resume_params = _resume_fingerprint_params(
        audio_input=audio_input,
        model=model,
        birdnet=birdnet,
        min_conf=min_conf,
        classifier=classifier,
        cc_species_list=cc_species_list,
        lat=lat,
        lon=lon,
        week=week,
        slist=slist,
        species_min_conf=min_confs,
        sensitivity=sensitivity,
        overlap=overlap,
        fmin=fmin,
        fmax=fmax,
        audio_speed=audio_speed,
        top_n=top_n,
        sf_thresh=sf_thresh,
        locale=locale,
        device=device,
        batch_size=batch_size,
        geo_model=geo_version,
    )

    if not output:
        if os.path.isfile(audio_input):
            output = os.path.dirname(audio_input)
        else:
            output = audio_input

    if not _return_only and os.path.exists(audio_input):
        _check_output_folder(output)

    if species_from_location:
        from birdnet_analyzer.utils import warn_about_location_minus_one

        warn_about_location_minus_one(lat, lon)

        if slist is not None:
            raise ValueError(
                "Cannot use both location (lat/lon) and custom species list (slist) "
                "together."
            )

        # In English: where a model names a species differently, run_inference
        # finds it by scientific name and then by English name.
        slist = run_geomodel(
            lat, lon, week=week, threshold=sf_thresh, version=geo_version
        ).to_set()

    # For directory analyses, journal per-file results so an interrupted run can
    # resume: already-stored files are skipped, the rest analyzed and persisted.
    journal = None
    input_files: list[Path] = []
    inference_input = audio_input

    if not _return_only and os.path.isdir(audio_input):
        input_files = _audio_files(audio_input)
        try:
            journal = ResumeJournal.open(
                output, resume_params, n_files_total=len(input_files)
            )
        except OSError as e:
            raise OSError(e.errno, e.strerror, output) from e
        completed = journal.completed_subset(input_files)
        # If the previous run could not read a single file, retry them all.
        if len(completed) == len(input_files) and completed == journal.invalid_subset(
            input_files
        ):
            completed.clear()
        inference_input = [f for f in input_files if f not in completed]

        if completed:
            logger.info(
                "Continuing the analysis in %s: %d of %d audio files were analyzed "
                "before and are skipped.",
                output,
                len(completed),
                len(input_files),
            )

    predictions = None

    if inference_input:
        try:
            predictions = run_inference(
                inference_input,
                model=model,
                top_k=top_n,
                batch_size=batch_size,
                prefetch_ratio=3,
                overlap_duration_s=overlap,
                bandpass_fmin=fmin,
                bandpass_fmax=fmax,
                sigmoid_sensitivity=sensitivity,
                speed=audio_speed,
                min_confidence=min_conf,
                custom_species_list=slist,
                species_from_location=species_from_location,
                species_min_conf=min_confs,
                label_language=locale,
                classifier=classifier,
                cc_species_list=cc_species_list,
                version=birdnet,
                strict_species_list=strict_species_list,
                callback=on_update,
                n_workers=n_workers,
                n_producers=n_producers,
                device=device,
                on_file_complete=journal.on_file_complete if journal else None,
                keep_result=journal is None,
            )
        finally:
            if journal is not None:
                journal.close()

    if _return_only:
        return predictions

    if predictions is not None:
        meta = RunMetadata.from_result(predictions)
    else:
        # Everything was already completed earlier; build outputs from the journal.
        meta = journal.metadata() if journal else None

        if meta is None:
            raise RuntimeError(
                "Resume state in the output directory is incomplete. Delete "
                f"'{Path(output) / '.birdnet-resume'}' and run the analysis again."
            )

    write_options = {
        "bandpass_fmin": fmin,
        "bandpass_fmax": fmax,
        "audio_speed": audio_speed,
        "meta": meta,
        "additional_columns": additional_columns,
        "column_values": _column_values(
            lat=lat,
            lon=lon,
            week=week,
            overlap=overlap,
            min_conf=min_conf,
            sensitivity=sensitivity,
            species_list_file=species_list_file,
            model_path=meta.model_path,
        ),
    }

    from birdnet_analyzer.utils import warn_about_unreadable_files

    inputs, unreadable = _analysed_inputs(predictions, journal, input_files)
    warn_about_unreadable_files(unreadable, len(inputs) + len(unreadable))

    if unreadable and not inputs:
        raise ValueError(
            "None of the audio files could be read. No results were written."
        )

    if journal is None:
        pieces = [(predictions.to_dataframe(), inputs)]
    else:
        # A piece is a step of the progress, and a row group of a combined parquet.
        small_pieces = split_tables or "parquet" not in rtypes
        pieces = journal.detections(
            inputs, _ROWS_PER_PIECE, _FILES_PER_PIECE if small_pieces else None
        )

    n_detections = 0
    n_written = 0
    species = set()

    with contextlib.ExitStack() as stack:
        combined = None

        if not split_tables:
            combined = stack.enter_context(
                _Tables(
                    _combined_paths(Path(output)),
                    rtypes,
                    len(inputs) > 1,
                    **write_options,
                )
            )

        for detections, piece in pieces:
            df = _merged_in_input_order(
                detections, merge_consecutive, meta.hop_duration_s
            )
            n_detections += len(df)
            species.update(df["species_name"].unique())

            if combined is None:
                _split_tables(
                    df, piece, Path(audio_input), Path(output), rtypes, **write_options
                )
            else:
                combined.add(df, piece)

            n_written += len(piece)

            if on_write is not None:
                on_write(n_written, len(inputs))

    if save_params:
        save_params_file(
            _params_path(output),
            by_header(
                ANALYSIS_PARAMS,
                {
                    "model": model,
                    "birdnet": classifier_version(classifier)
                    if classifier
                    else birdnet,
                    "segment_length": meta.segment_duration_s,
                    "sample_rate": meta.model_sr,
                    "overlap": overlap,
                    "fmin": fmin,
                    "fmax": fmax,
                    "merge_consecutive": merge_consecutive,
                    "audio_speed": audio_speed,
                    "min_conf": min_conf,
                    "sensitivity": sensitivity,
                    "top_n": top_n or "",
                    "batch_size": batch_size,
                    "n_workers": n_workers or "",
                    "n_producers": n_producers,
                    "device": device,
                    "rtype": ", ".join(rtypes),
                    "additional_columns": ", ".join(additional_columns)
                    if additional_columns
                    else "",
                    "lat": "" if lat is None else lat,
                    "lon": "" if lon is None else lon,
                    "week": "" if week is None else week,
                    "sf_thresh": sf_thresh,
                    "slist": species_list_file or "",
                    "species_min_conf": species_min_conf
                    if isinstance(species_min_conf, (str, Path))
                    else "",
                    "locale": locale,
                    "classifier": classifier or "",
                    "cc_species_list": cc_species_list or "",
                    "split_tables": split_tables,
                },
            ),
        )

    if journal is not None:
        journal.finalize()

    logger.info(
        "%d detections in %d audio %s, saved in %s",
        n_detections,
        len(inputs),
        "file" if len(inputs) == 1 else "files",
        output,
    )

    if on_finish is not None:
        on_finish(WrittenResults(n_detections, len(species), len(inputs), str(output)))

    return predictions


def _check_output_folder(output) -> None:
    """Fails before the analysis if its results cannot be written to ``output`` or
    to the folder it would be created in, creating nothing."""
    from birdnet_analyzer.utils import check_folder_writable

    folder = os.path.abspath(output)

    while not os.path.isdir(folder):
        if os.path.exists(folder):
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), folder)

        if os.path.dirname(folder) == folder:
            return

        folder = os.path.dirname(folder)

    try:
        check_folder_writable(folder)
    except OSError as e:
        raise type(e)(e.errno, e.strerror, folder) from e


def _check_audio_format(audio_input: str) -> None:
    from birdnet.utils.audio_files import SF_FORMATS

    if os.path.isfile(audio_input) and Path(audio_input).suffix.upper() not in (
        SF_FORMATS
    ):
        formats = ", ".join(sorted(f.lstrip(".").lower() for f in SF_FORMATS))

        raise ValueError(
            f"{audio_input} is not an audio file that BirdNET-Analyzer can read. "
            f"These formats can be read: {formats}."
        )


def _read_species_min_conf(
    species_min_conf: str | Path | Mapping[str, float] | None,
) -> dict[str, float] | None:
    from birdnet_analyzer.model_utils import validate_min_conf
    from birdnet_analyzer.utils import read_species_min_conf

    if species_min_conf is None:
        return None

    if isinstance(species_min_conf, (str, Path)):
        min_confs = read_species_min_conf(species_min_conf)
    else:
        min_confs = dict(species_min_conf)

    if not min_confs:
        raise ValueError("The minimum confidences per species name no species.")

    for min_conf in min_confs.values():
        validate_min_conf(min_conf)

    return min_confs


def _resume_fingerprint_params(**params) -> dict:
    """Normalize the parameters that identify a resumable run.

    Only parameters that affect which detections are produced belong here;
    output formatting (rtype, merge_consecutive, split_tables, ...) may change
    between an interrupted run and its resume.
    """
    if params["device"] == "CPU":
        # Only on a GPU do these change the scores. Leaving them out keeps CPU journals
        # of 3.0.0 valid: test_a_3_0_0_journal_continues_unless_filtered_by_location.
        del params["device"], params["batch_size"]

    if params["geo_model"] is not None:
        # A location filter of 3.0.0 removed the non-event classes, so its journals
        # start over.
        params["non_event_classes"] = "kept"

    if params["geo_model"] in (None, "2.4"):
        # Unchanged since 3.0.0, which did not record it.
        del params["geo_model"]

    if params["species_min_conf"] is None:
        del params["species_min_conf"]

    slist = params["slist"]

    if slist is None or isinstance(slist, (str, Path)):
        params["slist"] = str(slist) if slist is not None else None
    else:
        params["slist"] = sorted(map(str, slist))

    params["audio_input"] = os.path.normcase(
        os.path.normpath(os.path.abspath(params["audio_input"]))
    )
    return params


def _analysed_inputs(
    predictions, journal, input_files: list[Path]
) -> tuple[list[str], list[str]]:
    """The inputs an analysis read, detections or not, and those it could not read."""
    files = input_files or [Path(f) for f in predictions.inputs]
    unprocessable = journal.invalid_subset(input_files) if journal else set()

    if predictions is not None:
        unprocessable |= predictions.get_unprocessed_files()

    return (
        [str(f) for f in files if f not in unprocessable],
        [str(f) for f in files if f in unprocessable],
    )


def _path_key(path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _split_tables(
    df: pd.DataFrame,
    inputs: Sequence[str],
    audio_input_path: Path,
    output: Path,
    rtypes: Collection[str],
    **write_options,
):
    """Writes the results of each of ``inputs`` to files of their own."""
    input_root = (
        Path(os.path.abspath(audio_input_path)) if audio_input_path.is_dir() else None
    )
    frames = {_path_key(input_file): (input_file, df.iloc[:0]) for input_file in inputs}

    for input_file, df_file in df.groupby("input", sort=False, observed=True):
        frames[_path_key(input_file)] = (input_file, df_file)

    for input_file, df_file in frames.values():
        _write_outputs(
            df_file,
            _split_paths(input_file, input_root, output),
            rtypes,
            [input_file],
            **write_options,
        )


def _audio_files(folder) -> list[Path]:
    from birdnet.acoustic.inference.configs import InferenceConfig

    return InferenceConfig.validate_input_files(folder)


def _combined_paths(output: Path) -> dict[str, Path]:
    return {rtype: output / name for rtype, (name, _) in _RESULT_FILES.items()}


def _split_paths(input_file, input_root: Path | None, output: Path) -> dict[str, Path]:
    file_shorthand = _split_shorthand(input_file, input_root)

    return {
        rtype: output / (file_shorthand + suffix)
        for rtype, (_, suffix) in _RESULT_FILES.items()
    }


def _split_shorthand(input_file, input_root: Path | None) -> str:
    rpath = Path(os.path.abspath(input_file))
    rpath = rpath.relative_to(input_root) if input_root else Path(rpath.name)

    return str(rpath.with_suffix(""))


@dataclass(frozen=True)
class EarlierResults:
    """Result files of an earlier analysis in the folder an analysis writes into and
    its subfolders: those it writes again and those of other names, which it leaves
    beside its own; and the settings file of an earlier analysis it writes anew."""

    replaced: list[str]
    kept: list[str]
    settings: list[str]


def earlier_results(
    audio_input: str | None,
    output: str | None,
    rtype: RESULT_TYPES | list[RESULT_TYPES],
    split_tables: bool = False,
    save_params: bool = False,
) -> EarlierResults:
    """The result files that ``analyze`` with these arguments would find in its
    output folder and its subfolders.

    One table per recording needs a readable ``audio_input`` to name the tables;
    without it, nothing is found. The settings file is named only with
    ``save_params``, as ``analyze`` takes it.
    """
    rtypes = [rtype] if isinstance(rtype, str) else rtype

    if not output and audio_input:
        is_file = os.path.isfile(audio_input)
        output = os.path.dirname(audio_input) if is_file else audio_input

    result = EarlierResults([], [], [])
    written = output and _result_paths(audio_input, Path(output), rtypes, split_tables)

    if not written:
        return result

    keys = {os.path.normcase(path) for path in written}

    for path in _result_files_under(Path(output)):
        rewritten = os.path.normcase(path) in keys
        (result.replaced if rewritten else result.kept).append(path)

    if save_params and _params_path(output).is_file():
        result.settings.append(str(_params_path(output)))

    return result


def _params_path(output) -> Path:
    return Path(output) / cfg.ANALYSIS_PARAMS_FILENAME


def _result_paths(
    audio_input: str | None, output: Path, rtypes: Collection[str], split_tables: bool
) -> list[Path]:
    if not split_tables:
        paths = _combined_paths(output)

        return [paths[rtype] for rtype in rtypes]

    if audio_input and os.path.isdir(audio_input):
        root = Path(os.path.abspath(audio_input))

        try:
            inputs = _audio_files(root)
        except (ValueError, OSError):
            return []
    elif audio_input and os.path.isfile(audio_input):
        root, inputs = None, [audio_input]
    else:
        return []

    suffixes = [sfx for rtype, (_, sfx) in _RESULT_FILES.items() if rtype in rtypes]

    return [
        output / (shorthand + suffix)
        for input_file in inputs
        for shorthand in [_split_shorthand(input_file, root)]
        for suffix in suffixes
    ]


_RESULT_NAMES = {os.path.normcase(name) for name, _ in _RESULT_FILES.values()}
_RESULT_SUFFIXES = tuple(os.path.normcase(sfx) for _, sfx in _RESULT_FILES.values())


# The scan of a whole drive picked as output stops here.
_SCAN_LIMIT = 1_000_000


def _result_files_under(folder: Path) -> list[str]:
    found, seen = [], 0

    for root, dirs, files in os.walk(folder):
        found += [
            os.path.join(root, name)
            for name in files
            if os.path.normcase(name) in _RESULT_NAMES
            or os.path.normcase(name).endswith(_RESULT_SUFFIXES)
        ]
        seen += len(dirs) + len(files)

        if seen > _SCAN_LIMIT:
            break

    return found


def _write_outputs(
    df: pd.DataFrame,
    paths: dict[str, Path],
    rtypes: Collection[str],
    inputs: Sequence[str],
    *,
    bandpass_fmin: int,
    bandpass_fmax: int,
    audio_speed: float,
    meta: RunMetadata,
    additional_columns: list[ADDITIONAL_COLUMNS] | None,
    column_values: dict,
):
    """Writes ``df`` as each of ``rtypes``, to the path ``paths`` holds for it."""
    with _Tables(
        paths,
        rtypes,
        len(inputs) > 1,
        bandpass_fmin=bandpass_fmin,
        bandpass_fmax=bandpass_fmax,
        audio_speed=audio_speed,
        meta=meta,
        additional_columns=additional_columns,
        column_values=column_values,
    ) as tables:
        tables.add(df, inputs)


def _no_detections() -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame(
        {
            "input": pd.Series(dtype=object),
            "start_time": pd.Series(dtype="float32"),
            "end_time": pd.Series(dtype="float32"),
            "species_name": pd.Series(dtype=object),
            "confidence": pd.Series(dtype="float32"),
        }
    )


class _Tables:
    """Result files that take their detections in pieces.

    A piece holds whole inputs, and the pieces come in the order of the inputs. The
    files get their names when the block ends without an error.
    """

    def __init__(
        self,
        paths: dict[str, Path],
        rtypes: Collection[str],
        several_inputs: bool,
        *,
        bandpass_fmin: int,
        bandpass_fmax: int,
        audio_speed: float,
        meta: RunMetadata,
        additional_columns: list[ADDITIONAL_COLUMNS] | None,
        column_values: dict,
    ):
        def tabular(df, _inputs):
            return _tabular(df, additional_columns, column_values)

        self._paths = {rtype: path for rtype, path in paths.items() if rtype in rtypes}
        self._rows = {
            "table": _RavenRows(
                bandpass_fmin,
                bandpass_fmax,
                meta.model_fmin,
                meta.model_fmax,
                audio_speed,
                several_inputs,
            ),
            "csv": tabular,
            "kaleidoscope": lambda df, _inputs: _kaleidoscope_rows(df),
            "audacity": lambda df, _inputs: _audacity_rows(df),
            "parquet": tabular,
        }
        self._open = contextlib.ExitStack()
        self._files = {}
        self._parquet = None
        self._started = False

    def __enter__(self):
        with contextlib.ExitStack() as opening:
            opening.push(self)

            for rtype, path in self._paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)

                if rtype != "parquet":
                    self._files[rtype] = self._open.enter_context(
                        _unfinished(path).open("w", encoding="utf-8", newline="")
                    )

            opening.pop_all()

        return self

    def add(self, df: pd.DataFrame, inputs: Sequence[str] = ()) -> None:
        for rtype in self._paths:
            rows = self._rows[rtype](df, inputs)

            if rtype == "parquet":
                if len(rows):
                    self._add_parquet(rows)
            else:
                options = {"header": True, **_TEXT_OPTIONS[rtype]}
                options["header"] = options["header"] and not self._started
                rows.to_csv(self._files[rtype], index=False, **options)

        self._started = True

    def _add_parquet(self, rows: pd.DataFrame) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(
            rows, schema=_parquet_schema(rows), preserve_index=False
        )

        if self._parquet is None:
            self._parquet = self._open.enter_context(
                pq.ParquetWriter(_unfinished(self._paths["parquet"]), table.schema)
            )

        self._parquet.write_table(table)

    def __exit__(self, exc_type, *_) -> None:
        try:
            with self._open:
                if exc_type is None:
                    if not self._started:
                        self.add(_no_detections())

                    if "parquet" in self._paths and self._parquet is None:
                        self._add_parquet(self._rows["parquet"](_no_detections(), ()))

            if exc_type is None:
                from birdnet_analyzer.utils import replace_file

                for path in self._paths.values():
                    replace_file(_unfinished(path), path)
        finally:
            for path in self._paths.values():
                with contextlib.suppress(OSError):
                    _unfinished(path).unlink()


def _unfinished(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _merged_in_input_order(
    df: pd.DataFrame, merge_consecutive: int, hop_size: float
) -> pd.DataFrame:
    """Merges like ``_merge_consecutive_segments`` and keeps the inputs in place."""
    merged = _merge_consecutive_segments(df, merge_consecutive, hop_size=hop_size)

    if merged is df:
        return df

    position = {name: i for i, name in enumerate(df["input"].unique())}

    return merged.sort_values(
        by="input", key=lambda names: names.map(position), kind="stable"
    )


def result_dataframe(predictions, merge_consecutive: int) -> pd.DataFrame:
    """The detections of an in-memory result as the result files would hold them."""
    return _merge_consecutive_segments(
        predictions.to_dataframe(),
        merge_consecutive,
        hop_size=float(predictions.hop_duration_s),
    )


# Times are float32 products of a segment index and the step; a hundredth of a
# step is far above their rounding and far below a missing segment.
_MERGE_TOLERANCE = 0.01


def _merge_consecutive_segments(
    df: pd.DataFrame, merge_consecutive: int, hop_size: float = 3.0
) -> pd.DataFrame:
    """
    Merge consecutive prediction segments for the same input and species.
    Parameters
    ----------
    df : pandas.DataFrame
        Input predictions containing at least "input", "species_name", "start_time",
        "end_time" and "confidence".
    merge_consecutive : int
        Maximum number of consecutive contiguous rows to collapse into a single
        segment. Runs longer than this are split into chunks of at most
        ``merge_consecutive`` rows; runs shorter than it are still merged.
    hop_size : float, optional
        The step (in seconds) from one segment to the next, by default 3.0. A row
        follows the one before it when it starts where that one ends, or before,
        as in v2.4.0: touching and overlapping segments are consecutive. The step
        only sets how much rounding of the times is allowed for.
    Returns
    -------
    pandas.DataFrame
        Merged prediction segments, with continuous ranges collapsed and the
        confidence averaged when available. Raises ValueError when required columns
        are missing or time columns are non-numeric.
    """
    import numpy as np
    import pandas as pd

    if merge_consecutive <= 1:
        return df

    if df.empty:
        return df

    required_cols = {"input", "species_name", "start_time", "end_time"}

    if not required_cols.issubset(set(df.columns)):
        raise ValueError(
            "DataFrame is badly formed, missing required columns: "
            f"{required_cols - set(df.columns)}"
        )

    df = df.copy()

    try:
        # time columns can be float16, which cannot be sorted by pandas
        df["start_time"] = df["start_time"].astype("float32", copy=False)
        df["end_time"] = df["end_time"].astype("float32", copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Time columns must be numeric.") from exc

    df_sorted = df.sort_values(
        by=["input", "species_name", "start_time", "end_time"]
    ).reset_index(drop=True)
    inputs = df_sorted["input"].to_numpy()
    species = df_sorted["species_name"].to_numpy()
    start = df_sorted["start_time"].to_numpy(dtype="float64")
    end = df_sorted["end_time"].to_numpy(dtype="float64")

    rows = np.arange(len(df_sorted))
    run_break = np.ones(len(df_sorted), dtype=bool)
    run_break[1:] = ~(
        (inputs[1:] == inputs[:-1])
        & (species[1:] == species[:-1])
        & (start[1:] - end[:-1] <= hop_size * _MERGE_TOLERANCE)
    )
    run_start = np.maximum.accumulate(np.where(run_break, rows, 0))
    firsts = np.flatnonzero((rows - run_start) % merge_consecutive == 0)
    lasts = np.append(firsts[1:], len(df_sorted)) - 1

    merged_df = df_sorted.iloc[firsts].reset_index(drop=True)
    merged_df["end_time"] = df_sorted["end_time"].to_numpy()[lasts]

    if "confidence" in df.columns:
        confidences = df_sorted["confidence"].to_numpy(dtype="float64").tolist()
        windows = np.flatnonzero(lasts > firsts)
        # Keep the built-in sum: the result must round exactly as it does.
        means = [
            sum(confidences[first : last + 1]) / (last + 1 - first)
            for first, last in zip(
                firsts[windows].tolist(), lasts[windows].tolist(), strict=True
            )
        ]
        merged_df.loc[windows, "confidence"] = pd.array(
            means, dtype=merged_df["confidence"].dtype
        )

    # Native dtypes (float64, int64): the writers' number formatting depends on them.
    return (
        merged_df.astype(object)
        .infer_objects()
        .sort_values(by=["input", "start_time", "end_time", "species_name"])
    )


def _split_species_name(species_name: pd.Series) -> tuple[pd.Series, pd.Series]:
    parts = species_name.str.split("_", n=1)
    return parts.str[0], parts.str[-1]


def _as_written(times: pd.Series):
    """float32 times as float64, each the number it prints as: 2.9, not 2.9000000954."""
    import numpy as np

    values, inverse = np.unique(times.to_numpy(), return_inverse=True)

    return np.array([float(str(value)) for value in values], dtype="float64")[inverse]


class _RavenRows:
    """Turns detections into the rows of one selection table, piece by piece.

    The selections are numbered and, with ``several_inputs``, timed across the
    pieces, each of which has to hold whole inputs.
    """

    def __init__(
        self,
        bandpass_fmin,
        bandpass_fmax,
        model_fmin,
        model_fmax,
        audio_speed,
        several_inputs: bool,
    ):
        self._low_freq = max(model_fmin, int(bandpass_fmin / audio_speed))
        self._max_high_freq = min(
            int(model_fmax / audio_speed), int(bandpass_fmax / audio_speed)
        )
        self._several_inputs = several_inputs
        self._n_rows = 0
        # float64: float32 drops the fraction of a file's length once the sum is large.
        self._offset = 0.0

    def __call__(self, df: pd.DataFrame, inputs: Sequence[str] = ()) -> pd.DataFrame:
        import numpy as np

        from birdnet_analyzer.audio import get_audio_info
        from birdnet_analyzer.utils import species_code

        df = df.copy()
        files = df["input"].unique()
        file_infos = {file: get_audio_info(file) for file in files}
        n_rows = df.shape[0]
        df["Selection"] = list(range(self._n_rows + 1, self._n_rows + n_rows + 1))
        self._n_rows += n_rows
        df["View"] = ["Spectrogram 1"] * n_rows
        df["Channel"] = [1] * n_rows
        df["High Freq (Hz)"] = df["input"].map(
            lambda file: int(
                min(file_infos[file]["samplerate"] / 2, self._max_high_freq)
            )
        )
        df["Low Freq (Hz)"] = [self._low_freq] * n_rows
        df["File Offset (s)"] = df["start_time"]
        df["Scientific Name"], df["Common Name"] = _split_species_name(
            df["species_name"]
        )
        df["Species Code"] = df["species_name"].map(lambda x: species_code(str(x)))
        df = df.rename(
            columns={
                "start_time": "Begin Time (s)",
                "end_time": "End Time (s)",
                "input": "Begin Path",
                "confidence": "Confidence",
            },
        )
        durations = {_path_key(file): file_infos[file]["duration"] for file in files}
        offsets_by_key = {}

        for file in [*inputs, *files]:
            key = _path_key(file)

            if key in offsets_by_key:
                continue

            offsets_by_key[key] = self._offset
            self._offset += float(
                durations[key] if key in durations else get_audio_info(file)["duration"]
            )

        if self._several_inputs:
            file_offsets = {file: offsets_by_key[_path_key(file)] for file in files}
            offsets = (
                df["Begin Path"]
                .astype(object)
                .map(file_offsets)
                .to_numpy(dtype="float64")
            )

            for column in ("Begin Time (s)", "End Time (s)"):
                if df[column].dtype == "float64":
                    # Merged times are widened float32: no printed form to restore.
                    df[column] = df[column] + offsets
                else:
                    # Whole microseconds keep the binary noise of the sum out of the
                    # table.
                    df[column] = np.round(_as_written(df[column]) + offsets, 6)

        return df[
            [
                "Selection",
                "Begin Time (s)",
                "End Time (s)",
                "Common Name",
                "Scientific Name",
                "Species Code",
                "Confidence",
                "View",
                "Channel",
                "File Offset (s)",
                "Low Freq (Hz)",
                "High Freq (Hz)",
                "Begin Path",
            ]
        ]


def save_as_rtable(
    df: pd.DataFrame,
    bandpass_fmin,
    bandpass_fmax,
    model_fmin,
    model_fmax,
    audio_speed,
    outfile: Path,
    inputs: Sequence[str] = (),
):
    files = {_path_key(file) for file in [*inputs, *df["input"].unique()]}
    rows = _RavenRows(
        bandpass_fmin,
        bandpass_fmax,
        model_fmin,
        model_fmax,
        audio_speed,
        len(files) > 1,
    )(df, inputs)

    outfile.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(outfile, index=False, **_TEXT_OPTIONS["table"])


def save_as_csv(
    df: pd.DataFrame,
    output: Path,
    additional_columns: list[ADDITIONAL_COLUMNS] | None = None,
    lat=None,
    lon=None,
    week=None,
    overlap=None,
    min_conf=None,
    sensitivity=None,
    species_list_file=None,
    model_path=None,
):
    _save_csv(
        df,
        output,
        additional_columns,
        _column_values(
            lat=lat,
            lon=lon,
            week=week,
            overlap=overlap,
            min_conf=min_conf,
            sensitivity=sensitivity,
            species_list_file=species_list_file,
            model_path=model_path,
        ),
    )


def _column_values(
    *, lat, lon, week, overlap, min_conf, sensitivity, species_list_file, model_path
) -> dict:
    """The values of the additional columns of the csv and parquet results."""
    return {
        "lat": lat,
        "lon": lon,
        "week": week,
        "overlap": overlap,
        "sensitivity": sensitivity,
        "min_conf": min_conf,
        "species_list": None
        if species_list_file is None
        else os.fspath(species_list_file),
        "model": os.path.basename(model_path or ""),
    }


def _tabular(
    df: pd.DataFrame,
    additional_columns: list[ADDITIONAL_COLUMNS] | None,
    column_values: dict,
) -> pd.DataFrame:
    """The detections as the csv and parquet results hold them."""
    df = df.rename(
        columns={
            "input": "File",
            "start_time": "Start (s)",
            "end_time": "End (s)",
            "confidence": "Confidence",
        }
    )
    df["Scientific name"], df["Common name"] = _split_species_name(df["species_name"])
    additional_columns = [
        col for col in additional_columns or () if col in column_values
    ]

    for col in additional_columns:
        df[col] = column_values[col]

    return df[[*_TABULAR_COLUMNS, *additional_columns]]


def _save_csv(df, output: Path, additional_columns, column_values: dict):
    table = _tabular(df, additional_columns, column_values)

    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, **_TEXT_OPTIONS["csv"])


def _parquet_schema(table: pd.DataFrame):
    import pyarrow as pa

    types = {**_TABULAR_COLUMNS, **_ADDITIONAL_COLUMN_TYPES}

    return pa.schema([(col, pa.type_for_alias(types[col])) for col in table.columns])


def _save_parquet(df, output: Path, additional_columns, column_values: dict):
    table = _tabular(df, additional_columns, column_values)

    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output, index=False, schema=_parquet_schema(table))


def _kaleidoscope_rows(df: pd.DataFrame) -> pd.DataFrame:
    import pandas as pd

    paths = df["input"].map(Path)
    _, common_names = _split_species_name(df["species_name"])
    columns = (
        paths.map(lambda p: str(p.parent.parent)),
        paths.map(lambda p: p.parent.name),
        paths.map(lambda p: p.name),
        df["start_time"],
        df["end_time"] - df["start_time"],
        common_names,
        df["confidence"],
    )

    return pd.DataFrame(dict(zip(cfg.KALEIDOSCOPE_COLUMNS, columns, strict=True)))


def save_as_kaleidoscope(df: pd.DataFrame, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    _kaleidoscope_rows(df).to_csv(output, index=False, **_TEXT_OPTIONS["kaleidoscope"])


def _audacity_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[["start_time", "end_time", "species_name", "confidence"]]


def save_as_audacity(df: pd.DataFrame, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    _audacity_rows(df).to_csv(output, index=False, **_TEXT_OPTIONS["audacity"])


def save_as_parquet(
    df: pd.DataFrame,
    output: Path,
    additional_columns: list[ADDITIONAL_COLUMNS] | None = None,
    lat=None,
    lon=None,
    week=None,
    overlap=None,
    min_conf=None,
    sensitivity=None,
    species_list_file=None,
    model_path=None,
):
    _save_parquet(
        df,
        output,
        additional_columns,
        _column_values(
            lat=lat,
            lon=lon,
            week=week,
            overlap=overlap,
            min_conf=min_conf,
            sensitivity=sensitivity,
            species_list_file=species_list_file,
            model_path=model_path,
        ),
    )
