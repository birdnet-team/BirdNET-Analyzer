from __future__ import annotations

import importlib.util
import logging
import os
import threading
from collections import OrderedDict
from contextlib import suppress
from typing import TYPE_CHECKING, cast

import birdnet

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    import numpy as np
    from birdnet.acoustic.inference.core.encoding.encoding_result import (
        AcousticFileEncodingResult,
    )
    from birdnet.acoustic.inference.core.perf_tracker import (
        AcousticProgressStats,
    )
    from birdnet.acoustic.inference.core.prediction.prediction_result import (
        AcousticFilePredictionResult,
    )
    from birdnet.acoustic.inference.session import (
        AcousticEncodingSession,
        AcousticSessionBase,
    )
    from birdnet.acoustic.models.base import AcousticModelBase
    from birdnet.globals import (
        ACOUSTIC_MODEL_VERSIONS,
        MODEL_LANGUAGES,
        MODEL_LANGUAGES_V2_4,
        MODEL_LANGUAGES_V3_0,
    )

logger = logging.getLogger(__name__)

GLOBAL_PREFETCH_RATIO = 2
# Attribute of the log record that reports a species filter that matched nothing.
SPECIES_FILTER_DROPPED = "species_filter_dropped"

# Species that BirdNET 3.0 has no class for, each with the one it was split from, whose
# class stands for both: model-converter's geomodel_ids.csv, the split_from column of
# BirdNET+ Taxonomy v0.6, and Bubo nacurutu, which neither lists.
_SPLIT_FROM = {
    "Bubo nacurutu": "Bubo virginianus",
    "Camptostoma caucae": "Camptostoma obsoletum",
    "Camptostoma flaviventre": "Camptostoma obsoletum",
    "Camptostoma napaeum": "Camptostoma obsoletum",
    "Camptostoma pusillum": "Camptostoma obsoletum",
    "Camptostoma sclateri": "Camptostoma obsoletum",
    "Cistothorus paludicola": "Cistothorus palustris",
    "Diglossa melanopis": "Diglossa cyanea",
    "Enicurus frontalis": "Enicurus leschenaulti",
    "Enicurus sinensis": "Enicurus leschenaulti",
    "Hierococcyx tiganada": "Hierococcyx bocki",
    "Hypsipetes flavicaudus": "Hypsipetes affinis",
    "Macropygia albicapilla": "Macropygia doreya",
    "Mitrephanes aurantiiventris": "Mitrephanes phaeocercus",
    "Myophonus flavirostris": "Myophonus caeruleus",
    "Myzomela annabellae": "Myzomela boiei",
    "Oenanthe halophila": "Oenanthe lugens",
    "Patagona peruviana": "Patagona gigas",
    "Pycnonotus porphyreus": "Pycnonotus plumosus",
    "Tanysiptera doris": "Tanysiptera galatea",
    "Tanysiptera margarethae": "Tanysiptera galatea",
    "Tanysiptera nais": "Tanysiptera galatea",
    "Tanysiptera rosseliana": "Tanysiptera galatea",
    "Tringa inornata": "Tringa semipalmata",
    "Turdus phaeopygus": "Turdus albicollis",
}

# The other splits of that column. BirdNET 3.0 names both species, and so may a
# classifier; only the older names of BirdNET 2.4 and Perch give one class for both.
_SPLIT_BEFORE_3_0 = {
    "Atlapetes nigrifrons": "Atlapetes latinuchus",
    "Butorides atricapilla": "Butorides striata",
    "Dacnis egregia": "Dacnis lineata",
    "Numenius hudsonicus": "Numenius phaeopus",
    "Oriolus consanguineus": "Oriolus cruentus",
    "Pteroglossus erythropygius": "Pteroglossus torquatus",
    "Pyrrhura emma": "Pyrrhura picta",
    "Setophaga aestiva": "Setophaga petechia",
    "Strix hadorami": "Strix butleri",
    "Turdus daguae": "Turdus assimilis",
    "Vireo swainsoni": "Vireo gilvus",
}

# The classes of each BirdNET version that are no species, by the first part of their
# labels, which no label language translates:
# test_the_non_event_classes_of_the_faq_are_found_in_every_label_language.
_NON_EVENT_CLASSES = {
    "3.0": frozenset(
        {
            "Aircraft",
            "Boat",
            "Chainsaw",
            "Engine",
            "Explosion",
            "Fire",
            "Fireworks",
            "Gun",
            "Hammer",
            "Motor vehicle",
            "Music",
            "Power tool",
            "Sawing",
            "Siren",
            "Train",
            "Vehicle horn",
        }
    ),
    "2.4": frozenset(
        {
            "Dog",
            "Engine",
            "Environmental",
            "Fireworks",
            "Gun",
            "Human non-vocal",
            "Human vocal",
            "Human whistle",
            "Noise",
            "Power tools",
            "Siren",
        }
    ),
}


def non_event_classes(
    model_species: Collection[str], model: str, version: str
) -> set[str]:
    """The labels of ``model_species`` that are sounds without a range, such as Engine.

    For Perch, its sound classes: every label that is no binomial. Otherwise the labels
    named like a non-event class of the BirdNET ``version``, which for a classifier is
    the one it was trained on.
    """
    if model == "perch":
        return {label for label in model_species if " " not in label}

    names = _NON_EVENT_CLASSES[version]

    return {label for label in model_species if label.partition("_")[0] in names}


def match_species_to_model(
    requested_species: Collection[str],
    model_species: Collection[str],
    english_species: Collection[str] | None = None,
    *,
    older_names: bool = False,
) -> tuple[set[str], list[str]]:
    """Reconcile requested species onto a model's own labels.

    A requested ``"Scientific name_Common name"`` label often does not match a model
    label exactly. Two things drift independently between model versions (and across
    label languages): common names get revised while the scientific name stays put
    (e.g. ``Columba livia`` "Rock Pigeon" -> "Rock Dove"), and taxa get reclassified so
    the scientific name changes while the common name is stable (e.g. ``Accipiter``
    -> ``Astur cooperii`` "Cooper's Hawk"). Each requested entry is therefore matched,
    in order, by: the exact label, the scientific name (language-independent), then the
    common name (only when it maps to a single model label). Matched labels are taken
    verbatim from ``model_species``, so they are always valid for the model.

    A reclassified species is only found by its common name, and a geo-model
    prediction carries English ones. With ``english_species`` an entry that matched
    nothing is therefore matched against the English labels the same way.

    An entry that still matched nothing, for a species of ``_SPLIT_FROM`` (and with
    ``older_names`` of ``_SPLIT_BEFORE_3_0``), is matched to the class of the species
    it was split from: a location in Utah predicts ``Cistothorus paludicola``, and
    BirdNET 3.0's only Marsh Wren class is ``Cistothorus palustris``.

    Args:
        requested_species: Species to keep - a user list or a geo-model prediction.
        model_species: The model's own species labels.
        english_species: The same labels in English, in the same order.
        older_names: The labels are BirdNET 2.4's or Perch's.

    Returns:
        ``(matched, unmatched)``: the set of model labels to use, and the requested
        entries that matched nothing (order preserved, for reporting to the user).
    """
    match = _species_matcher(model_species, english_species, older_names=older_names)
    matched: set[str] = set()
    unmatched: list[str] = []

    for requested in requested_species:
        label = match(requested)

        if label is None:
            unmatched.append(requested)
        else:
            matched.add(label)

    return matched, unmatched


def _species_matcher(
    model_species: Collection[str],
    english_species: Collection[str] | None = None,
    *,
    older_names: bool = False,
) -> Callable[[str], str | None]:
    """The model label an entry names, as :func:`match_species_to_model` matches it.

    The name indexes are built once, so a long list is matched in linear time.
    """
    splits = {**_SPLIT_FROM, **_SPLIT_BEFORE_3_0} if older_names else _SPLIT_FROM
    labels = set(model_species)
    by_scientific: dict[str, str] = {}
    by_common: dict[str, str] = {}
    ambiguous_common: set[str] = set()
    for label in model_species:
        # First label wins should a name ever map to more than one label.
        scientific, _, common = label.partition("_")
        by_scientific.setdefault(scientific, label)
        if common:
            key = common.casefold()
            if key in by_common and by_common[key] != label:
                # A common name shared by two species can't disambiguate; drop it.
                ambiguous_common.add(key)
            else:
                by_common.setdefault(key, label)

    in_english = None

    if english_species is not None:
        in_english = _species_matcher(english_species, older_names=older_names)
        model_label = dict(zip(english_species, model_species, strict=True))

    def match(requested: str) -> str | None:
        if requested in labels:
            return requested
        scientific, _, common = requested.partition("_")
        if scientific in by_scientific:
            return by_scientific[scientific]
        # With no underscore the whole entry may be a bare common name.
        key = (common or scientific).casefold()
        if key in by_common and key not in ambiguous_common:
            return by_common[key]
        if in_english is not None:
            label = in_english(requested)
            if label is not None:
                return model_label[label]
        split_from = splits.get(scientific)
        return by_scientific.get(split_from) if split_from else None

    return match


def _reconcile_species_list(
    species_list,
    model_species: Collection[str],
    *,
    strict: bool,
    english_species: Collection[str] | None = None,
    older_names: bool = False,
) -> set[str]:
    """Reconcile a custom species list against a model's labels.

    ``species_list`` is either a path to a user ``--slist`` file/folder or an
    in-memory collection (e.g. a geo-model prediction). It is matched onto the model's
    own labels via :func:`match_species_to_model`, which takes ``english_species``
    and ``older_names``.

    For a user file, species the model does not know are reported - skipped with a
    warning, or raised when ``strict`` - because the user expects every entry to
    count. A geo-derived collection is broader than the acoustic model on purpose (it
    can include non-birds), so its unmatched species are filtered out silently, unless
    none match: then a warning is logged.
    """
    from pathlib import Path

    from birdnet_analyzer.utils import read_lines

    is_user_file = isinstance(species_list, (str, Path))
    if is_user_file:
        path = Path(species_list)
        if path.is_dir():
            # A folder is expected to contain a "species_list.txt" (see the CLI help).
            path = path / "species_list.txt"
        requested: Collection[str] = [s for s in read_lines(path, trim=True) if s]
    else:
        requested = species_list

    matched, unmatched = match_species_to_model(
        requested, model_species, english_species, older_names=older_names
    )

    if not is_user_file and not matched:
        logger.warning(
            "The location or species list names no species of the model, so the "
            "analysis is not filtered by species.",
            extra={SPECIES_FILTER_DROPPED: True},
        )

    if is_user_file and unmatched:
        listing = "\n  ".join(sorted(unmatched))
        if not matched:
            # An empty custom list means "no filter" to the library - it would then
            # analyze EVERY species, the opposite of what the user asked for. If
            # nothing matched, that is always an error, even without --strict.
            raise ValueError(
                f"None of the {len(requested)} species in the list are available in "
                f"the model:\n  {listing}"
            )
        if strict:
            raise ValueError(
                f"{len(unmatched)} of {len(requested)} species in the list are not "
                f"available in the model:\n  {listing}"
            )
        logger.warning(
            "%d of %d species in the list are not available in the model and were "
            "skipped:\n  %s",
            len(unmatched),
            len(requested),
            listing,
        )

    return matched


def _model_min_confs(
    min_confs: dict[str, float],
    model_species: Collection[str],
    english_species: Collection[str] | None = None,
    *,
    older_names: bool = False,
) -> dict[str, float]:
    """The minimum confidences per species by the model's own labels.

    Each entry is matched as a species list entry is (see
    :func:`match_species_to_model`).

    Raises:
        ValueError: If an entry names no species of the model, or two entries
            name one class of the model with different minimum confidences.
    """
    match = _species_matcher(model_species, english_species, older_names=older_names)
    by_label: dict[str, tuple[str, float]] = {}
    unmatched = []

    for entry, min_conf in min_confs.items():
        label = match(entry)

        if label is None:
            unmatched.append(entry)
        else:
            earlier, earlier_conf = by_label.setdefault(label, (entry, min_conf))

            if earlier_conf != min_conf:
                raise ValueError(
                    f"{earlier} and {entry} in the minimum confidences per species "
                    "have different minimum confidences, but the model has one "
                    f"class for both, {label}."
                )

    if unmatched:
        listing = "\n  ".join(unmatched)
        raise ValueError(
            "These species of the minimum confidences per species are not in the "
            f"model:\n  {listing}\n"
            'Name a species by its "Scientific name_Common name" label as in the '
            "species lists, by its scientific name or by its common name."
        )

    return {label: min_conf for label, (_, min_conf) in by_label.items()}


def acoustic_species_list(version: str, language: str = "en_us") -> list[str]:
    """The species labels of a BirdNET acoustic model version, in ``language``.

    Loads the model to read its labels: on a fresh install this downloads the model
    files (hundreds of MB) on first use, exactly as an analysis would - it is only
    cheap once the model is cached. Callers that must not trigger a download (e.g. a
    GUI preview) should ask ``model_store.model_files`` first. ``language`` is
    coerced to one the version supports; the backend matches ``run_inference``.
    """
    language = _language_for_version(cast("MODEL_LANGUAGES", language), version)
    if version == "3.0":
        model = birdnet.load(
            "acoustic", "3.0", "onnx", lang=cast("MODEL_LANGUAGES_V3_0", language)
        )
    else:
        model = birdnet.load(
            "acoustic", "2.4", "tf", lang=cast("MODEL_LANGUAGES_V2_4", language)
        )

    return list(model.species_list)


def perch_species_list() -> list[str]:
    """The labels of the Perch model, read without loading it into TensorFlow.

    Downloads the model on a fresh install, like :func:`acoustic_species_list`.
    """
    from birdnet.acoustic.models.perch_v2.pb import AcousticPBDownloaderPerchV2

    return list(AcousticPBDownloaderPerchV2.get_model_path_and_labels("CPU")[1])


# Live sessions, so they can be cancelled from another thread. Lock-guarded: sessions
# register from Gradio worker threads while cancel_active_analyses() runs on the main.
_ACTIVE_SESSIONS: set[AcousticSessionBase] = set()
_ACTIVE_SESSIONS_LOCK = threading.Lock()
# Latched once shutdown begins: a session registering after this cancels itself, so
# none can slip past cancel_active_analyses() and keep running headless.
_SHUTDOWN = threading.Event()


def _register_session(session) -> None:
    """Track a live inference session so it can be cancelled on shutdown."""
    with _ACTIVE_SESSIONS_LOCK:
        _ACTIVE_SESSIONS.add(session)
        # Read the latch under cancel_active_analyses()'s lock, so a session racing
        # shutdown is caught by the cancel loop or cancels itself here, never missed.
        shutting_down = _SHUTDOWN.is_set()

    if shutting_down:
        with suppress(Exception):
            session.cancel()


def _unregister_session(session) -> None:
    with _ACTIVE_SESSIONS_LOCK:
        _ACTIVE_SESSIONS.discard(session)


def active_session_count() -> int:
    """Return the number of inference sessions currently running."""
    with _ACTIVE_SESSIONS_LOCK:
        return len(_ACTIVE_SESSIONS)


def shutting_down() -> bool:
    """Whether the application is closing (see :func:`cancel_active_analyses`)."""
    return _SHUTDOWN.is_set()


def cancel_active_analyses() -> int:
    """Signal every in-flight analysis to cancel and latch shutdown.

    Uses the birdnet session cancel event, which stops the inference pipeline
    from consuming new work and lets each session tear down its worker/producer
    subprocesses and shared memory cleanly via its context manager. Safe to call
    from any thread.

    Latches shutdown so any analysis started after this call (e.g. by a Gradio
    worker thread still finishing a queued request) is cancelled as soon as it
    registers, instead of running headless.

    Returns:
        The number of sessions that were asked to cancel.
    """
    with _ACTIVE_SESSIONS_LOCK:
        _SHUTDOWN.set()
        sessions = list(_ACTIVE_SESSIONS)

    for session in sessions:
        with suppress(Exception):
            session.cancel()

    return len(sessions)


def pause_active_analyses() -> int:
    """Cancel every in-flight analysis without latching shutdown.

    Unlike :func:`cancel_active_analyses`, new analyses may still be started
    afterwards. Used by the GUI to pause a run: the resume journal keeps the
    per-file progress, so re-running the same analysis continues where it
    stopped.

    Returns:
        The number of sessions that were asked to cancel.
    """
    with _ACTIVE_SESSIONS_LOCK:
        sessions = list(_ACTIVE_SESSIONS)

    for session in sessions:
        with suppress(Exception):
            session.cancel()

    return len(sessions)


def _language_for_version(language: MODEL_LANGUAGES, version: str) -> MODEL_LANGUAGES:
    """Return ``language`` if the model ``version`` supports it, else ``en_us``.

    The 2.4 and 3.0 models support overlapping but non-identical language sets (e.g.
    3.0 has no Italian, 2.4 no Croatian), and the birdnet library raises on an
    unsupported ``(version, locale)`` pair. A locale that was valid for the model the
    user last used - or that they typed on the CLI - would otherwise crash the whole
    analysis. Coercing to English keeps the run going; only the label language, not
    the detections, is affected. The caller should have already surfaced a warning to
    the user where possible (the GUI limits the locale choices to the model).
    """
    from birdnet.globals import (
        MODEL_LANGUAGE_EN_US,
        VALID_MODEL_LANGUAGES_V2_4,
        VALID_MODEL_LANGUAGES_V3_0,
    )

    supported = (
        VALID_MODEL_LANGUAGES_V3_0 if version == "3.0" else VALID_MODEL_LANGUAGES_V2_4
    )
    if language in supported:
        return language

    logger.warning(
        "Locale '%s' is not available for BirdNET %s; using '%s' for labels instead.",
        language,
        version,
        MODEL_LANGUAGE_EN_US,
    )
    return MODEL_LANGUAGE_EN_US


def _model_class(model: str) -> type[AcousticModelBase]:
    if model == "perch":
        return birdnet.AcousticModelPerchV2
    if model == "3.0":
        return birdnet.AcousticModelV3_0
    return birdnet.AcousticModelV2_4


def segment_length_s(model: str) -> float:
    """The length in seconds of the segments a model scores."""
    return _model_class(model).get_segment_size_s()


def sample_rate(model: str) -> int:
    """The sample rate in Hz of the audio a model takes."""
    return _model_class(model).get_sample_rate()


def embeddings_dim(model: str) -> int:
    """The length of the embedding a model computes for a segment."""
    return _model_class(model).get_embeddings_dim()


def class_count(model: str) -> int:
    """The number of classes an official model outputs; not all of them are species."""
    return _model_class(model).get_n_classes()


_INSPECTIONS: OrderedDict[
    tuple[str, int, int], birdnet.CustomTFLiteInfo | OSError | ValueError
] = OrderedDict()
_INSPECTIONS_LOCK = threading.Lock()
_INSPECTIONS_KEPT = 8


def classifier_info(
    classifier: str, *, retry_failed: bool = False
) -> birdnet.CustomTFLiteInfo:
    """What the birdnet library reads from a custom classifier file.

    Each file is inspected once, and a failure is remembered too, so switching models
    with an unusable classifier stays instant. ``retry_failed`` inspects such a file
    again, for the paths where the user waits for the answer anyway.

    Raises:
        OSError: The file cannot be read.
        ValueError: The file is not a BirdNET classifier (e.g. a detached head).
    """
    stat = os.stat(classifier)
    key = (os.path.abspath(classifier), stat.st_mtime_ns, stat.st_size)

    with _INSPECTIONS_LOCK:
        info = _INSPECTIONS.get(key)

        if info is None or (retry_failed and isinstance(info, Exception)):
            try:
                info = birdnet.inspect_custom_tflite(
                    key[0], library=_inspection_library()
                )
            except (OSError, ValueError) as e:
                info = e

            _INSPECTIONS[key] = info
            while len(_INSPECTIONS) > _INSPECTIONS_KEPT:
                _INSPECTIONS.popitem(last=False)

    if isinstance(info, Exception):
        raise info

    return info


def _inspection_library() -> str:
    """LiteRT opens a classifier in ~0.3 s, TensorFlow's interpreter in ~3.5 s; the
    frozen builds ship only the latter."""
    try:
        litert = importlib.util.find_spec("ai_edge_litert") is not None
    except ValueError:
        litert = False

    return "litert" if litert else "tflite"


def classifier_version(classifier: str) -> ACOUSTIC_MODEL_VERSIONS:
    """The BirdNET version a custom classifier was trained on, read from its file."""
    info = classifier_info(classifier, retry_failed=True)
    return cast("ACOUSTIC_MODEL_VERSIONS", info.version)


def classifier_batch_size(version: str, batch_size: int) -> int:
    """The batch size a custom classifier can take.

    Classifiers trained on 3.0 inherit the base model's static batch of one segment.
    """
    if version == "2.4" or batch_size == 1:
        return batch_size

    logger.info(
        "Batch size %d reduced to 1: a classifier trained on BirdNET %s processes "
        "one segment at a time.",
        batch_size,
        version,
    )

    return 1


def supports_sensitivity(model: str) -> bool:
    """Whether the selected model takes a scaled (sensitivity) sigmoid.

    Every BirdNET model and custom classifier does; for one with the sigmoid in its
    graph the birdnet library recovers the logits first. Perch outputs logits that
    are normalized with a softmax (not a sigmoid), so sensitivity does not apply.
    """
    return model != "perch"


def effective_sensitivity(sensitivity: float, model: str) -> float:
    """The sensitivity the analysis will use; warns if the requested one is dropped."""
    if supports_sensitivity(model):
        return sensitivity

    if sensitivity != 1.0:
        logger.warning(
            "Sensitivity %s ignored: Perch normalizes its scores with a softmax, "
            "not a sigmoid.",
            sensitivity,
        )

    return 1.0


_GPU_DOCS = "https://birdnet-team.github.io/BirdNET-Analyzer/stable/usage/gpu.html"


def parse_device(device: str) -> str:
    """``device`` in the form the library takes: "CPU", "GPU" or "GPU:<index>".

    Raises:
        ValueError: ``device`` is none of these, in any case.
    """
    canonical = device.strip().upper()
    name, colon, index = canonical.partition(":")

    if (name == "CPU" and not colon) or (
        name == "GPU" and (not colon or index.isdigit())
    ):
        return canonical

    raise ValueError(f"Unknown device {device!r}: use CPU, GPU or GPU:<index>.")


def effective_device(
    device: str, model: str, version: str, classifier: str | None = None
) -> str:
    """The device the model will run on.

    For a GPU, the library starts its processes with spawn from then on, unless
    ``BIRDNET_START_METHOD`` is set.

    Raises:
        ValueError: ``device`` is unknown, a model other than BirdNET 3.0 is to run on
            a GPU, or the installed ONNX Runtime cannot use the GPU.
    """
    device = parse_device(device)

    if device == "CPU":
        return device

    if classifier:
        other_model = "A custom classifier"
    elif model == "perch":
        other_model = "Perch"
    elif version != "3.0":
        other_model = f"BirdNET {version}"
    else:
        _require_onnxruntime_gpu()
        # A process forked after TensorFlow has looked for GPUs in this one, as the
        # fit of a training does, cannot use the card.
        os.environ.setdefault("BIRDNET_START_METHOD", "spawn")
        return device

    raise ValueError(
        f"Only BirdNET 3.0 runs on a GPU. {other_model} runs on the CPU: "
        "leave out the device or set it to CPU."
    )


def _require_onnxruntime_gpu() -> None:
    try:
        import onnxruntime

        providers = onnxruntime.get_available_providers()
    except (ImportError, AttributeError):
        providers = []

    if "CUDAExecutionProvider" in providers:
        return

    import sys

    from birdnet_analyzer import settings

    if sys.platform == "darwin":
        raise ValueError("On a Mac, BirdNET-Analyzer runs on the CPU only.")

    if settings.FROZEN:
        raise ValueError(
            "This installation of BirdNET-Analyzer can only use the CPU. To use an "
            f"NVIDIA GPU, install the Python package as {_GPU_DOCS} describes."
        )

    raise ValueError(
        "The installed ONNX Runtime cannot use an NVIDIA GPU. Run 'pip uninstall -y "
        "onnxruntime onnxruntime-gpu', then 'pip install onnxruntime-gpu==1.26.0', the "
        "last release built for CUDA 12. Installing or upgrading BirdNET-Analyzer "
        "installs the CPU build again, which then hides the GPU build. More on "
        f"{_GPU_DOCS}"
    )


def validate_min_conf(min_conf: float) -> None:
    """Rejects confidence thresholds outside [0, 1).

    Every model's scores are normalized to probabilities (sigmoid for BirdNET
    and custom classifiers, softmax for Perch), so a threshold of 1 or more
    would silently discard every detection.
    """
    if not 0 <= min_conf < 1:
        raise ValueError(
            f"min_conf {min_conf} is out of range: confidence scores are "
            "probabilities, so the threshold must lie in [0, 1)."
        )


def run_inference(
    path,
    model="birdnet",
    version: ACOUSTIC_MODEL_VERSIONS = "3.0",
    top_k: int | None = 5,
    batch_size=1,
    n_workers: int | None = None,
    n_producers: int = 1,
    prefetch_ratio=GLOBAL_PREFETCH_RATIO,
    overlap_duration_s=0.0,
    bandpass_fmin=0,
    bandpass_fmax=15_000,
    sigmoid_sensitivity=1.0,
    speed=1.0,
    min_confidence=0.1,
    custom_species_list=None,
    species_from_location: bool = False,
    species_min_conf: dict[str, float] | None = None,
    label_language: MODEL_LANGUAGES = "en_us",
    classifier: str | None = None,
    cc_species_list: str | None = None,
    strict_species_list: bool = False,
    device: str = "CPU",
    callback: Callable[[AcousticProgressStats], None] | None = None,
    on_file_complete: Callable[[AcousticFilePredictionResult], None] | None = None,
    keep_result: bool = True,
) -> AcousticFilePredictionResult:
    english_species = None

    if device != "CPU" and n_workers is None:
        # The library's default, a worker per CPU core, puts a copy of the model on
        # the card for each of them.
        n_workers = 1

    if classifier:
        if not cc_species_list:
            cc_species_list = classifier.replace(".tflite", "_Labels.txt", 1)

        version = classifier_version(classifier)
        batch_size = classifier_batch_size(version, batch_size)
        acoustic_model = birdnet.load_custom(
            "acoustic", version, "tf", classifier, cc_species_list
        )
    elif model == "birdnet":
        # Coerce the locale to one this version supports (the library rejects an
        # unsupported pair); the cast into the version's set is then sound.
        lang = _language_for_version(label_language, version)
        if version == "3.0":
            # 3.0 uses the ONNX backend: equivalent predictions (~1e-6 diff), faster
            # CPU inference, and no TensorFlow import in the workers.
            acoustic_model = birdnet.load(
                "acoustic", "3.0", "onnx", lang=cast("MODEL_LANGUAGES_V3_0", lang)
            )
        else:
            # 2.4 has no ONNX build, so it stays on the TensorFlow backend.
            acoustic_model = birdnet.load(
                "acoustic", version, "tf", lang=cast("MODEL_LANGUAGES_V2_4", lang)
            )

        if (custom_species_list is not None or species_min_conf) and lang != "en_us":
            english_species = acoustic_species_list(version)
    elif model == "perch":
        acoustic_model = birdnet.load_perch_v2("CPU")
    else:
        raise ValueError(
            f"Unsupported model: {model}\nSupported models are: 'birdnet', 'perch' or "
            "use a custom classifier."
        )

    older_names = not classifier and (model == "perch" or version == "2.4")

    # A custom species list (user --slist or geo prediction) may name labels the model
    # lacks verbatim (names drift across versions/languages), which the library rejects;
    # reconcile it against the model's own labels first (see _reconcile_species_list).
    if custom_species_list is not None:
        custom_species_list = _reconcile_species_list(
            custom_species_list,
            acoustic_model.species_list,
            strict=strict_species_list,
            english_species=english_species,
            older_names=older_names,
        )

        # An empty list filters nothing; the non-event classes alone would remove every
        # species.
        if species_from_location and custom_species_list:
            custom_species_list |= non_event_classes(
                acoustic_model.species_list, model, version
            )

    if species_min_conf:
        species_min_conf = _model_min_confs(
            species_min_conf,
            acoustic_model.species_list,
            english_species,
            older_names=older_names,
        )

    from birdnet.acoustic.inference.configs import InferenceConfig

    input_files = InferenceConfig.validate_input_files(path)

    sigmoid_sensitivity = effective_sensitivity(sigmoid_sensitivity, model)

    with acoustic_model.predict_session(
        top_k=top_k,
        batch_size=batch_size,
        prefetch_ratio=prefetch_ratio,
        overlap_duration_s=overlap_duration_s,
        bandpass_fmin=bandpass_fmin,
        bandpass_fmax=bandpass_fmax,
        sigmoid_sensitivity=sigmoid_sensitivity,
        speed=speed,
        default_confidence_threshold=min_confidence,
        custom_confidence_thresholds=species_min_conf,
        custom_species_list=custom_species_list,
        progress_callback=callback,
        show_stats="progress",
        n_workers=n_workers,
        n_producers=n_producers,
        apply_sigmoid=model != "perch",
        apply_softmax=model == "perch",
        max_n_files=len(input_files),
        device=device,
        on_file_complete=on_file_complete,
        keep_result=keep_result,
    ) as session:
        _register_session(session)
        try:
            return session.run(input_files)  # ty:ignore[invalid-return-type]
        finally:
            _unregister_session(session)


def run_geomodel(
    lat,
    lon,
    week=None,
    language: MODEL_LANGUAGES = "en_us",
    threshold: float = 0.03,
    version: str | None = None,
) -> birdnet.GeoPredictionResult:
    """Predict the species of a location with the geo model ``version``.

    ``version`` is "2.4" or, by default, "4.0". ``language`` only affects localized
    names, so scientific-name matchers can leave it default.
    """
    from birdnet_analyzer.config import DEFAULT_GEO_MODEL_VERSION

    version = version or DEFAULT_GEO_MODEL_VERSION

    if version == "2.4":
        # 2.4 has no ONNX build, so this prediction imports TensorFlow.
        language = _language_for_version(language, "2.4")
        model = birdnet.load(
            "geo", "2.4", "tf", lang=cast("MODEL_LANGUAGES_V2_4", language)
        )
    elif version == "4.0":
        # ONNX keeps TensorFlow out of the calling process.
        language = _language_for_version(language, "3.0")
        model = birdnet.load(
            "geo", "4.0", "onnx", lang=cast("MODEL_LANGUAGES_V3_0", language)
        )
    else:
        raise ValueError(f"Unsupported geo model version: {version}")

    return model.predict(lat, lon, week=week, min_confidence=threshold)


def _load_acoustic_for_embeddings(version: ACOUSTIC_MODEL_VERSIONS):
    """Load the acoustic model for embedding, avoiding TensorFlow where possible.

    3.0 has an ONNX backend (no TensorFlow, faster) and its embeddings are equivalent
    to the TensorFlow backend's; 2.4 only has TensorFlow. Embedding takes no label
    language, so unlike :func:`run_inference` this loader has nothing to coerce.
    """
    if version == "3.0":
        return birdnet.load("acoustic", "3.0", "onnx")

    return birdnet.load("acoustic", version, "tf")


def get_embeddings(
    path: str,
    version: ACOUSTIC_MODEL_VERSIONS = "3.0",
    batch_size=1,
    n_workers: int | None = None,
    n_producers: int = 1,
    prefetch_ratio=GLOBAL_PREFETCH_RATIO,
    overlap_duration_s=0.0,
    bandpass_fmin=0,
    bandpass_fmax=15_000,
    speed=1.0,
    callback: Callable[[AcousticProgressStats], None] | None = None,
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
    keep_result: bool = True,
) -> AcousticFileEncodingResult:
    model = _load_acoustic_for_embeddings(version)
    return model.encode(
        path,
        batch_size=batch_size,
        prefetch_ratio=prefetch_ratio,
        overlap_duration_s=overlap_duration_s,
        bandpass_fmin=bandpass_fmin,
        bandpass_fmax=bandpass_fmax,
        speed=speed,
        progress_callback=callback,
        show_stats="progress",
        n_workers=n_workers,
        n_producers=n_producers,
        on_file_complete=on_file_complete,
        keep_result=keep_result,
    )  # ty:ignore[invalid-return-type]


def get_embeddings_array_with_session(
    session: AcousticEncodingSession,
    signals: list[tuple[np.ndarray, int]],
) -> np.ndarray:
    result = session.run_arrays(signals)

    # embeddings is (n_inputs, n_segments, embed_dim); each input is one segment, so
    # squeeze the middle dim to get (n_inputs, embed_dim).
    return result.embeddings[:, 0, :]


def encode_arrays_batched(
    session: AcousticEncodingSession,
    signals: list[tuple[np.ndarray, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a batch of single-segment signals through an open encoding session.

    Unlike :func:`get_embeddings_array_with_session`, this runs the whole batch through
    the library pipeline in a single call (enabling worker parallelism and real
    batching) and reports which inputs produced a valid embedding.

    Args:
        session: An open ``AcousticEncodingSession``.
        signals: A list of ``(signal, sample_rate)`` tuples. Each signal must be exactly
            one model segment long (e.g. 3 s) so that it yields exactly one segment.

    Returns:
        A tuple ``(embeddings, valid_mask)`` where ``embeddings`` has shape
        ``(n_inputs, embed_dim)`` and ``valid_mask`` is a boolean array of shape
        ``(n_inputs,)`` that is ``True`` where the corresponding input produced a valid
        embedding. Inputs that could not be processed (e.g. failed decoding) are marked
        ``False`` and their embedding row should be discarded by the caller.
    """
    import numpy as np

    result = session.run_arrays(signals)

    # Shapes are (n_inputs, n_segments, embed_dim). This helper assumes one segment per
    # input; guard so a longer signal isn't silently truncated by the [:, 0, :] slice.
    n_segments = result.embeddings.shape[1]
    if n_segments != 1:
        raise ValueError(
            "encode_arrays_batched expects one segment per input, but the session "
            f"produced {n_segments} segments per input. Pass signals that are exactly "
            "one model segment long (e.g. 3 s)."
        )

    # A segment is invalid when every value in its mask row is True (see
    # AcousticEncodingResultBase.to_structured_array).
    embeddings = result.embeddings[:, 0, :]
    valid_mask = ~result.embeddings_masked[:, 0, :].all(axis=1)

    return embeddings, np.asarray(valid_mask, dtype=bool)


def get_embeddings_array(
    signals: list[np.ndarray],
    version: ACOUSTIC_MODEL_VERSIONS = "3.0",
    batch_size=1,
    n_workers: int | None = None,
    n_producers: int = 1,
    prefetch_ratio=GLOBAL_PREFETCH_RATIO,
    bandpass_fmin=0,
    bandpass_fmax=15_000,
    speed=1.0,
    callback: Callable[[AcousticProgressStats], None] | None = None,
) -> np.ndarray:
    model = _load_acoustic_for_embeddings(version)
    sr = model.get_sample_rate()

    # run_arrays expects (ndarray, sample_rate) tuples.
    inputs = [(sig, sr) for sig in signals]

    with model.encode_session(
        batch_size=batch_size,
        prefetch_ratio=prefetch_ratio,
        bandpass_fmin=bandpass_fmin,
        bandpass_fmax=bandpass_fmax,
        speed=speed,
        progress_callback=callback,
        n_workers=n_workers,
        n_producers=n_producers,
    ) as session:
        result = session.run_arrays(inputs)

    # embeddings is (n_inputs, n_segments, embed_dim); each input is one segment, so
    # squeeze the middle dim to get (n_inputs, embed_dim).
    return result.embeddings[:, 0, :]
