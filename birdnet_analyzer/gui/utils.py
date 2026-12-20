# ruff: noqa: PLW0603
import base64
import dis
import errno
import functools
import io
import logging
import multiprocessing
import os
import sys
import textwrap
import threading
import time
from abc import ABCMeta
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from enum import StrEnum
from html import escape, unescape
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast, get_args
from unicodedata import east_asian_width
from urllib.parse import urlencode, urlsplit

import gradio as gr
from birdnet.globals import ACOUSTIC_MODEL_VERSIONS, MODEL_LANGUAGE_EN_US
from gradio.context import Context

import birdnet_analyzer.config as cfg
import birdnet_analyzer.gui.localization as loc
import birdnet_analyzer.gui.state as gs
from birdnet_analyzer import model_store, settings, utils
from birdnet_analyzer.gui.state import TabState

if TYPE_CHECKING:
    import webview

logger = logging.getLogger(__name__)
SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
# The ids of the species-list and model choices. state.json and presets store them.
ALL_SPECIES = "all"
CUSTOM_SPECIES = "custom-list"
PREDICT_SPECIES = "predict-list"
CUSTOM_CLASSIFIER = "custom-classifier"
USE_PERCH = "perch"
USE_BIRDNET_3_0 = "3.0"
USE_BIRDNET_2_4 = "2.4"
_LABEL_KEYS = {
    ALL_SPECIES: "species-list-radio-option-all",
    CUSTOM_SPECIES: "species-list-radio-option-custom-list",
    PREDICT_SPECIES: "species-list-radio-option-predict-list",
    CUSTOM_CLASSIFIER: "species-list-radio-option-custom-classifier",
    USE_PERCH: "species-list-radio-option-use-perch",
}
# Newest first. Not localized: the version number is the label.
_BIRDNET_MODEL_LABELS = {
    USE_BIRDNET_3_0: "BirdNET 3.0",
    USE_BIRDNET_2_4: "BirdNET 2.4",
}

SPECIES_FILE_KEY = "species_list_file"
CLASSIFIER_FILE_KEY = "custom_classifier_file"
SPECIES_MIN_CONF_FILE_KEY = "species_min_conf_file"

_WINDOW: "webview.Window | None" = None
_URL = ""
_STARTUP_WARNINGS: list[str] = []
_HEART_LOGO = "data:image/svg+xml;base64,PHN2ZyBoZWlnaHQ9IjE2IiB2aWV3Qm94PSIwIDAgMTYgMTYiIHZlcnNpb249IjEuMSIgd2lkdGg9IjE2IiBkYXRhLXZpZXctY29tcG9uZW50PSJ0cnVlIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciPg0KICAgIDxwYXRoIGQ9Im04IDE0LjI1LjM0NS42NjZhLjc1Ljc1IDAgMCAxLS42OSAwbC0uMDA4LS4wMDQtLjAxOC0uMDFhNy4xNTIgNy4xNTIgMCAwIDEtLjMxLS4xNyAyMi4wNTUgMjIuMDU1IDAgMCAxLTMuNDM0LTIuNDE0QzIuMDQ1IDEwLjczMSAwIDguMzUgMCA1LjUgMCAyLjgzNiAyLjA4NiAxIDQuMjUgMSA1Ljc5NyAxIDcuMTUzIDEuODAyIDggMy4wMiA4Ljg0NyAxLjgwMiAxMC4yMDMgMSAxMS43NSAxIDEzLjkxNCAxIDE2IDIuODM2IDE2IDUuNWMwIDIuODUtMi4wNDUgNS4yMzEtMy44ODUgNi44MThhMjIuMDY2IDIyLjA2NiAwIDAgMS0zLjc0NCAyLjU4NGwtLjAxOC4wMS0uMDA2LjAwM2gtLjAwMlpNNC4yNSAyLjVjLTEuMzM2IDAtMi43NSAxLjE2NC0yLjc1IDMgMCAyLjE1IDEuNTggNC4xNDQgMy4zNjUgNS42ODJBMjAuNTggMjAuNTggMCAwIDAgOCAxMy4zOTNhMjAuNTggMjAuNTggMCAwIDAgMy4xMzUtMi4yMTFDMTIuOTIgOS42NDQgMTQuNSA3LjY1IDE0LjUgNS41YzAtMS44MzYtMS40MTQtMy0yLjc1LTMtMS4zNzMgMC0yLjYwOS45ODYtMy4wMjkgMi40NTZhLjc0OS43NDkgMCAwIDEtMS40NDIgMEM2Ljg1OSAzLjQ4NiA1LjYyMyAyLjUgNC4yNSAyLjVaIj48L3BhdGg+DQo8L3N2Zz4="  # noqa: E501
_SAMPLE_KEYS = Literal[
    "use_top_n_checkbox",
    "top_n_input",
    "confidence_slider",
    "species_min_conf_checkbox",
    "species_min_conf_textbox",
    "sensitivity_slider",
    "overlap_slider",
    "merge_consecutive_slider",
    "audio_speed_slider",
    "fmin_number",
    "fmax_number",
]
_SPECIES_KEYS = Literal[
    "species_list_radio",
    "species_file_input",
    "species_file_state",
    "lat_number",
    "lon_number",
    "week_number",
    "sf_thresh_number",
    "yearlong_checkbox",
    "selected_classifier_state",
    "location_download_note",
    "species_file_picked",
    "list_preview",
    "refresh_list_preview",
]

_SETTINGS_TAB_ID = "settings"
_SPECTROGRAM_COLORMAPS = ["viridis", "magma", "plasma", "inferno", "Greys", "jet"]
_SPECTROGRAM_FFT_SIZES = [256, 512, 1024, 2048, 4096]
_SPECTROGRAM_FREQ_SCALES = ["linear", "log"]
_SPECTROGRAM_DEFAULTS = {
    "spectrogram_colormap_dropdown": "viridis",
    "spectrogram_fft_size_dropdown": 1024,
    "spectrogram_overlap_slider": 50,
    "spectrogram_dynamic_range_slider": 80,
    "spectrogram_freq_scale_radio": "linear",
}


def _label(choice: str) -> str:
    if choice in _BIRDNET_MODEL_LABELS:
        return _BIRDNET_MODEL_LABELS[choice]

    return loc.localize(_LABEL_KEYS[choice])


def birdnet_label(version: str) -> str:
    """The name of a BirdNET version as the GUI shows it."""
    return _BIRDNET_MODEL_LABELS[version]


def _choices(*ids: str) -> list[tuple[str, str]]:
    return [(_label(choice), choice) for choice in ids]


def is_birdnet_model(model_choice: str) -> bool:
    """Whether the selected model is an official BirdNET acoustic model."""
    return model_choice in _BIRDNET_MODEL_LABELS


def birdnet_version(model_choice: str) -> str:
    """The acoustic model version for a BirdNET model choice (falls back to 2.4)."""
    return model_choice if is_birdnet_model(model_choice) else "2.4"


def model_supports_sensitivity(model_choice: str) -> bool:
    """Whether the sensitivity slider applies to the selected model choice."""
    from birdnet_analyzer.model_utils import supports_sensitivity

    return supports_sensitivity("perch" if model_choice == USE_PERCH else "birdnet")


def _species_choices(is_perch: bool) -> list[tuple[str, str]]:
    if is_perch:
        return _choices(ALL_SPECIES, CUSTOM_SPECIES)

    return _choices(ALL_SPECIES, CUSTOM_SPECIES, PREDICT_SPECIES)


def _max_overlap(is_perch: bool) -> float:
    return 4.9 if is_perch else 2.9


def model_languages(model_choice: str) -> list[str]:
    """The label languages the given model's version supports, sorted.

    The 2.4 and 3.0 models ship overlapping but non-identical language sets, and the
    birdnet library rejects a locale a version does not have. Offering only the
    supported ones keeps the locale dropdown from presenting a choice that would fail.
    """
    from birdnet.globals import (
        VALID_MODEL_LANGUAGES_V2_4,
        VALID_MODEL_LANGUAGES_V3_0,
    )

    languages = (
        VALID_MODEL_LANGUAGES_V3_0
        if birdnet_version(model_choice) == "3.0"
        else VALID_MODEL_LANGUAGES_V2_4
    )

    return sorted(languages)


def spectrogram_settings() -> dict:
    """Reads the spectrogram settings the user chose in the settings tab.

    The values are read from disk at call time, so a change in the settings tab shows
    in the next spectrogram that is drawn, without a restart.

    Returns:
        The keyword arguments for `utils.spectrogram_from_file` and
        `utils.spectrogram_from_audio`.
    """
    state = TabState(_SETTINGS_TAB_ID)
    defaults = _SPECTROGRAM_DEFAULTS
    n_fft = cast(
        "int",
        state.get(
            "spectrogram_fft_size_dropdown",
            defaults["spectrogram_fft_size_dropdown"],
            choices=_SPECTROGRAM_FFT_SIZES,
        ),
    )
    overlap = cast(
        "float",
        state.get(
            "spectrogram_overlap_slider",
            defaults["spectrogram_overlap_slider"],
            minimum=0,
            maximum=90,
        ),
    )

    return {
        "n_fft": n_fft,
        "hop_length": max(1, round(n_fft * (1 - overlap / 100))),
        "colormap": state.get(
            "spectrogram_colormap_dropdown",
            defaults["spectrogram_colormap_dropdown"],
            choices=_SPECTROGRAM_COLORMAPS,
        ),
        "top_db": state.get(
            "spectrogram_dynamic_range_slider",
            defaults["spectrogram_dynamic_range_slider"],
            minimum=30,
            maximum=120,
        ),
        "freq_scale": state.get(
            "spectrogram_freq_scale_radio",
            defaults["spectrogram_freq_scale_radio"],
            choices=_SPECTROGRAM_FREQ_SCALES,
        ),
    }


# Overlaps the SignaVis player offers, by its overlap level.
_PLAYER_OVERLAPS = (0, 25, 50, 75, 87.5, 93.75)


def player_spectrogram_settings() -> dict:
    """The settings-tab spectrogram settings in the form the SignaVis player takes.

    Returns:
        The ``spectrogram`` argument of `signavis.gradio.player_value`.
    """
    settings = spectrogram_settings()
    n_fft = settings["n_fft"]
    overlap = 100 * (1 - settings["hop_length"] / n_fft)

    return {
        "colorScheme": (
            "grayscale" if settings["colormap"] == "Greys" else settings["colormap"]
        ),
        "windowSize": n_fft,
        "overlapLevel": min(
            range(len(_PLAYER_OVERLAPS)),
            key=lambda level: abs(_PLAYER_OVERLAPS[level] - overlap),
        ),
        "oversamplingLevel": 0,
        "scale": "cqt" if settings["freq_scale"] == "log" else "linear",
        "contrastRangeDb": settings["top_db"],
    }


# This long after their last click or pick, the user may have turned away.
UNATTENDED_AFTER_SECONDS = 5

_USER_ACTED: ContextVar[float] = ContextVar("user_acted")


def _user_acted() -> None:
    if _USER_ACTED.get(None) is not None:
        _USER_ACTED.set(time.monotonic())


def toast_seconds(message: str) -> float | None:
    """How long an error with ``message`` stays: the time to read it, or None, until
    the user closes it, when they may no longer be at the screen."""
    acted = _USER_ACTED.get(None)

    if acted is not None and time.monotonic() - acted > UNATTENDED_AFTER_SECONDS:
        return None

    # The Chinese language files say the same in a third of the characters.
    length = sum(3 if east_asian_width(char) in "WF" else 1 for char in message)

    # Time to read it in a language that is not one's own; gradio's 10 s at least.
    return max(10.0, length / 10)


def gui_runtime_error_handler(f):
    """Wrap ``f`` so any exception is logged and re-raised as a ``gr.Error``.

    A ``gr.Error`` raised by ``f`` itself keeps its message and reaches the error log
    only when it wraps another exception (``raise gr.Error(...) from e``); a message
    raised on its own is a validation result and is logged at INFO. The error stays
    on screen for ``toast_seconds``.

    Args:
        f: The callable to wrap.

    Returns:
        The result of ``f`` when it does not raise.

    Raises:
        gr.Error: If ``f`` raises.
    """

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        clicked = _USER_ACTED.set(time.monotonic())

        try:
            return f(*args, **kwargs)
        except gr.Error as e:
            if e.__cause__ is not None:
                _log_failure(e, e.__cause__, e.message)
            else:
                logger.info(e.message)

            e.duration = toast_seconds(e.message)
            raise
        except Exception as e:
            message = _explanation(e)
            _log_failure(e, e, message)
            raise gr.Error(message=message, duration=toast_seconds(message)) from e
        finally:
            _USER_ACTED.reset(clicked)

    return wrapper


def _log_failure(raised: Exception, error: BaseException, told: str) -> None:
    """Writes the ``error`` that ended a handler to the error log, under what the
    user was ``told`` about it. ``raised`` is ``error``, or the gr.Error of a
    handler that explained it.

    With the stacktrace of ``raised``, unless the program explained the error or
    raised it itself: a text of its own for the user is no fault to track down.
    """
    unexpected = raised is error and _unexpected(error)
    heading = utils.error_log_heading(unescape(told), error if unexpected else None)

    if not isinstance(error, utils.PROGRAMMING_ERRORS) and (
        _explained(error) or _raised_by_the_package(error)
    ):
        utils.write_error_log(error, heading, stacktrace=False)
    else:
        utils.write_error_log(raised, heading)


_RAISE = dis.opmap["RAISE_VARARGS"]


def _raised_by_the_package(error: BaseException) -> bool:
    """Whether a ``raise`` statement of this package raised ``error``, and not a
    call it made into a library or into Python itself."""
    site = settings.raise_site(error)

    if site is None:
        return False

    frame = site.tb_frame

    return (
        frame.f_globals.get("__name__", "").startswith("birdnet_analyzer.")
        and frame.f_code.co_code[site.tb_lasti] == _RAISE
    )


@contextmanager
def warnings_shown(source: logging.Logger, attribute: str, text: Callable[..., str]):
    """Shows the user the records with ``attribute`` that the work started in this
    thread logs to ``source``, as the ``text`` of the attribute's value."""
    thread = threading.get_ident()

    class Notice(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.thread == thread and hasattr(record, attribute):
                gr.Warning(text(getattr(record, attribute)), duration=None)

    notice = Notice()
    source.addHandler(notice)

    try:
        yield
    finally:
        source.removeHandler(notice)


def after_either_outcome(event) -> tuple:
    """The listener methods of ``event`` for its success and for its failure, for
    what has to follow it either way: gradio starts no ``.then`` listener after the
    handler raised."""
    return event.then, event.failure


def _explained(error: BaseException) -> str | None:
    """The program's own words for a failed download, a full disk and a path that
    is missing or locked, None for any other error."""
    if message := _download_failure_message(error):
        return message

    if isinstance(error, OSError):
        if error.errno == errno.ENOSPC:
            return loc.localize("error-disk-full")

        if error.filename and isinstance(error, FileNotFoundError):
            return loc.localize("error-path-not-found").format(
                path=escape(_missing_part(str(error.filename)), quote=False)
            )

        if error.filename and (
            isinstance(error, PermissionError) or error.errno == errno.EROFS
        ):
            return loc.localize("error-path-no-access").format(
                path=escape(str(error.filename), quote=False)
            )

    return None


def _unexpected(error: BaseException) -> bool:
    """Whether ``error`` is a mistake in the program that it has no words for."""
    return isinstance(error, utils.PROGRAMMING_ERRORS) and not _explained(error)


def _explanation(error: Exception) -> str:
    """What to tell the user about an error no handler explained."""
    if _unexpected(error):
        name = type(error).__name__
        text = textwrap.shorten(str(error), 300, placeholder=" ...")

        return loc.localize("error-unexpected").format(
            error=escape(f"{name}: {text}" if text else name, quote=False)
        )

    return _explained(error) or escape(str(error) or repr(error), quote=False)


def _missing_part(path: str) -> str:
    """The outermost folder of ``path`` that is not there, or ``path`` itself."""
    parent = os.path.dirname(path)

    while parent and parent != path and not os.path.exists(parent):
        path, parent = parent, os.path.dirname(parent)

    return path


def _download_failure_message(error: BaseException) -> str | None:
    """What to tell the user when ``error`` is a failed model download, else None."""
    import requests
    from birdnet.globals import ENV_VAR_OFFLINE
    from birdnet.utils.downloads import DownloadError

    if os.environ.get(ENV_VAR_OFFLINE, "0") not in ("", "0"):
        return None

    if isinstance(error, requests.RequestException):
        url = getattr(error.request, "url", None)
        host = urlsplit(url).hostname if url else None
        reason = f"{type(error).__name__}, {host}" if host else type(error).__name__
    elif isinstance(error, DownloadError):
        reason = " ".join(str(error).split()).rstrip(".")
    else:
        return None

    return loc.localize("model-download-failed-error").format(
        reason=reason, directory=_effective_model_directory()
    )


_LEFT_TO_RIGHT_MARK = chr(0x200E)


def _shown_path(textbox: gr.Textbox, value: str | None) -> str | None:
    value = gr.Textbox.postprocess(textbox, value)

    return f"{_LEFT_TO_RIGHT_MARK}{value}{_LEFT_TO_RIGHT_MARK}" if value else value


def plain_path(shown: str | None) -> str | None:
    """The path of a PathTextbox value as the page holds it.

    A listener with preprocess=False gets that value, marks included.
    """
    return shown.strip(_LEFT_TO_RIGHT_MARK) if shown else shown


def _path(textbox: gr.Textbox, payload: str | None) -> str | None:
    return plain_path(gr.Textbox.preprocess(textbox, payload))


# The textbox for a path, used with rtl=True, which keeps the end of a long path in
# view. Right-to-left layout alone moves a leading "/" to the far end; between two
# left-to-right marks the path stays in one piece, and no handler gets to see them.
#
# Not a class statement: gradio's metaclass writes a .pyi file beside the module of
# every component class it is asked to create.
PathTextbox: type[gr.Textbox] = ABCMeta.__new__(
    type(gr.Textbox),
    "PathTextbox",
    (gr.Textbox,),
    {
        "__module__": __name__,
        "is_template": True,
        "postprocess": _shown_path,
        "preprocess": _path,
    },
)


def window_memory() -> int | None:
    """Memory in bytes of the processes that draw the window, None if unknown.

    These are what the audio player and the spectrogram run in. macOS does not start
    them as children of the program.
    """
    import psutil

    engines = ("msedgewebview2", "qtwebengine", "webkitwebprocess")
    used = 0

    try:
        for process in psutil.Process().children(recursive=True):
            try:
                if process.name().lower().startswith(engines):
                    # Not rss, which counts the memory they share once for each.
                    used += process.memory_full_info().uss
            except psutil.Error:
                continue
    except psutil.Error:
        return None

    return used or None


def format_bytes(n: int) -> str:
    return f"{n / 1e6:.0f} MB" if n < 1e9 else f"{n / 1e9:.1f} GB"


def _effective_model_directory() -> str:
    """The model directory the library loads models from right now."""
    from birdnet.utils.local_data import get_birdnet_app_data_folder

    return str(get_birdnet_app_data_folder())


_STORED_MODEL_NAMES = {
    model_store.ACOUSTIC_3_0: "BirdNET 3.0",
    model_store.ACOUSTIC_2_4: "BirdNET 2.4",
    model_store.PERCH: "Perch v2",
    model_store.GEO_4_0: "BirdNET Geomodel 4.0",
    model_store.GEO_2_4: "BirdNET Geomodel 2.4",
    model_store.TRAINING_3_0: "BirdNET 3.0 SavedModel",
    model_store.TRAINING_2_4: "BirdNET 2.4 SavedModel",
}
_STORED_MODEL_USES = {
    model_store.ACOUSTIC_3_0: "settings-tab-models-use-acoustic",
    model_store.ACOUSTIC_2_4: "settings-tab-models-use-acoustic",
    model_store.PERCH: "settings-tab-models-use-analysis",
    model_store.GEO_4_0: "model-selection-facts-location-label",
    model_store.GEO_2_4: "model-selection-facts-location-label",
    model_store.TRAINING_3_0: "settings-tab-models-use-training",
    model_store.TRAINING_2_4: "settings-tab-models-use-training",
}


def _stored_model_rows() -> list[list[str]]:
    rows = []

    for files in model_store.all_model_files():
        use = loc.localize(_STORED_MODEL_USES[files.key])

        if files.key == model_store.GEO_2_4:
            use = f"{use} ({_BIRDNET_MODEL_LABELS[USE_BIRDNET_2_4]})"

        status = loc.localize(
            "settings-tab-models-status-downloaded"
            if files.downloaded
            else "settings-tab-models-status-missing"
        )
        rows.append(
            [
                _STORED_MODEL_NAMES[files.key],
                use,
                status,
                format_bytes(files.download_size),
            ]
        )

    return rows


def _stored_models_info() -> str:
    size = model_store.stored_size(_effective_model_directory())

    return loc.localize("settings-tab-models-info").format(size=format_bytes(size))


def download_note(*keys: str) -> str:
    """Says that a first use of these models downloads them; empty when none will."""
    size = model_store.missing_download_size(*keys)

    if not size:
        return ""

    return loc.localize("model-download-note").format(size=format_bytes(size))


def _open_directory(directory: str) -> None:
    with suppress(OSError):
        os.makedirs(directory, exist_ok=True)

    if sys.platform == "win32":
        os.startfile(directory)
    elif sys.platform == "darwin":
        import subprocess

        subprocess.Popen(["open", directory])
    else:
        import webbrowser
        from pathlib import Path

        webbrowser.open(Path(directory).as_uri())


def markdown_path(path: str) -> str:
    """``path`` as Markdown code, so that none of its characters is read as markup."""
    fence = "`"

    while fence in path:
        fence += "`"

    return f"{fence} {path} {fence}"


@gui_runtime_error_handler
def _open_run_folder(folder: str | None) -> None:
    if folder:
        validate_exists(folder)
        _open_directory(folder)


class Notice(StrEnum):
    """The kinds of message box, each with one look in ``gui.css``."""

    STOP = "stop-notice"
    """The run will not start, or the thing cannot be used."""
    WARNING = "warning-notice"
    """The run starts, but something is replaced, skipped or ignored."""
    INFO = "info-notice"


def notice_box(kind: Notice, *elem_classes: str, **kwargs) -> gr.Markdown:
    """A message box; ``elem_classes`` name the message, ``kind`` gives its look."""
    return gr.Markdown(elem_classes=[*elem_classes, kind.value], **kwargs)


def notice_update(kind: Notice, text: str, *elem_classes: str) -> dict:
    """Shows ``text`` in a box built by :func:`notice_box` with these classes."""
    return gr.update(
        value=text, visible=bool(text), elem_classes=[*elem_classes, kind.value]
    )


class RunSummary:
    """The line that stays after a run to say what it did and where it wrote, with a
    button that opens that folder."""

    def __init__(self) -> None:
        self.folder = gr.State()

        with gr.Row(visible=False) as self.row:
            self.line = notice_box(Notice.INFO, "run-summary", scale=4)
            button = gr.Button(
                loc.localize("result-folder-open-button"), scale=0, min_width=160
            )

        button.click(_open_run_folder, inputs=self.folder, show_progress="hidden")

    @property
    def outputs(self) -> list:
        return [self.row, self.line, self.folder]

    @staticmethod
    def shown(text: str, folder: str) -> tuple:
        return gr.update(visible=True), text, folder

    @staticmethod
    def hidden() -> tuple:
        return gr.update(visible=False), "", None


class EarlierResultsNotice:
    """The box above a start button that says what a run would do to the results of
    an earlier one where it writes.

    It is worked out again after a folder pick, a change of a setting it depends on,
    a failed or paused run and when its tab is selected. A finished run hides it until
    the next pick or change of any run setting, so that it does not read as a
    complaint about that run.
    """

    def __init__(
        self,
        state: TabState,
        notice_of: Callable[..., tuple[str, bool] | None],
        folders: list[gr.State],
        named_by: dict[str, gr.components.Component],
    ) -> None:
        """
        Args:
            state: The persisted settings of the tab.
            notice_of: Takes the values of ``folders`` and of ``named_by``, returns
                the text and whether it warns of a loss, or None.
            folders: The folders the run reads and writes.
            named_by: The persisted components, by setting key, that the notice
                depends on.
        """
        self._state = state
        self._notice_of = notice_of
        self._folders = folders
        self._named_by = named_by
        self.box = notice_box(Notice.WARNING, "earlier-results", visible=False)
        self._held = gr.State(False)

    def _shown(self, folders, **values) -> dict:
        notice = self._notice_of(
            *folders,
            *(
                values[key] if key in values else self._state.persisted_value(key)
                for key in self._named_by
            ),
        )

        if notice is None:
            return gr.update(visible=False)

        text, warns = notice

        return notice_update(
            Notice.WARNING if warns else Notice.INFO, text, "earlier-results"
        )

    def wire(
        self,
        picks: list,
        others: list[gr.components.Component],
        run_event,
        done_folder: gr.State | None = None,
    ) -> None:
        """
        Args:
            picks: The events of the folder picks.
            others: The other inputs of the run. Of these, only the folders of the
                notice work it out again on every change; each folder can mean a
                scan.
            run_event: The event of the run.
            done_folder: The state a run that finished sets to its folder, if one
                that returns may also have been paused or have written nothing.
        """
        listener = {
            "outputs": [self.box, self._held],
            "show_progress": "hidden",
            "trigger_mode": "always_last",
            "concurrency_id": f"earlier-results-{self._state.tab}",
        }

        @gui_runtime_error_handler
        def refresh_earlier_results(*folders):
            return self._shown(folders), False

        for key, component in self._named_by.items():

            @gui_runtime_error_handler
            def refresh_earlier_results_on_change(value, *folders, key=key):
                return self._shown(folders, **{key: value}), False

            component.change(
                refresh_earlier_results_on_change,
                inputs=[component, *self._folders],
                **listener,
            )

        @gui_runtime_error_handler
        def bring_back_earlier_results(held, *folders):
            return refresh_earlier_results(*folders) if held else (gr.skip(), gr.skip())

        folder_changes = [c.change for c in others if c in self._folders]
        setting_changes = [c.change for c in others if c not in self._folders]

        if folder_changes:
            gr.on(
                folder_changes,
                refresh_earlier_results,
                inputs=self._folders,
                **listener,
            )

        if setting_changes:
            gr.on(
                setting_changes,
                bring_back_earlier_results,
                inputs=[self._held, *self._folders],
                **listener,
            )

        for pick in picks:
            pick.then(refresh_earlier_results, inputs=self._folders, **listener)

        @gui_runtime_error_handler
        def unless_held(held, *folders):
            return gr.update(visible=False) if held else self._shown(folders)

        tab = _enclosing_tab()

        if tab is not None:
            tab.select(
                unless_held,
                inputs=[self._held, *self._folders],
                **{**listener, "outputs": self.box},
            )

        @gui_runtime_error_handler
        def after_run(*values):
            if done_folder is not None:
                done, *folders = values

                if not done:
                    return refresh_earlier_results(*folders)

            return gr.update(visible=False), True

        done = [done_folder] if done_folder is not None else []
        then, failure = after_either_outcome(run_event)
        then(after_run, inputs=[*done, *self._folders], **listener)
        failure(refresh_earlier_results, inputs=self._folders, **listener)


# Download sinks by the thread that runs birdnet.load; the library's callback fires
# synchronously on that thread. One dispatcher is registered with the library while
# any sink is active, so overlapping GUI events neither misroute nor clobber each
# other's registration (the library's own scoped registration is a plain set/restore).
_DOWNLOAD_SINKS: dict[int, "gr.Progress | None"] = {}
_DOWNLOAD_SINKS_LOCK = threading.Lock()
# Threads that started a download inside their current download_progress block.
_DOWNLOADING: set[int] = set()


def _show_download_update(update, progress: "gr.Progress | None") -> None:
    name = update.description.removeprefix("Downloading ")
    if update.attempt > 1:
        name = f"{name} ({update.attempt}/{update.max_attempts})"

    label = f"{loc.localize('progress-downloading-model')}: {name}"

    if update.status == "started" and progress is None:
        gr.Info(label)
    elif update.status in ("progress", "finished") and progress is not None:
        if update.status == "finished":
            progress(
                1.0,
                desc=f"{loc.localize('progress-preparing-model')}: {name} ...",
            )
        elif update.bytes_total:
            done = format_bytes(update.bytes_done)
            total = format_bytes(update.bytes_total)
            progress(
                min(update.bytes_done / update.bytes_total, 1.0),
                desc=f"{label} ({done} / {total})",
            )
        else:
            progress(0.0, desc=f"{label} ({format_bytes(update.bytes_done)})")
    elif update.status == "retrying":
        retrying = f"{loc.localize('progress-download-retrying')}: {name}"
        gr.Warning(retrying)

        # The toast is gone long before the next attempt starts.
        if progress is not None:
            progress(0.0, desc=retrying)
    # "failed": the library raises right after; the operation reports it.


def _dispatch_download_update(update) -> None:
    from birdnet_analyzer import model_utils

    thread = threading.get_ident()

    with _DOWNLOAD_SINKS_LOCK:
        if thread not in _DOWNLOAD_SINKS:
            return
        progress = _DOWNLOAD_SINKS[thread]
        _DOWNLOADING.add(thread)

    # An exception escaping the callback aborts the download in the library, which
    # then removes its partial files; a process that just exits leaves them behind.
    if update.status != "failed" and model_utils.shutting_down():
        raise RuntimeError("Model download cancelled: the application is closing.")

    try:
        _show_download_update(update, progress)
    except Exception:
        logging.getLogger(__name__).exception("Download progress UI update failed")


@contextmanager
def download_progress(progress: "gr.Progress | None" = None):
    """Shows the birdnet library's model downloads while the ``with`` block runs.

    Models are fetched on first use inside ``birdnet.load``; the library's own tqdm
    bar goes to stderr, which the frozen GUI diverts to the log file. This routes the
    updates to ``progress`` when a bar is available and to toasts otherwise, so a
    first-run download of several hundred MB never looks like a hang.
    """
    import birdnet

    thread = threading.get_ident()
    with _DOWNLOAD_SINKS_LOCK:
        if not _DOWNLOAD_SINKS:
            birdnet.set_download_progress_callback(_dispatch_download_update)
        _DOWNLOAD_SINKS[thread] = progress
    try:
        yield
    finally:
        with _DOWNLOAD_SINKS_LOCK:
            _DOWNLOAD_SINKS.pop(thread, None)
            _DOWNLOADING.discard(thread)
            if not _DOWNLOAD_SINKS:
                birdnet.set_download_progress_callback(None)


def _refuse_while_models_in_use() -> None:
    if _DOWNLOAD_SINKS:
        raise gr.Error(loc.localize("model-dir-busy-error"))


def _switch_model_directory(directory: str) -> None:
    # Under the lock, no model operation can start between the check and the switch.
    with _DOWNLOAD_SINKS_LOCK:
        _refuse_while_models_in_use()
        settings.set_model_directory(directory)


def select_folder(state_key=None):
    """Opens a folder selection dialog and returns the selected folder path.

    Uses tkinter on Windows and webview's folder dialog elsewhere. If a state_key is
    given, the dialog starts in the saved directory and the choice is saved back.

    Args:
        state_key (str, optional): The key to retrieve and save the folder path in the
        state. Defaults to None.
    Returns:
        str: The path of the selected folder, or None if no folder was selected.
    """
    import webview

    initial_dir = _start_folder(state_key)

    if sys.platform == "win32":
        from tkinter import Tk, filedialog

        tk = Tk()
        tk.withdraw()

        folder_selected = filedialog.askdirectory(initialdir=initial_dir or None)

        tk.destroy()
    else:
        dirname = _WINDOW.create_file_dialog(
            webview.FileDialog.FOLDER, directory=initial_dir
        )
        folder_selected = dirname[0] if dirname else None

    _user_acted()

    if folder_selected and state_key:
        settings.set_state(state_key, folder_selected)

    return folder_selected.replace("/", os.sep) if folder_selected else folder_selected


def _start_folder(state_key: str | None) -> str:
    """The folder remembered for a dialog, or the nearest one above it that is still
    there."""
    folder = settings.get_state(state_key, "") if state_key else ""

    if not isinstance(folder, str):
        return ""

    while folder and not os.path.isdir(folder):
        parent = os.path.dirname(folder)
        folder = "" if parent == folder else parent

    return folder


def set_dialog_start_folders(folders: dict[str, str]) -> None:
    """Makes the dialogs of these state keys start in these folders, as if each had
    been picked there."""
    settings.update_state(folders)


def get_audio_files_and_durations(folder, max_files=None):
    """
    Collects audio files from a specified folder and retrieves their durations.
    Args:
        folder (str): The path to the folder containing audio files.
        max_files (int, optional): The maximum number of files to collect. If None, all
            files are collected.
    Returns:
        list: A list of lists, where each inner list contains the relative file path and
            its duration as a string.
    """
    from birdnet_analyzer import audio

    files_and_durations = []
    files = utils.collect_audio_files(folder, max_files=max_files)

    for file_path in files:
        try:
            duration = format_seconds(audio.get_audio_info(file_path)["duration"])

        except Exception as _:
            duration = "0:00"  # Default value in case of an error

        files_and_durations.append([os.path.relpath(file_path, folder), duration])
    return files_and_durations


def count_audio_files(folder):
    """Counts the audio files in a folder without collecting their paths or durations.

    Args:
        folder (str): The path to the folder containing audio files.

    Returns:
        int: The number of audio files in the folder (recursively).
    """
    return utils.count_audio_files(folder)


def set_window(window):
    """
    Sets the global _WINDOW variable to the provided window object.

    Args:
        window: The window object to be set as the global _WINDOW.
    """
    global _WINDOW
    _WINDOW = window


def validate(value, msg):
    """Checks if the value ist not falsy.

    If the value is falsy, an error will be raised.

    Args:
        value: Value to be tested.
        msg: Message in case of an error.
    """
    if not value:
        raise gr.Error(msg)


def read_min_confs(file: str) -> dict[str, float]:
    """Reads a file of minimum confidences per species.

    Raises:
        gr.Error: If the file is not UTF-8 text, has a line that cannot be used, or
            names no species.
    """
    from birdnet_analyzer.utils import SpeciesFileEncodingError, SpeciesFileError

    try:
        min_confs = utils.read_species_min_conf(file)
    except SpeciesFileEncodingError:
        raise gr.Error(
            loc.localize("segments-tab-species-min-conf-encoding-error")
        ) from None
    except SpeciesFileError as e:
        raise gr.Error(
            loc.localize("segments-tab-species-min-conf-line-error").format(
                line=e.number, text=escape(e.line.strip(), quote=False)
            )
        ) from None

    validate(min_confs, loc.localize("segments-tab-species-min-conf-empty-error"))

    return min_confs


def validate_exists(path: str):
    """Checks that a file or folder the user selected is still there.

    Args:
        path: The selected file or folder.

    Raises:
        gr.Error: If ``path`` is gone.
    """
    if not os.path.exists(path):
        raise gr.Error(
            loc.localize("error-path-not-found").format(path=escape(path, quote=False))
        )


def validate_audio_input(path: str):
    """Checks that an audio file or a folder holding audio files is there to read.

    Args:
        path: The audio file or the folder the user selected.

    Raises:
        gr.Error: If ``path`` is gone or is a folder without readable audio files.
    """
    from pathlib import Path

    from birdnet.utils.audio_files import get_supported_audio_files_recursive

    validate_exists(path)

    if not os.path.isdir(path):
        return

    shown = escape(path, quote=False)

    try:
        os.scandir(path).close()
    except PermissionError as e:
        raise gr.Error(
            loc.localize("error-path-not-readable").format(path=shown)
        ) from e

    if not any(get_supported_audio_files_recursive(Path(path))):
        raise gr.Error(
            loc.localize("validation-no-audio-files-found").format(path=shown)
        )


def validate_output_folder(path: str):
    """Checks that results can be written into a folder, creating it if it is gone.

    Args:
        path: The folder the user selected for the results.

    Raises:
        gr.Error: If the folder cannot be created or cannot be written to.
    """
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        raise gr.Error(
            loc.localize("error-path-not-found").format(
                path=escape(_missing_part(path), quote=False)
            )
        ) from e

    try:
        utils.check_folder_writable(path)
    except OSError as e:
        if e.errno == errno.ENOSPC:
            raise

        raise gr.Error(
            loc.localize("error-path-no-access").format(path=escape(path, quote=False))
        ) from e


def format_seconds(secs: float):
    """Formats a number of seconds into a string.

    Formats the seconds into the format "h:mm:ss.ms"

    Args:
        secs: Number of seconds.

    Returns:
        A string with the formatted seconds.
    """
    hours, secs = divmod(secs, 3600)
    minutes, secs = divmod(secs, 60)

    return f"{hours:2.0f}:{minutes:02.0f}:{secs:06.3f}"


def select_directory(state_key=None):
    """Shows a directory selection system dialog.

    Uses the pywebview to create a system dialog.

    Returns:
        The directory path, or None if the dialog is cancelled.
    """
    return select_folder(state_key=state_key) or None


def build_header(logo="assets/img/birdnet_logo.png"):
    with gr.Row():
        gr.Markdown(
            f"""
<div style='display: flex; align-items: center;'>
    <img src='data:image/png;base64,{utils.img2base64(os.path.join(SCRIPT_DIR, logo))}'
        style='width: 50px; height: 50px; margin-right: 10px;'>
    <h2>BirdNET Analyzer</h2>
</div>
            """
        )


_REPORT_FORM = "https://github.com/birdnet-team/BirdNET-Analyzer/issues/new"
_REPORT_EMAIL = "ccb-birdnet@cornell.edu"


def _app_version() -> str:
    if settings.FROZEN:
        return os.environ["GUI_VERSION"]

    from importlib import metadata

    try:
        return metadata.version("birdnet_analyzer")
    except metadata.PackageNotFoundError:
        return "main"


def _system_details() -> str:
    import platform

    details = [
        platform.platform(),
        platform.machine(),
        "installed application" if settings.FROZEN else "Python package",
        f"Python {platform.python_version()}",
    ]

    if sys.platform == "linux":
        with suppress(OSError):
            details.insert(0, platform.freedesktop_os_release()["PRETTY_NAME"])

    return ", ".join(details)


def _report_url(system: str = "") -> str:
    """The problem form on GitHub with the version and ``system`` filled in."""
    fields = {"template": "bug_report.yml", "version": _app_version()}

    # Text fields only: whether GitHub fills dropdowns from the link is untested.
    if system:
        fields["system"] = system

    return f"{_REPORT_FORM}?{urlencode(fields)}"


def build_footer():
    with gr.Row():
        gr.Markdown(
            f"""
<div style='display: flex; justify-content: space-around; align-items: center; padding: 10px; text-align: center'>
    <div>
        <div style="display: flex;flex-direction: row;">{loc.localize("footer-gui-version")}:&nbsp<span
                id="current-version">{os.environ["GUI_VERSION"] if settings.FROZEN else "main"}</span><span
                style="display: none" id="update-available"><a>+</a></span></div>
        <a href='{escape(_report_url())}' target='_blank'>{loc.localize("settings-tab-report-button-label")}</a>
    </div>
    <div>K. Lisa Yang Center for Conservation Bioacoustics<br>Chemnitz University of Technology</div>
    <div>{loc.localize("footer-help")}:&nbsp;<a href='https://birdnet.cornell.edu/analyzer'
            target='_blank'>birdnet.cornell.edu/analyzer</a>
            <br><img id='heart' src='{_HEART_LOGO}'>{loc.localize("footer-support")}: <a href='https://birdnet.cornell.edu/donate' target='_blank'>birdnet.cornell.edu/donate</a>
    </div>

</div>"""  # noqa: E501
        )


def build_settings():
    with gr.Tab(loc.localize("settings-tab-title")) as settings_tab:
        with gr.Group():
            with gr.Row():
                languages_dropdown = gr.Dropdown(
                    loc.available_languages(),
                    value=loc.TARGET_LANGUAGE,
                    label=loc.localize("settings-tab-language-dropdown-label"),
                    info=loc.localize("settings-tab-language-dropdown-info"),
                    interactive=True,
                )

            with gr.Row():
                theme_radio = gr.Radio(
                    [
                        (
                            loc.localize("settings-tab-theme-dropdown-dark-option"),
                            "dark",
                        ),
                        (
                            loc.localize("settings-tab-theme-dropdown-light-option"),
                            "light",
                        ),
                    ],
                    value=settings.theme,
                    label=loc.localize("settings-tab-theme-dropdown-label"),
                    info="⚠️" + loc.localize("settings-tab-theme-dropdown-info"),
                    interactive=True,
                    scale=10,
                )

            @gui_runtime_error_handler
            def on_model_dir_select():
                _refuse_while_models_in_use()
                dir_name = select_folder(state_key="model-directory")

                if not dir_name:
                    return gr.skip()

                verdict = settings.probe_model_directory(dir_name)

                if verdict == "invalid":
                    raise gr.Error(loc.localize("model-dir-invalid-error"))

                _switch_model_directory(dir_name)

                if verdict == "readonly":
                    gr.Warning(loc.localize("model-dir-readonly-warning"))
                elif verdict == "ok-low-space":
                    gr.Warning(loc.localize("model-dir-low-space-warning"))

                gr.Info(loc.localize("settings-tab-model-dir-saved-info"))

                return (
                    _effective_model_directory(),
                    _stored_model_rows(),
                    _stored_models_info(),
                )

            @gui_runtime_error_handler
            def on_model_dir_reset():
                _switch_model_directory("")
                gr.Info(loc.localize("settings-tab-model-dir-saved-info"))

                return (
                    _effective_model_directory(),
                    _stored_model_rows(),
                    _stored_models_info(),
                )

            @gui_runtime_error_handler
            def on_model_dir_open():
                _open_directory(_effective_model_directory())

            state = TabState(_SETTINGS_TAB_ID)

            with gr.Accordion(
                loc.localize("settings-tab-spectrogram-accordion-label"), open=False
            ):
                gr.Markdown(loc.localize("settings-tab-spectrogram-info"))

                with gr.Row():
                    state.persist(
                        "spectrogram_colormap_dropdown",
                        gr.Dropdown,
                        choices=[
                            ("Viridis", "viridis"),
                            ("Magma", "magma"),
                            ("Plasma", "plasma"),
                            ("Inferno", "inferno"),
                            (
                                loc.localize(
                                    "settings-tab-spectrogram-colormap-grayscale-option"
                                ),
                                "Greys",
                            ),
                            ("Jet", "jet"),
                        ],
                        value=_SPECTROGRAM_DEFAULTS["spectrogram_colormap_dropdown"],
                        label=loc.localize("settings-tab-spectrogram-colormap-label"),
                        info=loc.localize("settings-tab-spectrogram-colormap-info"),
                        interactive=True,
                    )
                    state.persist(
                        "spectrogram_freq_scale_radio",
                        gr.Radio,
                        choices=[
                            (
                                loc.localize(
                                    "settings-tab-spectrogram-freq-scale-linear-option"
                                ),
                                "linear",
                            ),
                            (
                                loc.localize(
                                    "settings-tab-spectrogram-freq-scale-log-option"
                                ),
                                "log",
                            ),
                        ],
                        value=_SPECTROGRAM_DEFAULTS["spectrogram_freq_scale_radio"],
                        label=loc.localize("settings-tab-spectrogram-freq-scale-label"),
                        info=loc.localize("settings-tab-spectrogram-freq-scale-info"),
                        interactive=True,
                    )

                with gr.Row():
                    state.persist(
                        "spectrogram_fft_size_dropdown",
                        gr.Dropdown,
                        choices=_SPECTROGRAM_FFT_SIZES,
                        value=_SPECTROGRAM_DEFAULTS["spectrogram_fft_size_dropdown"],
                        label=loc.localize("settings-tab-spectrogram-fft-size-label"),
                        info=loc.localize("settings-tab-spectrogram-fft-size-info"),
                        interactive=True,
                    )
                    state.persist(
                        "spectrogram_overlap_slider",
                        gr.Slider,
                        minimum=0,
                        maximum=90,
                        step=5,
                        value=_SPECTROGRAM_DEFAULTS["spectrogram_overlap_slider"],
                        label=loc.localize("settings-tab-spectrogram-overlap-label"),
                        info=loc.localize("settings-tab-spectrogram-overlap-info"),
                        interactive=True,
                    )
                    state.persist(
                        "spectrogram_dynamic_range_slider",
                        gr.Slider,
                        minimum=30,
                        maximum=120,
                        step=5,
                        value=_SPECTROGRAM_DEFAULTS["spectrogram_dynamic_range_slider"],
                        label=loc.localize(
                            "settings-tab-spectrogram-dynamic-range-label"
                        ),
                        info=loc.localize(
                            "settings-tab-spectrogram-dynamic-range-info"
                        ),
                        interactive=True,
                    )

            env_controlled = settings.MODEL_DIR_FROM_ENV

            with gr.Row(equal_height=True):
                model_dir_tb = gr.Textbox(
                    value=_effective_model_directory,
                    interactive=False,
                    max_lines=1,
                    elem_classes="path-textbox",
                    scale=3,
                    label=loc.localize("settings-tab-model-dir-label"),
                    info=loc.localize(
                        "settings-tab-model-dir-env-info"
                        if env_controlled
                        else "settings-tab-model-dir-info"
                    ),
                )
                model_dir_select_btn = gr.Button(
                    loc.localize("settings-tab-model-dir-select-button"),
                    interactive=not env_controlled,
                )
                model_dir_reset_btn = gr.Button(
                    loc.localize("settings-tab-model-dir-reset-button"),
                    interactive=not env_controlled,
                )
                model_dir_open_btn = gr.Button(
                    loc.localize("settings-tab-model-dir-open-button")
                )

            # Filled when the tab is selected.
            stored_models_df = gr.Dataframe(
                headers=[
                    loc.localize("settings-tab-models-model-header"),
                    loc.localize("settings-tab-models-use-header"),
                    loc.localize("settings-tab-models-status-header"),
                    loc.localize("settings-tab-models-size-header"),
                ],
                label=loc.localize("settings-tab-models-label"),
                interactive=False,
                buttons=[],
            )
            stored_models_info = gr.Markdown(elem_classes="stored-models-info")
            model_dir_outputs = [model_dir_tb, stored_models_df, stored_models_info]

            model_dir_select_btn.click(
                on_model_dir_select, outputs=model_dir_outputs, show_progress="hidden"
            )
            model_dir_reset_btn.click(
                on_model_dir_reset, outputs=model_dir_outputs, show_progress="hidden"
            )
            model_dir_open_btn.click(on_model_dir_open, show_progress="hidden")

            # Built last, so every tab has registered its settings by now.
            persisted_components = gs.persisted_components()

            if persisted_components:
                with gr.Row():
                    reset_settings_btn = gr.Button(
                        loc.localize("settings-tab-reset-button-label"),
                    )

                @gui_runtime_error_handler
                def on_reset_click():
                    updates = gs.reset_to_defaults()
                    gr.Info(loc.localize("settings-tab-reset-info"))

                    return updates

                reset_settings_btn.click(
                    on_reset_click,
                    outputs=persisted_components,
                    show_progress="hidden",
                )

        report_label = loc.localize("settings-tab-report-button-label")

        gr.Markdown(
            loc.localize("settings-tab-error-log-report-info")
            + "\n\n"
            + loc.localize("settings-tab-report-form-info").format(
                button=f"**{report_label}**", email=_REPORT_EMAIL
            ),
            label=loc.localize("settings-tab-error-log-textbox-label"),
            elem_classes="mh-200",
        )
        report_details_tb = gr.Textbox(
            label=loc.localize("settings-tab-report-details-label"),
            interactive=False,
            buttons=["copy"],
        )
        report_btn = gr.Button(report_label)

        error_log_tb = gr.TextArea(
            label=loc.localize("settings-tab-error-log-textbox-label"),
            info=(
                f"{loc.localize('settings-tab-error-log-textbox-info-path')}: "
                f"{settings.ERROR_LOG_FILE}"
            ),
            interactive=False,
            placeholder=loc.localize("settings-tab-error-log-textbox-placeholder"),
            buttons=["copy"],
        )

        @gui_runtime_error_handler
        def on_report_click():
            import webbrowser

            webbrowser.open(_report_url(_system_details()))

        @gui_runtime_error_handler
        def on_language_change(value):
            # A Dropdown fires .input again when it loses focus.
            if value == settings.get_setting("language-id", loc.TARGET_LANGUAGE):
                return

            loc.set_language(value)
            gr.Warning(loc.localize("settings-tab-language-dropdown-info"))

        @gui_runtime_error_handler
        def on_theme_change(value):
            prev_theme = settings.theme()
            if prev_theme != value:
                settings.set_setting("theme", value)
                _WINDOW.load_url(_URL.rstrip("/") + f"?__theme={value}")  # type: ignore

        @gui_runtime_error_handler
        def on_tab_select(value: gr.SelectData):
            if not value.selected:
                return "", gr.skip(), gr.skip(), gr.skip()

            error_log = ""

            if os.path.exists(settings.ERROR_LOG_FILE):
                with open(settings.ERROR_LOG_FILE, mode="rb") as f:
                    lines = [line.decode("utf-8", errors="ignore") for line in f]
                    error_log = "".join(lines[-100:])

            return (
                error_log,
                _stored_model_rows(),
                _stored_models_info(),
                f"{_app_version()}, {_system_details()}",
            )

        report_btn.click(on_report_click, show_progress="hidden")
        languages_dropdown.input(
            on_language_change, inputs=languages_dropdown, show_progress="hidden"
        )
        theme_radio.input(on_theme_change, inputs=theme_radio, show_progress="hidden")
        settings_tab.select(
            on_tab_select,
            outputs=[
                error_log_tb,
                stored_models_df,
                stored_models_info,
                report_details_tb,
            ],
            show_progress="hidden",
        )


def birdnet_model_choices() -> list[tuple[str, str]]:
    """The BirdNET acoustic models as ``(label, version)``, newest first.

    The known versions are filtered down to those the installed birdnet library ships,
    so a dropped version stops being offered without a code change. A brand-new major
    version still needs a label in ``_BIRDNET_MODEL_LABELS``.
    """
    available = get_args(ACOUSTIC_MODEL_VERSIONS)

    return _choices(
        *(version for version in _BIRDNET_MODEL_LABELS if version in available)
    )


def model_choices():
    """The models that can be selected, as ``(label, id)``."""
    birdnet_models = [version for _, version in birdnet_model_choices()]

    return _choices(*birdnet_models, CUSTOM_CLASSIFIER, USE_PERCH)


def default_model():
    """The model selected by default: the newest available BirdNET acoustic model."""
    models = [model for _, model in model_choices()]

    return USE_BIRDNET_3_0 if USE_BIRDNET_3_0 in models else models[0]


def _drop_choices_with_missing_files(state: TabState):
    """Falls back to the default model or species list if the file it needs is gone."""
    model_choice = state.get(
        "model_selection_radio", default_model(), choices=model_choices()
    )

    if (
        model_choice == CUSTOM_CLASSIFIER
        and state.get_file(CLASSIFIER_FILE_KEY) is None
    ):
        state.remember({"model_selection_radio": default_model()})
        _STARTUP_WARNINGS.append(
            loc.localize("startup-classifier-missing-warning").format(
                model=_label(default_model())
            )
        )

    species_choice = state.get(
        "species_list_radio", ALL_SPECIES, choices=_species_choices(False)
    )

    if species_choice == CUSTOM_SPECIES and state.get_file(SPECIES_FILE_KEY) is None:
        state.remember({"species_list_radio": ALL_SPECIES})
        _STARTUP_WARNINGS.append(loc.localize("startup-species-list-missing-warning"))


def sample_species_model_settings(state: TabState, opened=True):
    _drop_choices_with_missing_files(state)

    # The model decides which sample and species settings are available, so it has to
    # be known before those are built, even though it is shown below them.
    model_choice = state.get(
        "model_selection_radio", default_model(), choices=model_choices()
    )
    is_perch = model_choice == USE_PERCH

    sample_settings = sample_sliders(
        state,
        opened=opened,
        is_perch=is_perch,
        sensitivity_enabled=model_supports_sensitivity(model_choice),
    )
    locale_choice = MODEL_LANGUAGE_EN_US

    if is_birdnet_model(model_choice):
        locale_choice = state.get(
            "locale_dropdown", locale_choice, choices=model_languages(model_choice)
        )

    species_settings = species_lists(
        state,
        opened=opened,
        is_perch=is_perch,
        model_choice=model_choice,
        locale=locale_choice,
    )
    model_settings = model_selection(
        state,
        opened=opened,
        location_note=species_settings["location_download_note"],
    )

    def on_model_change(value, species_choice, overlap, current_locale):
        is_perch = value == USE_PERCH
        choices = _species_choices(is_perch)
        max_overlap = _max_overlap(is_perch)
        shown = {
            "overlap_slider": overlap,
            "species_list_radio": species_choice,
            "locale_dropdown": current_locale,
        }
        fitted = dict(shown, overlap_slider=min(overlap, max_overlap))

        # Keep the current species selection (e.g. the one a preset was just
        # applied with) as long as the new model offers it.
        if species_choice not in [choice for _, choice in choices]:
            fitted["species_list_radio"] = ALL_SPECIES

        if model_supports_sensitivity(value):
            sensitivity_update = gr.update(
                interactive=True, value=state.persisted_value("sensitivity_slider")
            )
        else:
            sensitivity_update = gr.update(interactive=False, value=1.0)

        if is_birdnet_model(value):
            # Re-scope the locale dropdown to this model's languages, keeping the
            # current locale only if the new version still offers it (else English).
            languages = model_languages(value)

            if current_locale not in languages:
                fitted["locale_dropdown"] = MODEL_LANGUAGE_EN_US

            locale_update = gr.update(
                visible=True, choices=languages, value=fitted["locale_dropdown"]
            )
        else:
            # Perch / custom classifier don't use the locale; just hide it and leave
            # its value alone so switching back keeps the user's language.
            locale_update = gr.update(visible=False, choices=cfg.ALL_MODEL_LANGUAGES)

        state.remember({key: v for key, v in fitted.items() if v != shown[key]})

        return (
            sensitivity_update,
            gr.update(maximum=max_overlap, value=fitted["overlap_slider"]),
            gr.update(choices=choices, value=fitted["species_list_radio"]),
            locale_update,
        )

    inputs = [
        model_settings["model_selection_radio"],
        species_settings["species_list_radio"],
        sample_settings["overlap_slider"],
        model_settings["locale_dropdown"],
    ]
    outputs = [
        sample_settings["sensitivity_slider"],
        sample_settings["overlap_slider"],
        species_settings["species_list_radio"],
        model_settings["locale_dropdown"],
    ]
    state.add_fitter(on_model_change, inputs, outputs)

    files = [
        species_settings["species_file_state"],
        model_settings["selected_classifier_state"],
    ]
    list_preview = species_settings["list_preview"]

    def preview_of(species_file, model_choice, classifier, locale) -> list:
        return _preview_updates(
            _read_or_none(
                lambda file: _species_list_preview(
                    file, model_choice, classifier, locale
                ),
                species_file,
            )
        )

    # One listener: the frontend runs them one after another, repainting piece by piece.
    @gui_runtime_error_handler
    def on_model_selection_change(
        value, species_choice, overlap, current_locale, species_file, classifier
    ):
        shown = state.shown_with("model_selection_radio", value)
        species_choice = shown.get("species_list_radio", species_choice)
        overlap = shown.get("overlap_slider", overlap)
        current_locale = shown.get("locale_dropdown", current_locale)
        fitted = on_model_change(value, species_choice, overlap, current_locale)
        locale = fitted[outputs.index(model_settings["locale_dropdown"])]

        return [
            *fitted,
            *model_settings["updates_for_model"](value, classifier),
            *preview_of(
                species_file, value, classifier, locale.get("value", current_locale)
            ),
        ]

    model_settings["model_selection_radio"].change(
        on_model_selection_change,
        inputs=[*inputs, *files],
        outputs=[*outputs, *model_settings["model_outputs"], *list_preview],
        show_progress="hidden",
    )

    # Read back, not taken as inputs: those are stale right after a preset load.
    @gui_runtime_error_handler
    def on_species_file_change(species_file, classifier):
        if not species_file:
            return _preview_updates(None)

        return _preview_updates(
            _species_list_preview(
                species_file,
                state.persisted_value("model_selection_radio"),
                classifier,
                state.persisted_value("locale_dropdown"),
            )
        )

    species_settings["species_file_input"].change(
        on_species_file_change,
        inputs=files,
        outputs=list_preview,
        show_progress="hidden",
    )

    @gui_runtime_error_handler
    def refresh_list_preview(species_file, classifier):
        return preview_of(
            species_file,
            state.persisted_value("model_selection_radio"),
            classifier,
            state.persisted_value("locale_dropdown"),
        )

    # A run or the Settings tab may have downloaded the model since.
    refresh = _refreshed_with_its_tab(refresh_list_preview, files, list_preview)
    species_settings["refresh_list_preview"] = refresh
    model_settings["selected_classifier_state"].change(**refresh)
    # Picking the same path again, after an edit, changes no value.
    species_settings["species_file_picked"].then(**refresh)

    @gui_runtime_error_handler
    def on_locale_change(locale, species_file, classifier):
        return preview_of(
            species_file,
            state.persisted_value("model_selection_radio"),
            classifier,
            locale,
        )

    model_settings["locale_dropdown"].change(
        on_locale_change,
        inputs=[model_settings["locale_dropdown"], *files],
        outputs=list_preview,
        show_progress="hidden",
    )

    return sample_settings, species_settings, model_settings


def sample_sliders(
    state: TabState, opened=True, is_perch=False, sensitivity_enabled=True
) -> dict[_SAMPLE_KEYS, gr.components.Component]:
    """Creates the gradio accordion for sample settings.

    Args:
        state: The persisted settings of the tab the accordion belongs to.
        opened: If True the accordion is open on init.
        is_perch: If True the settings are limited to what the Perch model supports.
        sensitivity_enabled: Whether the selected model supports a sensitivity.
    Returns:
        A dict with the created elements.
    """
    with (
        gr.Group(),
        gr.Accordion(loc.localize("inference-settings-accordion-label"), open=opened),
    ):
        with gr.Group():
            with gr.Row():
                use_top_n_checkbox = state.persist(
                    "use_top_n_checkbox",
                    gr.Checkbox,
                    label=loc.localize("inference-settings-use-top-n-checkbox-label"),
                    value=False,
                    info=loc.localize("inference-settings-use-top-n-checkbox-info"),
                )
                use_top_n = bool(use_top_n_checkbox.value)
                top_n_input = state.persist(
                    "top_n_input",
                    gr.Number,
                    value=5,
                    minimum=1,
                    precision=1,
                    visible=use_top_n,
                    label=loc.localize("inference-settings-top-n-number-label"),
                    info=loc.localize("inference-settings-top-n-number-info"),
                )
                confidence_slider = state.persist(
                    "confidence_slider",
                    gr.Slider,
                    minimum=0.05,
                    maximum=0.95,
                    value=0.25,
                    step=0.05,
                    visible=not use_top_n,
                    label=loc.localize("inference-settings-confidence-slider-label"),
                    info=loc.localize("inference-settings-confidence-slider-info"),
                )

            with gr.Column(visible=not use_top_n) as species_min_conf_column:
                species_min_conf_checkbox = state.persist(
                    "species_min_conf_checkbox",
                    gr.Checkbox,
                    value=False,
                    label=loc.localize("segments-tab-species-min-conf-checkbox-label"),
                    info=loc.localize("segments-tab-species-min-conf-checkbox-info"),
                )

                with gr.Row(
                    equal_height=True, visible=species_min_conf_checkbox.value
                ) as species_min_conf_row:
                    species_min_conf_button = gr.Button(
                        loc.localize("segments-tab-species-min-conf-button-label")
                    )
                    species_min_conf_textbox = state.persist(
                        SPECIES_MIN_CONF_FILE_KEY,
                        PathTextbox,
                        value="",
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(
                            "segments-tab-species-min-conf-textbox-placeholder"
                        ),
                        scale=3,
                        max_lines=1,
                        rtl=True,
                        elem_classes="path-textbox",
                    )

            use_top_n_checkbox.change(
                lambda use_top_n: (
                    gr.Number(visible=use_top_n),
                    gr.Slider(visible=not use_top_n),
                    gr.Column(visible=not use_top_n),
                ),
                inputs=use_top_n_checkbox,
                outputs=[top_n_input, confidence_slider, species_min_conf_column],
                show_progress="hidden",
            )
            species_min_conf_checkbox.change(
                lambda checked: gr.Row(visible=checked),
                inputs=species_min_conf_checkbox,
                outputs=species_min_conf_row,
                show_progress="hidden",
            )

            @gui_runtime_error_handler
            def on_species_min_conf_click():
                file = select_file(
                    ("Text files (*.txt;*.csv;*.tsv)",),
                    state_key=SPECIES_MIN_CONF_FILE_KEY,
                )

                if not file:
                    return gr.skip()

                # Raises for a file the analysis could not use, before it is taken.
                read_min_confs(file)
                state.remember({SPECIES_MIN_CONF_FILE_KEY: file})

                return file

            species_min_conf_button.click(
                on_species_min_conf_click,
                outputs=species_min_conf_textbox,
                show_progress="hidden",
            )

            with gr.Row():
                sensitivity_slider = state.persist(
                    "sensitivity_slider",
                    gr.Slider,
                    minimum=0.5,
                    maximum=1.5,
                    value=1.0,
                    step=0.01,
                    interactive=sensitivity_enabled,
                    label=loc.localize("inference-settings-sensitivity-slider-label"),
                    info=loc.localize("inference-settings-sensitivity-slider-info"),
                )
                if not sensitivity_enabled:
                    sensitivity_slider.value = 1.0
                overlap_slider = state.persist(
                    "overlap_slider",
                    gr.Slider,
                    accepts={"maximum": _max_overlap(is_perch=True)},
                    minimum=0,
                    maximum=_max_overlap(is_perch),
                    value=0.0,
                    step=0.1,
                    label=loc.localize("inference-settings-overlap-slider-label"),
                    info=loc.localize("inference-settings-overlap-slider-info"),
                )

            with gr.Row():
                merge_consecutive_slider = state.persist(
                    "merge_consecutive_slider",
                    gr.Slider,
                    minimum=1,
                    maximum=10,
                    value=1,
                    step=1,
                    label=loc.localize(
                        "inference-settings-merge-consecutive-slider-label"
                    ),
                    info=loc.localize(
                        "inference-settings-merge-consecutive-slider-info"
                    ),
                )
                audio_speed_slider = state.persist(
                    "audio_speed_slider",
                    gr.Slider,
                    minimum=-10,
                    maximum=10,
                    value=0,
                    step=1,
                    label=loc.localize("inference-settings-audio-speed-slider-label"),
                    info=loc.localize("inference-settings-audio-speed-slider-info"),
                )

            fmin_number, fmax_number = bandpass_settings(state)

        return {
            "use_top_n_checkbox": use_top_n_checkbox,
            "top_n_input": top_n_input,
            "confidence_slider": confidence_slider,
            "species_min_conf_checkbox": species_min_conf_checkbox,
            "species_min_conf_textbox": species_min_conf_textbox,
            "sensitivity_slider": sensitivity_slider,
            "overlap_slider": overlap_slider,
            "merge_consecutive_slider": merge_consecutive_slider,
            "audio_speed_slider": audio_speed_slider,
            "fmin_number": fmin_number,
            "fmax_number": fmax_number,
        }


def bandpass_settings(state: TabState):
    with gr.Row():
        fmin_number = state.persist(
            "fmin_number",
            gr.Number,
            value=0,
            minimum=0,
            label=loc.localize("inference-settings-fmin-number-label"),
            info=loc.localize("inference-settings-fmin-number-info"),
        )

        fmax_number = state.persist(
            "fmax_number",
            gr.Number,
            value=15000,
            minimum=0,
            label=loc.localize("inference-settings-fmax-number-label"),
            info=loc.localize("inference-settings-fmax-number-info"),
        )

    return fmin_number, fmax_number


def locale(
    state: TabState,
    languages: list[str],
    visible=True,
    accepts: list[str] | None = None,
):
    """Creates the gradio elements for locale selection

    Args:
        state: The persisted settings of the tab the dropdown belongs to.
        languages: The locales offered as choices - the set the model that will run
            supports, so a locale it would reject can't be picked. `state.persist`
            drops a persisted value that is not among them back to the English default,
            so pass the union when the dropdown is hidden (see ``model_selection``) to
            avoid discarding a still-valid saved locale.
        visible: If True the dropdown is shown on init.
        accepts: The wider set of locales a preset may set, if the choices depend on
            another setting of the tab.

    Returns:
        The dropdown element.
    """
    return state.persist(
        "locale_dropdown",
        gr.Dropdown,
        accepts={"choices": accepts} if accepts else None,
        choices=languages,
        value=cast("str", MODEL_LANGUAGE_EN_US),
        visible=visible,
        label=loc.localize("analyze-locale-dropdown-label"),
        info=loc.localize("analyze-locale-dropdown-info"),
    )


def plot_map_scatter_mapbox(lat, lon, zoom=4):
    import plotly.express as px

    # plotly 7 no longer centres the map on its points.
    fig = px.scatter_map(
        lat=[lat],
        lon=[lon],
        zoom=zoom,
        center={"lat": lat, "lon": lon},
        map_style="open-street-map",
        size=[10],
    )
    fig.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
    return fig


def species_list_coordinates(state: TabState, show_map=False):
    with gr.Row(equal_height=True):
        with gr.Column(scale=1), gr.Group(elem_classes="species-coordinates"):
            lat_number = state.persist(
                "lat_number",
                gr.Slider,
                minimum=-90,
                maximum=90,
                value=0,
                step=1,
                label=loc.localize("species-list-coordinates-lat-number-label"),
                info=loc.localize("species-list-coordinates-lat-number-info"),
            )
            lon_number = state.persist(
                "lon_number",
                gr.Slider,
                minimum=-180,
                maximum=180,
                value=0,
                step=1,
                label=loc.localize("species-list-coordinates-lon-number-label"),
                info=loc.localize("species-list-coordinates-lon-number-info"),
            )

        map_plot = None

        if show_map:
            map_plot = gr.Plot(show_label=False, scale=2)

            for coordinate in (lat_number, lon_number):
                coordinate.change(
                    plot_map_scatter_mapbox,
                    inputs=[lat_number, lon_number],
                    outputs=map_plot,
                    show_progress="hidden",
                )

    with gr.Group():
        with gr.Row():
            yearlong_checkbox = state.persist(
                "yearlong_checkbox",
                gr.Checkbox,
                value=True,
                label=loc.localize("species-list-coordinates-yearlong-checkbox-label"),
            )
            week_number = state.persist(
                "week_number",
                gr.Slider,
                minimum=1,
                maximum=48,
                value=1,
                step=1,
                interactive=not yearlong_checkbox.value,
                label=loc.localize("species-list-coordinates-week-slider-label"),
                info=loc.localize("species-list-coordinates-week-slider-info"),
            )

        sf_thresh_number = state.persist(
            "sf_thresh_number",
            gr.Slider,
            minimum=0.01,
            maximum=0.99,
            value=0.03,
            step=0.01,
            label=loc.localize("species-list-coordinates-threshold-slider-label"),
            info=loc.localize("species-list-coordinates-threshold-slider-info"),
        )

    def on_change(use_yearlong):
        return gr.Slider(interactive=(not use_yearlong))

    yearlong_checkbox.change(
        on_change, inputs=yearlong_checkbox, outputs=week_number, show_progress="hidden"
    )

    return (
        lat_number,
        lon_number,
        week_number,
        sf_thresh_number,
        yearlong_checkbox,
        map_plot,
    )


def _create_file_dialog(*args, **kwargs):
    """Shows a pywebview file dialog and returns its result.

    On Windows the dialog gets a thread that ends with it. WinForms makes the thread
    showing it a COM apartment, and one that lives on without pumping messages, as a
    Gradio worker does, blocks the .NET finalizers pythonnet waits for at exit.
    """
    assert _WINDOW is not None

    if sys.platform != "win32":
        chosen = _WINDOW.create_file_dialog(*args, **kwargs)
        _user_acted()

        return chosen

    create_file_dialog = _WINDOW.create_file_dialog
    shown: Future = Future()

    def show():
        try:
            shown.set_result(create_file_dialog(*args, **kwargs))
        except BaseException as e:
            shown.set_exception(e)

    # A daemon, so a dialog still open at exit does not keep the process waiting.
    thread = threading.Thread(target=show, daemon=True)
    thread.start()
    thread.join()
    _user_acted()

    return shown.result()


def save_file_dialog(filetypes=(), state_key=None, default_filename=""):
    """Creates a file save dialog.

    Args:
        filetypes: List of filetypes to be filtered in the dialog.

    Returns:
        The selected file or None of the dialog was canceled.
    """
    import webview

    file = _create_file_dialog(
        webview.FileDialog.SAVE,
        file_types=filetypes,
        directory=_start_folder(state_key),
        save_filename=default_filename,
    )

    if file:
        file: str = file[0] if isinstance(file, list | tuple) else file  # ty:ignore[invalid-assignment]

        if state_key:
            settings.set_state(state_key, os.path.dirname(file))

        return str(file)

    return None


def select_file(filetypes=(), state_key=None):
    """Creates a file selection dialog.

    Args:
        filetypes: List of filetypes to be filtered in the dialog.

    Returns:
        The selected file or None of the dialog was canceled.
    """
    import webview

    files = _create_file_dialog(
        webview.FileDialog.OPEN,
        file_types=filetypes,
        directory=_start_folder(state_key),
    )

    if files:
        if state_key:
            settings.set_state(state_key, os.path.dirname(files[0]))

        return files[0]

    return None


def show_species_choice(choice: str):
    """Sets the visibility of the species list choices.

    Args:
        choice: The currently active choice.

    Returns:
        A list of [
            Position row update,
            Species file selector update,
            Species list preview update,
        ]
    """
    return [
        gr.update(visible=choice == PREDICT_SPECIES),
        gr.update(visible=choice == CUSTOM_SPECIES),
        gr.update(visible=choice == CUSTOM_SPECIES),
    ]


def _read_or_none(read: Callable, path: str | None):
    """Reads a file restored from the last session; one it cannot read shows nothing."""
    if path is None:
        return None

    try:
        return read(path)
    except (OSError, ValueError):
        logger.debug("Restored file could not be read", exc_info=True)
        return None


_FACT_COUNT = 4


def _thousands(number: int) -> str:
    return f"{number:,}".replace(",", "\u202f")


def _reason_without_path(error: Exception, file: str) -> str:
    """The error's cause, naming the file as the notice does, without its directory."""
    cause = error.__cause__ or error
    if isinstance(cause, OSError) and cause.strerror:
        return cause.strerror

    path, name = os.path.abspath(file), os.path.basename(file)
    reason = str(cause) or str(error)
    for form in (repr(path), path):
        reason = reason.replace(form, name)

    return reason


def _model_facts(
    model_choice: str, classifier_file: str | None, *, retry_failed: bool = False
) -> tuple[list[tuple[str, str]], str | None]:
    """The captions and values that summarize the selected model, plus a warning.

    Empty when there is nothing to show: no classifier chosen yet, or one the library
    cannot read, which the warning then explains.
    """
    from birdnet_analyzer import model_utils

    def seconds(model: str) -> str:
        return loc.localize("model-selection-facts-segment-value").format(
            f"{model_utils.segment_length_s(model):g}"
        )

    segment_label = loc.localize("model-selection-facts-segment-label")

    if model_choice == CUSTOM_CLASSIFIER:
        if classifier_file is None:
            return [], None

        try:
            info = model_utils.classifier_info(
                classifier_file, retry_failed=retry_failed
            )
        except (OSError, ValueError) as e:
            logger.debug("Classifier could not be inspected", exc_info=True)
            return [], loc.localize(
                "model-selection-classifier-unreadable-warning"
            ).format(
                file=os.path.basename(classifier_file),
                error=_reason_without_path(e, classifier_file),
            )

        if info.mode == "append":
            output = loc.localize("model-selection-facts-output-append")
            classes = info.n_species - model_utils.class_count(info.version)
        else:
            output = loc.localize("model-selection-facts-output-replace")
            classes = info.n_species

        labels = _read_or_none(utils.read_classifier_labels, classifier_file)
        warning = None

        if labels is not None and len(labels) != info.n_species:
            labels_file = utils.classifier_labels_path(classifier_file) or ""
            warning = loc.localize("model-selection-labels-mismatch-warning").format(
                labels=len(labels),
                classes=info.n_species,
                file=os.path.basename(labels_file),
            )

        return [
            (
                loc.localize("model-selection-facts-base-model-label"),
                _label(info.version),
            ),
            (loc.localize("model-selection-facts-classes-label"), _thousands(classes)),
            (loc.localize("model-selection-facts-output-label"), output),
            (segment_label, seconds(info.version)),
        ], warning

    if model_choice == USE_PERCH:
        languages = loc.localize("model-selection-facts-languages-scientific")
        location = loc.localize("model-selection-facts-location-unavailable")
    else:
        languages = str(len(model_languages(model_choice)))
        location = loc.localize("model-selection-facts-location-available")

    return [
        (segment_label, seconds(model_choice)),
        (
            loc.localize("model-selection-facts-classes-label"),
            _thousands(model_utils.class_count(model_choice)),
        ),
        (loc.localize("model-selection-facts-languages-label"), languages),
        (loc.localize("model-selection-facts-location-label"), location),
    ], None


_MODEL_CHOICE_FILES = {
    USE_BIRDNET_3_0: model_store.ACOUSTIC_3_0,
    USE_BIRDNET_2_4: model_store.ACOUSTIC_2_4,
    USE_PERCH: model_store.PERCH,
}


def _model_choice_files(model_choice: str) -> tuple[str, ...]:
    key = _MODEL_CHOICE_FILES.get(model_choice)

    return (key,) if key else ()


def _location_filter_files(
    model_choice: str, classifier_file: str | None
) -> tuple[str, ...]:
    """The geo model a location filter loads for the selected model."""
    if is_birdnet_model(model_choice):
        return (model_store.geo_key(model_choice),)

    if model_choice != CUSTOM_CLASSIFIER or classifier_file is None:
        return ()

    from birdnet_analyzer import model_utils

    try:
        version = model_utils.classifier_info(classifier_file).version
    except (OSError, ValueError):
        return ()

    return (model_store.geo_key(version),)


def _note_update(note: str) -> dict:
    return gr.update(value=note, visible=bool(note))


def _download_note_md(note: str) -> gr.Markdown:
    return gr.Markdown(note, visible=bool(note), elem_classes="model-download-note")


def _enclosing_tab() -> gr.Tab | None:
    block = Context.block

    while block is not None and not isinstance(block, gr.Tab):
        block = block.parent

    return block


def download_note_line(
    selector: gr.components.Component, files: Callable[[str], tuple[str, ...]]
) -> tuple[gr.Markdown, dict]:
    """A line that says when the choice of ``selector`` is downloaded on first use.

    Returns it with the arguments of a listener that brings it up to date; selecting
    the tab it is built in does so already.
    """

    @gui_runtime_error_handler
    def refresh_download_note(choice: str):
        return _note_update(download_note(*files(choice)))

    line = _download_note_md(download_note(*files(selector.value)))

    return line, _refreshed_with_its_tab(refresh_download_note, selector, line)


def _refreshed_with_its_tab(fn, inputs, outputs) -> dict:
    refresh = {
        "fn": fn,
        "inputs": inputs,
        "outputs": outputs,
        "show_progress": "hidden",
    }
    tab = _enclosing_tab()

    if tab is not None:
        tab.select(**refresh)

    return refresh


def _facts_updates(facts: list[tuple[str, str]], warning: str | None) -> list:
    return [
        gr.update(visible=bool(facts)),
        *(gr.update(label=caption, value=value) for caption, value in facts),
        *([gr.skip()] * (_FACT_COUNT - len(facts))),
        gr.update(value=warning or "", visible=warning is not None),
    ]


def model_selection(
    state: TabState, opened=True, location_note: gr.Markdown | None = None
):
    """Creates the gradio accordion for the model selection.

    ``location_note`` is the line that says when a location filter downloads its
    model, which depends on the model chosen here.
    """
    with (
        gr.Group(),
        gr.Accordion(loc.localize("model-selection-accordion-label"), open=opened),
    ):
        with gr.Row():
            model_selection_radio = state.persist(
                "model_selection_radio",
                gr.Radio,
                choices=model_choices(),
                value=default_model(),
                label=loc.localize("model-selection-radio-label"),
            )
            selected_model = model_selection_radio.value
            classifier_file = state.get_file(CLASSIFIER_FILE_KEY)

            with gr.Column(
                visible=selected_model == CUSTOM_CLASSIFIER
            ) as custom_classifier_selector:
                classifier_selection_button = gr.Button(
                    loc.localize(
                        "species-list-custom-classifier-selection-button-label"
                    )
                )
                classifier_file_input = gr.Files(
                    value=classifier_file,
                    file_types=[".tflite"],
                    visible=classifier_file is not None,
                    interactive=False,
                    show_label=False,
                )
                selected_classifier_state = gr.State(classifier_file)

                @gui_runtime_error_handler
                def on_custom_classifier_selection_click():
                    from birdnet_analyzer.model_utils import classifier_info

                    file = select_file(
                        ("TFLite classifier (*.tflite)",),
                        state_key="custom_classifier_file",
                    )

                    if not file:
                        return gr.skip()

                    try:
                        classifier_info(file, retry_failed=True)
                    except (OSError, ValueError) as e:
                        gr.Warning(
                            loc.localize(
                                "species-list-custom-classifier-invalid-warning"
                            ).format(e)
                        )

                        return gr.skip()

                    state.remember({CLASSIFIER_FILE_KEY: file})
                    labels = utils.read_classifier_labels(file)
                    facts = [
                        *_facts_updates(*_model_facts(CUSTOM_CLASSIFIER, file)),
                        *note_updates(CUSTOM_CLASSIFIER, file),
                    ]

                    if labels is None:
                        gr.Warning(
                            loc.localize(
                                "species-list-custom-classifier-no-labelfile-warning"
                            )
                        )

                        return (
                            file,
                            gr.update(value=file, visible=True),
                            gr.update(visible=False),
                            *facts,
                        )

                    return (
                        file,
                        gr.update(value=file, visible=True),
                        gr.update(value=labels, visible=True),
                        *facts,
                    )

        facts, warning = (
            ([], None)
            if selected_model == CUSTOM_CLASSIFIER
            else _model_facts(selected_model, None)
        )

        with gr.Row(
            variant="panel", elem_classes="model-facts", visible=bool(facts)
        ) as facts_row:
            fact_boxes = [
                gr.Textbox(value=value, label=caption, interactive=False)
                for caption, value in facts or [("", "")] * _FACT_COUNT
            ]

        facts_warning = notice_box(
            Notice.STOP,
            "model-facts-warning",
            value=warning or "",
            visible=warning is not None,
        )
        note_lines = [
            _download_note_md(download_note(*_model_choice_files(selected_model))),
            *([] if location_note is None else [location_note]),
        ]

        def note_updates(choice: str, classifier: str | None) -> list[dict]:
            """One update per ``note_lines``."""
            notes = [download_note(*_model_choice_files(choice))]

            if location_note is not None:
                notes.append(download_note(*_location_filter_files(choice, classifier)))

            return [_note_update(note) for note in notes]

        @gui_runtime_error_handler
        def refresh_download_note(choice: str, classifier: str | None):
            return note_updates(choice, classifier)

        refresh_download_note = _refreshed_with_its_tab(
            refresh_download_note,
            [model_selection_radio, selected_classifier_state],
            note_lines,
        )
        facts_outputs = [facts_row, *fact_boxes, facts_warning, *note_lines]

        # Shown: restrict locale to the model's languages. Hidden (Perch/custom): offer
        # the union so a saved locale from another version isn't dropped by persist.
        show_locale = is_birdnet_model(selected_model)
        locale_settings = locale(
            state,
            model_languages(selected_model) if show_locale else cfg.ALL_MODEL_LANGUAGES,
            visible=show_locale,
            accepts=cfg.ALL_MODEL_LANGUAGES,
        )

        classifier_labels = _read_or_none(utils.read_classifier_labels, classifier_file)
        species_list_df = gr.List(
            value=classifier_labels or [],
            headers=[loc.localize("model-selection-facts-classes-label")],
            max_height=200,
            show_label=False,
            buttons=[],
            visible=selected_model == CUSTOM_CLASSIFIER
            and classifier_labels is not None,
        )

    classifier_selection_button.click(
        on_custom_classifier_selection_click,
        outputs=[
            selected_classifier_state,
            classifier_file_input,
            species_list_df,
            *facts_outputs,
        ],
        show_progress="hidden",
    )

    model_outputs = [custom_classifier_selector, species_list_df, *facts_outputs]

    def updates_for_model(choice: str, classifier: str | None) -> list:
        """One update per ``model_outputs`` for the choice."""
        custom = choice == CUSTOM_CLASSIFIER
        labels = (
            _read_or_none(utils.read_classifier_labels, classifier) if custom else None
        )

        return [
            gr.update(visible=custom),
            gr.update(visible=labels is not None),
            *_facts_updates(*_model_facts(choice, classifier)),
            *note_updates(choice, classifier),
        ]

    @gui_runtime_error_handler
    def on_classifier_change(choice: str, classifier: str | None):
        return updates_for_model(choice, classifier)

    selected_classifier_state.change(
        on_classifier_change,
        inputs=[model_selection_radio, selected_classifier_state],
        outputs=model_outputs,
        show_progress="hidden",
    )

    if classifier_file is not None:

        @gui_runtime_error_handler
        def on_page_load(choice: str, classifier: str | None):
            """Inspects the persisted classifier once the window is up, not at build.

            Shown as the summary when it is the selected model; otherwise only cached,
            so the first switch to it is instant.
            """
            from birdnet_analyzer import model_utils

            if choice == CUSTOM_CLASSIFIER:
                return updates_for_model(choice, classifier)

            with suppress(OSError, ValueError):
                model_utils.classifier_info(classifier)

            return gr.skip()

        Context.root_block.load(
            on_page_load,
            inputs=[model_selection_radio, selected_classifier_state],
            outputs=model_outputs,
            show_progress="hidden",
        )

    return {
        "model_selection_radio": model_selection_radio,
        "selected_classifier_state": selected_classifier_state,
        "classifier_file_input": classifier_file_input,
        "classifier_labels_df": species_list_df,
        "locale_dropdown": locale_settings,
        "model_facts_row": facts_row,
        "model_facts": fact_boxes,
        "model_facts_warning": facts_warning,
        "refresh_download_note": refresh_download_note,
        "model_outputs": model_outputs,
        "updates_for_model": updates_for_model,
    }


def _read_species_entries(file: str) -> list[str]:
    return utils.read_lines(file, fail_on_blank_lines=True)


def _awaits_download(model_choice: str) -> bool:
    return any(
        (files := model_store.model_files(key)) is not None and not files.downloaded
        for key in _model_choice_files(model_choice)
    )


def _model_species(
    model_choice: str, classifier_file: str | None, locale: str
) -> tuple[list[str], list[str] | None] | None:
    """The labels an analysis matches a species list against, and their English forms.

    None while they cannot be read without downloading the model, or not at all.
    """
    from birdnet_analyzer import model_utils

    if model_choice == CUSTOM_CLASSIFIER:
        if classifier_file is None:
            return None

        labels = utils.read_classifier_labels(classifier_file)

        return None if labels is None else (labels, None)

    for key in _model_choice_files(model_choice):
        files = model_store.model_files(key)

        if files is None or not files.downloaded:
            return None

    if model_choice == USE_PERCH:
        return model_utils.perch_species_list(), None

    version = birdnet_version(model_choice)

    return (
        model_utils.acoustic_species_list(version, locale),
        model_utils.acoustic_species_list(version, MODEL_LANGUAGE_EN_US),
    )


def unknown_species(
    requested: list[str], model_choice: str, classifier_file: str | None, locale: str
) -> set[str] | None:
    """The entries the selected model does not have; None if that cannot be told."""
    from birdnet_analyzer import model_utils

    try:
        labels = _model_species(model_choice, classifier_file, locale)

        if labels is None:
            return None

        older_names = model_choice in (USE_PERCH, USE_BIRDNET_2_4)

        return set(
            model_utils.match_species_to_model(
                requested, *labels, older_names=older_names
            )[1]
        )
    except Exception:
        logger.debug("Species list could not be matched", exc_info=True)
        return None


class _ListPreview(NamedTuple):
    notice: str
    refused: bool
    summary: str
    rows: list[list[str]]


def _species_list_preview(
    file: str, model_choice: str, classifier_file: str | None, locale: str
) -> _ListPreview:
    """A species list as the analysis with the selected model will use it."""
    entries = _read_species_entries(file)
    requested = [name for entry in entries if (name := entry.strip())]
    compared = unknown_species(requested, model_choice, classifier_file, locale)
    unknown = compared or set()
    note = f"⚠️ {loc.localize('species-list-note-unknown')}"
    rows = sorted(
        ([entry, note if entry.strip() in unknown else ""] for entry in entries),
        key=lambda row: not row[1],
    )
    total = len(requested)
    skipped = sum(name in unknown for name in requested)
    notice = summary = ""
    refused = False

    if not total:
        notice = loc.localize("species-list-empty-warning")
    elif skipped == total:
        key = "species-list-none-known-warning"

        if total == 1:
            key += "-one"

        prefix = loc.localize("species-list-refusal-prefix")
        notice = f"**{prefix}** {loc.localize(key).format(total=total)}"
        refused = True
    elif skipped:
        notice = loc.localize("species-list-unmatched-warning").format(
            count=skipped, total=total
        )
    elif compared is None:
        key = "species-list-summary-not-compared"

        if _awaits_download(model_choice):
            key += "-download"

        summary = loc.localize(key).format(total=total)
    else:
        summary = loc.localize("species-list-summary-all-known").format(total=total)

    return _ListPreview(notice, refused, summary, rows)


def _preview_updates(preview: _ListPreview | None) -> list[dict]:
    """One update per component of the species list preview."""
    if preview is None:
        preview = _ListPreview("", False, "", [])

    return [
        notice_update(
            Notice.STOP if preview.refused else Notice.WARNING,
            preview.notice,
            "species-list-notice",
        ),
        _note_update(preview.summary),
        gr.update(value=preview.rows, visible=bool(preview.rows)),
    ]


def species_lists(
    state: TabState,
    opened=True,
    is_perch=False,
    model_choice: str | None = None,
    locale: str = MODEL_LANGUAGE_EN_US,
) -> dict[_SPECIES_KEYS, Any]:
    """Creates the gradio accordion for species list selection.
    Args:
        state: The persisted settings of the tab the accordion belongs to.
        opened: If True the accordion is open on init.
        is_perch: If True the choices are limited to what the Perch model supports.
        model_choice: The selected model, which decides the geo model a location
            filter loads. A classifier's is known once its file was inspected.
        locale: The selected label language of the model.
    Returns:
        A dict with the created elements, the event of a picked list and the
        components of the list preview.
    """
    with (
        gr.Group(),
        gr.Accordion(loc.localize("species-list-accordion-label"), open=opened),
    ):
        with gr.Row():
            species_list_radio = state.persist(
                "species_list_radio",
                gr.Radio,
                accepts={"choices": _species_choices(is_perch=False)},
                choices=_species_choices(is_perch),
                value=ALL_SPECIES,
                label=loc.localize("species-list-radio-label"),
                info=loc.localize("species-list-radio-info"),
                elem_classes="d-block",
            )
            selected_species_list = species_list_radio.value

            with gr.Column(
                visible=selected_species_list == PREDICT_SPECIES
            ) as position_row:
                (
                    lat_number,
                    lon_number,
                    week_number,
                    sf_thresh_number,
                    yearlong_checkbox,
                    _,
                ) = species_list_coordinates(state)
                location_download_note = _download_note_md(
                    download_note(*_location_filter_files(model_choice or "", None))
                )

            species_file = state.get_file(SPECIES_FILE_KEY)

            with gr.Column(
                visible=selected_species_list == CUSTOM_SPECIES
            ) as species_file_selector:
                species_file_button = gr.Button(
                    loc.localize("species-list-custom-list-selection-button-label")
                )
                species_file_input = gr.File(
                    value=species_file,
                    file_types=[".txt"],
                    # Not False: created together with its first value, the box fires
                    # .change several times.
                    visible=species_file is not None or "hidden",
                    interactive=False,
                    show_label=False,
                )
                species_file_state = gr.State(species_file)

        notice, summary, table = _preview_updates(
            _read_or_none(
                lambda file: _species_list_preview(
                    file,
                    model_choice or default_model(),
                    state.get_file(CLASSIFIER_FILE_KEY),
                    locale,
                ),
                species_file,
            )
        )

        with gr.Column(visible=selected_species_list == CUSTOM_SPECIES) as list_column:
            list_notice = gr.Markdown(
                notice["value"],
                visible=notice["visible"],
                elem_classes=notice["elem_classes"],
            )
            list_summary = notice_box(
                Notice.INFO, value=summary["value"], visible=summary["visible"]
            )
            list_df = gr.Dataframe(
                value=table["value"],
                headers=[
                    loc.localize("species-list-header"),
                    loc.localize("species-list-note-header"),
                ],
                datatype=["str", "str"],
                type="array",
                wrap=True,
                interactive=False,
                max_height=200,
                show_label=False,
                buttons=[],
                visible=table["visible"],
            )

    species_list_radio.change(
        show_species_choice,
        inputs=species_list_radio,
        outputs=[position_row, species_file_selector, list_column],
        show_progress="hidden",
    )

    @gui_runtime_error_handler
    def on_species_file_selection_click():
        file = select_file(("Text files (*.txt)",), state_key="species_list_file")

        if not file:
            return gr.skip(), gr.skip()

        # Raises for a list the analysis could not use, before it is taken.
        _read_species_entries(file)
        state.remember({SPECIES_FILE_KEY: file})

        return file, gr.update(value=file, visible=True)

    species_file_picked = species_file_button.click(
        on_species_file_selection_click,
        outputs=[species_file_state, species_file_input],
        show_progress="hidden",
    )

    return {
        "species_list_radio": species_list_radio,
        "species_file_input": species_file_input,
        "species_file_state": species_file_state,
        "lat_number": lat_number,
        "lon_number": lon_number,
        "week_number": week_number,
        "sf_thresh_number": sf_thresh_number,
        "yearlong_checkbox": yearlong_checkbox,
        "location_download_note": location_download_note,
        "species_file_picked": species_file_picked,
        "list_preview": [list_notice, list_summary, list_df],
    }


_PLOT_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".gif": "GIF",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


def download_plot(plot, filename=""):
    import webview
    from PIL import Image

    res: str = _create_file_dialog(  # type: ignore
        webview.FileDialog.SAVE,
        file_types=("PNG (*.png)", "Webp (*.webp)", "JPG (*.jpg)"),
        save_filename=filename,
    )

    if res:
        imgdata = base64.b64decode(plot.plot.split(",", 1)[1])

        if isinstance(res, list | tuple):
            res: str = res[0]

        file_ext = _PLOT_FORMATS.get(os.path.splitext(res)[1].lower())

        if file_ext == "WEBP":
            with open(res, "wb") as f:
                f.write(imgdata)
        else:
            if file_ext is None:
                file_ext = "PNG"
                res += ".png"

            img = Image.open(io.BytesIO(imgdata))

            if file_ext != "PNG":
                img = img.convert("RGB")

            img.save(res, file_ext)


def _get_network_shortcuts():
    """Resolves the user's Windows network shortcuts to their target paths.

    Returns:
        list: A list of resolved network shortcut paths.

    Notes:
        - Uses the `pythoncom` and `win32com.shell` modules from `pywin32`.
    """
    import pythoncom
    from win32com.shell import shell, shellcon  # type: ignore

    # CSIDL_FLAG_DONT_VERIFY (0x4000): a profile without the folder gets its path
    # back instead of a COM error, and the listing below decides.
    folder = shellcon.CSIDL_NETHOOD | 0x4000

    try:
        network_shortcuts = shell.SHGetFolderPath(0, folder, None, 0)  # pyright: ignore[reportArgumentType]
        items = os.listdir(network_shortcuts)
    except FileNotFoundError:
        return []
    except Exception as e:
        utils.write_error_log(e, "The network shortcuts could not be listed:")
        return []

    shortcuts = []

    for item in items:
        item_path = os.path.join(network_shortcuts, item)

        if os.path.isdir(item_path):
            # network shortcuts are folders containing a target.lnk file
            target_lnk = os.path.join(item_path, "target.lnk")

            if os.path.exists(target_lnk):
                try:
                    shell_link = pythoncom.CoCreateInstance(  # ty:ignore[unresolved-attribute]
                        shell.CLSID_ShellLink,
                        None,
                        pythoncom.CLSCTX_INPROC_SERVER,  # ty:ignore[unresolved-attribute]
                        shell.IID_IShellLink,
                    )

                    persist_file = shell_link.QueryInterface(
                        pythoncom.IID_IPersistFile  # ty:ignore[unresolved-attribute]
                    )

                    persist_file.Load(target_lnk)

                    path_buffer, _ = shell_link.GetPath(shell.SLGP_RAWPATH)

                    shortcuts.append(path_buffer)
                except Exception as e:
                    logger.exception(f"Error reading {target_lnk}: {e}")

    return shortcuts


def _get_win_drives():
    from string import ascii_uppercase as UPPER_CASE

    return [f"{drive}:\\" for drive in UPPER_CASE] + _get_network_shortcuts()


def computing_settings(state: TabState):
    import psutil

    with gr.Row():
        bs_number = state.persist(
            "batch_size_number",
            gr.Number,
            precision=1,
            label=loc.localize("computing-settings-batchsize-number-label"),
            value=1,
            info=loc.localize("computing-settings-batchsize-number-info"),
            minimum=1,
        )
        producers_number = state.persist(
            "producers_number",
            gr.Number,
            precision=1,
            label=loc.localize("computing-settings-producers-number-label"),
            value=1,
            info=loc.localize("computing-settings-producers-number-info"),
            minimum=1,
        )
        workers_auto_checkbox = state.persist(
            "workers_auto_checkbox",
            gr.Checkbox,
            value=True,
            label=loc.localize("computing-settings-workers-auto-checkbox-label"),
            info=loc.localize("computing-settings-workers-auto-checkbox-info"),
        )
        workers_number = state.persist(
            "workers_number",
            gr.Number,
            precision=1,
            label=loc.localize("computing-settings-workers-number-label"),
            value=psutil.cpu_count(logical=False) or 1,
            info=loc.localize("computing-settings-workers-number-info"),
            minimum=1,
            visible=not workers_auto_checkbox.value,
        )

    workers_auto_checkbox.change(
        lambda auto: gr.update(visible=not auto),
        inputs=workers_auto_checkbox,
        outputs=workers_number,
        show_progress="hidden",
    )

    return bs_number, producers_number, workers_auto_checkbox, workers_number


def info_box(description: str, title="Info") -> gr.Accordion:
    title = escape(title)
    description = escape(description)

    with gr.Accordion(
        title,
        elem_classes="info-accordion-dark"
        if settings.theme() == "dark"
        else "info-accordion",
        open=False,
    ) as c:
        gr.Markdown(description)

        return c


def slider_to_value(value: float):
    return max(0.1, 1.0 / (value * -1)) if value < 0 else max(1.0, float(value))


def shutdown_running_analyses(timeout: float = 15.0) -> None:
    """Stop any analysis still running when the GUI window is closed.

    Closing the window returns from ``webview.start()``, but the Gradio worker
    thread executing the analysis (and the birdnet worker/producer subprocesses
    it spawned) keep running otherwise, so the analysis would continue headless
    until it finishes on its own.

    This cancels every in-flight session via the birdnet cancel event, which
    lets each session stop the pipeline and tear down its subprocesses and shared
    memory cleanly, then terminates anything still alive as a backstop.

    Args:
        timeout: Seconds to wait for cancelled sessions to shut down cleanly
            before force-terminating leftover subprocesses.
    """
    from birdnet_analyzer import model_utils

    # No early-out on an empty registry: a Gradio worker thread can still
    # register a session while we tear down. cancel_active_analyses() latches
    # shutdown so any such late session cancels itself on registration.
    model_utils.cancel_active_analyses()

    deadline = time.monotonic() + timeout
    while (
        model_utils.active_session_count() or _DOWNLOADING
    ) and time.monotonic() < deadline:
        time.sleep(0.1)

    # Force terminate any subprocesses still alive, then join them so none are
    # left unreaped. join() also gives terminate() time to take effect.
    children = multiprocessing.active_children()
    for child in children:
        with suppress(Exception):
            child.terminate()
    for child in children:
        with suppress(Exception):
            child.join(timeout=5)


# A clean exit took 8 to 20 s when measured, most of it pythonnet shutting down.
EXIT_TIMEOUT_S = 60.0


def _exit_within(seconds: float) -> None:
    """Ends the process if it is still running after ``seconds``.

    The timer is faulthandler's because it needs no GIL: an exit handler that blocks
    while holding it stops every Python thread. The thread stacks written to stderr
    first show what was stuck.
    """
    import faulthandler

    try:
        # Its own descriptor: the diverted log closes and reopens its file.
        stream = os.dup(sys.stderr.fileno())
    except (AttributeError, OSError, ValueError):
        stream = os.open(os.devnull, os.O_WRONLY)

    faulthandler.dump_traceback_later(seconds, exit=True, file=stream)


def _show_startup_warnings():
    # Tabs sharing a setting fall back alike, so their warnings repeat.
    for message in dict.fromkeys(_STARTUP_WARNINGS):
        gr.Warning(message)

    if settings.MODEL_DIR_STARTUP_WARNING:
        gr.Warning(
            loc.localize("model-dir-fallback-warning").format(
                path=settings.MODEL_DIR_STARTUP_WARNING
            )
        )


def _close_splash():
    if "_PYI_SPLASH_IPC" not in os.environ:
        return

    with suppress(ModuleNotFoundError):
        import pyi_splash  # type: ignore

        pyi_splash.close()


@contextmanager
def _loopback_bypasses_proxy():
    """Keeps the requests gradio sends to its own server off a configured proxy.

    launch() calls the local server through httpx, which applies a proxy from the
    environment or the Windows settings to 127.0.0.1 as well. Scoped to the block,
    because a proxy exclusion in the environment makes Python ignore the Windows
    proxy settings altogether, and model downloads may depend on them.
    """
    names = ("NO_PROXY",) if os.name == "nt" else ("no_proxy", "NO_PROXY")
    previous = {name: os.environ.get(name) for name in names}

    for name, value in previous.items():
        hosts = [host for host in (value or "").split(",") if host.strip()]
        os.environ[name] = ",".join([*hosts, "127.0.0.1", "localhost", "::1"])

    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class _SourceSansPro(gr.themes.LocalFont):
    def __init__(self):
        super().__init__("Source Sans Pro", weights=(400, 700))

    def stylesheet(self) -> dict:
        sheet = super().stylesheet()
        semibold = utils.img2base64(
            os.path.join(SCRIPT_DIR, "assets/fonts/SourceSans3-SemiBold.woff2")
        )
        sheet["css"] += f"""
@font-face {{
    font-family: '{self.name}';
    src: url('data:font/woff2;base64,{semibold}') format('woff2');
    font-weight: 600;
    font-style: normal;
}}
"""

        return sheet


def _theme() -> gr.themes.Base:
    # Gradio's font files for weight 600 hold a few glyphs only. The sans font has
    # a complete one in the package; semibold mono text takes the bold face.
    return gr.themes.Default(
        font=[_SourceSansPro(), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[
            gr.themes.LocalFont("IBM Plex Mono", weights=(400, 700)),
            "ui-monospace",
            "Consolas",
            "monospace",
        ],
    )


def _webview_storage_path() -> str | None:
    """A browser profile of the app's own, or None for pywebview's default.

    The default is shared by every pywebview application and sits in the home
    directory on Linux and in the roaming profile on Windows. The macOS backend
    takes no path.
    """
    if sys.platform == "darwin":
        return None

    directory = settings.webview_storage_directory()

    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    # pywebview refuses to start with a path it cannot write to.
    return str(directory) if os.access(directory, os.W_OK) else None


def _prefer_theme_color_scheme(sender, _args):
    try:
        from Microsoft.Web.WebView2.Core import (  # type: ignore
            CoreWebView2PreferredColorScheme,
        )

        sender.CoreWebView2.Profile.PreferredColorScheme = (
            CoreWebView2PreferredColorScheme.Dark
            if settings.theme() == "dark"
            else CoreWebView2PreferredColorScheme.Light
        )
    except Exception:
        logger.warning("The window loads in the system's colours.", exc_info=True)


def _turn_off_smartscreen(sender):
    try:
        sender.CoreWebView2.Settings.IsReputationCheckingRequired = False
    except Exception:
        logger.warning("SmartScreen checks the window's pages.", exc_info=True)


def _prepare_webview2(storage_path: str | None) -> None:
    """Sets up the window's WebView2 before pywebview opens the first page.

    SmartScreen goes off: left on, it sends the user's information to Microsoft,
    and every user would have to be told so. A page's first frame is painted in the
    saved theme: that frame follows prefers-color-scheme, not the theme in the URL.
    The preference persists in the browser profile, so pywebview's shared default
    one is left alone.
    """
    try:
        from webview.platforms.edgechromium import EdgeChrome

        on_webview_ready = EdgeChrome.on_webview_ready
    except (ImportError, AttributeError):
        logger.warning("The window's browser keeps its defaults.", exc_info=True)

        return

    def on_webview_ready_prepared(self, sender, args):
        # pywebview navigates from this handler, so all of this comes first.
        if args.IsSuccess:
            _turn_off_smartscreen(sender)

            if storage_path is not None:
                sender.NavigationStarting += _prefer_theme_color_scheme

        on_webview_ready(self, sender, args)

    EdgeChrome.on_webview_ready = on_webview_ready_prepared


def _open_links_as_the_desktop_would() -> None:
    """Keeps the app's log file and libraries away from a browser a link opens.

    A program the app starts inherits its output, which may be the log file, and the
    library path of the bundle, whose libraries are not the browser's.
    """
    import subprocess
    import webbrowser

    # The user's own choice of browser, which a preferred one would go ahead of.
    if os.environ.get("BROWSER"):
        return

    environment = dict(os.environ)
    library_path = environment.pop("LD_LIBRARY_PATH_ORIG", None)

    if library_path is None:
        environment.pop("LD_LIBRARY_PATH", None)
    else:
        environment["LD_LIBRARY_PATH"] = library_path

    stdout, stderr = settings.REPLACED_OUTPUT

    class Desktop(webbrowser.BaseBrowser):
        def open(self, url, new=0, autoraise=True):
            try:
                subprocess.Popen(
                    ["xdg-open", url],
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    env=environment,
                    start_new_session=True,
                )
            except OSError:
                return False

            return True

    webbrowser.register("xdg-open", None, Desktop(), preferred=True)


# FastAPI 0.142 and newer trace, count and log every request with OpenTelemetry.
_FASTAPI_TELEMETRY_OFF = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "auto_configure": False,
}

WINDOW_SIZE = (1300, 900)
SMALL_SCREEN_MIN_SIZE = (800, 600)
# Taskbar, dock or panels: a screen's size includes them.
SCREEN_MARGIN = 100


def _window_size_options(screens: list) -> dict:
    """The size arguments of the window on the first of ``screens``.

    Where the window does not fit, it opens maximized with a minimum size that does:
    Cinnamon gives a window that cannot fit the screen no maximize button.
    """
    width, height = WINDOW_SIZE

    if not screens:
        return {"width": width, "height": height, "min_size": WINDOW_SIZE}

    room = (screens[0].width - SCREEN_MARGIN, screens[0].height - SCREEN_MARGIN)

    if room[0] >= width and room[1] >= height:
        return {"width": width, "height": height, "min_size": WINDOW_SIZE}

    return {
        "width": min(width, screens[0].width),
        "height": min(height, screens[0].height),
        "min_size": tuple(map(min, SMALL_SCREEN_MIN_SIZE, room)),
        "maximized": True,
    }


def _screens() -> list:
    import webview

    try:
        return webview.screens
    except Exception:
        logger.warning("The screen size is unknown.", exc_info=True)

        return []


def open_window(builder: list[Callable[[], None]] | Callable[[], None]):
    """
    Opens a GUI window using the Gradio library and the webview module.
    Args:
        builder (list[Callable] | Callable): A callable or a list of callables that
        build the GUI components.
    """
    import webview

    global _URL

    with (
        gr.Blocks(analytics_enabled=False) as demo,
    ):
        build_header()

        if callable(builder):
            builder()  # ty:ignore[call-top-callable]
        elif isinstance(builder, tuple | set | list):
            for build in builder:
                build()

        build_settings()
        build_footer()

        if _STARTUP_WARNINGS or settings.MODEL_DIR_STARTUP_WARNING:
            demo.load(_show_startup_warnings)
    theme = _theme()

    with (
        open(os.path.join(SCRIPT_DIR, "assets/gui.css")) as css_file,
        open(os.path.join(SCRIPT_DIR, "assets/gui.js")) as js_file,
        _loopback_bypasses_proxy(),
    ):
        _URL = demo.queue(api_open=False).launch(
            css=css_file.read(),
            js=js_file.read(),
            theme=theme,
            prevent_thread_lock=True,
            quiet=True,
            # The default opens a public link in hosted notebooks or by GRADIO_SHARE.
            share=False,
            # Not GRADIO_SERVER_NAME's: this server gives out any file on the computer.
            server_name="127.0.0.1",
            enable_monitoring=False,
            allowed_paths=_get_win_drives() if sys.platform == "win32" else ["/"],
            footer_links=[],
            app_kwargs={"telemetry": _FASTAPI_TELEMETRY_OFF},
        )[1]
    theme_mode = settings.theme()
    dark = theme_mode == "dark"
    webview.settings["ALLOW_DOWNLOADS"] = True
    _WINDOW = webview.create_window(
        "BirdNET-Analyzer",
        _URL.rstrip("/") + f"?__theme={theme_mode}",
        **_window_size_options(_screens()),
        # The page's body fill, so the window does not flash white before it renders.
        # pywebview takes "#rrggbb" only; the light fill is the keyword "white".
        background_color=theme.neutral_950 if dark else "#ffffff",
    )
    set_window(_WINDOW)
    _WINDOW.events.shown += _close_splash
    storage_path = _webview_storage_path()

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        from webview.platforms.winforms import BrowserView

        dwmapi = ctypes.windll.LoadLibrary("dwmapi")

        def color_title_bar():
            dwmapi.DwmSetWindowAttribute(
                BrowserView.instances[_WINDOW.uid].Handle.ToInt32(),  # type: ignore
                20,  # DWMWA_USE_IMMERSIVE_DARK_MODE
                ctypes.byref(ctypes.c_bool(settings.theme() == "dark")),
                ctypes.sizeof(wintypes.BOOL),
            )

        _WINDOW.events.shown += color_title_bar
        _WINDOW.events.loaded += color_title_bar
        _prepare_webview2(storage_path)

    if settings.FROZEN and sys.platform == "linux":
        _open_links_as_the_desktop_would()

    webview.start(
        private_mode=False,
        storage_path=storage_path,
        # Only the Linux backends take one; elsewhere it comes with the bundle.
        icon=os.path.join(SCRIPT_DIR, "assets/img/birdnet_logo.png")
        if sys.platform == "linux"
        else None,
    )

    _exit_within(EXIT_TIMEOUT_S)
    # Window closed: stop any analysis still running with no UI to control it.
    shutdown_running_analyses()
