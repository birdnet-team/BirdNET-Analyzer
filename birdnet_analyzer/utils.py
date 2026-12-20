"""Module containing common function."""

import logging
import os
import re
import sys
import traceback
import warnings
from contextlib import suppress
from functools import cache
from pathlib import Path

from birdnet_analyzer import settings
from birdnet_analyzer.config import ALLOWED_FILETYPES, CODES_FILE
from birdnet_analyzer.logs import setup_logging
from birdnet_analyzer.settings import seed_bundled_models, write_error_log

# The libraries that report usage to their vendor unless told not to. ONNX Runtime's
# Linux wheels would send a device id and the path of the executable to Microsoft;
# its Windows wheels ignore the variable.
_TELEMETRY_OPT_OUTS = {
    "ORT_DISABLE_TELEMETRY": "1",
    "GRADIO_ANALYTICS_ENABLED": "False",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}

MAX_LISTED_FILES = 20
# The log record attribute that holds the files a run could not read.
UNREADABLE_FILES = "unreadable_files"

# The note C2. Below it the "log" frequency axis is linear, so that it can show 0 Hz.
_LINEAR_BELOW_HZ = 440 * 2 ** (-33 / 12)
# Transformed at a time, which keeps the memory small for a long recording.
_STFT_BLOCK_SAMPLES = 2**16

# Raised by gradio's own gr.List/gr.Matrix defaults and event loop helpers.
_UNACTIONABLE_WARNINGS = [
    (DeprecationWarning, "gradio", "Passing a tuple to 'row_count'"),
    (DeprecationWarning, "gradio", "The 'col_count' parameter will be removed"),
    (UserWarning, "gradio", "The `col_count` parameter is deprecated"),
    (ResourceWarning, "asyncio", "unclosed event loop"),
]


def configure_runtime():
    """Prepares the process of a shipped application (CLI or GUI).

    Sets defaults for the environment variables its libraries read, keeping any
    value the user set, and hides the warnings a user cannot act on.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    # Otherwise the library uses whatever start method something else in the
    # process has fixed by then.
    os.environ.setdefault("BIRDNET_START_METHOD", "spawn")

    for name, off in _TELEMETRY_OPT_OUTS.items():
        os.environ.setdefault(name, off)

    for category, module, message in _UNACTIONABLE_WARNINGS:
        warnings.filterwarnings("ignore", message, category, module)

    seed_bundled_models()

    # Model downloads verify against the operating system's certificates, which is
    # where the root of a TLS-inspecting company or campus proxy is installed.
    with suppress(Exception):
        import truststore

        truststore.inject_into_ssl()


def runtime_error_handler(f):
    """Decorator preparing the runtime of the CLI entry points.

    Configures logging, so messages reach the console and the error log file,
    prepares the process with configure_runtime, and ends a failed command with
    its error message and exit status 1, leaving the stacktrace to the error log.

    Args:
        f: The function to be decorated.

    Returns:
        The decorated function.
    """

    def wrapper(*args, **kwargs):
        setup_logging()
        configure_runtime()

        try:
            return f(*args, **kwargs)
        except KeyboardInterrupt as ex:
            print(
                "\nStopped.",
                *getattr(ex, "__notes__", ()),
                sep="\n",
                file=sys.stderr,
                flush=True,
            )

            raise SystemExit(130) from None
        except Exception as ex:
            fault = ex if isinstance(ex, PROGRAMMING_ERRORS) else None
            write_error_log(ex, error_log_heading(explain_error(ex), fault))

            if not logging.getLogger(__name__).isEnabledFor(logging.DEBUG):
                print(
                    f"The stacktrace is in {settings.ERROR_LOG_FILE}; "
                    "--verbose shows it here.",
                    file=sys.stderr,
                )

            raise SystemExit(1) from ex

    return wrapper


# The error types that mean a mistake in the program rather than in its input.
PROGRAMMING_ERRORS = (
    ArithmeticError,
    AssertionError,
    AttributeError,
    LookupError,
    NameError,
    TypeError,
)


def error_log_heading(told: str, fault: BaseException | None = None) -> str:
    """The first line of an error log entry: what the user was ``told``, or that
    the error is a ``fault`` in the program."""
    if fault is None:
        return f"Error: {told}"

    reason = "".join(traceback.format_exception_only(fault)).strip()

    return f"Unexpected error, a fault in the program: {reason}"


_EXTRA_OF_MODULE = {
    "perch_hoplite": "embeddings",
    "ml_collections": "embeddings",
    "optuna": "train",
    "optuna_integration": "train",
}


def explain_error(error: BaseException) -> str:
    """The message a command line user reads for an error that ended a command."""
    import errno

    if isinstance(error, ModuleNotFoundError) and error.name:
        extra = _EXTRA_OF_MODULE.get(error.name.partition(".")[0])

        if extra:
            return (
                f"This needs the optional {extra} features of BirdNET-Analyzer, "
                "which are not installed. Install them with: "
                f'pip install "birdnet_analyzer[{extra}]"'
            )

    if isinstance(error, OSError) and error.filename:
        if isinstance(error, FileNotFoundError):
            return (
                f"{error.filename} could not be found. It may have been moved, "
                "renamed or deleted, or the drive it is on is not connected."
            )

        if isinstance(error, PermissionError) or error.errno == errno.EROFS:
            return (
                f"{error.filename} could not be opened or written. If it is open in "
                "another program, such as Excel, close it there and try again. "
                "Otherwise choose a folder that you are allowed to write to."
            )

    if isinstance(error, OSError) and error.errno == errno.ENOSPC:
        return (
            "There is no space left on the disk. Free up some space or choose a "
            "folder on another drive, then try again."
        )

    return str(error) or repr(error)


def spectrogram_from_file(
    path,
    fig_num=None,
    fig_size=None,
    offset=0,
    duration=None,
    fmin=None,
    fmax=None,
    speed=1.0,
    sig_fmin=0,
    sig_fmax=15000,
    show_freq_axis=False,
    n_fft=1024,
    hop_length=None,
    colormap=None,
    top_db=80,
    freq_scale="linear",
):
    """
    Generate a spectrogram from an audio file.

    Parameters:
    path (str): The path to the audio file.
    show_freq_axis (bool): Whether to display the frequency scale (y-axis).
    n_fft (int): The FFT window size in samples.
    hop_length (int | None): The hop between adjacent FFT windows in samples.
        None uses half the window size.
    colormap (str): The matplotlib colormap to draw with. None uses its default.
    top_db (float): The dynamic range in dB, measured down from the peak.
    freq_scale (str): The scale of the frequency axis, "linear" or "log".

    Returns:
    matplotlib.figure.Figure: The generated spectrogram figure.
    """
    from birdnet_analyzer import audio

    s, sr = audio.open_audio_file(
        path,
        offset=offset,
        duration=duration,
        fmin=fmin,
        fmax=fmax,
        speed=speed,
        sig_fmin=sig_fmin,
        sig_fmax=sig_fmax,
    )

    return spectrogram_from_audio(
        s,
        sr,
        fig_num=fig_num,
        fig_size=fig_size,
        show_freq_axis=show_freq_axis,
        n_fft=n_fft,
        hop_length=hop_length,
        colormap=colormap,
        top_db=top_db,
        freq_scale=freq_scale,
    )


def spectrogram_from_audio(
    s,
    sr,
    fig_num=None,
    fig_size=None,
    show_freq_axis=False,
    n_fft=1024,
    hop_length=None,
    colormap=None,
    top_db=80,
    freq_scale="linear",
):
    """
    Generate a spectrogram from an audio signal.

    Parameters:
    s: The signal
    sr: The sample rate
    show_freq_axis (bool): Whether to display the frequency scale (y-axis).
    n_fft (int): The FFT window size in samples.
    hop_length (int | None): The hop between adjacent FFT windows in samples.
        None uses half the window size.
    colormap (str): The matplotlib colormap to draw with. None uses its default.
    top_db (float): The dynamic range in dB, measured down from the peak.
    freq_scale (str): The scale of the frequency axis, "linear" or "log".

    Returns:
    matplotlib.figure.Figure: The generated spectrogram figure.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import numpy as np

    matplotlib.use("agg")

    if hop_length is None:
        hop_length = n_fft // 2

    if isinstance(fig_size, tuple):
        f = plt.figure(fig_num, figsize=fig_size)
    elif fig_size == "auto":
        duration = len(s) / sr
        width = min(12, max(3, duration / 10))
        f = plt.figure(fig_num, figsize=(width, 3))
    else:
        f = plt.figure(fig_num)

    f.clf()

    ax = f.add_subplot(111)

    S_db = _stft_db(s, n_fft, hop_length, top_db)
    S_db = _pool_frames(S_db, int(f.get_figwidth() * f.dpi))

    ax.pcolormesh(
        np.arange(S_db.shape[1]),
        np.fft.rfftfreq(n_fft, 1 / sr),
        S_db,
        cmap=colormap,
        shading="auto",
        rasterized=True,
    )

    if freq_scale == "log":
        ax.set_yscale("symlog", base=2, linthresh=_LINEAR_BELOW_HZ, linscale=0.5)
    elif freq_scale != "linear":
        raise ValueError(f"The frequency scale {freq_scale!r} is not linear or log.")

    ax.set_xticks([])

    if show_freq_axis:
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}")
        )
        ax.set_ylabel("Frequency (kHz)")
        f.tight_layout(pad=0.5)
    else:
        ax.set_axis_off()
        f.tight_layout(pad=0)

    return f


def _stft_db(s, n_fft: int, hop_length: int, top_db: float):
    """The magnitude of the Hann-windowed STFT in dB, measured down from its peak."""
    import numpy as np

    from birdnet_analyzer import audio

    audio.check_finite(s)

    padded = np.pad(s, n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop_length]
    window = 0.5 + 0.5 * np.cos(np.linspace(-np.pi, np.pi, n_fft + 1)[:-1])
    magnitude = np.empty((n_fft // 2 + 1, len(frames)), dtype="float32")
    step = max(1, _STFT_BLOCK_SAMPLES // n_fft)

    for i in range(0, len(frames), step):
        block = slice(i, i + step)
        spectrum = np.fft.rfft(frames[block] * window).astype("complex64")
        magnitude[:, block] = np.abs(spectrum).T

    peak = magnitude.max()
    db = 10 * np.log10(np.maximum(magnitude**2, 1e-10))
    db -= 10 * np.log10(np.maximum(peak**2, 1e-10))

    return np.maximum(db, db.max() - top_db)


def _pool_frames(S_db, width_px: int):
    """Keeps at most one frame per pixel of width, each the maximum of its block.

    Drawing one frame per column costs seconds for an hour of audio and shows nothing
    more, and a column narrower than a pixel is often not drawn at all; the maximum
    keeps short calls visible.
    """
    import numpy as np

    frames = S_db.shape[1]
    columns = width_px

    if frames <= columns:
        return S_db

    factor = -(-frames // columns)
    padding = -frames % factor
    S_db = np.pad(S_db, ((0, 0), (0, padding)), constant_values=S_db.min())

    return S_db.reshape(S_db.shape[0], -1, factor).max(axis=2)


def collect_audio_files(path: str, max_files: int | None = None):
    """Collects all audio files in the given directory.

    Args:
        path: The directory to be searched.

    Returns:
        A sorted list of all audio files in the directory.
    """
    files = []

    for root, _, flist in os.walk(path):
        for f in flist:
            if (
                not f.startswith(".")
                and f.rsplit(".", 1)[-1].lower() in ALLOWED_FILETYPES
            ):
                files.append(os.path.join(root, f))

                if max_files and len(files) >= max_files:
                    return sorted(files)

    return sorted(files)


def count_audio_files(path: str) -> int:
    """Counts all audio files in the given directory.

    Faster than ``collect_audio_files`` when only the number of files is needed,
    as it neither stores nor sorts the paths.

    Args:
        path: The directory to be searched.

    Returns:
        The number of audio files in the directory (recursively).
    """
    count = 0

    for _, _, flist in os.walk(path):
        for f in flist:
            if (
                not f.startswith(".")
                and f.rsplit(".", 1)[-1].lower() in ALLOWED_FILETYPES
            ):
                count += 1

    return count


def read_lines(
    path: str | Path | None, trim: bool = False, fail_on_blank_lines: bool = False
) -> list[str]:
    """Reads the lines of a file into a list, one line per species or label.

    Args:
        path: Absolute path to the species file.

    Returns:
        A list of all species inside the file.
    """

    if not path:
        return []

    lines = Path(path).read_text(encoding="utf-8").splitlines()
    cleaned_lines = []

    for line in lines:
        if not line and fail_on_blank_lines:
            raise ValueError(
                f"Blank lines are not allowed in species list\nFile: {path}"
            )

        cleaned_lines.append(line.strip() if trim else line)

    return cleaned_lines


_SPECIES_MIN_CONF_LINE = re.compile(
    r"(?P<species>.+?)\s*[,;\t]\s*(?P<min_conf>[0-9]*[.,]?[0-9]+)\s*"
)


class SpeciesFileError(ValueError):
    """A line of a file of minimum confidences per species that cannot be used."""

    def __init__(self, path, number: int, line: str, reason: str):
        super().__init__(f"Line {number} of {path} {reason}: {line}")
        self.number = number
        self.line = line


class SpeciesFileEncodingError(SpeciesFileError):
    """A file of minimum confidences per species that is not UTF-8 text."""


def read_species_min_conf(path: str | Path) -> dict[str, float]:
    """Reads a file that holds a species and its minimum confidence on each line.

    A line is the species, a comma, semicolon or tab, and the minimum confidence,
    a number from 0 to below 1 with a decimal point or comma, e.g.
    ``Turdus merula_Eurasian Blackbird,0.7``. A species in double quotes is taken
    without them. Blank lines are skipped. The file is UTF-8 text.

    Returns:
        The minimum confidence by species, in the order of the file.

    Raises:
        SpeciesFileEncodingError: If the file is not UTF-8 text.
        SpeciesFileError: If a line is not of this form, its number is outside
            [0, 1), or it names a species again with another minimum confidence.
    """
    import unicodedata

    data = Path(path).read_bytes()

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        number = data[: e.start].count(b"\n") + 1
        line = data.split(b"\n")[number - 1].decode("utf-8", errors="replace")

        raise SpeciesFileEncodingError(
            path, number, line.strip(), "is not UTF-8 text"
        ) from e

    seen: dict[str, tuple[str, float, int]] = {}

    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue

        match = _SPECIES_MIN_CONF_LINE.fullmatch(line.strip())
        species = match and match["species"]

        if species and len(species) > 1 and species[0] == species[-1] == '"':
            species = species[1:-1].replace('""', '"').strip()

        if not species:
            raise SpeciesFileError(
                path,
                number,
                line,
                "is not a species followed by a comma, semicolon or tab and its "
                "minimum confidence",
            )

        min_conf = float(match["min_conf"].replace(",", "."))

        if not 0 <= min_conf < 1:
            raise SpeciesFileError(
                path, number, line, "has a minimum confidence outside [0, 1)"
            )

        _, earlier, earlier_number = seen.setdefault(
            unicodedata.normalize("NFC", species).casefold(),
            (species, min_conf, number),
        )

        if earlier != min_conf:
            raise SpeciesFileError(
                path,
                number,
                line,
                f"names the species of line {earlier_number} with another minimum "
                "confidence",
            )

    return {species: min_conf for species, min_conf, _ in seen.values()}


# The shipped BirdNET models drop this suffix to name their label file, e.g.
# BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite -> BirdNET_GLOBAL_6K_V2.4_Labels.txt, while
# a trained classifier keeps its full name, e.g. Custom.tflite -> Custom_Labels.txt.
_BIRDNET_SUFFIX = "Model_FP32.tflite"


def classifier_labels_path(classifier_file: str) -> str | None:
    """The label file next to a custom classifier, or None if there is none.

    Follows the naming used when a custom classifier is trained, and falls back to the
    naming of the shipped BirdNET models.
    """
    base_name = os.path.splitext(classifier_file)[0]
    labels_file = base_name + "_Labels.txt"

    if not os.path.isfile(labels_file) and classifier_file.endswith(_BIRDNET_SUFFIX):
        labels_file = classifier_file.removesuffix(_BIRDNET_SUFFIX) + "Labels.txt"

    return labels_file if os.path.isfile(labels_file) else None


def read_classifier_labels(classifier_file: str) -> list[str] | None:
    """The labels of a custom classifier, or None if it has no label file."""
    labels_file = classifier_labels_path(classifier_file)

    if labels_file is None:
        return None

    return read_lines(labels_file, fail_on_blank_lines=True)


def list_subdirectories(path: str):
    """Lists all directories inside a path.

    Retrieves all the subdirectories in a given path without recursion.

    Args:
        path: Directory to be searched.

    Returns:
        A filter sequence containing the absolute paths to all directories.
    """
    return filter(lambda el: os.path.isdir(os.path.join(path, el)), os.listdir(path))


def parse_folder_labels(folder: str) -> list[str]:
    return [label for label in (part.strip() for part in folder.split(",")) if label]


@cache
def load_codes() -> dict[str, str]:
    """Loads the eBird codes.

    Returns:
        A dictionary containing the eBird codes.
    """
    import json

    with open(CODES_FILE, encoding="utf-8") as cfile:
        return json.load(cfile)


@cache
def _codes_by_name() -> tuple[dict[str, str], dict[str, str]]:
    by_scientific_name: dict[str, str] = {}
    by_common_name: dict[str, set[str]] = {}

    for label, code in load_codes().items():
        scientific_name, separator, common_name = label.partition("_")

        if separator:
            by_scientific_name[scientific_name] = code
            by_common_name.setdefault(common_name.casefold(), set()).add(code)

    return by_scientific_name, {
        name: codes.pop() for name, codes in by_common_name.items() if len(codes) == 1
    }


def species_code(label: str) -> str:
    """The eBird code of a ``Scientific name_Common name`` label.

    Found by the scientific name, which is the same in every label language, and
    for a species whose scientific name has changed since by its English name. A
    label without a code is returned as it is.
    """
    scientific_name, _, common_name = label.partition("_")
    by_scientific_name, by_common_name = _codes_by_name()

    return by_scientific_name.get(scientific_name) or by_common_name.get(
        common_name.casefold(), label
    )


def check_folder_writable(folder: str) -> None:
    """Raises the OSError of creating a file in ``folder``, leaving no file behind.

    Tries once: on Windows, tempfile retries a PermissionError up to 2**31 - 1 times.
    """
    import uuid

    probe = os.path.join(folder, f".birdnet-write-check-{uuid.uuid4().hex}")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_TEMPORARY", 0)
    os.close(os.open(probe, flags))

    with suppress(FileNotFoundError):
        os.remove(probe)


def replace_file(source, target) -> None:
    """``os.replace``, which waits a moment for a program that holds the file.

    On Windows a virus scanner or a sync tool can have a file that was just
    written open, and moving it then fails with a PermissionError.
    """
    import time

    for wait_s in (0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            os.replace(source, target)
        except PermissionError:
            time.sleep(wait_s)
        else:
            return

    os.replace(source, target)


def warn_about_location_minus_one(lat, lon) -> None:
    """Up to v2.4.0, latitude and longitude -1 meant that no location is set."""
    if lat == -1 and lon == -1:
        logging.getLogger(__name__).warning(
            "Latitude -1 and longitude -1 are a place in the Gulf of Guinea. Up to "
            "version 2.4.0 they meant that no location is set: leave both out "
            "for that."
        )


def warn_about_unreadable_files(files: list[str], n_files: int) -> None:
    """Names the audio files a run left out because it could not read them."""
    if not files:
        return

    listed = [f"  {file}" for file in files[:MAX_LISTED_FILES]]

    if len(files) > MAX_LISTED_FILES:
        listed.append(f"  ... and {len(files) - MAX_LISTED_FILES} more")

    logging.getLogger(__name__).warning(
        "%d of %d audio files could not be read and were skipped:\n%s",
        len(files),
        n_files,
        "\n".join(listed),
        extra={UNREADABLE_FILES: files},
    )


def img2base64(path):
    import base64

    with open(path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def save_params_file(file_path, params: dict):
    """Saves the parameters of an analysis or training run as a two-column CSV.

    One parameter per row, so the file reads as a table in a spreadsheet or text
    editor. Written with a BOM so spreadsheet applications pick up the encoding.

    Args:
        file_path: The path to the file.
        params: The parameters to save, by their human-readable names.
    """
    import csv

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "w", newline="", encoding="utf-8-sig") as paramsfile:
        paramswriter = csv.writer(paramsfile)
        paramswriter.writerow(("Parameter", "Value"))
        paramswriter.writerows(params.items())
