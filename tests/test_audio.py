import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from birdnet_analyzer import audio
from birdnet_analyzer.segments.utils import cut_segments


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("gone.wav", FileNotFoundError),
        (".", PermissionError if sys.platform == "win32" else IsADirectoryError),
    ],
    ids=["missing", "a folder"],
)
def test_a_recording_that_cannot_be_opened_is_named_in_the_error(tmp_path, name, error):
    path = os.path.join(tmp_path, name)

    with pytest.raises(error) as raised:
        audio.open_audio_file(path)

    assert raised.value.filename == path


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a folder its user cannot enter",
)
def test_a_recording_in_a_folder_that_cannot_be_entered_is_not_called_missing(
    tmp_path,
):
    locked = tmp_path / "locked"
    locked.mkdir()
    _write_stereo(locked / "a.wav")
    locked.chmod(0o600)

    try:
        with pytest.raises(PermissionError):
            audio.open_audio_file(str(locked / "a.wav"))
    finally:
        locked.chmod(0o755)


def _write_stereo(path, seconds=1, rate=44100):
    t = np.arange(seconds * rate + 1) / rate
    sweep = 0.5 * np.sin(2 * np.pi * (1234 * t + 3456 * t**2))
    tone = 0.5 * np.sin(2 * np.pi * 19000 * t)
    sf.write(path, np.stack([sweep, tone], axis=1), rate)


# Taken from librosa 0.11.0.
@pytest.mark.parametrize(
    ("settings", "rate", "length", "values"),
    [
        ({"sample_rate": None}, 44100, 44101, [0.2201, -0.1102, -0.0332, 0.3294]),
        ({"speed": 0.5}, 48000, 96003, [-0.0973, -0.4349, -0.4963, -0.4105]),
        (
            {"speed": 2.0, "offset": 0.30002, "duration": 0.20004},
            48000,
            4801,
            [-0.2007, -0.2155, -0.217, -0.1952],
        ),
        (
            {"fmin": 500, "fmax": 9000},
            48000,
            48002,
            [0.1844, 0.1259, 0.2206, -0.1863],
        ),
        ({"offset": 5.0}, 48000, 0, []),
    ],
    ids=[
        "native rate",
        "half speed",
        "part at double speed",
        "bandpass",
        "behind the end",
    ],
)
def test_a_recording_is_read_in_mono_as_the_settings_say(
    tmp_path, settings, rate, length, values
):
    path = str(tmp_path / "stereo.wav")
    _write_stereo(path)

    sig, sig_rate = audio.open_audio_file(path, **settings)

    assert (sig_rate, len(sig), sig.dtype) == (rate, length, np.float32)
    assert sig[500:4000:1111] == pytest.approx(values, abs=1e-3)


# Taken from librosa 0.11.0.
def test_a_slowed_down_rate_is_truncated_to_whole_hertz(tmp_path):
    path = str(tmp_path / "96k.wav")
    _write_stereo(path, rate=96000)

    sig, _ = audio.open_audio_file(path, speed=1 / 9)

    assert len(sig) == 432032
    assert sig[500:4000:1111] == pytest.approx(
        [0.0858, -0.4044, -0.3734, 0.1385], abs=1e-3
    )


def test_an_mp3_is_read_in_one_go(tmp_path):
    path = str(tmp_path / "stereo.mp3")
    _write_stereo(path, seconds=12)

    sig, _ = audio.open_audio_file(path, sample_rate=None)

    assert np.array_equal(sig, sf.read(path, dtype="float32")[0].mean(axis=1))


def _read_from_4_to_7_s(path):
    return audio.open_audio_file(path, sample_rate=None, offset=4.0, duration=3.0)[0]


def _cut_from_4_to_7_s(path):
    clips = Path(path).parent / "clips"
    detection = {"start": 4.0, "end": 7.0, "species": "Sci_Common", "confidence": 0.9}
    rate = sf.info(path).samplerate
    cut_segments(path, str(clips), 3.0, [detection], sample_rate=rate)
    (clip,) = clips.rglob("*.wav")

    return sf.read(clip, dtype="float32")[0]


@pytest.mark.parametrize(
    "from_4_to_7_s",
    [_read_from_4_to_7_s, _cut_from_4_to_7_s],
    ids=["read by open_audio_file", "cut by the segment extraction"],
)
def test_a_part_of_a_low_bitrate_mp3_is_that_part_of_the_whole_recording(
    tmp_path, from_4_to_7_s
):
    pytest.importorskip("soundfile", minversion="0.13.0")
    path = str(tmp_path / "8kbps.mp3")
    noise = 0.1 * np.random.default_rng(0).standard_normal((12 * 24000, 2))
    sf.write(path, noise, 24000, compression_level=0.99, bitrate_mode="CONSTANT")

    part = from_4_to_7_s(path)

    whole = sf.read(path, dtype="float32")[0].mean(axis=1)
    np.testing.assert_allclose(part, whole[4 * 24000 : 7 * 24000], rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    ("sample", "sample_rate"), [(np.nan, 48000), (np.inf, None), (-np.inf, 44100)]
)
def test_a_recording_with_a_sample_that_is_not_finite_is_refused(
    tmp_path, sample, sample_rate
):
    path = str(tmp_path / "broken.wav")
    sf.write(path, [0.0, sample, 0.0], 44100, subtype="FLOAT")

    with pytest.raises(ValueError, match="finite"):
        audio.open_audio_file(path, sample_rate)


# perch-hoplite installs soxr and librosa wherever the tests run.
def test_a_plain_install_brings_what_reads_audio_and_not_librosa():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    names = {re.split(r"[^\w-]", entry)[0].lower() for entry in project["dependencies"]}

    assert {"soundfile", "soxr"} <= names
    assert "librosa" not in names


def test_importing_the_module_leaves_the_signal_libraries_unloaded():
    probe = (
        "import sys, birdnet_analyzer.audio;"
        "print([m for m in ('soxr', 'scipy.signal') if m in sys.modules])"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=110,
    )

    assert result.stdout.strip() == "[]"


READ_DRAW_AND_LIST_PROBE = """
import json
import os
import sys

from birdnet_analyzer import audio, utils
from birdnet_analyzer.gui import utils as gu

path = sys.argv[1]
audio.open_audio_file(path, sample_rate=32000)
utils.spectrogram_from_file(path, duration=3)
listed = gu.get_audio_files_and_durations(os.path.dirname(path))
loaded = [m for m in ("librosa", "numba", "llvmlite", "audioread") if m in sys.modules]

print(json.dumps({"listed": listed, "loaded": loaded}))
"""


def test_reading_drawing_and_listing_recordings_load_no_librosa_or_numba(tmp_path):
    pytest.importorskip("gradio")
    example = Path(__file__).resolve().parents[1] / "birdnet_analyzer" / "example"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            READ_DRAW_AND_LIST_PROBE,
            str(example / "soundscape.wav"),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)},
        timeout=110,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.splitlines()[-1])

    assert ["soundscape.wav", " 0:02:00.000"] in seen["listed"]
    assert seen["loaded"] == []
