import logging
import os

import numpy as np
import pytest
import soundfile as sf
from birdnet.utils.audio_files import get_supported_audio_files_recursive

from birdnet_analyzer import utils

# The first bytes of a TFLite model. Not valid UTF-8, so reading it as text fails.
TFLITE_BYTES = bytes([0x1C, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4C, 0x33, 0xFF, 0xFE, 0x80])


def classifier(tmp_path, name="CustomClassifier.tflite"):
    path = tmp_path / name
    path.write_bytes(TFLITE_BYTES)

    return str(path)


def test_the_labels_of_a_trained_classifier_are_read(tmp_path):
    path = classifier(tmp_path)
    (tmp_path / "CustomClassifier_Labels.txt").write_text(
        "Species one\nSpecies two\n", encoding="utf-8"
    )

    assert utils.read_classifier_labels(path) == ["Species one", "Species two"]


def test_the_labels_of_a_birdnet_model_are_read(tmp_path):
    path = classifier(tmp_path, "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite")
    (tmp_path / "BirdNET_GLOBAL_6K_V2.4_Labels.txt").write_text(
        "Cyanocitta cristata_Blue Jay\n", encoding="utf-8"
    )

    assert utils.read_classifier_labels(path) == ["Cyanocitta cristata_Blue Jay"]


def test_a_classifier_without_a_label_file_has_no_labels(tmp_path):
    # The classifier must not be mistaken for its own label file, which would read the
    # model as UTF-8 text.
    assert utils.read_classifier_labels(classifier(tmp_path)) is None


def test_a_birdnet_model_without_a_label_file_has_no_labels(tmp_path):
    path = classifier(tmp_path, "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite")

    assert utils.read_classifier_labels(path) is None


def _mesh(figure):
    return figure.axes[0].collections[0].get_array()


def test_a_short_silent_clip_is_drawn_frame_by_frame_in_one_color(tmp_path):
    path = str(tmp_path / "clip.wav")
    sf.write(path, np.zeros(48000 * 3), 48000)

    figure = utils.spectrogram_from_file(path, fig_num="spec", fig_size=(20, 4))
    mesh = _mesh(figure)

    assert mesh.shape[1] == 1 + 48000 * 3 // 512
    assert np.abs(mesh).max() < 1e-3


def _quiet_sweep_with_a_gap():
    t = np.arange(48000) / 48000
    # 70 dB below full scale: a quiet call must stay above the floor of the dB scale.
    sweep = 3e-4 * np.sin(2 * np.pi * (500 * t + 9750 * t**2))

    return np.where((t < 0.5) | (t >= 0.75), sweep, 0).astype("float32")


# Taken from librosa 0.11.0.
@pytest.mark.parametrize(
    ("top_db", "lowest", "cells"),
    [
        (
            30,
            -30,
            {
                (4, 0): -9.92,
                (8, 0): -17.69,
                (59, 32): -14.53,
                (2, 128): -30,
                (211, 128): -13.4,
                (213, 128): -5.74,
            },
        ),
        (80, -71.366, {(100, 80): -71.37, (2, 128): -59.28}),
    ],
    ids=["30 dB", "80 dB"],
)
def test_a_spectrogram_is_drawn_as_the_settings_say(top_db, lowest, cells):
    figure = utils.spectrogram_from_audio(
        _quiet_sweep_with_a_gap(),
        48000,
        fig_num="settings",
        fig_size="auto",
        n_fft=512,
        hop_length=375,
        top_db=top_db,
        colormap="magma",
        freq_scale="log",
    )
    figure.canvas.draw()
    ax = figure.axes[0]
    mesh = _mesh(figure)
    in_axes = ax.transData + ax.transAxes.inverted()

    assert mesh.shape == (257, 129)
    assert (mesh.min(), mesh.max()) == pytest.approx((lowest, 0), abs=1e-3)
    assert [mesh[cell] for cell in cells] == pytest.approx([*cells.values()], abs=0.01)
    assert [
        in_axes.transform((0, hz))[1] for hz in (100, 1000, 10000)
    ] == pytest.approx([0.2275, 0.5519, 0.8764], abs=1e-3)
    assert ax.get_xlim() == pytest.approx((-0.5, 128.5))
    assert ax.get_ylim() == pytest.approx((0, 24000), abs=50)
    assert ax.collections[0].get_clim() == pytest.approx((lowest, 0), abs=1e-3)
    assert ax.collections[0].get_cmap().name == "magma"


def test_the_frequency_axis_is_labelled_in_kilohertz():
    figure = utils.spectrogram_from_audio(
        _quiet_sweep_with_a_gap(), 48000, fig_num="labelled", show_freq_axis=True
    )
    ax = figure.axes[0]

    assert ax.get_ylabel() == "Frequency (kHz)"
    assert "10" in [label.get_text() for label in ax.get_yticklabels()]
    assert list(ax.get_xticks()) == []


def test_a_signal_with_a_sample_that_is_not_finite_is_not_drawn():
    with pytest.raises(ValueError, match="finite"):
        utils.spectrogram_from_audio(np.array([0, np.nan]), 48000)


def test_a_folder_scan_offers_the_formats_the_analysis_reads_and_no_others(tmp_path):
    for name in ("a.wav", "b.m4a", "c.wma", "d.flac", "e.opus", "f.AIFC", "g.w64"):
        (tmp_path / name).write_bytes(b"")

    found = utils.collect_audio_files(str(tmp_path))

    assert [os.path.basename(f) for f in found] == [
        "a.wav",
        "d.flac",
        "e.opus",
        "f.AIFC",
        "g.w64",
    ]
    assert found == sorted(map(str, get_supported_audio_files_recursive(tmp_path)))


def test_a_long_recording_is_drawn_at_pixel_resolution_keeping_peaks():
    sr = 48000
    signal = np.zeros(sr * 600, dtype="float32")
    signal[sr * 300 : sr * 300 + 480] = 1.0

    figure = utils.spectrogram_from_audio(signal, sr, fig_num="spec", fig_size=(20, 4))
    mesh = _mesh(figure)

    assert 20 * figure.dpi / 2 < mesh.shape[1] <= 20 * figure.dpi
    assert mesh.max() == pytest.approx(0)
    assert mesh.max(axis=0).argmax() == pytest.approx(mesh.shape[1] / 2, abs=2)


def test_minimum_confidences_are_read_as_editors_and_spreadsheets_write_them(
    tmp_path,
):
    path = tmp_path / "minimums.csv"
    path.write_text(
        "Turdus merula,0.7\n"
        "\n"
        "Erithacus rubecula_European Robin;0,55\n"
        "Amsel\t.6\n"
        '"Cetacea_Whales, Dolphins and Porpoises" , 0.5\n'
        "turdus merula, 0.7\n",
        encoding="utf-8-sig",
    )

    assert utils.read_species_min_conf(path) == {
        "Turdus merula": 0.7,
        "Erithacus rubecula_European Robin": 0.55,
        "Amsel": 0.6,
        "Cetacea_Whales, Dolphins and Porpoises": 0.5,
    }


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("Turdus merula,0.7\nErithacus rubecula 0.6\n", 2),
        ("species,min_conf\nTurdus merula,0.7\n", 1),
        ("Turdus merula,1\n", 1),
        ("Turdus merula,0.7\n\nturdus merula;0.8\n", 3),
        ("Turdus merula,0.7\nGrauhäubchenmeise;0,6\n".encode("cp1252"), 2),
    ],
    ids=["no separator", "a header", "not below 1", "a species twice", "not UTF-8"],
)
def test_a_line_of_minimum_confidences_that_cannot_be_used_is_named(
    tmp_path, text, line
):
    path = tmp_path / "minimums.csv"
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))

    with pytest.raises(utils.SpeciesFileError) as raised:
        utils.read_species_min_conf(path)

    assert raised.value.number == line


def test_a_long_list_of_unreadable_files_is_cut_short(caplog):
    files = [f"{i:02}.wav" for i in range(23)]

    with caplog.at_level(logging.WARNING, logger="birdnet_analyzer"):
        utils.warn_about_unreadable_files(files, 100)

    lines = caplog.records[0].getMessage().splitlines()

    assert lines[0] == "23 of 100 audio files could not be read and were skipped:"
    assert lines[1:] == [*(f"  {file}" for file in files[:20]), "  ... and 3 more"]


def test_a_run_that_read_every_file_reports_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="birdnet_analyzer"):
        utils.warn_about_unreadable_files([], 100)

    assert caplog.records == []
