import asyncio
import os
import sys

import pytest

gr = pytest.importorskip("gradio")

import birdnet_analyzer.gui.localization as loc  # noqa: E402
from birdnet_analyzer.gui import review  # noqa: E402
from birdnet_analyzer.gui import segments as gui_segments  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402


@pytest.mark.parametrize(("slider", "speed"), [(-2, 0.5), (0, 1.0), (3, 3.0)])
def test_the_speed_slider_reaches_the_extraction_as_a_factor(
    monkeypatch, tmp_path, slider, speed
):
    seen = {}

    def fake_segments(*args, **kwargs):
        seen.update(kwargs)
        return [(str(tmp_path / "a.wav"), True)]

    monkeypatch.setattr(gui_segments, "segments", fake_segments)

    gui_segments._extract_segments(
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        0.25,
        1.0,
        100,
        slider,
        3.0,
        1,
        "random",
        10,
        progress=None,
    )

    assert seen["audio_speed"] == speed


_SHOWN = {
    "min_conf": 0.25,
    "max_conf": 1.0,
    "num_seq": 100,
    "speed": 0,
    "seq_length": 3.0,
    "threads": 1,
    "mode": "random",
    "bins": 10,
    "limit_mode": "number",
    "percent": 25,
    "species": [],
    "per_species": False,
    "min_conf_file": None,
}


@pytest.mark.parametrize(
    ("shown", "max_segments", "percent"),
    [
        ({}, 100, None),
        ({"limit_mode": "percent", "num_seq": None}, None, 25),
        ({"mode": "balanced", "num_seq": 10, "bins": 10}, 10, None),
    ],
    ids=[
        "number",
        "percent with the number box empty",
        "as many segments as bins in the balanced mode",
    ],
)
def test_the_chosen_limit_reaches_the_extraction(
    monkeypatch, tmp_path, shown, max_segments, percent
):
    seen = {}

    def fake_segments(*args, **kwargs):
        seen.update(kwargs)
        return [(str(tmp_path / "a.wav"), True)]

    monkeypatch.setattr(gui_segments, "segments", fake_segments)

    gui_segments._extract_segments(
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        *{**_SHOWN, **shown}.values(),
        progress=None,
    )

    assert seen["max_segments"] == max_segments
    assert seen["percent"] == percent


@pytest.mark.parametrize(
    ("shown", "key"),
    [
        ({"num_seq": None}, "validation-max-segments"),
        ({"num_seq": 2.5}, "validation-max-segments"),
        ({"num_seq": 0}, "validation-max-segments"),
        ({"limit_mode": "percent", "percent": None}, "validation-percentage"),
        ({"limit_mode": "percent", "percent": 150}, "validation-percentage"),
        (
            {"limit_mode": "percent", "mode": "balanced", "percent": None},
            "validation-percentage-in-balanced-mode",
        ),
        ({"mode": "balanced", "bins": None}, "validation-n-bins"),
        (
            {"mode": "balanced", "num_seq": 9},
            "validation-max-segments-below-n-bins",
        ),
        ({"seq_length": None}, "validation-segment-length"),
        ({"threads": None}, "validation-threads"),
    ],
    ids=[
        "empty number",
        "fractional number",
        "maximum of 0",
        "empty percentage",
        "percentage above 100",
        "percentage in balanced mode",
        "empty bins",
        "fewer segments than bins",
        "empty segment length",
        "empty threads",
    ],
)
def test_a_value_the_extraction_cant_use_is_reported(monkeypatch, tmp_path, shown, key):
    monkeypatch.setattr(
        gui_segments, "segments", lambda *a, **k: pytest.fail("extraction ran")
    )

    with pytest.raises(gr.Error) as raised:
        gui_segments._extract_segments(
            str(tmp_path),
            str(tmp_path),
            str(tmp_path),
            *{**_SHOWN, **shown}.values(),
            progress=None,
        )

    assert raised.value.message == loc.LANGUAGE_LOOKUP[key].format(
        max_segments=9, n_bins=10
    )


@pytest.mark.parametrize(
    ("shown", "slist", "species_min_conf"),
    [
        (
            {"species": ["Rotkardinal"], "per_species": True},
            ["Rotkardinal"],
            {"Cardinalis cardinalis": 0.5},
        ),
        ({"species": [], "per_species": False}, None, None),
    ],
    ids=["chosen", "none chosen, file not ticked"],
)
def test_the_chosen_species_and_their_minimums_reach_the_extraction(
    monkeypatch, tmp_path, shown, slist, species_min_conf
):
    seen = {}
    min_conf_file = tmp_path / "minimums.csv"
    min_conf_file.write_text("Cardinalis cardinalis;0,5\n", encoding="utf-8")

    def fake_segments(*args, **kwargs):
        seen.update(kwargs)
        return [(str(tmp_path / "a.wav"), True)]

    monkeypatch.setattr(gui_segments, "segments", fake_segments)

    gui_segments._extract_segments(
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        *{**_SHOWN, "min_conf_file": str(min_conf_file), **shown}.values(),
        progress=None,
    )

    assert (seen["slist"], seen["species_min_conf"]) == (slist, species_min_conf)


@pytest.mark.parametrize(
    ("content", "max_conf", "key"),
    [
        (None, 1.0, "segments-tab-species-min-conf-no-file-error"),
        ("Turdus merula 0.7\n", 1.0, "segments-tab-species-min-conf-line-error"),
        ("\n", 1.0, "segments-tab-species-min-conf-empty-error"),
        ("Turdus merula,0.7\n", 0.6, "segments-tab-species-min-conf-above-max-error"),
        (
            "Grauhäubchenmeise;0,6\n".encode("cp1252"),
            1.0,
            "segments-tab-species-min-conf-encoding-error",
        ),
    ],
    ids=[
        "no file",
        "no separator",
        "no species",
        "minimum not below the maximum",
        "saved by a spreadsheet in Windows-1252",
    ],
)
def test_a_file_of_minimums_the_extraction_cant_use_is_reported(
    monkeypatch, tmp_path, content, max_conf, key
):
    monkeypatch.setattr(
        gui_segments, "segments", lambda *a, **k: pytest.fail("extraction ran")
    )
    min_conf_file = None

    if content is not None:
        min_conf_file = tmp_path / "minimums.csv"
        min_conf_file.write_bytes(
            content if isinstance(content, bytes) else content.encode("utf-8")
        )

    shown = {"max_conf": max_conf, "per_species": True, "min_conf_file": min_conf_file}

    with pytest.raises(gr.Error) as raised:
        gui_segments._extract_segments(
            str(tmp_path),
            str(tmp_path),
            str(tmp_path),
            *{**_SHOWN, **shown}.values(),
            progress=None,
        )

    assert raised.value.message == loc.LANGUAGE_LOOKUP[key].format(
        line=1, text="Turdus merula 0.7", species="Turdus merula", min_conf="0.7"
    )


def _unfound(source):
    from birdnet_analyzer.segments import utils as segments_utils

    segments_utils.logger.warning(
        "", extra={segments_utils.UNFOUND_SPECIES: (source, ["Amsel", "Star"])}
    )


def _without_segments():
    from birdnet_analyzer.segments import utils as segments_utils

    segments_utils.logger.warning(
        "", extra={segments_utils.SPECIES_WITHOUT_SEGMENTS: [("Amsel", 0.7)]}
    )


def _none_found():
    from birdnet_analyzer.segments import utils as segments_utils

    raise segments_utils.SpeciesNotFound("species_min_conf", ["Amsel", "Star"])


def _conflict():
    from birdnet_analyzer.segments import utils as segments_utils

    raise segments_utils.SpeciesConflict(["Amsel", "Turdus merula"], "Amsel")


_AMSEL_STAR = {"species": "Amsel, Star"}


@pytest.mark.parametrize(
    ("extraction", "key", "fields"),
    [
        (lambda: _unfound("slist"), "segments-tab-species-not-in-results", _AMSEL_STAR),
        (
            lambda: _unfound("species_min_conf"),
            "segments-tab-species-min-conf-not-in-results",
            _AMSEL_STAR,
        ),
        (
            _without_segments,
            "segments-tab-species-without-segments-warning",
            {"species": "Amsel (0.7-1)"},
        ),
        (
            _none_found,
            "segments-tab-species-min-conf-none-in-results-error",
            _AMSEL_STAR,
        ),
        (
            _conflict,
            "segments-tab-species-min-conf-conflict-error",
            {"entries": "Amsel, Turdus merula", "species": "Amsel"},
        ),
    ],
    ids=[
        "chosen",
        "minimum",
        "no detections",
        "none of the minimums",
        "two minimums for one species",
    ],
)
def test_what_the_extraction_reports_about_named_species_is_shown_in_the_gui_language(
    monkeypatch, tmp_path, extraction, key, fields
):
    shown = []
    monkeypatch.setattr(gr, "Warning", lambda message, **_: shown.append(message))

    def fake_segments(*args, **kwargs):
        extraction()
        return [(str(tmp_path / "a.wav"), True)]

    monkeypatch.setattr(gui_segments, "segments", fake_segments)

    try:
        gui_segments._extract_segments(
            str(tmp_path),
            str(tmp_path),
            str(tmp_path),
            *_SHOWN.values(),
            progress=None,
        )
    except gr.Error as e:
        shown.append(e.message)

    assert shown == [loc.localize(key).format(**fields)]


def test_the_species_of_the_results_are_listed_with_what_the_file_names_there(
    tmp_path,
):
    results = tmp_path / "results"
    results.mkdir()
    audio = tmp_path / "rec.wav"
    (results / "BirdNET_SelectionTable.txt").write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\tCommon Name\tScientific Name\t"
        "Confidence\tFile Offset (s)\tBegin Path\n"
        f"1\t0\t3\tRotkardinal\tCardinalis cardinalis\t0.5\t0\t{audio}\n"
        f"2\t3\t6\tBlauhäher\tCyanocitta cristata\t0.5\t3\t{audio}\n"
        f"3\t6\t9\tnocall\tnocall\t1.0\t6\t{audio}\n",
        encoding="utf-8",
    )
    min_conf_file = tmp_path / "minimums.csv"
    min_conf_file.write_text(
        "Cardinalis cardinalis,0.5\nTurdus merula,0.7\n", encoding="utf-8"
    )

    species, found = gui_segments._list_species(
        str(tmp_path), str(results), ["Rotkardinal", "Amsel"]
    )
    table = gui_segments._show_min_confs(str(min_conf_file), found)

    assert species["choices"] == [
        ("Blauhäher (Cyanocitta cristata)", "Blauhäher"),
        ("Rotkardinal (Cardinalis cardinalis)", "Rotkardinal"),
    ]
    assert species["value"] == ["Rotkardinal"]
    assert table["value"] == [
        ["Cardinalis cardinalis", "0.5", "Rotkardinal"],
        [
            "Turdus merula",
            "0.7",
            loc.localize("segments-tab-species-min-conf-not-found"),
        ],
    ]


def _extract_through_gradio(monkeypatch, tmp_path, shown):
    from gradio.state_holder import SessionState

    seen = []

    def fake_segments(*args, **kwargs):
        seen.append(kwargs)
        return [(str(tmp_path / "a.wav"), True)]

    monkeypatch.setattr(gui_segments, "segments", fake_segments)

    with gr.Blocks() as demo:
        gui_segments.build_segments_tab()

    extract = next(
        event
        for event in demo.fns.values()
        if getattr(event.fn, "__name__", "") == "_extract_segments"
    )
    session = SessionState(demo)
    session[extract.inputs[0]._id] = str(tmp_path)
    asyncio.run(
        demo.process_api(
            extract, [None, None, None, *{**_SHOWN, **shown}.values()], session
        )
    )

    return seen


@pytest.mark.parametrize(
    "shown",
    [
        {"limit_mode": "number", "percent": 150},
        {"limit_mode": "percent", "num_seq": 0},
        {"mode": "random", "bins": 1},
    ],
    ids=["percentage", "maximum number", "bins"],
)
def test_a_hidden_box_holding_a_value_out_of_its_range_does_not_stop_the_extraction(
    appdir, monkeypatch, tmp_path, shown
):
    assert len(_extract_through_gradio(monkeypatch, tmp_path, shown)) == 1


@pytest.mark.parametrize(
    ("shown", "key"),
    [
        ({"threads": 0}, "validation-threads"),
        ({"seq_length": 0}, "validation-segment-length"),
    ],
    ids=["threads", "segment length"],
)
def test_a_box_out_of_its_range_is_reported_in_the_gui_language(
    appdir, monkeypatch, tmp_path, shown, key
):
    with pytest.raises(gr.Error) as raised:
        _extract_through_gradio(monkeypatch, tmp_path, shown)

    assert raised.value.message == loc.LANGUAGE_LOOKUP[key]


@pytest.mark.parametrize("picked", ["recordings", None], ids=["picked", "cancelled"])
def test_a_picked_folder_is_kept_and_a_cancelled_pick_changes_nothing(
    appdir, handler, monkeypatch, picked
):
    dialogs = {"segments-audio-dir": picked}
    monkeypatch.setattr(gu, "select_folder", lambda state_key: dialogs[state_key])
    select = handler(
        gui_segments.build_segments_tab, "select_directory_to_state_and_tb"
    )
    unchanged = (gr.update(), gr.update())

    assert select("segments-audio-dir") == ((picked, picked) if picked else unchanged)


def test_a_failing_folder_pick_is_logged_and_shown(appdir, handler, monkeypatch):
    logged = []
    monkeypatch.setattr(gu.utils, "write_error_log", logged.append)

    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(gu, "select_folder", fail)
    select = handler(
        gui_segments.build_segments_tab, "select_directory_to_state_and_tb"
    )

    with pytest.raises(gr.Error, match="disk"):
        select("segments-audio-dir")

    assert len(logged) == 1


def test_an_extraction_that_found_nothing_is_reported_instead_of_called_a_success(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(gui_segments, "segments", lambda *args, **kwargs: [])

    with pytest.raises(gr.Error) as raised:
        gui_segments._extract_segments(
            str(tmp_path),
            str(tmp_path),
            str(tmp_path),
            0.25,
            1.0,
            100,
            0,
            3.0,
            1,
            "random",
            10,
            progress=None,
        )

    assert raised.value.message == loc.LANGUAGE_LOOKUP["segments-tab-no-segments-error"]


def _extract(audio, results, output=None):
    return gui_segments._extract_segments(
        audio,
        results,
        output,
        0.25,
        1.0,
        100,
        0,
        3.0,
        1,
        "random",
        10,
        progress=None,
    )


@pytest.mark.parametrize(
    ("audio", "results"),
    [("recordings", "May & June"), ("May & June", None)],
    ids=["chosen results folder", "results next to the recordings"],
)
def test_a_results_folder_that_is_gone_is_reported_instead_of_searched(
    monkeypatch, tmp_path, audio, results
):
    def fail(*args, **kwargs):
        raise AssertionError("the extraction started")

    monkeypatch.setattr(gui_segments, "segments", fail)
    (tmp_path / "recordings").mkdir()

    with pytest.raises(gr.Error) as raised:
        _extract(str(tmp_path / audio), results and str(tmp_path / results))

    assert raised.value.message == loc.LANGUAGE_LOOKUP["error-path-not-found"].format(
        path=str(tmp_path / "May & June").replace("&", "&amp;")
    )


@pytest.mark.parametrize(
    ("audio", "results"),
    [("recordings", None), ("gone", "results")],
    ids=["results next to the recordings", "recordings named by the result table"],
)
def test_an_extraction_starts_when_its_results_folder_is_there(
    monkeypatch, tmp_path, audio, results
):
    started = []
    (tmp_path / "recordings").mkdir()
    (tmp_path / "results").mkdir()

    def fake_segments(*args, **kwargs):
        started.append(args)
        return [(str(tmp_path / "a.wav"), True)]

    monkeypatch.setattr(gui_segments, "segments", fake_segments)

    _extract(str(tmp_path / audio), results and str(tmp_path / results))

    assert len(started) == 1


def test_nothing_found_because_the_recordings_are_gone_is_reported_as_such(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(gui_segments, "segments", lambda *args, **kwargs: [])
    (tmp_path / "results").mkdir()

    with pytest.raises(gr.Error) as raised:
        _extract(str(tmp_path / "May & June"), str(tmp_path / "results"))

    assert raised.value.message == loc.LANGUAGE_LOOKUP["error-path-not-found"].format(
        path=str(tmp_path / "May & June").replace("&", "&amp;")
    )


@pytest.mark.parametrize(
    ("skipped", "shown"),
    [
        (os.path.join("audio", "site", "rec.wav"), os.path.join("site", "rec.wav")),
        (os.path.join("elsewhere", "rec.wav"), None),
    ],
    ids=["below the audio folder", "outside of it"],
)
def test_recordings_that_could_not_be_cut_are_listed(
    monkeypatch, tmp_path, skipped, shown
):
    (tmp_path / "audio").mkdir()
    skipped = str(tmp_path / skipped)
    monkeypatch.setattr(
        gui_segments, "segments", lambda *args, **kwargs: [(skipped, False)]
    )

    listed, *_ = _extract(str(tmp_path / "audio"), None)

    assert listed["value"] == [shown or skipped]


@pytest.mark.skipif(sys.platform != "win32", reason="drive letters")
def test_a_recording_on_another_drive_that_could_not_be_cut_is_listed(
    monkeypatch, tmp_path
):
    drive = "E:" if tmp_path.drive.upper() != "E:" else "F:"
    skipped = os.path.join(drive + os.sep, "audio", "rec.wav")
    monkeypatch.setattr(
        gui_segments, "segments", lambda *args, **kwargs: [(skipped, False)]
    )

    listed, *_ = _extract(str(tmp_path), None)

    assert listed["value"] == [skipped]


@pytest.mark.parametrize(
    ("cut", "output"),
    [([True, False], None), ([True], "segments"), ([False], None)],
    ids=["some, next to the recordings", "some, into a folder", "none"],
)
def test_the_end_says_where_segments_are_and_the_review_dialog_starts_there_if_any_cut(
    appdir, dialogs, click, monkeypatch, tmp_path, cut, output
):
    audio = str(tmp_path / "May & June")
    os.mkdir(audio)
    output = output and str(tmp_path / output)

    if output:
        os.mkdir(output)

    monkeypatch.setattr(
        gui_segments,
        "segments",
        lambda *args, **kwargs: [
            (os.path.join(audio, f"{i}.wav"), done) for i, done in enumerate(cut)
        ],
    )
    written_to = output or audio
    line = loc.localize("segments-tab-result-summary").format(
        folder=gu.markdown_path(written_to)
    )

    _, row, text, folder = _extract(audio, None, output)
    click(review.build_review_tab, "review-tab-input-directory-button-label")

    assert (row["visible"], text, folder) == (
        (True, line, written_to) if any(cut) else (False, "", None)
    )
    assert dialogs.opened == [written_to if any(cut) else None]
