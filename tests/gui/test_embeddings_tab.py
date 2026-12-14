import inspect
import os
import re
from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

import birdnet_analyzer.gui.localization as loc  # noqa: E402
from birdnet_analyzer.embeddings import core as embeddings_core  # noqa: E402
from birdnet_analyzer.gui import embeddings as gui_embeddings  # noqa: E402
from birdnet_analyzer.gui import search  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402

DB_SETTINGS = {
    "AUDIO_SPEED": 2.0,
    "BANDPASS_FMIN": 500,
    "BANDPASS_FMAX": 8000,
    "AUDIO_ROOT": "recordings",
}
SELECT_DB_DIRECTORY = "select_directory_and_update_tb"


@pytest.fixture
def embeddings_calls(monkeypatch, made_up_inputs):
    calls = []
    monkeypatch.setattr(
        embeddings_core, "embeddings", lambda *a, **k: calls.append((a, k))
    )
    return calls


def _run(db_directory, fmin=200, fmax=9000, progress=None):
    return gui_embeddings.run_embeddings(
        input_path="recordings",
        db_directory=db_directory,
        overlap=0.5,
        producers_number=3,
        workers_auto=False,
        workers_number=5,
        batch_size=7,
        audio_speed=-2,
        fmin=fmin,
        fmax=fmax,
        file_output=None,
        progress=progress,
    )


def test_the_progress_bar_follows_the_segments_of_the_run(embeddings_calls, tmp_path):
    shown = []

    _run(str(tmp_path / "new_db"), progress=lambda *a, **k: shown.append(a[0]))
    [(_, kwargs)] = embeddings_calls
    kwargs["on_update"](SimpleNamespace(processed_segments=3, total_segments=12))

    assert shown == [(3, 12)]


def test_a_new_database_is_built_with_the_tabs_settings(embeddings_calls, tmp_path):
    db_directory = tmp_path / "new_db"

    _run(str(db_directory))

    assert embeddings_calls == [
        (
            ("recordings", str(db_directory)),
            {
                "overlap": 0.5,
                "n_producers": 3,
                "n_workers": 5,
                "batch_size": 7,
                "audio_speed": 0.5,
                "fmin": 200,
                "fmax": 9000,
                "file_output": None,
                "on_update": None,
            },
        )
    ]
    assert not db_directory.exists()


def _passed_bandpass_and_speed(embeddings_calls):
    [(_, kwargs)] = embeddings_calls
    return kwargs["audio_speed"], kwargs["fmin"], kwargs["fmax"]


def test_a_database_without_settings_gets_the_tabs_settings(
    embeddings_calls, hoplite_database
):
    _run(hoplite_database())

    assert _passed_bandpass_and_speed(embeddings_calls) == (0.5, 200, 9000)


def test_a_leftover_folder_gets_the_tabs_settings(embeddings_calls, hoplite_leftover):
    _run(hoplite_leftover)

    assert _passed_bandpass_and_speed(embeddings_calls) == (0.5, 200, 9000)


def test_an_invalid_bandpass_is_rejected_before_inference(embeddings_calls, tmp_path):
    message = loc.localize("validation-no-valid-frequency")

    with pytest.raises(gr.Error, match=re.escape(message)):
        _run(str(tmp_path / "new_db"), fmin=9000, fmax=200)

    assert embeddings_calls == []


def test_an_existing_database_keeps_its_settings(embeddings_calls, hoplite_database):
    _run(hoplite_database(DB_SETTINGS))

    [(_, kwargs)] = embeddings_calls
    assert kwargs["audio_speed"] == DB_SETTINGS["AUDIO_SPEED"]
    assert kwargs["fmin"] == DB_SETTINGS["BANDPASS_FMIN"]
    assert kwargs["fmax"] == DB_SETTINGS["BANDPASS_FMAX"]
    assert (kwargs["n_producers"], kwargs["n_workers"]) == (3, 5)


@pytest.mark.usefixtures("made_up_inputs")
def test_a_failing_run_is_neither_retried_nor_masked(monkeypatch, hoplite_database):
    raised = []

    def fail(*args, **kwargs):
        raised.append(RuntimeError("inference failed"))
        raise raised[-1]

    monkeypatch.setattr(embeddings_core, "embeddings", fail)

    with pytest.raises(gr.Error, match="inference failed") as excinfo:
        _run(hoplite_database(DB_SETTINGS))

    assert len(raised) == 1
    assert excinfo.value.__cause__ is raised[0]


def test_picking_a_folder_for_a_new_database_leaves_it_empty(
    appdir, handler, monkeypatch, tmp_path
):
    folder = tmp_path / "new_db"
    folder.mkdir()
    dialogs = {"embeddings-db-dir": str(folder)}
    monkeypatch.setattr(gu, "select_folder", lambda state_key: dialogs[state_key])

    kept, shown, model, speed, fmin, fmax, _ = handler(
        gui_embeddings.build_embeddings_tab, SELECT_DB_DIRECTORY
    )("the folder picked before")

    assert (kept, shown) == (str(folder), gr.update(value=str(folder)))
    assert list(folder.iterdir()) == []
    assert model == "BirdNET 3.0"
    assert [u["interactive"] for u in (speed, fmin, fmax)] == [True, True, True]


@pytest.mark.parametrize(
    ("picked", "kept"), [("new", "new"), (None, "old")], ids=["picked", "cancelled"]
)
def test_the_recordings_folder_changes_only_when_one_is_picked(
    appdir, handler, monkeypatch, picked, kept
):
    dialogs = {"embeddings-input-dir": picked}
    monkeypatch.setattr(gu, "select_folder", lambda state_key: dialogs[state_key])
    select = handler(
        gui_embeddings.build_embeddings_tab, "select_directory_to_state_and_tb"
    )

    assert select("old", state_key="embeddings-input-dir") == (kept, kept)


def test_picking_a_leftover_folder_treats_it_as_new_and_leaves_it_as_is(
    appdir, handler, monkeypatch, hoplite_leftover
):
    monkeypatch.setattr(gu, "select_folder", lambda *a, **k: hoplite_leftover)

    _, _, _, speed, fmin, fmax, _ = handler(
        gui_embeddings.build_embeddings_tab, SELECT_DB_DIRECTORY
    )(None)

    assert os.listdir(hoplite_leftover) == ["hoplite.sqlite"]
    assert [u["interactive"] for u in (speed, fmin, fmax)] == [True, True, True]


def test_picking_an_existing_database_shows_and_locks_its_settings(
    appdir, handler, monkeypatch, hoplite_database, hoplite_connections
):
    path = hoplite_database(DB_SETTINGS)
    monkeypatch.setattr(gu, "select_folder", lambda *a, **k: path)
    monkeypatch.setattr(gr, "Info", lambda *a, **k: None)

    _, _, model, speed, fmin, fmax, _ = handler(
        gui_embeddings.build_embeddings_tab, SELECT_DB_DIRECTORY
    )(None)

    assert model == "BirdNET 2.4"
    assert speed == gr.update(value=2.0, interactive=False)
    assert fmin == gr.update(value=500, interactive=False)
    assert fmax == gr.update(value=8000, interactive=False)
    assert hoplite_connections.still_open() == []


def test_a_failing_database_read_is_logged_and_shown(
    appdir, handler, monkeypatch, tmp_path
):
    logged = []
    monkeypatch.setattr(gu.utils, "write_error_log", logged.append)
    monkeypatch.setattr(gu, "select_folder", lambda *a, **k: str(tmp_path))

    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(gui_embeddings, "read_database_settings", fail)

    with pytest.raises(gr.Error, match="disk"):
        handler(gui_embeddings.build_embeddings_tab, SELECT_DB_DIRECTORY)(None)

    assert len(logged) == 1


def test_embedding_lets_birdnet_pick_the_worker_count_by_default(
    appdir, embeddings_calls, tmp_path
):
    with gr.Blocks() as demo:
        gui_embeddings.build_embeddings_tab()

    run = next(
        e
        for e in demo.fns.values()
        if getattr(e.fn, "__name__", None) == "run_embeddings_with_tqdm_tracking"
    )
    names = list(inspect.signature(run.fn).parameters)[: len(run.inputs)]
    inputs = dict(zip(names, run.inputs, strict=True))
    assert isinstance(inputs["workers_auto"], gr.Checkbox)
    assert isinstance(inputs["workers_number"], gr.Number)
    values = {name: component.value for name, component in inputs.items()}
    values.update(input_path="recordings", db_directory=str(tmp_path / "new_db"))

    def start(**overrides):
        run.fn(*[{**values, **overrides}[name] for name in names])
        return embeddings_calls.pop()[1]["n_workers"]

    assert start() is None
    assert start(workers_auto=False, workers_number=5) == 5


@pytest.mark.parametrize(
    ("there", "key"),
    [(False, "error-path-not-found"), (True, "validation-no-audio-files-found")],
    ids=["gone", "without audio"],
)
def test_a_recordings_folder_with_nothing_to_embed_is_reported_instead_of_embedded(
    monkeypatch, tmp_path, there, key
):
    def fail(*args, **kwargs):
        raise AssertionError("the embedding started")

    monkeypatch.setattr(embeddings_core, "embeddings", fail)
    monkeypatch.chdir(tmp_path)

    if there:
        (tmp_path / "recordings").mkdir()
        (tmp_path / "recordings" / "notes.txt").touch()

    with pytest.raises(gr.Error) as raised:
        _run(str(tmp_path / "new_db"))

    assert raised.value.message == loc.LANGUAGE_LOOKUP[key].format(path="recordings")


@pytest.mark.usefixtures("made_up_inputs")
@pytest.mark.parametrize(
    ("skipped", "listed"),
    [
        (["R&D/broken.wav"], "R&amp;D/broken.wav"),
        (
            [f"{i:02}.wav" for i in range(23)],
            ", ".join([*(f"{i:02}.wav" for i in range(20)), "..."]),
        ),
    ],
    ids=["named", "cut short"],
)
def test_files_the_embedding_could_not_read_are_named_in_a_notice_that_stays(
    monkeypatch, tmp_path, skipped, listed
):
    notices = []
    monkeypatch.setattr(
        gr, "Warning", lambda message, **k: notices.append((message, k))
    )
    monkeypatch.setattr(
        embeddings_core,
        "embeddings",
        lambda *a, **k: [
            os.path.join("recordings", *name.split("/")) for name in skipped
        ],
    )

    _run(str(tmp_path / "new_db"))

    header = loc.LANGUAGE_LOOKUP[
        "multi-tab-result-dataframe-column-invalid-file-header"
    ]
    assert notices == [
        (
            f"{header} ({len(skipped)}): {listed.replace('/', os.sep)}",
            {"duration": None},
        )
    ]


@pytest.mark.parametrize(
    "unreadable", [["b.wav"], ["a.wav", "b.wav"]], ids=["one of two", "all"]
)
def test_the_end_says_where_the_database_is_and_search_opens_it_unless_none_was_read(
    appdir, dialogs, click, monkeypatch, tmp_path, unreadable
):
    recordings = tmp_path / "recordings"
    recordings.mkdir()

    for name in ("a.wav", "b.wav"):
        (recordings / name).touch()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gr, "Warning", lambda *a, **k: None)
    monkeypatch.setattr(
        embeddings_core,
        "embeddings",
        lambda *a, **k: [str(recordings / name) for name in unreadable],
    )
    database = str(tmp_path / "new_db")
    os.mkdir(database)
    read_some = len(unreadable) < 2

    *_, row, text, folder = _run(database)
    click(search.build_search_tab, "embeddings-search-db-selection-button-label")

    assert dialogs.opened == [database if read_some else None]
    assert (row["visible"], folder) == (
        (True, database) if read_some else (False, None)
    )
    assert (gu.markdown_path(database) in text) == read_some
