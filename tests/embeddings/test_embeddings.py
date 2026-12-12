import logging
import pathlib
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from birdnet_analyzer.cli import embeddings_parser
from birdnet_analyzer.embeddings.core import create_csv_output, embeddings
from birdnet_analyzer.search.core import open_database, read_database_settings

RECORDING = pathlib.Path("tests/data/embeddings/embeddings-dataset/s1/file01.wav")


def _make_empty_encoding_result():
    mock_result = MagicMock()
    mock_result.segment_duration_s = 3.0
    mock_result.overlap_duration_s = 0.0
    mock_result.n_inputs = 0
    mock_result.max_n_segments = 0
    mock_result.embeddings = np.zeros((0, 0, 1024), dtype=np.float32)
    mock_result.embeddings_masked = np.zeros((0, 0, 1024), dtype=bool)
    mock_result.inputs = np.array([], dtype="<U1")
    mock_result.input_durations = np.array([])
    return mock_result


def _handing_over(result, stop_after: int | None = None):
    """Stands in for the library, which hands each file of ``result`` to the callback
    and returns no segments."""

    def get_embeddings(*args, on_file_complete, **kwargs):
        for i in range(result.n_inputs):
            if i == stop_after:
                raise RuntimeError("stopped")

            on_file_complete(
                SimpleNamespace(
                    inputs=result.inputs[i : i + 1],
                    input_durations=result.input_durations[i : i + 1],
                    embeddings=result.embeddings[i : i + 1],
                    embeddings_masked=result.embeddings_masked[i : i + 1],
                    segment_duration_s=result.segment_duration_s,
                    overlap_duration_s=result.overlap_duration_s,
                )
            )

        return SimpleNamespace(
            inputs=result.inputs, n_inputs=result.n_inputs, unprocessable_inputs=[]
        )

    return get_embeddings


@patch("birdnet_analyzer.embeddings.core.create_csv_output")
@patch("birdnet_analyzer.embeddings.core._check_database_settings")
@patch("birdnet_analyzer.embeddings.core.get_or_create_database")
@patch("birdnet_analyzer.model_utils.get_embeddings")
def test_embeddings_cli_accepts_full_parser_surface(
    mock_get_embeddings: MagicMock,
    mock_get_db: MagicMock,
    mock_check_settings: MagicMock,
    mock_csv_output: MagicMock,
    tmp_path,
):
    mock_get_embeddings.return_value = _make_empty_encoding_result()
    mock_get_db.return_value = MagicMock()
    input_dir = str(tmp_path / "input")
    file_output = str(tmp_path / "embeddings.csv")
    args = embeddings_parser().parse_args(
        [
            "--input",
            input_dir,
            "-db",
            str(tmp_path / "database"),
            "--overlap",
            "0.5",
            "--audio_speed",
            "1.1",
            "--fmin",
            "100",
            "--fmax",
            "10000",
            "-b",
            "4",
            "--n_workers",
            "2",
            "--n_producers",
            "3",
            "--birdnet",
            "2.4",
            "--file_output",
            file_output,
        ]
    )

    embeddings(**vars(args))

    mock_get_embeddings.assert_called_once()
    call_args, call_kwargs = mock_get_embeddings.call_args
    assert call_args[0] == input_dir
    assert call_kwargs["version"] == "2.4"
    assert call_kwargs["batch_size"] == 4
    assert call_kwargs["overlap_duration_s"] == 0.5
    assert call_kwargs["bandpass_fmin"] == 100
    assert call_kwargs["bandpass_fmax"] == 10000
    assert call_kwargs["speed"] == 1.1
    assert call_kwargs["n_workers"] == 2
    assert call_kwargs["n_producers"] == 3
    assert call_kwargs["keep_result"] is False
    assert mock_csv_output.called


@pytest.mark.parametrize(
    ("speed", "overlap", "offsets"),
    [
        (1.0, 0.0, [[0.0, 3.0], [3.0, 5.0]]),
        (2.0, 1.0, [[0.0, 5.0], [4.0, 5.0]]),
        (0.5, 1.0, [[0.0, 1.5], [1.0, 2.5], [2.0, 3.5]]),
    ],
)
@patch("birdnet_analyzer.embeddings.core._ensure_recording")
@patch("birdnet_analyzer.embeddings.core._ensure_deployment")
@patch("birdnet_analyzer.embeddings.core._check_database_settings")
@patch("birdnet_analyzer.embeddings.core.get_or_create_database")
@patch("birdnet_analyzer.model_utils.get_embeddings")
def test_embeddings_are_stored_at_their_place_in_the_recording_at_any_speed(
    mock_get_embeddings: MagicMock,
    mock_get_db: MagicMock,
    mock_check_settings: MagicMock,
    mock_ensure_deployment: MagicMock,
    mock_ensure_recording: MagicMock,
    tmp_path,
    speed,
    overlap,
    offsets,
):
    audio_input = str(tmp_path)
    example_wav = str(tmp_path / "example.wav")

    mock_result = MagicMock()
    mock_result.segment_duration_s = 3.0
    mock_result.overlap_duration_s = overlap
    mock_result.n_inputs = 1
    mock_result.max_n_segments = 3
    mock_result.embeddings = np.array(
        [[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]], dtype=np.float32
    )
    mock_result.embeddings_masked = np.zeros((1, 3, 1), dtype=bool)
    mock_result.inputs = np.array([example_wav])
    mock_result.input_durations = np.array([5.0])
    mock_get_embeddings.side_effect = _handing_over(mock_result)

    mock_db = MagicMock()
    mock_db.count_embeddings.return_value = 0
    mock_get_db.return_value = mock_db
    mock_ensure_deployment.return_value = 10
    mock_ensure_recording.return_value = 20

    embeddings(
        audio_input=audio_input,
        database=str(tmp_path / "test.sqlite"),
        overlap=overlap,
        audio_speed=speed,
    )

    expected_fpath = str(
        pathlib.Path(example_wav).relative_to(pathlib.Path(audio_input).parent)
    )
    mock_ensure_recording.assert_called_once_with(mock_db, expected_fpath, 10)
    mock_db.insert_windows_batch.assert_called_once()

    call_kwargs = mock_db.insert_windows_batch.call_args.kwargs
    windows_batch = call_kwargs["windows_batch"]
    embeddings_batch = call_kwargs["embeddings_batch"]

    assert windows_batch == [{"recording_id": 20, "offsets": o} for o in offsets]
    assert embeddings_batch.shape == (len(offsets), 4)
    np.testing.assert_array_equal(
        embeddings_batch[0], np.array([1, 2, 3, 4], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        embeddings_batch[1], np.array([5, 6, 7, 8], dtype=np.float32)
    )


def test_embeddings_cli_requires_input(capsys):
    with pytest.raises(SystemExit) as exc:
        embeddings_parser().parse_args(["-db", "x"])

    assert exc.value.code == 2
    assert "the following arguments are required: -i/--input" in capsys.readouterr().err


def test_a_settings_mismatch_fails_before_inference_and_closes_the_database(
    hoplite_database, hoplite_connections, monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils

    path = hoplite_database(
        {"AUDIO_SPEED": 2.0, "BANDPASS_FMIN": 0, "BANDPASS_FMAX": 15000}
    )
    monkeypatch.setattr(
        model_utils, "get_embeddings", lambda *a, **k: pytest.fail("inference ran")
    )

    with pytest.raises(ValueError, match="do not match"):
        embeddings(str(tmp_path / "recordings"), path)

    assert hoplite_connections.still_open() == []


@pytest.mark.skipif(sys.platform != "win32", reason="Case tells folders apart.")
def test_a_folder_spelled_in_another_case_is_still_the_databases_folder(
    monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils

    monkeypatch.setattr(
        model_utils, "get_embeddings", lambda *a, **k: _make_empty_encoding_result()
    )
    recordings = str(tmp_path / "recordings")
    database = str(tmp_path / "db")
    embeddings(recordings, database)

    embeddings(recordings.swapcase(), database)

    assert read_database_settings(database)["AUDIO_ROOT"] == str(tmp_path)


def test_naming_another_model_than_the_databases_fails_before_inference(
    hoplite_database, monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils

    path = hoplite_database(
        {
            "AUDIO_SPEED": 1.0,
            "BANDPASS_FMIN": 0,
            "BANDPASS_FMAX": 15000,
            "MODEL_VERSION": "3.0",
        }
    )
    monkeypatch.setattr(
        model_utils, "get_embeddings", lambda *a, **k: pytest.fail("inference ran")
    )

    with pytest.raises(ValueError, match=r"holds BirdNET 3\.0 embeddings"):
        embeddings(str(tmp_path / "recordings"), path, birdnet="2.4")


def test_a_failing_csv_export_closes_the_database(
    hoplite_database, hoplite_connections, tmp_path
):
    with pytest.raises((IsADirectoryError, PermissionError)):
        create_csv_output(str(tmp_path), hoplite_database())

    assert hoplite_connections.still_open() == []


def test_exporting_a_missing_database_creates_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_csv_output(str(tmp_path / "out.csv"), str(tmp_path / "typo"))

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("as_method", [True, False], ids=["method", "property"])
@patch("birdnet_analyzer.embeddings.core._ensure_recording", return_value=20)
@patch("birdnet_analyzer.embeddings.core._ensure_deployment", return_value=10)
@patch("birdnet_analyzer.embeddings.core._check_database_settings")
@patch("birdnet_analyzer.embeddings.core.get_or_create_database")
@patch("birdnet_analyzer.model_utils.get_embeddings")
def test_embeddings_name_and_return_the_files_they_could_not_read(
    mock_get_embeddings: MagicMock,
    mock_get_db: MagicMock,
    mock_check_settings: MagicMock,
    mock_ensure_deployment: MagicMock,
    mock_ensure_recording: MagicMock,
    tmp_path,
    caplog,
    as_method,
):
    good, broken = str(tmp_path / "good.wav"), str(tmp_path / "broken.wav")
    result = _make_empty_encoding_result()
    result.n_inputs = 2
    result.inputs = np.array([good, broken])
    result.input_durations = np.array([0.0, 0.0])
    skipped = np.array([1])
    result.unprocessable_inputs = (
        MagicMock(return_value=skipped) if as_method else skipped
    )
    mock_get_embeddings.return_value = result

    with caplog.at_level(logging.WARNING, logger="birdnet_analyzer"):
        skipped = embeddings(audio_input=str(tmp_path), database=str(tmp_path / "db"))

    assert skipped == [broken]
    assert [r.getMessage() for r in caplog.records] == [
        f"1 of 2 audio files could not be read and were skipped:\n  {broken}"
    ]


def test_adding_a_recording_again_stores_only_the_segments_that_are_new(
    monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils

    result = _make_empty_encoding_result()
    result.n_inputs = 1
    result.inputs = np.array([str(tmp_path / "recordings" / "a.wav")])
    result.input_durations = np.array([6.0])
    monkeypatch.setattr(model_utils, "get_embeddings", _handing_over(result))
    vectors = np.eye(1280, dtype=np.float32)
    database = str(tmp_path / "db")

    for overlap, rows in ((0.0, [0, 2]), (1.5, [0, 1, 2, 3])):
        result.overlap_duration_s = overlap
        result.max_n_segments = len(rows)
        result.embeddings = vectors[rows][None]
        result.embeddings_masked = np.zeros((1, len(rows), 1), dtype=bool)
        embeddings(str(tmp_path / "recordings"), database, overlap=overlap)

    with open_database(database) as db:
        stored = sorted(
            (*db.get_window(w).offsets, int(db.get_embedding(w).argmax()))
            for w in db.match_window_ids()
        )

    assert stored == [(0.0, 3.0, 0), (1.5, 4.5, 1), (3.0, 6.0, 2), (4.5, 6.0, 3)]


def _two_recordings_of_two_segments(tmp_path, names="ab"):
    result = _make_empty_encoding_result()
    result.n_inputs = 2
    result.inputs = np.array([str(tmp_path / "recordings" / f"{n}.wav") for n in names])
    result.input_durations = np.full(2, 6.0)
    result.embeddings = np.random.default_rng(0).random((2, 2, 1280), dtype=np.float32)
    result.embeddings_masked = np.zeros((2, 2, 1), dtype=bool)
    return result


def test_a_recording_stored_with_a_rounded_length_gets_no_second_last_segment(
    monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils

    result = _two_recordings_of_two_segments(tmp_path)
    monkeypatch.setattr(model_utils, "get_embeddings", _handing_over(result))
    database = str(tmp_path / "db")

    for length in (float(np.float16(5.98)), 5.98):
        result.input_durations = np.full(2, length)
        embeddings(str(tmp_path / "recordings"), database)

    assert _count_embeddings(database) == 4


def test_segments_a_failed_save_left_without_embedding_are_stored_by_the_next_run(
    monkeypatch, tmp_path
):
    from usearch.index import Index

    from birdnet_analyzer import model_utils
    from birdnet_analyzer.index_paths import reach_any_path

    monkeypatch.setattr(
        model_utils,
        "get_embeddings",
        _handing_over(_two_recordings_of_two_segments(tmp_path)),
    )
    database = str(tmp_path / "db")
    reach_any_path()
    save = Index.save

    def save_that_fails_once_there_are_embeddings(index, *args, **kwargs):
        if len(index):
            raise RuntimeError("Permission denied")

        return save(index, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Index, "save", save_that_fails_once_there_are_embeddings)

        with pytest.raises(RuntimeError, match="Permission denied"):
            embeddings(str(tmp_path / "recordings"), database)

    embeddings(str(tmp_path / "recordings"), database)

    assert _count_embeddings(database) == 4


def test_a_database_is_written_less_often_the_larger_it_gets(monkeypatch, tmp_path):
    from perch_hoplite.db.sqlite_usearch_impl import SQLiteUSearchDB

    from birdnet_analyzer import model_utils
    from birdnet_analyzer.embeddings import core

    n_files = 60
    result = _make_empty_encoding_result()
    result.n_inputs = n_files
    result.inputs = np.array(
        [str(tmp_path / "recordings" / f"{i:02d}.wav") for i in range(n_files)]
    )
    result.input_durations = np.full(n_files, 6.0)
    result.max_n_segments = 2
    result.embeddings = np.random.default_rng(0).random(
        (n_files, 2, 1280), dtype=np.float32
    )
    result.embeddings_masked = np.zeros((n_files, 2, 1), dtype=bool)
    monkeypatch.setattr(model_utils, "get_embeddings", _handing_over(result))
    monkeypatch.setattr(core, "COMMIT_BS_SIZE", 2)
    windows_written = []
    commit = SQLiteUSearchDB.commit

    def counting_commit(db):
        windows_written.append(db.count_embeddings())
        commit(db)

    monkeypatch.setattr(SQLiteUSearchDB, "commit", counting_commit)

    embeddings(str(tmp_path / "recordings"), str(tmp_path / "db"))

    assert windows_written[-1] == 2 * n_files
    assert any(0 < n < 2 * n_files for n in windows_written)
    assert sum(windows_written) < 6 * windows_written[-1]


def _count_embeddings(database: str) -> int:
    with open_database(database) as db:
        return db.count_embeddings()


def test_a_run_that_stops_keeps_the_recordings_it_finished(
    hoplite_connections, monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils

    result = _two_recordings_of_two_segments(tmp_path)
    monkeypatch.setattr(
        model_utils, "get_embeddings", _handing_over(result, stop_after=1)
    )
    database = str(tmp_path / "db")

    with pytest.raises(RuntimeError, match="stopped"):
        embeddings(str(tmp_path / "recordings"), database)

    assert hoplite_connections.still_open() == []
    assert _count_embeddings(database) == 2


def test_the_csv_export_is_sorted_by_recording_and_start_whatever_was_stored_first(
    monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils

    result = _two_recordings_of_two_segments(tmp_path, names="ba")
    result.embeddings = np.random.default_rng(0).random((2, 4, 1280), dtype=np.float32)
    result.embeddings_masked = np.zeros((2, 4, 1), dtype=bool)
    monkeypatch.setattr(model_utils, "get_embeddings", _handing_over(result))
    recordings, database = str(tmp_path / "recordings"), str(tmp_path / "db")
    csv = tmp_path / "embeddings.csv"

    for overlap in (0.0, 1.5):
        result.overlap_duration_s = overlap
        embeddings(recordings, database, overlap=overlap, file_output=str(csv))

    rows = [line.split(",")[:3] for line in csv.read_text().splitlines()[1:]]
    segments = [("0.0", "3.0"), ("1.5", "4.5"), ("3.0", "6.0"), ("4.5", "6.0")]
    assert [(pathlib.Path(f).as_posix(), s, e) for f, s, e in rows] == [
        (f"recordings/{name}.wav", *segment) for name in "ab" for segment in segments
    ]


@pytest.mark.parametrize(
    "folder", ["recordings", "recordings/", "nested/../recordings"]
)
def test_a_folder_named_from_the_working_directory_is_embedded_like_its_full_path(
    folder, tmp_path, monkeypatch
):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    (tmp_path / "nested").mkdir()
    shutil.copy(RECORDING, recordings)
    database = str(tmp_path / "db")
    monkeypatch.chdir(tmp_path)

    embeddings(folder, database, n_workers=1)

    n_embeddings = _count_embeddings(database)
    assert n_embeddings > 0
    assert read_database_settings(database)["AUDIO_ROOT"] == str(tmp_path)

    embeddings(str(recordings), database, n_workers=1)

    assert _count_embeddings(database) == n_embeddings
