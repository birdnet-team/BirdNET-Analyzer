import hashlib
import importlib
import logging
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from birdnet_analyzer.analyze.core import analyze
from birdnet_analyzer.analyze.resume import JOURNAL_DIRNAME, ResumeJournal

RESULT_COLUMNS = ["input", "start_time", "end_time", "species_name", "confidence"]


class FakeResult:
    def __init__(self, files, rows, invalid_indices=()):
        self.inputs = np.array([str(f) for f in files])
        self.unprocessable_inputs = list(invalid_indices)
        self._rows = rows
        self.hop_duration_s = 3.0
        self.model_fmin = 0
        self.model_fmax = 15000
        self.model_path = "fake_model.tflite"
        self.model_sr = 48000
        self.segment_duration_s = 3.0

    def get_unprocessed_files(self):
        return {Path(self.inputs[i]) for i in self.unprocessable_inputs}

    def to_dataframe(self):
        df = pd.DataFrame(self._rows, columns=RESULT_COLUMNS)

        if not df.empty:
            # The library uses float16 for these columns.
            for col in ("start_time", "end_time", "confidence"):
                df[col] = df[col].astype("float16")

        return df


def detection_rows(file):
    name = Path(file).stem
    return [
        (str(file), 0.0, 3.0, f"Sci{name}_Common{name}", 0.8),
        (str(file), 3.0, 6.0, f"Sci{name}_Common{name}", 0.6),
    ]


def make_fake_run_inference(crash_after=None, invalid_files=(), silent_files=()):
    calls = []

    def fake_run_inference(path, on_file_complete=None, keep_result=True, **kwargs):
        files = sorted(Path(p) for p in path) if not isinstance(path, str) else []
        calls.append(files)
        all_rows = []

        for i, file in enumerate(files):
            invalid = file in set(invalid_files)
            silent = invalid or file in set(silent_files)
            rows = [] if silent else detection_rows(file)
            all_rows.extend(rows)

            if on_file_complete is not None:
                on_file_complete(
                    FakeResult([file], rows, invalid_indices=[0] if invalid else [])
                )

            if crash_after is not None and i + 1 >= crash_after:
                raise RuntimeError("simulated crash")

        return FakeResult(files, all_rows if keep_result else [])

    return fake_run_inference, calls


@pytest.fixture
def env(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()

    audio = np.zeros(4800, dtype=np.float32)
    files = []

    for i in range(4):
        file = input_dir / f"rec_{i}.wav"
        sf.write(file, audio, 48000)
        files.append(file.absolute())

    return {"input_dir": input_dir, "output_dir": output_dir, "files": files}


def run_analyze(env, **kwargs):
    return analyze(str(env["input_dir"]), str(env["output_dir"]), rtype="csv", **kwargs)


def read_combined_csv(env):
    return pd.read_csv(env["output_dir"] / "BirdNET_CombinedTable.csv")


def interrupted_after(env, n_files, **settings):
    fake, calls = make_fake_run_inference(crash_after=n_files)

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises(RuntimeError, match="simulated crash"),
    ):
        run_analyze(env, **settings)

    return calls[0]


def interrupted_by_3_0_0(env, n_files, **settings):
    """What 3.0.0 left after ``n_files`` audio files: a file for each result."""
    audio_input = os.path.normcase(os.path.normpath(os.path.abspath(env["input_dir"])))
    ResumeJournal.open(
        env["output_dir"],
        {**_DEFAULT_PARAMS_OF_3_0_0, **settings, "audio_input": audio_input},
        n_files_total=len(env["files"]),
    )
    results = env["output_dir"] / JOURNAL_DIRNAME / "results"
    results.mkdir(exist_ok=True)
    stored = []

    for file in env["files"][:n_files]:
        stat = os.stat(file)
        path = os.path.normcase(os.path.normpath(file))
        identity = f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}"
        key = hashlib.sha1(identity.encode()).hexdigest()[:24]
        stored.append(results / f"{key}.parquet")
        pd.DataFrame(detection_rows(file), columns=RESULT_COLUMNS).astype(
            dict.fromkeys(("start_time", "end_time", "confidence"), "float32")
        ).to_parquet(stored[-1], index=False)

    return stored


def journal_files_opened_with(monkeypatch, mode, opened):
    """Has the journal open its files of ``mode`` through ``opened``."""
    resume = importlib.import_module("birdnet_analyzer.analyze.resume")

    def open_as(path, as_mode="r", **kwargs):
        return (opened if as_mode == mode else open)(path, as_mode, **kwargs)

    monkeypatch.setattr(resume, "open", open_as, raising=False)


def test_journal_persistence_and_inspect(env):
    files = env["files"]
    params = {"min_conf": 0.25, "model": "birdnet"}
    journal = ResumeJournal.open(env["output_dir"], params, n_files_total=4)

    journal.on_file_complete(FakeResult([files[0]], detection_rows(files[0])))
    journal.on_file_complete(FakeResult([files[1]], [], invalid_indices=[0]))

    assert journal.completed_subset(files) == {files[0], files[1]}
    assert journal.invalid_subset(files) == {files[1]}

    progress = ResumeJournal.inspect(env["output_dir"])
    assert progress is not None
    assert progress.n_completed == 2
    assert progress.n_files_total == 4

    journal = ResumeJournal.open(env["output_dir"], params, n_files_total=4)
    assert journal.completed_subset(files) == {files[0], files[1]}
    assert journal.metadata() is not None

    journal = ResumeJournal.open(
        env["output_dir"], {**params, "min_conf": 0.5}, n_files_total=4
    )
    assert journal.completed_subset(files) == set()

    journal.on_file_complete(FakeResult([files[2]], detection_rows(files[2])))
    journal.finalize()
    assert not (env["output_dir"] / JOURNAL_DIRNAME).exists()
    assert ResumeJournal.inspect(env["output_dir"]) is None


def test_changed_file_is_not_treated_as_completed(env):
    files = env["files"]
    journal = ResumeJournal.open(env["output_dir"], {"p": 1}, n_files_total=4)

    journal.on_file_complete(FakeResult([files[0]], detection_rows(files[0])))
    assert journal.completed_subset(files) == {files[0]}

    sf.write(files[0], np.zeros(9600, dtype=np.float32), 48000)
    journal = ResumeJournal.open(env["output_dir"], {"p": 1}, n_files_total=4)

    assert journal.completed_subset(files) == set()


def test_a_file_that_changes_during_the_analysis_keeps_its_detections(env):
    changing = env["files"][1]
    fake, _ = make_fake_run_inference()

    def changing_during_the_run(path, on_file_complete=None, **kwargs):
        def on_complete(result):
            on_file_complete(result)

            if Path(result.inputs[0]) == changing:
                sf.write(changing, np.zeros(9600, dtype=np.float32), 48000)

        return fake(path, on_file_complete=on_complete, **kwargs)

    with patch("birdnet_analyzer.model_utils.run_inference", changing_during_the_run):
        run_analyze(env)

    assert set(read_combined_csv(env)["File"]) == {str(f) for f in env["files"]}


def test_stored_detections_come_in_pieces_of_whole_files(env):
    files = env["files"]
    journal = ResumeJournal.open(env["output_dir"], {"p": 1}, n_files_total=4)

    for file in files:
        rows = [] if file == files[1] else detection_rows(file)
        journal.on_file_complete(FakeResult([file], rows))

    pieces = [(len(df), piece) for df, piece in journal.detections(files, 3)]

    assert pieces == [(4, files[:3]), (2, files[3:])]


@pytest.mark.parametrize("merge_consecutive", [1, 2])
def test_result_files_written_in_pieces_equal_those_written_at_once(
    env, monkeypatch, merge_consecutive
):
    import importlib
    from typing import get_args

    import pyarrow.parquet as pq

    import birdnet_analyzer.config as cfg

    core = importlib.import_module("birdnet_analyzer.analyze.core")
    rtypes = list(get_args(cfg.RESULT_TYPES))
    outputs = {}

    for rows_per_piece in (1, 1000):
        monkeypatch.setattr(core, "_ROWS_PER_PIECE", rows_per_piece)
        outputs[rows_per_piece] = env["output_dir"] / str(rows_per_piece)
        fake, _ = make_fake_run_inference(silent_files=[env["files"][2]])

        with patch("birdnet_analyzer.model_utils.run_inference", fake):
            analyze(
                str(env["input_dir"]),
                str(outputs[rows_per_piece]),
                rtype=rtypes,
                merge_consecutive=merge_consecutive,
            )

    names = sorted(p.name for p in outputs[1000].iterdir())
    assert sorted(p.name for p in outputs[1].iterdir()) == names
    assert len(names) == len(rtypes)

    for name in names:
        if name.endswith(".parquet"):
            pd.testing.assert_frame_equal(
                pd.read_parquet(outputs[1] / name),
                pd.read_parquet(outputs[1000] / name),
            )
            assert [
                pq.ParquetFile(outputs[n] / name).num_row_groups for n in (1, 1000)
            ] == [3, 1]
        else:
            assert (outputs[1] / name).read_bytes() == (
                outputs[1000] / name
            ).read_bytes(), name

    table = pd.read_csv(outputs[1] / cfg.OUTPUT_RAVEN_FILENAME, sep="\t")
    assert table["Selection"].tolist() == list(range(1, 6 // merge_consecutive + 1))
    assert (table["Begin Time (s)"] - table["File Offset (s)"]).round(
        6
    ).unique().tolist() == [0.0, 0.1, 0.3]


@pytest.mark.parametrize(
    ("rtype", "split_tables", "reports"),
    [
        ("table", False, [(1, 4), (2, 4), (3, 4), (4, 4)]),
        ("parquet", True, [(1, 4), (2, 4), (3, 4), (4, 4)]),
        ("parquet", False, [(2, 4), (4, 4)]),
    ],
)
def test_writing_the_result_files_reports_progress_and_what_was_written(
    env, monkeypatch, rtype, split_tables, reports
):
    import importlib

    core = importlib.import_module("birdnet_analyzer.analyze.core")
    monkeypatch.setattr(core, "_ROWS_PER_PIECE", 4)
    monkeypatch.setattr(core, "_FILES_PER_PIECE", 1)
    fake, _ = make_fake_run_inference()
    seen = []
    finished = []

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        analyze(
            str(env["input_dir"]),
            str(env["output_dir"]),
            rtype=rtype,
            split_tables=split_tables,
            merge_consecutive=2,
            on_write=lambda *report: seen.append(report),
            on_finish=finished.append,
        )

    assert seen == reports
    assert finished == [core.WrittenResults(4, 4, 4, str(env["output_dir"]))]


def test_merged_detections_keep_the_order_of_the_inputs(env):
    folder = env["input_dir"] / "rec_1"
    folder.mkdir()
    sf.write(folder / "x.wav", np.zeros(4800, dtype=np.float32), 48000)
    fake, calls = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        run_analyze(env, merge_consecutive=2)

    assert [f.name for f in calls[0]] == [
        "rec_0.wav",
        "x.wav",
        "rec_1.wav",
        "rec_2.wav",
        "rec_3.wav",
    ]
    assert read_combined_csv(env)["File"].tolist() == [str(f) for f in calls[0]]


def test_an_analysis_stops_when_a_result_cannot_be_stored(env, monkeypatch):
    def on_a_full_disk(*args, **kwargs):
        file = MagicMock(wraps=open(*args, **kwargs))  # noqa: SIM115
        file.write.side_effect = OSError("disk full")
        return file

    journal_files_opened_with(monkeypatch, "ab", on_a_full_disk)
    fake, _ = make_fake_run_inference()

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises(RuntimeError, match=r"rec_0\.wav could not be stored.*disk full"),
    ):
        run_analyze(env)

    assert not (env["output_dir"] / "BirdNET_CombinedTable.csv").exists()


def test_an_analysis_stops_when_the_stored_results_cannot_be_read(env, monkeypatch):
    interrupted_after(env, 2)

    def held_by_another_program(path, *_, **__):
        raise PermissionError(13, "Permission denied", str(path))

    journal_files_opened_with(monkeypatch, "rb", held_by_another_program)
    fake, calls = make_fake_run_inference()

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises(PermissionError),
    ):
        run_analyze(env)

    assert calls == []
    assert ResumeJournal.inspect(env["output_dir"]) is None


def _with_a_zeroed_footer(content: bytes) -> bytes:
    footer = int.from_bytes(content[-8:-4], "little")
    return content[: -8 - footer] + bytes(footer) + content[-8:]


def _with_a_column_name_that_is_no_text(content: bytes) -> bytes:
    footer = int.from_bytes(content[-8:-4], "little")
    name = content.index(b"species_name", len(content) - 8 - footer)
    return content[:name] + b"\xff\xfe" + content[name + 2 :]


def _with_another_species_in_the_first_result(content: bytes) -> bytes:
    return content.replace(b"Scirec_0", b"Otherc_0", 1)


@pytest.mark.parametrize(
    ("stored_by_3_0_0", "damage", "runs_needed"),
    [
        (True, lambda _: b"", 1),
        (True, lambda _: b"not a parquet file", 2),
        (True, _with_a_zeroed_footer, 2),
        (True, _with_a_column_name_that_is_no_text, 2),
        (False, _with_another_species_in_the_first_result, 2),
    ],
    ids=[
        "of 3.0.0, empty",
        "of 3.0.0, no parquet file",
        "of 3.0.0, zeroed footer",
        "of 3.0.0, column name that is no text",
        "another species in a result",
    ],
)
def test_a_damaged_stored_result_is_analysed_again(
    env, stored_by_3_0_0, damage, runs_needed
):
    if stored_by_3_0_0:
        damaged = interrupted_by_3_0_0(env, 2)[0]
    else:
        interrupted_after(env, 2)
        (damaged,) = (env["output_dir"] / JOURNAL_DIRNAME).glob("results-*")

    damaged.write_bytes(damage(damaged.read_bytes()))
    analysed_again = []

    for run in range(1, runs_needed + 1):
        fake, calls = make_fake_run_inference()

        with patch("birdnet_analyzer.model_utils.run_inference", fake):
            if run < runs_needed:
                with pytest.raises(RuntimeError, match="missing or damaged"):
                    run_analyze(env)

                assert [p.name for p in env["output_dir"].iterdir()] == [
                    JOURNAL_DIRNAME
                ]
            else:
                run_analyze(env)

        analysed_again += calls[0]

    assert len(analysed_again) == 3
    assert read_combined_csv(env)["File"].value_counts().to_dict() == {
        str(f): 2 for f in env["files"]
    }


@pytest.mark.parametrize(
    ("after_the_crash", "results_kept"),
    [(lambda content: content[:-10], 1), (lambda content: content + bytes(1000), 2)],
    ids=["last result cut off", "zeros after the last result"],
)
def test_a_result_stored_after_what_a_crash_left_behind_is_found(
    env, after_the_crash, results_kept
):
    interrupted_after(env, 2)
    (pack,) = (env["output_dir"] / JOURNAL_DIRNAME).glob("results-*")
    pack.write_bytes(after_the_crash(pack.read_bytes()))

    assert ResumeJournal.inspect(env["output_dir"]).n_completed == results_kept
    assert set(interrupted_after(env, 1)) == set(env["files"][results_kept:])

    fake, calls = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        run_analyze(env)

    assert set(calls[0]) == set(env["files"][results_kept + 1 :])
    assert len(read_combined_csv(env)) == 8


@pytest.mark.parametrize(
    ("failing", "error"),
    [
        ("the inference", "simulated crash"),
        ("a stored result", "missing or damaged"),
        ("writing the result file", "disk full"),
    ],
)
def test_the_journal_of_a_failed_analysis_can_be_removed_at_once(
    env, monkeypatch, failing, error
):
    journal = env["output_dir"] / JOURNAL_DIRNAME

    if failing == "a stored result":
        interrupted_after(env, 2)
        (pack,) = journal.glob("results-*")
        pack.write_bytes(_with_another_species_in_the_first_result(pack.read_bytes()))
    elif failing == "writing the result file":
        monkeypatch.setattr(
            pd.DataFrame, "to_csv", MagicMock(side_effect=OSError("disk full"))
        )

    fake, _ = make_fake_run_inference(
        crash_after=2 if failing == "the inference" else None
    )

    # The failure keeps the journal object of the analysis alive.
    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises((RuntimeError, OSError), match=error) as failure,
    ):
        run_analyze(env)

    shutil.rmtree(journal)
    assert failure.traceback


def test_a_result_that_arrives_after_the_storing_ended_is_left_out(env):
    files = env["files"]
    journal = ResumeJournal.open(env["output_dir"], {"p": 1}, n_files_total=4)

    journal.on_file_complete(FakeResult([files[0]], detection_rows(files[0])))
    journal.close()
    journal.on_file_complete(FakeResult([files[1]], detection_rows(files[1])))

    journal = ResumeJournal.open(env["output_dir"], {"p": 1}, n_files_total=4)
    assert journal.completed_subset(files) == {files[0]}


def test_stored_results_are_kept_when_reading_them_runs_out_of_memory(env):
    fake, _ = make_fake_run_inference()

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        patch("pyarrow.parquet.ParquetFile", side_effect=MemoryError),
        pytest.raises(MemoryError),
    ):
        run_analyze(env)

    assert ResumeJournal.inspect(env["output_dir"]).n_completed == 4


def test_an_analysis_continues_with_results_stored_under_another_pandas(env):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def as_the_other_pandas(df, target, **_):
        table = pa.Table.from_pandas(df, preserve_index=False)
        # pandas 2 stores text as string, pandas 3 as large_string.
        other = {pa.string(): pa.large_string(), pa.large_string(): pa.string()}
        fields = [f.with_type(other.get(f.type, f.type)) for f in table.schema]
        pq.write_table(
            table.cast(pa.schema(fields, metadata=table.schema.metadata)), target
        )

    with patch.object(pd.DataFrame, "to_parquet", as_the_other_pandas):
        interrupted_after(env, 2)

    fake, calls = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        run_analyze(env)

    assert len(calls[0]) == 2
    assert len(read_combined_csv(env)) == 8


def test_an_analysis_waits_for_a_file_another_program_holds_for_a_moment(
    env, monkeypatch
):
    replace = os.replace
    held = set()

    def replace_when_free(source, target):
        if str(source) not in held:
            held.add(str(source))
            raise PermissionError(13, "Permission denied", str(source))

        replace(source, target)

    monkeypatch.setattr(os, "replace", replace_when_free)
    monkeypatch.setattr("time.sleep", lambda _: None)
    fake, _ = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        run_analyze(env)

    assert held
    assert len(read_combined_csv(env)) == 8


@pytest.mark.parametrize(
    ("bytes_per_pack", "journal_files"),
    [(None, 2), (1, 3)],
    ids=["results in one file", "a file per result"],
)
def test_analyze_resumes_after_crash(
    env, caplog, monkeypatch, bytes_per_pack, journal_files
):
    if bytes_per_pack:
        resume = importlib.import_module("birdnet_analyzer.analyze.resume")
        monkeypatch.setattr(resume, "_PACK_BYTES", bytes_per_pack)

    interrupted_after(env, 2)

    journal_dir = env["output_dir"] / JOURNAL_DIRNAME
    assert len([p for p in journal_dir.rglob("*") if p.is_file()]) == journal_files
    assert ResumeJournal.inspect(env["output_dir"]).n_completed == 2

    fake, calls = make_fake_run_inference()

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        caplog.at_level(logging.INFO, logger="birdnet_analyzer"),
    ):
        run_analyze(env)

    assert len(calls) == 1
    assert set(calls[0]) == set(env["files"][2:])
    assert caplog.messages == [
        f"Continuing the analysis in {env['output_dir']}: 2 of 4 audio files were "
        "analyzed before and are skipped.",
        f"8 detections in 4 audio files, saved in {env['output_dir']}",
    ]

    df = read_combined_csv(env)
    assert set(df["File"]) == {str(f) for f in env["files"]}
    assert len(df) == 8
    assert not journal_dir.exists(), "journal must be removed after success"


def test_analyze_all_files_already_completed(env):
    fake, _ = make_fake_run_inference(crash_after=4)

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises(RuntimeError, match="simulated crash"),
    ):
        run_analyze(env)

    assert ResumeJournal.inspect(env["output_dir"]).n_completed == 4

    def must_not_run(*args, **kwargs):
        raise AssertionError("run_inference must not be called")

    with patch("birdnet_analyzer.model_utils.run_inference", must_not_run):
        result = run_analyze(env)

    assert result is None
    df = read_combined_csv(env)
    assert set(df["File"]) == {str(f) for f in env["files"]}
    assert not (env["output_dir"] / JOURNAL_DIRNAME).exists()


@pytest.mark.parametrize(
    ("before", "after", "started_over"),
    [
        ({"min_conf": 0.25}, {"min_conf": 0.5}, True),
        (
            {"species_min_conf": {"Turdus merula": 0.5}},
            {"species_min_conf": {"Turdus merula": 0.7}},
            True,
        ),
        ({"batch_size": 1}, {"batch_size": 16}, False),
        ({"overlap": 0}, {"overlap": 0.0}, False),
        ({"device": "GPU"}, {}, True),
        (
            {"device": "GPU", "batch_size": 16},
            {"device": "GPU", "batch_size": 64},
            True,
        ),
    ],
    ids=[
        "min_conf",
        "species_min_conf",
        "batch size on the CPU",
        "the same overlap as another type of number",
        "device",
        "batch size on a GPU",
    ],
)
def test_only_settings_that_change_the_scores_invalidate_resume_state(
    env, monkeypatch, before, after, started_over
):
    import onnxruntime

    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    fake, _ = make_fake_run_inference(crash_after=2)

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises(RuntimeError, match="simulated crash"),
    ):
        run_analyze(env, **before)

    fake, calls = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        run_analyze(env, **after)

    assert len(calls[0]) == (4 if started_over else 2)
    assert not (env["output_dir"] / JOURNAL_DIRNAME).exists()


def test_an_interrupted_analysis_survives_a_run_with_other_settings(env, caplog):
    interrupted_after(env, 2)

    with caplog.at_level(logging.WARNING, logger="birdnet_analyzer"):
        assert len(interrupted_after(env, 1, min_conf=0.5)) == 4

    assert len(caplog.messages) == 1
    assert (
        f"analysis in {env['output_dir']}: min_conf was 0.25 and is 0.5."
        in (caplog.messages[0])
    )
    assert "The results of the 2 audio files" in caplog.messages[0]

    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="birdnet_analyzer"):
        interrupted_after(env, 1, species_min_conf={"Turdus merula": 0.5})

    assert "species_min_conf differs" in caplog.messages[0]

    fake, calls = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        run_analyze(env, overlap=0.0)

    assert set(calls[0]) == set(env["files"][2:])
    assert len(read_combined_csv(env)) == 8
    assert not list(env["output_dir"].glob(JOURNAL_DIRNAME + "*"))


_DEFAULT_PARAMS_OF_3_0_0 = {
    "audio_speed": 1.0,
    "birdnet": "3.0",
    "cc_species_list": None,
    "classifier": None,
    "fmax": 15000,
    "fmin": 0,
    "lat": None,
    "locale": "en_us",
    "lon": None,
    "min_conf": 0.25,
    "model": "birdnet",
    "overlap": 0,
    "sensitivity": 1.0,
    "sf_thresh": 0.03,
    "slist": None,
    "top_n": None,
    "week": None,
}


@pytest.mark.parametrize(
    ("settings", "started_over"),
    [
        ({}, False),
        ({"birdnet": "2.4", "lat": 42.5, "lon": -76.45}, True),
        ({"lat": 42.5, "lon": -76.45}, True),
    ],
    ids=["no location", "location with BirdNET 2.4", "location with BirdNET 3.0"],
)
def test_a_3_0_0_journal_continues_unless_filtered_by_location(
    env, settings, started_over
):
    interrupted_by_3_0_0(env, 2, **settings)
    fake, calls = make_fake_run_inference()

    with (
        patch("birdnet_analyzer.model_utils.run_geomodel"),
        patch("birdnet_analyzer.model_utils.run_inference", fake),
    ):
        run_analyze(env, **settings)

    assert set(calls[0]) == set(env["files"][0 if started_over else 2 :])
    assert len(read_combined_csv(env)) == 8


def test_when_no_file_can_be_read_the_previous_results_survive_and_a_retry_works(env):
    table = env["output_dir"] / "BirdNET_CombinedTable.csv"
    table.write_text("previous results")
    failed, _ = make_fake_run_inference(invalid_files=env["files"])

    with (
        patch("birdnet_analyzer.model_utils.run_inference", failed),
        pytest.raises(ValueError, match="None of the audio files could be read"),
    ):
        run_analyze(env)

    assert table.read_text() == "previous results"

    retry, _ = make_fake_run_inference()
    with patch("birdnet_analyzer.model_utils.run_inference", retry):
        run_analyze(env)

    assert set(read_combined_csv(env)["File"]) == {str(f) for f in env["files"]}


def test_analyze_with_invalid_file_completes_and_cleans_up(env):
    invalid = env["files"][1]
    fake, _ = make_fake_run_inference(invalid_files=[invalid])

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        run_analyze(env)

    df = read_combined_csv(env)
    assert str(invalid) not in set(df["File"])
    assert len(df) == 6
    assert not (env["output_dir"] / JOURNAL_DIRNAME).exists()


def test_a_resume_leaves_out_and_names_a_file_found_unprocessable_before(env, caplog):
    invalid = env["files"][1]
    invalid.write_bytes(b"not audio" * 100)
    fake, _ = make_fake_run_inference(crash_after=2, invalid_files=[invalid])

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises(RuntimeError, match="simulated crash"),
    ):
        analyze(str(env["input_dir"]), str(env["output_dir"]), rtype="table")

    fake, _ = make_fake_run_inference()
    caplog.clear()

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        caplog.at_level(logging.WARNING, logger="birdnet_analyzer"),
    ):
        analyze(str(env["input_dir"]), str(env["output_dir"]), rtype="table")

    table = pd.read_csv(env["output_dir"] / "BirdNET_SelectionTable.txt", sep="\t")
    assert set(table["Begin Path"]) == {str(f) for f in env["files"] if f != invalid}
    assert [r.getMessage() for r in caplog.records] == [
        f"1 of {len(env['files'])} audio files could not be read and were skipped:"
        f"\n  {invalid}"
    ]


@pytest.mark.skipif(os.name != "nt", reason="Only Windows ignores the case of paths.")
def test_a_resume_under_a_differently_cased_path_keeps_the_raven_times(env):
    fake, _ = make_fake_run_inference(crash_after=2)

    with (
        patch("birdnet_analyzer.model_utils.run_inference", fake),
        pytest.raises(RuntimeError, match="simulated crash"),
    ):
        analyze(str(env["input_dir"]), str(env["output_dir"]), rtype="table")

    fake, calls = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        analyze(str(env["input_dir"]).upper(), str(env["output_dir"]), rtype="table")

    assert len(calls[0]) == 2
    table = pd.read_csv(env["output_dir"] / "BirdNET_SelectionTable.txt", sep="\t")
    first_begin = table.groupby(table["Begin Path"].map(os.path.normcase))[
        "Begin Time (s)"
    ].min()
    assert first_begin[[os.path.normcase(f) for f in env["files"]]].tolist() == (
        pytest.approx([0.0, 0.1, 0.2, 0.3], abs=1e-6)
    )


def test_single_file_input_does_not_create_journal(env):
    single = env["files"][0]

    def fake_single(path, on_file_complete=None, **kwargs):
        assert on_file_complete is None
        assert kwargs["keep_result"]
        return FakeResult([single], detection_rows(single))

    with patch("birdnet_analyzer.model_utils.run_inference", fake_single):
        analyze(str(single), str(env["output_dir"]), rtype="csv")

    assert not (env["output_dir"] / JOURNAL_DIRNAME).exists()
    assert os.path.exists(env["output_dir"] / "BirdNET_CombinedTable.csv")


def test_a_folder_analysis_returns_no_detections_beside_its_result_files(env):
    fake, _ = make_fake_run_inference()

    with patch("birdnet_analyzer.model_utils.run_inference", fake):
        predictions = run_analyze(env)

    assert predictions.to_dataframe().empty
    assert len(read_combined_csv(env)) == 8
