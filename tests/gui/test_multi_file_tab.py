import inspect
import os
import threading

import numpy as np
import pytest
import soundfile as sf

gr = pytest.importorskip("gradio")

import birdnet_analyzer.config as cfg  # noqa: E402
import birdnet_analyzer.gui.localization as loc  # noqa: E402
import birdnet_analyzer.gui.multi_file as mfa  # noqa: E402
from birdnet_analyzer import utils  # noqa: E402
from birdnet_analyzer.analyze.core import WrittenResults  # noqa: E402
from birdnet_analyzer.gui import analysis as ga  # noqa: E402
from birdnet_analyzer.gui import evaluation, segments  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402


def test_a_failing_folder_pick_is_logged_and_shown(
    appdir, handler, monkeypatch, tmp_path
):
    logged = []
    monkeypatch.setattr(gu.utils, "write_error_log", logged.append)
    monkeypatch.setattr(gu, "select_folder", lambda *a, **k: str(tmp_path))

    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(gu, "get_audio_files_and_durations", fail)

    with pytest.raises(gr.Error, match="disk"):
        handler(mfa.build_multi_analysis_tab, "select_directory_on_empty")()

    assert len(logged) == 1


def test_a_picked_folder_lists_its_recordings_with_their_lengths(
    appdir, handler, monkeypatch, tmp_path
):
    sf.write(tmp_path / "a.wav", np.zeros(110250), 44100)
    (tmp_path / "b.wav").write_bytes(b"not audio")
    monkeypatch.setattr(gu, "select_folder", lambda *a, **k: str(tmp_path))

    _, _, files = handler(mfa.build_multi_analysis_tab, "select_directory_on_empty")()

    assert files["value"] == [["a.wav", " 0:00:02.500"], ["b.wav", "0:00"]]


def test_the_batch_analysis_lets_birdnet_pick_the_worker_count_by_default(
    appdir, monkeypatch
):
    with gr.Blocks() as demo:
        mfa.build_multi_analysis_tab()

    run = next(
        e
        for e in demo.fns.values()
        if getattr(e.fn, "__name__", None) == "run_batch_analysis"
    )
    names = list(inspect.signature(run.fn).parameters)[: len(run.inputs)]
    inputs = dict(zip(names, run.inputs, strict=True))
    assert isinstance(inputs["workers_auto"], gr.Checkbox)
    assert isinstance(inputs["workers_number"], gr.Number)
    values = {name: component.value for name, component in inputs.items()}
    values["input_dir"] = "recordings"
    seen = {}
    monkeypatch.setattr(ga, "run_analysis", lambda **kwargs: seen.update(kwargs))

    def start(**overrides):
        run.fn(*[{**values, **overrides}[name] for name in names])
        return seen["n_workers"]

    assert start() is None
    assert start(workers_auto=False, workers_number=4) == 4


def test_analyze_is_usable_again_after_a_failed_run(appdir):
    with gr.Blocks() as demo:
        mfa.build_multi_analysis_tab()

    events = demo.fns
    run = next(
        e
        for e in events.values()
        if getattr(e.fn, "__name__", None) == "run_batch_analysis"
    )
    analyze_button = events[run.trigger_after].outputs[0]
    on_failure = next(
        e
        for e in events.values()
        if e.trigger_after == run._id and e.trigger_only_on_failure
    )
    updates = dict(zip(on_failure.outputs, on_failure.fn(), strict=True))

    assert updates[analyze_button]["interactive"] is True


def test_a_run_starts_without_the_result_of_the_run_before(appdir, handler):
    _, _, result_list, *_ = handler(mfa.build_multi_analysis_tab, "prepare_run_ui")()

    assert (result_list["value"], result_list["headers"]) == ([], [""])


def _report_unreadable(files):
    utils.warn_about_unreadable_files(files, 3)


def _report_from_another_run(files):
    other = threading.Thread(target=_report_unreadable, args=(files,))
    other.start()
    other.join()


def _run_tab_analysis(monkeypatch, analysis):
    with gr.Blocks() as demo:
        mfa.build_multi_analysis_tab()

    run = next(
        e
        for e in demo.fns.values()
        if getattr(e.fn, "__name__", None) == "run_batch_analysis"
    )
    names = list(inspect.signature(run.fn).parameters)[: len(run.inputs)]
    values = {
        name: component.value for name, component in zip(names, run.inputs, strict=True)
    }
    values["input_dir"] = "recordings"
    monkeypatch.setattr(ga, "run_analysis", analysis)

    return run.fn(*[values[name] for name in names])


@pytest.mark.parametrize(
    ("report", "listed"),
    [(_report_unreadable, ["recordings/broken.wav"]), (_report_from_another_run, [])],
    ids=["this run", "another run"],
)
def test_files_a_run_could_not_read_are_listed_although_it_analyzed_none_itself(
    appdir, monkeypatch, report, listed
):
    shown, *_ = _run_tab_analysis(
        monkeypatch, lambda **kwargs: report(["recordings/broken.wav"])
    )

    assert (shown["value"], shown["visible"]) == (listed, bool(listed))
    assert shown["headers"] == [
        loc.LANGUAGE_LOOKUP["multi-tab-result-dataframe-column-invalid-file-header"]
    ]


def _finished(written):
    def analysis(on_finish, **kwargs):
        on_finish(written)

    return analysis


def _paused(**kwargs):
    mfa._PAUSE_REQUESTED.set()

    raise RuntimeError("cancelled")


@pytest.mark.parametrize(
    ("analysis", "key"),
    [
        (
            _finished(WrittenResults(1234, 56, 40, "results")),
            "multi-tab-result-summary",
        ),
        (_finished(WrittenResults(0, 0, 40, "results")), "multi-tab-result-empty"),
        (_finished(WrittenResults(0, 0, 0, "results")), None),
        (_paused, None),
    ],
    ids=["finished", "nothing detected", "no recording readable", "paused"],
)
def test_only_a_done_run_says_what_it_found_and_the_next_dialogs_start_in_its_folders(
    appdir, dialogs, click, monkeypatch, tmp_path, analysis, key
):
    monkeypatch.chdir(tmp_path)
    os.mkdir("recordings")
    os.mkdir("results")

    _, row, text, folder = _run_tab_analysis(monkeypatch, analysis)

    for label in (
        "segments-tab-select-audio-input-directory-button-label",
        "segments-tab-select-results-input-directory-button-label",
        "segments-tab-output-selection-button-label",
    ):
        click(segments.build_segments_tab, label)

    evaluation.select_directory("prediction", None, 3.0, 0.1)

    if key is None:
        assert (row["visible"], text, folder) == (False, "", None)
        assert dialogs.opened == [None] * 4
    else:
        line = loc.localize(key).format(
            detections=1234, species=56, folder="` results `"
        )
        assert (row["visible"], text, folder) == (True, line, "results")
        assert dialogs.opened == ["recordings", "results", "results", "results"]


def test_a_folder_picked_in_a_dialog_counts_until_the_next_run_is_done(
    appdir, dialogs, click, monkeypatch, tmp_path
):
    first, own, picked_while_running, second = (
        str(tmp_path / name) for name in ("first", "own", "while", "second")
    )

    for path in (first, own, picked_while_running, second):
        os.mkdir(path)

    def analysis_into(folder):
        def analysis(on_finish, **kwargs):
            dialogs.answers.append(picked_while_running)
            click(
                mfa.build_multi_analysis_tab, "multi-tab-output-selection-button-label"
            )
            on_finish(WrittenResults(1, 1, 1, folder))

        return analysis

    def results_dialog_start():
        click(
            segments.build_segments_tab,
            "segments-tab-select-results-input-directory-button-label",
        )

        return dialogs.opened[-1]

    _run_tab_analysis(monkeypatch, analysis_into(first))
    after_first_run = results_dialog_start()
    dialogs.answers.append(own)
    results_dialog_start()
    after_own_pick = results_dialog_start()
    _run_tab_analysis(monkeypatch, analysis_into(second))

    assert (after_first_run, after_own_pick, results_dialog_start()) == (
        first,
        own,
        second,
    )


def test_the_earlier_results_box_does_not_come_up_while_an_analysis_runs_there(
    appdir, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    os.mkdir("recordings")

    for name in ("a.wav", cfg.OUTPUT_RAVEN_FILENAME):
        (tmp_path / "recordings" / name).touch()

    def box():
        return mfa.earlier_results_notice("recordings", None, ["table"], False)

    during = []
    _run_tab_analysis(monkeypatch, lambda **kwargs: during.append(box()))

    assert during == [None]
    assert box() is not None
