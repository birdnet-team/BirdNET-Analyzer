from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple
from unittest.mock import patch

import pytest

gr = pytest.importorskip("gradio")

import birdnet_analyzer.config as cfg  # noqa: E402
import birdnet_analyzer.gui.localization as loc  # noqa: E402
from birdnet_analyzer import settings  # noqa: E402
from birdnet_analyzer.analyze.core import analyze  # noqa: E402
from birdnet_analyzer.analyze.resume import ResumeJournal  # noqa: E402
from birdnet_analyzer.gui import multi_file, species, train  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402
from tests.analyze.test_resume import FakeResult, detection_rows  # noqa: E402


def _touch(folder, *names):
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _text(key, **fields):
    return loc.localize(key).format(
        **{name: gu.markdown_path(str(value)) for name, value in fields.items()}
    )


@pytest.mark.parametrize(
    ("present", "settings", "expected"),
    [
        (["notes.txt", "weather.csv"], {}, None),
        ([cfg.OUTPUT_RAVEN_FILENAME], {}, ("replaced", gu.Notice.WARNING)),
        (
            [cfg.OUTPUT_RAVEN_FILENAME, cfg.OUTPUT_CSV_FILENAME],
            {},
            ("partly-replaced", gu.Notice.WARNING),
        ),
        ([cfg.OUTPUT_CSV_FILENAME], {}, ("kept", gu.Notice.INFO)),
        (
            [cfg.OUTPUT_CSV_FILENAME, cfg.ANALYSIS_PARAMS_FILENAME],
            {},
            ("settings-replaced", gu.Notice.WARNING),
        ),
        ([cfg.OUTPUT_RAVEN_FILENAME], {"paused": True}, None),
        ([cfg.OUTPUT_RAVEN_FILENAME], {"beside": True, "vanished": True}, None),
        ([cfg.OUTPUT_RAVEN_FILENAME], {"unpicked": True}, None),
    ],
    ids=[
        "unrelated files",
        "replaced",
        "partly replaced",
        "mixed",
        "mixed, with the settings file of the earlier analysis",
        "an analysis paused there",
        "beside recordings that are gone",
        "no folder picked yet",
    ],
)
def test_the_batch_tab_names_earlier_results_where_the_analysis_writes(
    appdir, tmp_path, present, settings, expected
):
    recordings, output = tmp_path / "recordings", tmp_path / "results"

    if settings.get("vanished"):
        folder = tmp_path
    else:
        _touch(recordings, "a.wav")
        folder = recordings if settings.get("beside") else output

    folder.mkdir(exist_ok=True)
    _touch(folder, *present)

    if settings.get("paused"):
        recording = recordings / "a.wav"
        ResumeJournal.open(folder, {}, n_files_total=2).on_file_complete(
            FakeResult([recording], detection_rows(recording))
        )

    with gr.Blocks() as demo:
        multi_file.build_multi_analysis_tab()

    events = list(demo.fns.values())
    box = _box(demo)
    recordings_picked, output_picked = (
        next(e for e in events if _name(e) == name)
        for name in ("select_directory_on_empty", "select_directory_wrapper")
    )
    (refresh,) = (
        e for e in events if e.trigger_after == output_picked._id and box in e.outputs
    )
    picked = not settings.get("unpicked")
    (recordings_state,), (output_state,) = (
        [c for c in e.outputs if isinstance(c, gr.State)]
        for e in (recordings_picked, output_picked)
    )

    shown = _call(
        refresh,
        {
            recordings_state: str(recordings) if picked else None,
            output_state: str(output)
            if picked and not settings.get("beside")
            else None,
        },
    )[box]

    if expected is None:
        assert shown["visible"] is False
    else:
        key, kind = expected
        assert shown["value"] == _text(
            f"multi-tab-earlier-results-{key}",
            folder=folder,
            file=cfg.ANALYSIS_PARAMS_FILENAME,
        )
        assert kind in shown["elem_classes"]


def test_an_analysis_that_failed_before_its_first_recording_was_not_paused(tmp_path):
    recordings, output = tmp_path / "recordings", tmp_path / "results"
    _touch(recordings, "a.wav", "b.wav")
    _touch(output, cfg.OUTPUT_RAVEN_FILENAME)

    unusable = ValueError("None of the 2 species in the list are in the model")

    with (
        patch("birdnet_analyzer.model_utils.run_inference", side_effect=unusable),
        pytest.raises(ValueError, match="None of the 2 species"),
    ):
        analyze(str(recordings), str(output))

    status, button = multi_file.refresh_resume_status(str(recordings), str(output))

    assert not status["visible"]
    assert button["value"] == loc.localize("analyze-start-button-label")
    assert multi_file.earlier_results_notice(
        str(recordings), str(output), ["table"], False
    ) == (_text("multi-tab-earlier-results-replaced", folder=output), True)


_REPLACED = ["CustomClassifier.tflite", "CustomClassifier_Labels.txt"]
_CLASSES = ["A/1.wav", "A/2.wav", "B/1.wav", "B/2.wav"]


@pytest.mark.parametrize(
    ("present", "formats", "data", "key"),
    [
        (["Other.tflite", "CustomClassifier_notes.txt"], ["tflite"], None, None),
        (["CustomClassifier_Labels.txt"], ["tflite"], None, None),
        (_REPLACED, ["tflite"], None, "training-tab-earlier-classifier-replaced"),
        (
            ["CustomClassifier/saved_model.pb", "CustomClassifier_Labels.txt"],
            ["tflite", "raven"],
            None,
            "training-tab-earlier-classifier-replaced",
        ),
        (
            ["CustomClassifier.tflite", "CustomClassifier/saved_model.pb"],
            ["tflite"],
            None,
            "training-tab-earlier-classifier-partly-replaced",
        ),
        (["CustomClassifier_detached.tflite"], ["tflite"], None, None),
        (
            ["CustomClassifier_detached.tflite", "CustomClassifier_sample_counts.csv"],
            ["tflite"],
            None,
            "training-tab-earlier-classifier-partly-replaced",
        ),
        (["CustomClassifier/notes.txt"], ["raven"], None, None),
        (
            _REPLACED,
            ["tflite"],
            (_CLASSES, "none"),
            "training-tab-earlier-classifier-replaced",
        ),
        (_REPLACED, ["tflite"], (["1.wav", "2.wav"], "none"), None),
        (
            _REPLACED,
            ["tflite"],
            (["1.wav", "2.wav"], "load"),
            "training-tab-earlier-classifier-replaced",
        ),
    ],
    ids=[
        "other names",
        "labels without a model",
        "replaced",
        "replaced in two formats",
        "partly replaced",
        "another format",
        "another format, with the sample counts of its training",
        "a folder of the name without a model",
        "training data picked",
        "training data refused",
        "training data refused, trained from a cache",
    ],
)
def test_a_training_names_an_earlier_classifier_of_its_name(
    tmp_path, present, formats, data, key
):
    output = tmp_path / "classifiers"
    output.mkdir()
    _touch(output, *present)
    data_dir, cache_mode = None, "none"

    if data:
        recordings, cache_mode = data
        data_dir = tmp_path / "data"
        _touch(data_dir, *recordings)

    notice = train.earlier_classifier_notice(
        str(output), data_dir and str(data_dir), "CustomClassifier", formats, cache_mode
    )

    if key is None:
        assert notice is None
    else:
        expected = _text(key, name="CustomClassifier", folder=output)
        assert notice == (expected, True)


@pytest.mark.parametrize(
    ("present", "name", "named"),
    [
        ([], "", None),
        (["species_list.txt"], "", "species_list.txt"),
        (["mine.txt"], "mine.txt", "mine.txt"),
        (["mine.txt"], "", None),
        (["lists/species_list.txt"], "lists", "lists/species_list.txt"),
    ],
    ids=["none", "default name", "own name", "another name", "a folder as name"],
)
def test_a_species_list_names_an_earlier_list_of_its_name(
    tmp_path, present, name, named
):
    _touch(tmp_path, *present)

    notice = species.earlier_list_notice(str(tmp_path), name)

    if named is None:
        assert notice is None
    else:
        path = tmp_path / named
        expected = _text(
            "species-tab-earlier-list-replaced", name=path.name, folder=path.parent
        )
        assert notice == (expected, True)


def _name(event) -> str:
    return getattr(getattr(event.fn, "func", event.fn), "__name__", "")


def _box(demo):
    return next(
        block
        for block in demo.blocks.values()
        if isinstance(block, gr.Markdown) and "earlier-results" in block.elem_classes
    )


def _call(event, values):
    result = event.fn(*(values.get(c) for c in event.inputs))
    results = result if len(event.outputs) > 1 else (result,)

    return dict(zip(event.outputs, results, strict=True))


class _Tab(NamedTuple):
    build: Callable
    run: str
    picks: set[str]
    earlier: list[str]
    module: ModuleType
    notice: str
    reads: set[str]
    """The localization keys of the label or info of the settings the notice reads."""
    reading_picks: frozenset[str] = frozenset()
    """The handlers whose picked folder reaches the notice through its change."""


TABS = {
    "batch analysis": _Tab(
        multi_file.build_multi_analysis_tab,
        "run_batch_analysis",
        {"select_directory_on_empty", "select_directory_wrapper"},
        [cfg.OUTPUT_RAVEN_FILENAME],
        multi_file,
        "earlier_results_notice",
        {"multi-tab-output-radio-label", "multi-tab-split-table-checkbox-label"},
    ),
    "training": _Tab(
        train.build_train_tab,
        "train_and_show_metrics",
        {"select_classifier_directory_and_update_tb"},
        ["CustomClassifier.tflite"],
        train,
        "earlier_classifier_notice",
        {
            "training-tab-classifier-textbox-info",
            "training-tab-output-format-radio-label",
            "training-tab-cache-mode-radio-label",
        },
        frozenset({"select_training_data"}),
    ),
    "species list": _Tab(
        species.build_species_tab,
        "run_species_list",
        {"select_directory_and_update_tb"},
        ["species_list.txt"],
        species,
        "earlier_list_notice",
        {"species-tab-filename-textbox-label"},
    ),
}


@pytest.mark.parametrize("tab", TABS)
def test_the_notice_follows_every_pick_change_and_run_but_not_a_finished_one(
    appdir, monkeypatch, tmp_path, tab
):
    spec = TABS[tab]
    _touch(tmp_path, *spec.earlier)
    scans = []
    notice_of = getattr(spec.module, spec.notice)
    monkeypatch.setattr(
        spec.module, spec.notice, lambda *args: scans.append(args) or notice_of(*args)
    )

    with gr.Blocks() as demo:
        spec.build()

    events = list(demo.fns.values())
    box = _box(demo)
    run = next(e for e in events if _name(e) == spec.run)
    picks = [e for e in events if _name(e) in spec.picks]
    folders = {c for e in picks for c in e.outputs if isinstance(c, gr.State)}
    values = {c: getattr(c, "value", None) for c in run.inputs}
    values.update(dict.fromkeys(folders, str(tmp_path)))

    def after(event_id, on_failure=False):
        return next(
            e
            for e in events
            if e.trigger_after == event_id
            and e.trigger_only_on_failure == on_failure
            and box in e.outputs
        )

    def on_change(component):
        (event,) = (
            e
            for e in events
            if (component._id, "change") in e.targets and box in e.outputs
        )

        return event

    def shown(updates):
        return updates[box].get("visible") is True

    def refreshed(updates):
        return shown(updates) and [v for c, v in updates.items() if c is not box] == [
            False
        ]

    (select,) = (
        e
        for e in events
        if box in e.outputs and any(trigger == "select" for _, trigger in e.targets)
    )
    hold = next(c for c in select.inputs if c not in folders)
    texts = {loc.localize(key) for key in spec.reads}
    reading = {
        c
        for e in events
        if _name(e) in spec.reading_picks
        for c in e.outputs
        if isinstance(c, gr.State)
    }

    assert {_name(e) for e in picks} == spec.picks
    assert all(refreshed(_call(after(pick._id), values)) for pick in picks)

    for component in (c for c in run.inputs if c not in folders):
        change = on_change(component)
        scans.clear()
        updates = _call(change, {**values, hold: False})

        described = {
            getattr(component, "label", None),
            getattr(component, "info", None),
        }

        if component in reading or described & texts:
            assert refreshed(updates)
        else:
            assert (updates[box], scans) == (gr.skip(), [])

        assert refreshed(_call(change, {**values, hold: True}))

    assert refreshed(_call(after(run._id, on_failure=True), values))

    finished = {c: str(tmp_path) for c in run.outputs if isinstance(c, gr.State)}
    done = _call(after(run._id), {**values, **finished})
    assert not shown(done)

    if finished:
        assert shown(_call(after(run._id), values)), (
            "a paused run or one that wrote no file"
        )

    assert not shown(_call(select, {**values, hold: True}))
    assert shown(_call(select, {**values, hold: False}))
    assert [v for c, v in done.items() if c is not box] == [True]


def test_a_preset_shows_the_notice_of_the_classifier_it_loads(appdir, tmp_path):
    _touch(tmp_path, "Loaded_detached.tflite")
    settings.save_preset(
        "train",
        "loaded",
        {
            "classifier_name_textbox": "Loaded",
            "output_format_checkboxgroup": ["detached"],
        },
    )

    with gr.Blocks() as demo:
        train.build_train_tab()

    load, pick = (
        next(e for e in demo.fns.values() if _name(e) == handler)
        for handler in ("on_load", "select_classifier_directory_and_update_tb")
    )
    name, formats = (
        next(c for c in load.outputs if c.value == value)
        for value in ("CustomClassifier", ["tflite"])
    )
    (folder,) = (c for c in pick.outputs if isinstance(c, gr.State))
    box = _box(demo)
    before = {name: name.value, formats: formats.value, folder: str(tmp_path)}
    _call(load, {load.inputs[0]: "loaded"} | {c: c.value for c in load.inputs[1:]})

    for trigger, loaded in ((name, "Loaded"), (formats, ["detached"])):
        (event,) = (
            e
            for e in demo.fns.values()
            if (trigger._id, "change") in e.targets and box in e.outputs
        )
        updates = _call(event, {**before, trigger: loaded})

        assert updates[box]["value"] == _text(
            "training-tab-earlier-classifier-replaced", name="Loaded", folder=tmp_path
        )
