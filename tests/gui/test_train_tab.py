import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

gr = pytest.importorskip("gradio")

import birdnet_analyzer.config as cfg  # noqa: E402
import birdnet_analyzer.gui.localization as loc  # noqa: E402
from birdnet_analyzer import settings  # noqa: E402
from birdnet_analyzer.gui import state as gs  # noqa: E402
from birdnet_analyzer.gui import train  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402
from tests.params_files import (  # noqa: E402
    V2_4_0_TRAIN_FILE,
    V2_4_0_TRAIN_VALUES,
    wide_file,
)


def _radio(label_key):
    label = loc.localize(label_key)

    return next(
        c
        for c in gs.persisted_components()
        if isinstance(c, gr.Radio) and c.label == label
    )


def build():
    with gr.Blocks() as demo:
        train.build_train_tab()

    return demo, _radio("training-tab-base-model-radio-label")


def test_the_newest_version_is_the_default_base(appdir):
    _, base_model = build()

    assert base_model.value == cfg.DEFAULT_ACOUSTIC_MODEL_VERSION
    assert base_model.interactive
    assert {version for _, version in base_model.choices} >= {"2.4", "3.0"}


def test_loading_a_cache_disables_the_base_choice(appdir):
    demo, base_model = build()
    cache_mode = _radio("training-tab-cache-mode-radio-label")

    disabled = _fire(demo, cache_mode, {cache_mode: "load"})[base_model]
    enabled = _fire(demo, cache_mode, {cache_mode: "none"})[base_model]

    assert disabled["interactive"] is False
    assert enabled["interactive"] is True


def test_the_base_choice_is_built_disabled_when_a_cache_is_persisted(appdir):
    settings.set_tab_setting("train", "cache_mode_radio", "load")

    _, base_model = build()

    assert not base_model.interactive


def _start_training(monkeypatch, tmp_path, fail_with=None, **overrides):
    from birdnet_analyzer.train import utils as train_utils

    seen = {}

    def fake_train_model(**kwargs):
        seen.update(kwargs)

        if fail_with:
            raise fail_with

        history = SimpleNamespace(
            epoch=[0], history={"val_AUPRC": [0.5], "val_AUROC": [0.5]}
        )
        return history, {}

    monkeypatch.setattr(train_utils, "train_model", fake_train_model)

    train.start_training(**_training_arguments(tmp_path) | overrides)

    return seen


def _training_arguments(tmp_path):
    return {
        "data_dir": str(tmp_path),
        "test_data_dir": None,
        "crop_mode": "center",
        "crop_overlap": 0.0,
        "fmin": 0,
        "fmax": 15000,
        "output_dir": str(tmp_path),
        "classifier_name": "cc",
        "model_save_mode": "replace",
        "birdnet_version": "3.0",
        "cache_mode": "none",
        "cache_file": None,
        "cache_file_name": "cache.npz",
        "model_formats": ["tflite"],
        "audio_speed": 1.0,
        "threads": 1,
        "progress": None,
    }


def test_the_end_of_a_training_says_where_the_classifier_is_and_when_it_stopped(
    appdir, dialogs, click, monkeypatch, tmp_path
):
    from birdnet_analyzer.gui import multi_file
    from birdnet_analyzer.train import utils as train_utils

    history = SimpleNamespace(
        epoch=list(range(7)), history={"val_AUPRC": [0.5] * 7, "val_AUROC": [0.5] * 7}
    )
    monkeypatch.setattr(train_utils, "train_model", lambda **kwargs: (history, None))

    output = str(tmp_path / "classifiers")
    os.mkdir(output)

    *_, (row, text, folder) = train.start_training(
        **_training_arguments(tmp_path) | {"output_dir": output}
    )
    click(
        multi_file.build_multi_analysis_tab,
        "species-list-custom-classifier-selection-button-label",
    )

    assert dialogs.opened == [output]
    assert (row["visible"], folder) == (True, output)
    assert gu.markdown_path(output) in text
    assert (
        loc.localize("training-tab-result-stopped-early").format(
            epochs=7, max_epochs=cfg.TRAIN_EPOCHS
        )
        in text
    )


def test_the_base_choice_reaches_training(monkeypatch, tmp_path):
    seen = _start_training(monkeypatch, tmp_path, birdnet_version="2.4")

    assert seen["birdnet"] == "2.4"


@pytest.mark.parametrize(("slider", "speed"), [(-2, 0.5), (0, 1.0), (3, 3.0)])
def test_the_speed_slider_reaches_training_as_a_factor(
    monkeypatch, tmp_path, slider, speed
):
    seen = _start_training(monkeypatch, tmp_path, audio_speed=slider)

    assert seen["audio_speed"] == speed


def test_an_out_of_range_bandpass_is_rejected(monkeypatch, tmp_path):
    message = loc.localize("validation-no-valid-frequency")

    with pytest.raises(gr.Error, match=re.escape(message)):
        _start_training(monkeypatch, tmp_path, fmin=-1)


@pytest.mark.parametrize("picked", ["nothing", "a file"])
def test_saving_a_cache_needs_a_directory(monkeypatch, tmp_path, picked):
    cache_file = None

    if picked == "a file":
        cache_file = tmp_path / "train_cache.npz"
        cache_file.touch()

    message = loc.localize("validation-no-directory-selected")

    with pytest.raises(gr.Error, match=re.escape(message)):
        _start_training(
            monkeypatch,
            tmp_path,
            cache_mode="save",
            cache_file=cache_file and str(cache_file),
        )


@pytest.mark.parametrize("name", ["", "  "])
def test_saving_a_cache_needs_a_file_name(monkeypatch, tmp_path, name):
    message = loc.localize("validation-no-valid-cache-file-name")

    with pytest.raises(gr.Error, match=re.escape(message)):
        _start_training(
            monkeypatch,
            tmp_path,
            cache_mode="save",
            cache_file=str(tmp_path),
            cache_file_name=name,
        )


@pytest.mark.parametrize("picked", ["nothing", "a missing file"])
def test_training_from_a_cache_needs_an_existing_file(monkeypatch, tmp_path, picked):
    cache_file = None if picked == "nothing" else str(tmp_path / "missing.npz")
    message = loc.localize("validation-no-cache-file-selected")

    with pytest.raises(gr.Error, match=re.escape(message)):
        _start_training(monkeypatch, tmp_path, cache_mode="load", cache_file=cache_file)


def test_a_saved_cache_lands_in_the_picked_directory(monkeypatch, tmp_path):
    seen = _start_training(
        monkeypatch,
        tmp_path,
        cache_mode="save",
        cache_file=str(tmp_path),
        cache_file_name="cache.npz",
    )

    assert seen["save_cache_to"] == os.path.join(str(tmp_path), "cache.npz")


def test_a_cache_file_name_is_used_without_surrounding_spaces(monkeypatch, tmp_path):
    seen = _start_training(
        monkeypatch,
        tmp_path,
        cache_mode="save",
        cache_file=str(tmp_path),
        cache_file_name="  cache.npz  ",
    )

    assert seen["save_cache_to"] == os.path.join(str(tmp_path), "cache.npz")


def test_a_training_error_with_a_localization_key_is_shown_translated(
    monkeypatch, tmp_path
):
    from birdnet_analyzer.train.errors import TrainingInputError

    key = "validation-no-audio-files-in-training-folders"
    error = TrainingInputError(key, "untranslated", "R&D, b")
    logged = []
    monkeypatch.setattr(gu.utils, "write_error_log", logged.append)

    with pytest.raises(gr.Error) as raised:
        _start_training(monkeypatch, tmp_path, fail_with=error)

    assert raised.value.message == loc.LANGUAGE_LOOKUP[key].format("R&amp;D, b")
    assert logged == []


def test_a_training_error_without_a_text_in_the_gui_keeps_its_own(
    monkeypatch, tmp_path
):
    from birdnet_analyzer.train.errors import TrainingInputError

    error = TrainingInputError("validation-not-translated-yet", "Only in English.")
    monkeypatch.setattr(gu.utils, "write_error_log", lambda e: None)

    with pytest.raises(gr.Error) as raised:
        _start_training(monkeypatch, tmp_path, fail_with=error)

    assert raised.value.message == "Only in English."


def test_any_other_training_error_is_logged_and_explained(monkeypatch, tmp_path):
    error = PermissionError(13, "Permission denied", "cc.tflite")
    logged = []
    monkeypatch.setattr(gu.utils, "write_error_log", logged.append)

    with pytest.raises(gr.Error) as raised:
        _start_training(monkeypatch, tmp_path, fail_with=error)

    assert raised.value.message == loc.LANGUAGE_LOOKUP["error-path-no-access"].format(
        path="cc.tflite"
    )
    assert len(logged) == 1


def test_a_failed_download_during_training_shows_the_download_message(
    monkeypatch, tmp_path
):
    import requests

    monkeypatch.setattr(gu.utils, "write_error_log", lambda e: None)
    monkeypatch.setenv("BIRDNET_APP_DATA", str(tmp_path))
    monkeypatch.delenv("BIRDNET_OFFLINE", raising=False)
    monkeypatch.setitem(
        loc.LANGUAGE_LOOKUP, "model-download-failed-error", "{reason}|{directory}"
    )
    request = requests.Request("GET", "https://zenodo.org/records/1/model.zip")
    error = requests.ConnectionError("Max retries exceeded", request=request.prepare())

    with pytest.raises(gr.Error) as raised:
        _start_training(monkeypatch, tmp_path, fail_with=error)

    assert raised.value.message == f"ConnectionError, zenodo.org|{tmp_path}"


def _recordings(path, per_folder):
    for folder, count in per_folder.items():
        (path / folder).mkdir(parents=True)

        for number in range(count):
            (path / folder / f"{number}.wav").touch()


def test_picked_training_data_lists_each_label_with_its_recordings(
    appdir, handler, monkeypatch, tmp_path
):
    _recordings(tmp_path, {"a, b": 1, "b": 2, "noise": 2, "-b": 1})
    monkeypatch.setattr(gu, "select_folder", lambda **_: str(tmp_path))

    _, _, refusal, table, _ = handler(train.build_train_tab, "select_training_data")(
        None
    )

    single = loc.localize("training-tab-classes-note-single")
    assert refusal["value"] == ""
    assert table["value"] == [
        ["a", 1, f"⚠️ {single}"],
        ["-b", 1, loc.localize("training-tab-classes-note-negative").format("b")],
        ["b", 3, ""],
        ["noise", 2, loc.localize("training-tab-classes-note-background")],
    ]


@pytest.mark.parametrize(
    ("picked", "other"), [("training", "test"), ("test", "training")]
)
def test_the_test_table_names_what_the_test_data_leaves_untested(
    appdir, handler, monkeypatch, tmp_path, picked, other
):
    _recordings(tmp_path / "training", {"a": 2, "b": 2, "noise": 2})
    _recordings(tmp_path / "test", {"b": 1, "c": 1})
    monkeypatch.setattr(gu, "select_folder", lambda **_: str(tmp_path / picked))
    select = handler(train.build_train_tab, f"select_{picked}_data")

    *_, table = select(str(tmp_path / other))

    untested = loc.localize("training-tab-classes-note-untested")
    only_with_class = loc.localize("training-tab-classes-note-test-only-with-class")
    unknown = loc.localize("training-tab-classes-note-test-unknown-folder")
    assert table["value"] == [
        ["a", 0, f"⚠️ {untested}"],
        ["b", 1, f"⚠️ {only_with_class}"],
        ["c", 1, f"⚠️ {unknown}"],
        ["noise", 0, loc.localize("training-tab-classes-note-background")],
    ]


@pytest.mark.parametrize(
    ("picked", "other"), [("training", "test"), ("test", "training")]
)
def test_a_folder_can_be_picked_after_the_other_one_was_removed(
    appdir, handler, monkeypatch, tmp_path, picked, other
):
    _recordings(tmp_path / picked, {"a": 2, "noise": 2})
    monkeypatch.setattr(gu, "select_folder", lambda **_: str(tmp_path / picked))
    select = handler(train.build_train_tab, f"select_{picked}_data")

    folder, *_ = select(str(tmp_path / other))

    assert folder == str(tmp_path / picked)


def test_picked_training_data_the_training_would_refuse_says_why(
    appdir, handler, monkeypatch, tmp_path
):
    _recordings(tmp_path, {"a": 3})
    monkeypatch.setattr(gu, "select_folder", lambda **_: str(tmp_path))

    _, _, refusal, *_ = handler(train.build_train_tab, "select_training_data")(None)

    assert (
        loc.localize("validation-non-event-samples-required-in-binary-classification")
        in refusal["value"]
    )


def _result_table(handler, monkeypatch, labelled, labels, scores):
    from birdnet_analyzer.train.utils import evaluate_model

    classifier = SimpleNamespace(
        predict=lambda rows: np.log(scores / (1 - scores)).astype("float32")
    )
    metrics = evaluate_model(classifier, np.zeros((len(labelled), 1)), labelled, labels)
    monkeypatch.setattr(
        train, "start_training", lambda *args: ("plot", metrics, gu.RunSummary.hidden())
    )

    _, table, *_ = handler(train.build_train_tab, "train_and_show_metrics")()

    return table.value["data"]


OVERALL = "training-tab-metrics-overall-label"
UNTESTED = "training-tab-classes-note-untested"
EVERYWHERE = "training-tab-classes-note-test-only-with-class"
TESTED = {
    "a": ([1, 1, 1, 0, 0, 0], [0.9, 0.8, 0.55, 0.6, 0.2, 0.1]),
    "b": ([0, 0, 0, 1, 1, 1], [0.1, 0.1, 0.1, 0.9, 0.9, 0.9]),
    "untested": ([0] * 6, [0.5] * 6),
    "everywhere": ([1] * 6, [0.5] * 6),
}
# precision, recall, F1, AUPRC, AUROC
A = ["0.7500", "1.0000", "0.8571", "0.9167", "0.8889"]
B = ["1.0000"] * 5
MEAN = ["0.8750", "1.0000", "0.9286", "0.9583", "0.9444"]
BLANK = [""] * 5


@pytest.mark.parametrize(
    ("classes", "rows"),
    [
        (
            ["a", "b", "untested", "everywhere"],
            [
                [OVERALL, *MEAN, "", ""],
                ["untested", *BLANK, "0(0.00%)", UNTESTED],
                ["everywhere", *BLANK, "6(100.00%)", EVERYWHERE],
                ["a", *A, "3(50.00%)", ""],
                ["b", *B, "3(50.00%)", ""],
            ],
        ),
        (
            ["everywhere"],
            [
                [OVERALL, *BLANK, "", ""],
                ["everywhere", *BLANK, "6(100.00%)", EVERYWHERE],
            ],
        ),
        (
            ["a", "b"],
            [
                [OVERALL, *MEAN, ""],
                ["a", *A, "3(50.00%)"],
                ["b", *B, "3(50.00%)"],
            ],
        ),
    ],
    ids=["some classes not scored", "no class scored", "every class scored"],
)
def test_the_result_table_has_the_scores_and_names_the_classes_without(
    appdir, handler, monkeypatch, classes, rows
):
    labelled, scores = (
        np.array([TESTED[name][part] for name in classes], dtype="float32").T
        for part in (0, 1)
    )

    def shown(cell):
        if cell in (UNTESTED, EVERYWHERE):
            return f"⚠️ {loc.localize(cell)}"

        return loc.localize(cell) if cell == OVERALL else cell

    table = _result_table(handler, monkeypatch, labelled, classes, scores)

    assert table == [[shown(cell) for cell in row] for row in rows]


@pytest.mark.parametrize(
    ("version", "width", "learning_rate"), [("3.0", 1280, 0.1), ("2.4", 1024, 0.01)]
)
def test_a_classifier_trained_in_the_tab_has_the_default_settings_of_its_base(
    tmp_path, version, width, learning_rate
):
    import inspect

    from birdnet_analyzer import params
    from birdnet_analyzer.train.core import train as train_api
    from birdnet_analyzer.train.utils import _save_to_cache

    rng = np.random.default_rng(0)
    y = np.repeat(np.eye(2, dtype="float32"), 20, axis=0)
    x = (rng.normal(size=(40, width)) + 2 * y[:, :1]).astype("float32")
    cache = str(tmp_path / "cache.npz")
    _save_to_cache(
        cache, x, y, np.array([]), np.array([]), ["a", "b"], model_version=version
    )

    train.start_training(
        data_dir=None,
        test_data_dir=None,
        crop_mode="center",
        crop_overlap=0.0,
        fmin=0,
        fmax=15000,
        output_dir=str(tmp_path),
        classifier_name="cc",
        model_save_mode="replace",
        birdnet_version=cfg.DEFAULT_ACOUSTIC_MODEL_VERSION,
        cache_mode="load",
        cache_file=cache,
        cache_file_name="",
        model_formats=[],
        audio_speed=1,
        threads=1,
        progress=None,
    )

    recorded = params.load_train_params(str(tmp_path / "cc") + cfg.TRAIN_PARAMS_SUFFIX)
    defaults = inspect.signature(train_api).parameters
    hyperparameters = [
        "autotune",
        "epochs",
        "batch_size",
        "hidden_units",
        "dropout",
        "label_smoothing",
        "mixup",
        "use_focal_loss",
        "focal_loss_gamma",
        "focal_loss_alpha",
        "upsampling_mode",
        "upsampling_ratio",
    ]

    assert recorded["learning_rate"] == learning_rate
    assert {key: recorded[key] for key in hyperparameters} == {
        key: defaults[key].default for key in hyperparameters
    }


def test_a_preset_of_the_previous_version_loads_without_a_warning(
    appdir, handler, monkeypatch
):
    warned = []
    monkeypatch.setattr(gr, "Warning", lambda message, **_: warned.append(message))
    settings.save_preset(
        "train",
        "Before 3.0",
        {
            "classifier_name_textbox": "Gibbons",
            "output_format_checkboxgroup": ["tflite"],
            "birdnet_version_radio": "2.4",
            "cache_mode_radio": "none",
            "cache_file_name_textbox": "train_cache.npz",
            "fmin_number": 0,
            "fmax_number": 12000,
            "audio_speed_slider": 0,
            "crop_mode_radio": "first",
            "crop_overlap_slider": 0.0,
            "threads_number": 1,
            "model_save_mode_radio": "replace",
            "autotune_checkbox": False,
            "autotune_trials_number": 50,
            "autotune_folds_number": 1,
            "autotune_repeats_number": 1,
            "epochs_number": 50,
            "batch_size_number": 32,
            "learning_rate_number": 0.0001,
            "hidden_units_number": 0,
            "dropout_number": 0.0,
            "use_label_smoothing_checkbox": False,
            "upsampling_mode_radio": "repeat",
            "upsampling_ratio_slider": 0.0,
            "use_mixup_checkbox": False,
            "use_focal_loss_checkbox": False,
            "focal_loss_gamma_slider": 2.0,
            "focal_loss_alpha_slider": 0.25,
        },
    )

    handler(train.build_train_tab, "on_load")("Before 3.0")

    restored = settings.get_tab_settings("train")
    assert warned == []
    assert restored["crop_mode_radio"] == "center"
    assert restored["fmax_number"] == 12000


def test_the_parameters_file_of_v2_4_0_loads_with_its_base_and_no_warning(
    appdir, handler, monkeypatch, tmp_path
):
    warned = []
    monkeypatch.setattr(gr, "Warning", lambda message, **_: warned.append(message))
    file = wide_file(tmp_path, V2_4_0_TRAIN_VALUES, name=V2_4_0_TRAIN_FILE)
    monkeypatch.setattr(gu, "select_file", lambda *a, **k: file)

    handler(train.build_train_tab, "on_load_params_file")()

    restored = settings.get_tab_settings("train")
    assert warned == []
    assert restored.get("birdnet_version_radio") == "2.4"
    assert restored.get("crop_mode_radio") == "center"


def _persisted(cls, label_key):
    label = loc.localize(label_key)

    return next(
        c for c in gs.persisted_components() if isinstance(c, cls) and c.label == label
    )


def _fire(demo, trigger, values):
    """Runs every handler of ``trigger``'s change event, merging their updates."""
    updates = {}

    for event in demo.fns.values():
        if (trigger._id, "change") in event.targets:
            result = event.fn(*(values.get(c) for c in event.inputs))
            results = result if len(event.outputs) > 1 else (result,)

            for output, update in zip(event.outputs, results, strict=True):
                assert output not in updates, "two handlers write the same output"
                updates[output] = update

    return updates


@pytest.mark.parametrize("cache", ["none", "load"])
@pytest.mark.parametrize("crop", ["center", "segments"])
def test_the_crop_overlap_follows_cache_and_crop_mode_whichever_changed(
    appdir, cache, crop
):
    with gr.Blocks() as demo:
        train.build_train_tab()
    cache_mode = _radio("training-tab-cache-mode-radio-label")
    crop_mode = _radio("training-tab-crop-mode-radio-label")
    crop_overlap = _persisted(gr.Slider, "training-tab-crop-overlap-number-label")
    expected = {
        "visible": crop == "segments",
        "interactive": crop == "segments" and cache != "load",
    }

    for trigger in (cache_mode, crop_mode):
        update = _fire(demo, trigger, {cache_mode: cache, crop_mode: crop})[
            crop_overlap
        ]

        assert {key: update.get(key) for key in expected} == expected


def test_a_cache_mode_switch_is_a_single_update(appdir):
    with gr.Blocks() as demo:
        train.build_train_tab()
    cache_mode = _radio("training-tab-cache-mode-radio-label")

    listeners = [
        event
        for event in demo.fns.values()
        if (cache_mode._id, "change") in event.targets
        and not any("earlier-results" in c.elem_classes for c in event.outputs)
    ]

    assert len(listeners) == 1


def test_changing_the_cache_mode_forgets_the_picked_cache_location(appdir):
    with gr.Blocks() as demo:
        train.build_train_tab()
    cache_mode = _radio("training-tab-cache-mode-radio-label")
    pickers = {
        getattr(event.fn, "__name__", ""): event.outputs for event in demo.fns.values()
    }
    picked = {
        *pickers["select_cache_directory_and_update"][:2],
        *pickers["on_cache_file_selection_click"][:3],
    }

    for mode in ("none", "load", "save"):
        updates = _fire(demo, cache_mode, {cache_mode: mode})

        for component in picked:
            update = updates[component]

            if isinstance(update, dict):
                assert "value" in update, component
                update = update["value"]

            assert update in (None, "")


def test_selecting_a_cache_shows_its_version(appdir, monkeypatch, tmp_path):
    cache = tmp_path / "cache.npz"
    np.savez(cache, x_train=np.zeros((1, 1024)), model_version="2.4")
    monkeypatch.setattr(gu, "select_file", lambda *a, **k: str(cache))

    with gr.Blocks() as demo:
        train.build_train_tab()
    base_model = _radio("training-tab-base-model-radio-label")
    on_select = next(
        event.fn
        for event in demo.fns.values()
        if event.targets
        and event.targets[0][1] == "click"
        and base_model in event.outputs
    )

    *_, update = on_select()
    assert update == gr.update(value="2.4")


def test_a_failing_folder_listing_is_logged_and_shown(
    appdir, handler, monkeypatch, tmp_path
):
    logged = []
    monkeypatch.setattr(gu.utils, "write_error_log", logged.append)
    monkeypatch.setattr(gu, "select_folder", lambda **_: str(tmp_path))

    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(train.folders.utils, "list_subdirectories", fail)

    with pytest.raises(gr.Error, match="disk"):
        handler(train.build_train_tab, "select_training_data")(None)

    assert len(logged) == 1


def _annotated(tmp_path, rows, class_column="Species", name="rec"):
    import soundfile as sf

    (tmp_path / "audio").mkdir(exist_ok=True)
    (tmp_path / "tables").mkdir(exist_ok=True)
    sf.write(tmp_path / "audio" / "rec.wav", np.zeros(32000 * 30), 32000)
    lines = [f"Begin Time (s)\tEnd Time (s)\t{class_column}"]
    lines += [f"{begin}\t{end}\t{label}" for begin, end, label in rows]
    (tmp_path / "tables" / f"{name}.Table.1.selections.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _extract(tmp_path, **overrides):
    arguments = {
        "audio_dir": str(tmp_path / "audio"),
        "tables_dir": str(tmp_path / "tables"),
        "class_column": None,
        "output_dir": str(tmp_path / "train"),
        "non_event_segments": 0,
        "audio_speed": 1,
        "threads": 1,
        "test_dir": None,
        "cache_mode": "none",
        "progress": None,
    }

    return train.extract_training_data(**{**arguments, **overrides})


def test_training_data_extracted_in_the_tab_becomes_the_training_data(appdir, tmp_path):
    _annotated(tmp_path, [(1, 2, "A"), (8, 9, "A"), (15, 16, "B"), (22, 23, "B")])

    folder, shown, refusal, table, _ = _extract(tmp_path, non_event_segments=2)

    background = loc.localize("training-tab-classes-note-background")
    assert folder == shown == str(tmp_path / "train")
    assert refusal["value"] == ""
    assert table["value"] == [["A", 2, ""], ["B", 2, ""], ["Noise", 2, background]]


@pytest.mark.parametrize(
    ("rows", "class_column", "name", "key", "fields"),
    [
        (
            [(1, 2, "A"), (8, 9, "A")],
            "Species",
            "ghost",
            "training-tab-annotations-without-audio-warning",
            {"recordings": "ghost"},
        ),
        (
            [(1, 2, ""), (8, 9, "A"), (15, 16, "A")],
            "Species",
            "rec",
            "training-tab-annotations-dropped-class-warning",
            {"count": 1},
        ),
        (
            [(1, 2, "A")],
            "Notes",
            "rec",
            "training-tab-annotations-no-class-column-error",
            {"columns": "Begin Time (s), End Time (s), Notes"},
        ),
    ],
    ids=["no audio", "no class", "no class column"],
)
def test_what_the_extraction_leaves_out_is_shown_in_the_gui_language(
    appdir, monkeypatch, tmp_path, rows, class_column, name, key, fields
):
    shown = []
    monkeypatch.setattr(gr, "Warning", lambda message, **_: shown.append(message))
    _annotated(tmp_path, rows, class_column, name)

    try:
        _extract(tmp_path)
    except gr.Error as e:
        shown.append(e.message)

    assert loc.localize(key).format(**fields) in shown


def test_the_extraction_takes_the_class_column_and_speed_chosen_in_the_tab(
    appdir, tmp_path
):
    _annotated(
        tmp_path,
        [(1, 2, "Wren\tsong"), (8, 9, "Wren\tcall")],
        class_column="Species\tSound",
    )

    _extract(tmp_path, class_column="Sound", audio_speed=-2)

    assert sorted(
        (folder, sorted(os.listdir(tmp_path / "train" / folder)))
        for folder in os.listdir(tmp_path / "train")
    ) == [("call", ["rec_7.750s_9.250s.wav"]), ("song", ["rec_0.750s_2.250s.wav"])]


def test_a_class_column_no_table_has_is_named_in_the_gui_language(appdir, tmp_path):
    _annotated(tmp_path, [(1, 2, "A")])
    (tmp_path / "tables" / "species.csv").write_text("Code,Name\n", encoding="utf-8")

    with pytest.raises(gr.Error) as raised:
        _extract(tmp_path, class_column="Name")

    assert raised.value.message == loc.localize(
        "training-tab-annotations-no-class-column-error"
    ).format(columns="Begin Time (s), Code, End Time (s), Name, Species")


def test_picked_annotation_tables_offer_their_columns_with_the_class_column_chosen(
    appdir, monkeypatch, tmp_path
):
    _annotated(tmp_path, [(1, 2, "A")], class_column="Species\tCall type")
    monkeypatch.setattr(gu, "select_folder", lambda **_: str(tmp_path / "tables"))

    folder, shown, columns = train.select_annotation_tables()

    assert folder == shown == str(tmp_path / "tables")
    assert columns == gr.update(
        choices=["Begin Time (s)", "End Time (s)", "Species", "Call type"],
        value="Species",
    )


def test_the_extraction_cuts_at_the_audio_speed_and_threads_of_the_tab(appdir):
    with gr.Blocks() as demo:
        train.build_train_tab()

    (event,) = (e for e in demo.fns.values() if e.fn is train.extract_training_data)
    speed = _persisted(gr.Slider, "training-tab-audio-speed-slider-label")
    threads = _persisted(gr.Number, "training-tab-threads-number-label")

    assert event.inputs[5:7] == [speed, threads]
