import csv
import inspect
import logging
import multiprocessing
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from birdnet_analyzer.cli import train_parser
from birdnet_analyzer.train.core import train
from tests.models import pb_model_cached
from tests.params_files import TRAIN_FILE, tall_file, train_values


@patch("birdnet_analyzer.train.utils.train_model")
def test_train_cli_accepts_full_parser_surface(mock_train_model, tmp_path):
    input_dir, test_data, classifier_output = (
        str(tmp_path / name) for name in ("input", "test", "cc")
    )
    cache_path = str(tmp_path / "train_cache.npz")
    args = train_parser().parse_args(
        [
            input_dir,
            "--test_data",
            test_data,
            "--crop_mode",
            "smart",
            "--birdnet",
            "2.4",
            "--device",
            "gpu:1",
            "-o",
            classifier_output,
            "--epochs",
            "3",
            "--val_split",
            "0.25",
            "--learning_rate",
            "0.001",
            "--focal-loss",
            "--focal-loss-gamma",
            "2.5",
            "--focal-loss-alpha",
            "0.5",
            "--hidden_units",
            "16",
            "--dropout",
            "0.3",
            "--label_smoothing",
            "--mixup",
            "--upsampling_ratio",
            "0.5",
            "--upsampling_mode",
            "mean",
            "--model_formats",
            "tflite",
            "raven",
            "detached",
            "--model_save_mode",
            "append",
            "--save_cache_to",
            cache_path,
            "--fmin",
            "100",
            "--fmax",
            "10000",
            "--audio_speed",
            "1.1",
            "--threads",
            "2",
            "--overlap",
            "1.5",
            "-b",
            "4",
            "--autotune",
            "--autotune_trials",
            "3",
            "--autotune_n_repeats",
            "2",
            "--autotune_n_splits",
            "2",
            "--autotune_metric",
            "val_AUROC",
        ]
    )
    kwargs = vars(args)
    kwargs.pop("load_params")

    train(**kwargs)

    mock_train_model.assert_called_once()
    call_args, call_kwargs = mock_train_model.call_args
    assert call_args[0] == input_dir
    assert call_kwargs["output"] == classifier_output
    assert call_kwargs["test_data"] == test_data
    assert call_kwargs["crop_mode"] == "smart"
    assert call_kwargs["model_formats"] == ["tflite", "raven", "detached"]
    assert call_kwargs["model_save_mode"] == "append"
    assert call_kwargs["save_cache_to"] == cache_path
    assert call_kwargs["autotune"] is True
    assert call_kwargs["autotune_metric"] == "val_AUROC"
    assert call_kwargs["birdnet"] == "2.4"
    assert call_kwargs["device"] == "GPU:1"


@pytest.mark.timeout(300)
@pytest.mark.skipif(not pb_model_cached("3.0"), reason="3.0 pb model not cached")
def test_a_classifier_trained_on_the_example_folder_analyses_the_soundscape(
    tmp_path, capsys, caplog
):
    from birdnet_analyzer import analyze, params
    from birdnet_analyzer.config import OUTPUT_CSV_FILENAME, TRAIN_PARAMS_SUFFIX

    classifier = str(tmp_path / "cc")

    with caplog.at_level(logging.INFO, logger="birdnet_analyzer"):
        train(
            "tests/data/training", output=classifier, epochs=1, model_formats=["tflite"]
        )

    assert "TensorSpec" not in capsys.readouterr().out
    assert caplog.messages[-1] == f"The classifier is saved in {classifier}.tflite"
    analyze(
        "birdnet_analyzer/example/soundscape.wav",
        str(tmp_path / "out"),
        classifier=classifier + ".tflite",
        rtype="csv",
        min_conf=0,
    )

    detections = pd.read_csv(tmp_path / "out" / OUTPUT_CSV_FILENAME)
    assert len(detections) > 0
    assert set(detections["Common name"]) <= {"a", "b", "c"}
    assert params.load_train_params(classifier + TRAIN_PARAMS_SUFFIX)["epochs"] == 1


@patch("birdnet_analyzer.train.utils.train_model")
def test_the_cli_writes_no_training_cache_unless_asked(mock_train_model, tmp_path):
    kwargs = vars(train_parser().parse_args([str(tmp_path)]))
    kwargs.pop("load_params")

    train(**kwargs)

    assert mock_train_model.call_args[1]["save_cache_to"] is None


def _recorded_learning_rate(output):
    from birdnet_analyzer import params
    from birdnet_analyzer.config import TRAIN_PARAMS_SUFFIX

    return params.load_train_params(output + TRAIN_PARAMS_SUFFIX)["learning_rate"]


@pytest.mark.usefixtures("synthetic_training_data", "export_model_in_place")
@pytest.mark.parametrize(
    ("recorded", "argv", "learning_rate"),
    [
        (None, [], 0.1),
        (None, ["--birdnet", "2.4"], 0.01),
        ("3.0", [], 0.05),
        ("3.0", ["--birdnet", "2.4"], 0.01),
        ("3.0", ["--birdnet", "2.4", "--learning_rate", "0.02"], 0.02),
    ],
    ids=["3.0", "2.4", "restored", "restored for 3.0", "given"],
)
def test_the_learning_rate_the_cli_trains_with(
    monkeypatch, tmp_path, recorded, argv, learning_rate
):
    from birdnet_analyzer.train import utils as train_utils
    from birdnet_analyzer.train.cli import train_kwargs

    monkeypatch.setattr(
        train_utils.model, "save_linear_classifier", lambda *a, **k: None
    )
    output = str(tmp_path / "cc")

    if recorded:
        file = tall_file(
            tmp_path,
            train_values(**{"BirdNET model version": recorded, "Learning rate": 0.05}),
            name=TRAIN_FILE,
        )
        argv = [*argv, "--load_params", file, "--model_formats", "tflite"]

    train(**train_kwargs(["unused", "-o", output, "--epochs", "1", *argv]))

    assert _recorded_learning_rate(output) == learning_rate


@pytest.mark.usefixtures("export_model_in_place")
def test_a_learning_rate_recorded_for_3_0_is_not_used_on_a_2_4_cache(
    monkeypatch, tmp_path, caplog
):
    from birdnet_analyzer.train import utils as train_utils
    from birdnet_analyzer.train.cli import train_kwargs

    monkeypatch.setattr(
        train_utils.model, "save_linear_classifier", lambda *a, **k: None
    )
    rng = np.random.default_rng(0)
    y = np.repeat(np.eye(2, dtype="float32"), 20, axis=0)
    x = (rng.normal(size=(40, 1024)) + 2 * y[:, :1]).astype("float32")
    cache = str(tmp_path / "cache.npz")
    train_utils._save_to_cache(
        cache, x, y, np.array([]), np.array([]), ["a", "b"], model_version="2.4"
    )
    file = tall_file(
        tmp_path,
        train_values(**{"BirdNET model version": "3.0", "Learning rate": 0.05}),
        name=TRAIN_FILE,
    )
    output = str(tmp_path / "cc")
    argv = [cache, "--load_params", file, "-o", output, "--model_formats", "tflite"]

    train(**train_kwargs([*argv, "--epochs", "1"]))

    assert _recorded_learning_rate(output) == 0.01
    assert "recorded for BirdNET 3.0" in caplog.text


@pytest.mark.usefixtures("synthetic_training_data", "export_model_in_place")
@pytest.mark.parametrize(("learning_rate", "warned"), [(None, True), (0.003, False)])
def test_hidden_units_at_the_default_learning_rate_draw_a_warning(
    monkeypatch, tmp_path, caplog, learning_rate, warned
):
    from birdnet_analyzer.train import utils as train_utils

    monkeypatch.setattr(
        train_utils.model, "save_linear_classifier", lambda *a, **k: None
    )

    train(
        "unused",
        output=str(tmp_path / "cc"),
        epochs=1,
        hidden_units=8,
        learning_rate=learning_rate,
    )

    assert ("without hidden units" in caplog.text) is warned


@pytest.mark.parametrize("argument", ["autotune_n_splits", "device"])
def test_the_api_and_the_cli_have_the_same_default(argument):
    api_default = inspect.signature(train).parameters[argument].default

    assert api_default == train_parser().get_default(argument)


def test_val_loss_is_not_an_autotune_metric_on_the_cli():
    with pytest.raises(SystemExit):
        train_parser().parse_args(["input", "--autotune_metric", "val_loss"])


def test_val_loss_is_rejected_before_the_data_is_loaded(monkeypatch, tmp_path):
    from birdnet_analyzer.train import utils as train_utils

    def load(*args, **kwargs):
        pytest.fail("the training data was loaded")

    monkeypatch.setattr(train_utils, "_load_training_data", load)

    with pytest.raises(ValueError, match="val_loss"):
        train_utils.train_model(
            "unused",
            output=str(tmp_path / "cc"),
            autotune=True,
            autotune_metric="val_loss",
        )


def test_binary_data_is_stratified_on_its_column():
    from birdnet_analyzer.train.utils import _stratification_labels

    y = np.array([[1], [0], [0], [1]], dtype="float32")

    assert _stratification_labels(y, True).tolist() == [1, 0, 0, 1]


def test_single_label_strata_keep_non_events_and_negatives_apart():
    from birdnet_analyzer.train.utils import _stratification_labels

    y = np.array([[1, 0, 0], [0, 0, 1], [0, 0, 0], [-1, 0, 0], [0, 1, 0]])

    strata = _stratification_labels(y, False)

    assert strata[[0, 4, 1]].tolist() == [0, 1, 2]
    assert len(set(strata.tolist())) == 5


def test_every_label_trains_in_every_multi_label_fold():
    from birdnet_analyzer.train.utils import _kfold_splits

    y = np.array(
        [[1, 0, 0]] * 8 + [[0, 1, 0]] * 8 + [[1, 1, 0]] * 2 + [[0, 1, 1]] * 2,
        dtype="float32",
    )

    for train_idx, _ in _kfold_splits(y, 2, 1, False, True, np.arange(20)):
        assert np.all(np.any(y[train_idx] > 0, axis=0))


@pytest.mark.parametrize("is_multi_label", [False, True])
def test_negative_label_rows_train_in_every_fold_and_never_validate(is_multi_label):
    from birdnet_analyzer.train.utils import _kfold_splits

    y = np.zeros((24, 3), dtype="float32")
    y[:6, 0] = y[6:12, 1] = y[12:18, 2] = 1
    y[18:21, 0] = -1
    if is_multi_label:
        y[18:21, 1] = 1
    negatives = set(range(18, 21))
    validated = []

    for train_idx, val_idx in _kfold_splits(
        y, 3, 1, False, is_multi_label, np.arange(24)
    ):
        assert negatives <= set(train_idx)
        assert not negatives & set(val_idx)
        assert not set(train_idx) & set(val_idx)
        validated.extend(val_idx)

    assert sorted(validated) == sorted(set(range(24)) - negatives)


def test_binary_folds_are_stratified():
    from birdnet_analyzer.train.utils import _kfold_splits

    y = np.zeros((30, 1), dtype="float32")
    y[:10] = 1

    for _, val_idx in _kfold_splits(y, 5, 1, True, False, np.arange(30)):
        assert y[val_idx].sum() == 2


def test_non_event_rows_form_their_own_stratum():
    from birdnet_analyzer.train.utils import _kfold_splits

    y = np.zeros((25, 2), dtype="float32")
    y[:10, 0] = y[10:20, 1] = 1

    for _, val_idx in _kfold_splits(y, 5, 1, False, False, np.arange(25)):
        assert np.sum(y[val_idx].sum(axis=1) == 0) == 1


def test_every_fold_validates_whole_files_and_trains_a_class_of_one_file():
    from birdnet_analyzer.train.utils import _kfold_splits

    files = np.repeat(np.arange(13), 3)
    y = np.zeros((39, 3), dtype="float32")
    y[:3, 2] = y[3:21, 0] = y[21:, 1] = 1
    validated = []

    for train_idx, val_idx in _kfold_splits(y, 3, 1, False, False, files):
        assert not set(files[train_idx]) & set(files[val_idx])
        assert {0, 1, 2} <= set(train_idx)
        assert [len(set(files[val_idx][y[val_idx, c] == 1])) for c in (0, 1)] == [2, 2]
        validated.extend(files[val_idx])

    assert sorted(validated) == list(np.repeat(np.arange(1, 13), 3))


def test_more_folds_than_files_of_any_class_are_refused():
    from birdnet_analyzer.train.utils import _kfold_splits

    y = np.repeat(np.eye(3, dtype="float32"), 12, axis=0)

    with pytest.raises(ValueError, match="5 folds needs a class with at least 5 files"):
        list(_kfold_splits(y, 5, 1, False, False, np.repeat(np.arange(12), 3)))


def test_off_grid_defaults_are_snapped_to_the_search_space(caplog):
    from birdnet_analyzer.train.utils import _search_space, _snap_to_search_space

    defaults = {
        "hidden_units": 300,
        "dropout": 0.1,
        "batch_size": 32,
        "learning_rate": 0.5,
        "upsampling_ratio": 0.3,
        "upsampling_mode": "smote",
        "weight_decay": 0.0,
        "mixup": False,
        "focal_loss_alpha": 0.25,
    }

    with caplog.at_level("INFO", logger="birdnet_analyzer.train.utils"):
        snapped = _snap_to_search_space(defaults, _search_space(False))

    assert snapped == {
        "hidden_units": 256,
        "dropout": 0.0,
        "batch_size": 32,
        "learning_rate": 0.1,
        "upsampling_ratio": 0.25,
        "weight_decay": 1e-6,
        "mixup": False,
        "focal_loss_alpha": 0.25,
    }
    assert len(caplog.records) == 6


def test_multi_label_defaults_lose_upsampling_modes_other_than_repeat():
    from birdnet_analyzer.train.utils import _search_space, _snap_to_search_space

    space = _search_space(True)

    assert _snap_to_search_space({"upsampling_mode": "mean"}, space) == {}
    assert _snap_to_search_space({"upsampling_mode": "repeat"}, space) == {
        "upsampling_mode": "repeat"
    }


def test_the_evaluation_leaves_out_rows_with_negative_labels():
    from birdnet_analyzer.train.utils import evaluate_model

    y = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [1, -1]], dtype="float32")
    logits = np.where(y > 0, 3.0, -3.0).astype("float32")
    classifier = MagicMock()
    classifier.predict.side_effect = lambda rows: logits[rows[:, 0]]

    metrics = evaluate_model(classifier, np.arange(6).reshape(-1, 1), y, ["a", "b"])

    assert set(metrics["class_metrics"]) == {"a", "b"}
    assert metrics["class_distribution"]["b"]["count"] == 3
    assert metrics["class_distribution"]["a"]["count"] == 2


def _synthetic_training_data(version="3.0"):
    rng = np.random.default_rng(0)
    y = np.zeros((40, 2), dtype="float32")
    y[:20, 0] = 1
    y[20:, 1] = 1
    x = (rng.normal(size=(40, 8)) + 2 * y[:, :1]).astype("float32")

    return (
        x,
        y,
        np.arange(40),
        np.array([]),
        np.array([]),
        ["a", "b"],
        False,
        False,
        version,
    )


def _files_of_labels(
    monkeypatch, files_per_label, labels, is_binary=False, is_multi_label=False
):
    """Loads four rows per file for each (label vector, number of files) pair."""
    from birdnet_analyzer.train import utils as train_utils

    y = np.array(
        [vector for vector, n in files_per_label for _ in range(4 * n)],
        dtype="float32",
    )
    files = np.repeat(np.arange(len(y) // 4), 4)
    x = (np.random.default_rng(0).normal(size=(len(y), 8)) + y[:, :1]).astype("float32")
    data = (
        *(x, y, files, np.array([]), np.array([]), labels),
        *(is_binary, is_multi_label, "3.0"),
    )
    monkeypatch.setattr(train_utils, "_load_training_data", lambda *a, **k: data)


@pytest.mark.parametrize(
    ("files_per_label", "is_multi_label", "named"),
    [
        ([([1, 0], 5), ([0, 1], 1), ([0, 0], 1)], False, "b, non-event"),
        ([([1, 0], 5), ([0, 1], 1), ([-1, 1], 2)], True, "b"),
    ],
    ids=["single-label", "multi-label with a negative label"],
)
def test_classes_of_one_file_train_and_are_named_as_left_out_of_the_validation(
    monkeypatch, tmp_path, caplog, files_per_label, is_multi_label, named
):
    from birdnet_analyzer.train.utils import train_model

    _files_of_labels(
        monkeypatch, files_per_label, ["a", "b"], is_multi_label=is_multi_label
    )

    train_model("unused", output=str(tmp_path / "cc"), epochs=1, model_formats=[])

    assert f"the validation score does not cover them: {named}\n" in caplog.text


@pytest.mark.usefixtures("fit_refused")
@pytest.mark.parametrize(
    ("files_per_label", "is_binary"),
    [
        ([([1, 0], 1), ([0, 1], 1)], False),
        ([([1, 0], 1), ([0, 1], 1), ([0, 0], 5)], False),
        ([([1], 5), ([0], 1)], True),
        ([([1], 1), ([0], 5)], True),
    ],
    ids=["one file each", "only non-events", "one non-event file", "one class file"],
)
def test_a_training_with_too_few_files_to_validate_on_is_refused(
    monkeypatch, tmp_path, files_per_label, is_binary
):
    from birdnet_analyzer.train.utils import train_model

    labels = ["a"] if is_binary else ["a", "b"]
    _files_of_labels(monkeypatch, files_per_label, labels, is_binary)

    with pytest.raises(ValueError, match="Too few files") as error:
        train_model("unused", output=str(tmp_path / "cc"), model_formats=[])

    assert error.value.key == "validation-too-few-files-to-validate"


@pytest.mark.parametrize(
    ("crop_mode", "warned"), [("segments", True), ("smart", True), ("center", False)]
)
def test_a_cache_without_its_files_trains_with_a_warning_if_files_gave_several_samples(
    tmp_path, caplog, crop_mode, warned
):
    from birdnet_analyzer.train import utils as train_utils

    x, y, *_ = _synthetic_training_data()
    cache = str(tmp_path / "cache.npz")
    train_utils._save_to_cache(
        cache, x, y, np.array([]), np.array([]), ["a", "b"], crop_mode=crop_mode
    )

    train_utils.train_model(
        cache, output=str(tmp_path / "cc"), epochs=1, model_formats=[]
    )

    assert ("does not record the file" in caplog.text) is warned


@pytest.fixture
def synthetic_training_data(monkeypatch):
    from birdnet_analyzer.train import utils as train_utils

    monkeypatch.setattr(
        train_utils,
        "_load_training_data",
        lambda *a, model_version="3.0", **k: _synthetic_training_data(model_version),
    )


@pytest.fixture
def export_model_in_place(monkeypatch):
    from birdnet_analyzer import base_models

    monkeypatch.setattr(base_models.BaseModel, "fetch", lambda self: None)


@pytest.fixture
def fit_refused(monkeypatch):
    from birdnet_analyzer.train import utils as train_utils

    def fit(*args, **kwargs):
        pytest.fail("the classifier was fitted")

    monkeypatch.setattr(train_utils.model, "train_linear_classifier", fit)


def _autotune(monkeypatch, tmp_path, **kwargs):
    """Runs a real two-epoch autotune; returns the pruning monitors and the study."""
    import keras
    import optuna
    import optuna_integration.keras

    from birdnet_analyzer.train.utils import train_model

    monitors = []
    studies = []

    class RecordingPruningCallback(keras.callbacks.Callback):
        def __init__(self, trial, monitor):
            super().__init__()
            monitors.append(monitor)

    create_study = optuna.create_study

    def recording_create_study(**study_kwargs):
        studies.append(create_study(**study_kwargs))
        return studies[-1]

    monkeypatch.setattr(
        optuna_integration.keras, "KerasPruningCallback", RecordingPruningCallback
    )
    monkeypatch.setattr(optuna, "create_study", recording_create_study)

    train_model(
        "unused",
        output=str(tmp_path / "cc"),
        epochs=2,
        model_formats=[],
        autotune=True,
        **kwargs,
    )

    return monitors, studies[0]


@pytest.mark.usefixtures("synthetic_training_data")
@pytest.mark.parametrize("metric", ["val_AUPRC", "val_AUROC"])
def test_autotune_prunes_and_maximises_the_tuned_metric(monkeypatch, tmp_path, metric):
    import optuna

    monitors, study = _autotune(
        monkeypatch, tmp_path, autotune_trials=2, autotune_metric=metric
    )

    assert monitors
    assert set(monitors) == {metric}
    assert study.direction == optuna.study.StudyDirection.MAXIMIZE


@pytest.mark.usefixtures("synthetic_training_data")
@pytest.mark.parametrize(
    ("metric", "other"), [("val_AUPRC", "val_AUROC"), ("val_AUROC", "val_AUPRC")]
)
def test_a_trial_scores_the_mean_restored_epoch_over_its_splits(
    monkeypatch, tmp_path, metric, other
):
    import optuna

    from birdnet_analyzer.train import utils as train_utils

    x = _synthetic_training_data()[0]
    fits = iter([([0.5, 0.8, 0.8009, 0.3], 2), ([0.6, 0.7, 0.2, 0.1], 0)])
    calls = []
    studies = []

    def fake_train(classifier, x_train, y_train, x_val, y_val, **kwargs):
        calls.append((x_train, x_val, kwargs))
        curve, kept = next(fits, ([0.5, 0.6], 1))
        history = MagicMock(epoch=list(range(len(curve))), restored_epoch=kept)
        history.history = {
            metric: curve,
            other: [0.9] + [0.1] * (len(curve) - 1),
            "val_loss": [0.1] + [0.9] * (len(curve) - 1),
        }
        return classifier, history

    create_study = optuna.create_study

    def recording_create_study(**study_kwargs):
        studies.append(create_study(**study_kwargs))
        return studies[-1]

    monkeypatch.setattr(train_utils.model, "train_linear_classifier", fake_train)
    monkeypatch.setattr(optuna, "create_study", recording_create_study)

    train_utils.train_model(
        "unused",
        output=str(tmp_path / "cc"),
        epochs=4,
        model_formats=[],
        autotune=True,
        autotune_trials=1,
        autotune_n_splits=2,
        autotune_metric=metric,
    )

    assert studies[0].direction == optuna.study.StudyDirection.MAXIMIZE
    assert studies[0].trials[0].value == pytest.approx((0.8009 + 0.6) / 2)
    assert len(calls) == 3
    assert all(k["monitor"] == metric and k["monitor_mode"] == "max" for *_, k in calls)

    for x_train, x_val, _ in calls[:2]:
        trained = {row.tobytes() for row in x_train}

        assert len(x_val)
        assert not any(row.tobytes() in trained for row in x_val)
        assert len(trained) + len(x_val) == len(x)


def test_tuning_and_early_stopping_never_see_the_test_data(monkeypatch, tmp_path):
    from birdnet_analyzer.train import utils as train_utils

    x, y, *_ = _synthetic_training_data()
    x_test = np.full((6, 8), 99.0, dtype="float32")
    y_test = np.repeat(np.eye(2, dtype="float32"), 3, axis=0)
    monkeypatch.setattr(
        train_utils,
        "_load_training_data",
        lambda *a, **k: (x, y, None, x_test, y_test, ["a", "b"], False, False, "3.0"),
    )
    fits = []
    evaluated = []
    train = train_utils.model.train_linear_classifier

    def recording_train(classifier, x_train, y_train, x_val, y_val, **kwargs):
        fits.append((x_train, x_val))
        return train(classifier, x_train, y_train, x_val, y_val, **kwargs)

    def recording_evaluate(classifier, x_eval, y_eval, labels):
        evaluated.append(x_eval)
        return {}

    monkeypatch.setattr(train_utils.model, "train_linear_classifier", recording_train)
    monkeypatch.setattr(train_utils, "evaluate_model", recording_evaluate)

    train_utils.train_model(
        "unused",
        output=str(tmp_path / "cc"),
        epochs=2,
        model_formats=[],
        autotune=True,
        autotune_trials=1,
        autotune_n_splits=2,
    )

    assert len(fits) == 3
    assert not any(np.any(part == 99) for fit in fits for part in fit)
    assert len(evaluated) == 1
    assert np.all(evaluated[0] == 99)


@pytest.mark.parametrize("autotune", [False, True])
@pytest.mark.parametrize("test_data", [None, "test"])
def test_a_validation_split_of_zero_is_rejected_before_loading(
    monkeypatch, tmp_path, autotune, test_data
):
    from birdnet_analyzer.train import utils as train_utils

    def load(*args, **kwargs):
        pytest.fail("the training data was loaded")

    monkeypatch.setattr(train_utils, "_load_training_data", load)

    with pytest.raises(ValueError, match="validation split"):
        train_utils.train_model(
            "unused",
            output=str(tmp_path / "cc"),
            test_data=test_data,
            autotune=autotune,
            autotune_n_splits=3,
            val_split=0.0,
        )


def test_autotune_needs_at_least_one_trial(monkeypatch, tmp_path):
    from birdnet_analyzer.train import utils as train_utils

    def load(*args, **kwargs):
        pytest.fail("the training data was loaded")

    monkeypatch.setattr(train_utils, "_load_training_data", load)

    with pytest.raises(ValueError, match="trial"):
        train_utils.train_model(
            "unused", output=str(tmp_path / "cc"), autotune=True, autotune_trials=0
        )


@pytest.mark.usefixtures("synthetic_training_data")
def test_the_params_file_records_the_autotune_metric(tmp_path):
    from birdnet_analyzer import params
    from birdnet_analyzer.config import TRAIN_PARAMS_SUFFIX
    from birdnet_analyzer.train.utils import train_model

    train_model(
        "unused",
        output=str(tmp_path / "cc"),
        epochs=1,
        model_formats=[],
        autotune_metric="val_AUROC",
    )

    recorded = params.load_train_params(str(tmp_path / "cc") + TRAIN_PARAMS_SUFFIX)

    assert recorded["autotune_metric"] == "val_AUROC"


def test_the_result_tables_take_a_label_outside_the_windows_code_page(
    monkeypatch, tmp_path
):
    from birdnet_analyzer.train import utils as train_utils

    x, y, *_ = _synthetic_training_data()
    labels = ["Wellington Tree Wētā", "b"]
    monkeypatch.setattr(
        train_utils,
        "_load_training_data",
        lambda *a, **k: (x, y, None, x[::4], y[::4], labels, False, False, "3.0"),
    )

    train_utils.train_model(
        "unused", output=str(tmp_path / "cc"), epochs=1, model_formats=[]
    )

    for suffix in ("_sample_counts.csv", "_evaluation.csv"):
        with open(str(tmp_path / "cc") + suffix, encoding="utf-8", newline="") as f:
            assert labels[0] in {row[0] for row in csv.reader(f)}


@pytest.mark.parametrize("always_a", [False, True])
def test_the_evaluation_file_lists_a_class_it_could_not_score_without_scores(
    monkeypatch, tmp_path, caplog, always_a
):
    from birdnet_analyzer.train import utils as train_utils

    x, y, *_ = _synthetic_training_data()
    y_test = y[::4].copy()
    y_test[:, 1] = 0

    if always_a:
        y_test[:, 0] = 1

    monkeypatch.setattr(
        train_utils,
        "_load_training_data",
        lambda *a, **k: (x, y, None, x[::4], y_test, ["a", "b"], False, False, "3.0"),
    )

    train_utils.train_model(
        "unused", output=str(tmp_path / "cc"), epochs=1, model_formats=[]
    )

    with open(
        str(tmp_path / "cc") + "_evaluation.csv", encoding="utf-8", newline=""
    ) as f:
        rows = {row[0]: row[1:] for row in csv.reader(f)}

    no_samples = "Not evaluated: the test data has no samples of this class"
    assert rows["Class"][-1] == "Note"
    assert rows["b"] == [*[""] * 13, "0", "0.00", no_samples]

    if always_a:
        assert rows["OVERALL (Macro-avg)"] == [""] * 16
        assert rows["a"][-1] == (
            "Not evaluated: the test data has no samples without this class"
        )
        assert "No class could be evaluated" in caplog.text
    else:
        assert list(rows) == ["Class", "OVERALL (Macro-avg)", "b", "a"]
        assert rows["OVERALL (Macro-avg)"][:8] == rows["a"][:8]
        assert rows["a"][-1] == ""


@pytest.mark.usefixtures("synthetic_training_data", "export_model_in_place")
def test_the_params_file_reads_back_as_the_arguments_of_the_training(
    monkeypatch, tmp_path
):
    from birdnet_analyzer import params
    from birdnet_analyzer.config import TRAIN_PARAMS_SUFFIX
    from birdnet_analyzer.train import utils as train_utils

    for save in ("save_linear_classifier", "save_raven_model"):
        monkeypatch.setattr(train_utils.model, save, lambda *args, **kwargs: None)

    arguments = {
        "model_formats": ["tflite", "raven"],
        "model_save_mode": "append",
        "fmin": 150,
        "fmax": 12000,
        "audio_speed": 2.0,
        "crop_mode": "segments",
        "overlap": 1.5,
        "autotune": False,
        "autotune_trials": 7,
        "autotune_n_splits": 3,
        "autotune_n_repeats": 2,
        "autotune_metric": "val_AUROC",
        "epochs": 1,
        "batch_size": 8,
        "learning_rate": 0.0005,
        "hidden_units": 16,
        "dropout": 0.25,
        "label_smoothing": True,
        "mixup": True,
        "use_focal_loss": True,
        "focal_loss_gamma": 3.0,
        "focal_loss_alpha": 0.5,
        "upsampling_mode": "mean",
        "upsampling_ratio": 0.5,
        "birdnet": "3.0",
    }

    train_utils.train_model("unused", output=str(tmp_path / "cc"), **arguments)

    assert params.load_train_params(str(tmp_path / "cc") + TRAIN_PARAMS_SUFFIX) == {
        "classifier_name": "cc",
        **arguments,
    }


@pytest.mark.usefixtures("synthetic_training_data")
def test_off_grid_defaults_run_as_the_first_trial(monkeypatch, tmp_path):
    _, study = _autotune(
        monkeypatch,
        tmp_path,
        autotune_trials=1,
        dropout=0.1,
        upsampling_ratio=0.3,
        upsampling_mode="smote",
    )

    assert study.trials[0].state.name == "COMPLETE"
    assert study.trials[0].params["dropout"] == 0.0
    assert study.trials[0].params["upsampling_ratio"] == 0.25


@pytest.mark.usefixtures("synthetic_training_data")
def test_a_pruned_trial_still_clears_the_keras_session(monkeypatch, tmp_path):
    import keras
    import optuna
    import optuna_integration.keras

    from birdnet_analyzer.train.utils import train_model

    class PruneTheFirstTrial(keras.callbacks.Callback):
        def __init__(self, trial, monitor):
            super().__init__()
            self.trial = trial

        def on_epoch_end(self, epoch, logs=None):
            if self.trial.number == 0:
                raise optuna.TrialPruned

    cleared = []
    clear_session = keras.backend.clear_session

    def recording_clear_session(*args, **kwargs):
        cleared.append(True)
        return clear_session(*args, **kwargs)

    monkeypatch.setattr(
        optuna_integration.keras, "KerasPruningCallback", PruneTheFirstTrial
    )
    monkeypatch.setattr(keras.backend, "clear_session", recording_clear_session)

    train_model(
        "unused",
        output=str(tmp_path / "cc"),
        epochs=2,
        model_formats=[],
        autotune=True,
        autotune_trials=2,
    )

    assert len(cleared) == 2


@pytest.mark.usefixtures("synthetic_training_data")
def test_the_first_autotune_trial_runs_the_given_weight_decay(monkeypatch, tmp_path):
    _, study = _autotune(monkeypatch, tmp_path, autotune_trials=1, weight_decay=0.0005)

    assert study.trials[0].params["weight_decay"] == 0.0005


@pytest.mark.usefixtures("synthetic_training_data")
def test_autotune_accepts_a_weight_decay_of_zero(monkeypatch, tmp_path):
    _, study = _autotune(monkeypatch, tmp_path, autotune_trials=1, weight_decay=0.0)

    assert study.trials[0].params["weight_decay"] > 0


@pytest.mark.usefixtures("synthetic_training_data")
def test_only_the_first_split_of_a_trial_reports_to_the_pruner(monkeypatch, tmp_path):
    monitors, _ = _autotune(
        monkeypatch, tmp_path, autotune_trials=1, autotune_n_splits=2
    )

    assert len(monitors) == 1


@pytest.mark.usefixtures("synthetic_training_data", "export_model_in_place")
@pytest.mark.parametrize(
    "failing", ["train_linear_classifier", "save_linear_classifier"]
)
def test_a_training_failure_reaches_the_caller_unchanged(
    monkeypatch, tmp_path, failing
):
    from birdnet_analyzer.train import utils as train_utils

    boom = RuntimeError("boom")

    def fail(*args, **kwargs):
        raise boom

    monkeypatch.setattr(train_utils.model, failing, fail)

    with pytest.raises(RuntimeError) as error:
        train_utils.train_model("unused", output=str(tmp_path / "cc"), epochs=1)

    assert error.value is boom


@pytest.mark.usefixtures("synthetic_training_data", "fit_refused")
@pytest.mark.parametrize("autotune", [False, True])
@pytest.mark.parametrize("model_formats", [["tflite"], ["raven"], "raven"])
def test_a_missing_export_model_ends_training_before_the_fit(
    monkeypatch, tmp_path, model_formats, autotune
):
    from birdnet.utils.downloads import DownloadError

    from birdnet_analyzer.train.utils import train_model

    monkeypatch.setenv("BIRDNET_APP_DATA", str(tmp_path / "models"))
    monkeypatch.setenv("BIRDNET_OFFLINE", "1")

    with pytest.raises(DownloadError):
        train_model(
            "unused",
            output=str(tmp_path / "cc"),
            model_formats=model_formats,
            autotune=autotune,
        )

    assert not list(tmp_path.glob("cc*"))


@pytest.mark.usefixtures("fit_refused")
def test_the_export_model_is_fetched_for_the_version_of_the_cache(
    monkeypatch, tmp_path
):
    from birdnet_analyzer import base_models
    from birdnet_analyzer.train import utils as train_utils

    *data, _ = _synthetic_training_data()
    monkeypatch.setattr(
        train_utils, "_load_training_data", lambda *a, **k: (*data, "2.4")
    )
    fetched = []

    class Fetched(Exception):
        pass

    def fetch(base):
        fetched.append(base.version)
        raise Fetched

    monkeypatch.setattr(base_models.BaseModel, "fetch", fetch)

    with pytest.raises(Fetched):
        train_utils.train_model("unused", output=str(tmp_path / "cc"), birdnet="3.0")

    assert fetched == ["2.4"]


@pytest.mark.usefixtures("fit_refused")
def test_a_cache_of_an_unsupported_version_fails_before_the_fit(monkeypatch, tmp_path):
    from birdnet_analyzer.train import utils as train_utils

    *data, _ = _synthetic_training_data()
    monkeypatch.setattr(
        train_utils, "_load_training_data", lambda *a, **k: (*data, "9.9")
    )

    with pytest.raises(ValueError, match="Unsupported BirdNET version"):
        train_utils.train_model("unused", output=str(tmp_path / "cc"), model_formats=[])


@pytest.mark.usefixtures("synthetic_training_data")
@pytest.mark.parametrize("model_formats", [["detached"], []])
def test_training_without_a_tflite_or_raven_export_fetches_no_model(
    monkeypatch, tmp_path, model_formats
):
    from birdnet_analyzer import base_models
    from birdnet_analyzer.config import TRAIN_PARAMS_SUFFIX
    from birdnet_analyzer.train import utils as train_utils

    def fetch(base):
        pytest.fail("the export model was fetched")

    monkeypatch.setattr(base_models.BaseModel, "fetch", fetch)
    monkeypatch.setattr(
        train_utils.model, "save_detached_classifier", lambda *args, **kwargs: None
    )

    train_utils.train_model(
        "unused", output=str(tmp_path / "cc"), epochs=1, model_formats=model_formats
    )

    assert (tmp_path / f"cc{TRAIN_PARAMS_SUFFIX}").is_file()


def _cuda_devices_of_a_new_process():
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ.get('CUDA_VISIBLE_DEVICES', 'all'))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.mark.usefixtures("synthetic_training_data")
def test_processes_started_during_and_after_a_training_keep_the_gpus(
    monkeypatch, tmp_path
):
    from birdnet_analyzer.train.utils import train_model

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seen = []

    train_model(
        "unused",
        output=str(tmp_path / "cc"),
        epochs=1,
        model_formats=[],
        on_epoch_end=lambda epoch, logs: seen.append(_cuda_devices_of_a_new_process()),
    )
    seen.append(_cuda_devices_of_a_new_process())

    assert seen == ["all", "all"]


def _tensorflow_gpus_of_a_new_process():
    return int(
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import tensorflow as tf; "
                "print(len(tf.config.list_logical_devices('GPU')))",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[-1]
    )


def _train_in_a_new_process(cache, output, tf_first, queue):
    from concurrent.futures import ThreadPoolExecutor

    import tensorflow as tf

    before = 0

    if tf_first:
        with tf.device("/GPU:0"):
            tf.zeros(1024)

        tf.config.experimental.reset_memory_stats("GPU:0")
        before = tf.config.experimental.get_memory_info("GPU:0")["current"]

    with ThreadPoolExecutor(1) as gui_thread:
        gui_thread.submit(
            train,
            cache,
            output,
            epochs=2,
            model_formats=["tflite", "detached"],
            autotune=True,
            autotune_trials=2,
        ).result()

    gpus = tf.config.list_logical_devices("GPU")
    allocated = (
        tf.config.experimental.get_memory_info("GPU:0")["peak"] - before if gpus else 0
    )
    queue.put(
        {
            "gpus": len(gpus),
            "allocated_on_the_gpu": allocated,
            "gpus_of_a_later_process": _tensorflow_gpus_of_a_new_process(),
        }
    )


@pytest.mark.skipif(not pb_model_cached("3.0"), reason="3.0 pb model not cached")
@pytest.mark.parametrize("tf_first", [False, True], ids=["fresh", "tf on the gpu"])
def test_a_training_takes_nothing_on_the_gpu(monkeypatch, tmp_path, tf_first):
    from birdnet_analyzer.train import utils as train_utils

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    n_gpus = _tensorflow_gpus_of_a_new_process()

    if not n_gpus:
        pytest.skip("TensorFlow sees no GPU")

    rng = np.random.default_rng(0)
    y = np.repeat(np.eye(2, dtype="float32"), 30, axis=0)
    x = (rng.normal(size=(60, 1280)) + y[:, :1]).astype("float32")
    cache = str(tmp_path / "cache.npz")
    train_utils._save_to_cache(
        cache, x, y, x[::3], y[::3], ["a", "b"], model_version="3.0"
    )
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_train_in_a_new_process,
        args=(cache, str(tmp_path / "cc"), tf_first, queue),
    )
    process.start()

    try:
        process.join(100)
        assert process.exitcode == 0
        report = queue.get(timeout=5)
    finally:
        process.kill()

    assert report == {
        "gpus": n_gpus if tf_first else 0,
        "allocated_on_the_gpu": 0,
        "gpus_of_a_later_process": n_gpus,
    }
