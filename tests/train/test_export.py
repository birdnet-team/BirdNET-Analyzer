"""Real exports of a classifier head on each BirdNET base.

They need the base model's SavedModel, so each test skips unless that model is
already cached. CI pre-downloads the 3.0 one only.
"""

import csv
import json

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
keras = pytest.importorskip("keras")

# The 3.0 TFLite conversions pass 120 s on the macOS runners.
pytestmark = pytest.mark.timeout(300)

from birdnet_analyzer import model  # noqa: E402
from birdnet_analyzer.train.files import format_files  # noqa: E402
from tests.models import pb_model_cached  # noqa: E402

LABELS = ["Sci a_Common a", "Sci b_Common b", "Sci c_Common c"]


def _audio(base):
    # Noise, not digital silence: silence takes the 3.0 SavedModel to NaN scores.
    rng = np.random.default_rng(0)

    return rng.normal(0, 0.05, (1, base.segment_samples)).astype(np.float32)


needs_3_0 = pytest.mark.skipif(
    not pb_model_cached("3.0"), reason="3.0 pb model not cached"
)
needs_2_4 = pytest.mark.skipif(
    not pb_model_cached("2.4"), reason="2.4 pb model not cached"
)


def _head(version: str):
    # As train_model hands a classifier over: the activation popped.
    classifier = model.build_linear_classifier(
        len(LABELS), model.base_model(version).embeddings_dim
    )
    classifier.pop()

    return classifier


def _interpreter(path):
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()

    return interpreter


def _written(folder):
    return sorted(str(path) for path in folder.iterdir())


def _read_labels(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


@pytest.fixture(scope="module")
def tflite_export(tmp_path_factory):
    exports = {}

    def export(version):
        if version not in exports:
            path = tmp_path_factory.mktemp("export") / "cc.tflite"
            model.save_linear_classifier(
                _head(version), str(path), LABELS, version=version
            )
            exports[version] = path

        return exports[version]

    return export


@needs_3_0
def test_tflite_export_on_3_0_mirrors_the_official_model(tflite_export):
    path = tflite_export("3.0")
    base = model.base_model("3.0")

    interpreter = _interpreter(path)
    signature = interpreter.get_signature_list()["serving_default"]
    assert signature["inputs"] == ["x"]
    assert sorted(signature["outputs"]) == ["embeddings", "predictions"]

    runner = interpreter.get_signature_runner("serving_default")
    out = runner(x=_audio(base))
    assert out["predictions"].shape == (1, len(LABELS))
    assert out["embeddings"].shape == (1, base.embeddings_dim)
    assert out["predictions"].min() >= 0
    assert out["predictions"].max() <= 1
    assert _read_labels(path.with_name("cc_Labels.txt")) == LABELS
    assert _written(path.parent) == sorted(format_files(str(path), ["tflite"]))


@needs_3_0
def test_tflite_append_on_3_0_keeps_the_official_classes_first(tmp_path):
    path = tmp_path / "cc.tflite"
    base = model.base_model("3.0")
    _, official = base.load()

    model.save_linear_classifier(
        _head("3.0"), str(path), LABELS, mode="append", version="3.0"
    )

    runner = _interpreter(path).get_signature_runner("serving_default")
    out = runner(x=_audio(base))
    assert out["predictions"].shape == (1, len(official) + len(LABELS))
    assert out["predictions"].min() >= 0
    assert out["predictions"].max() <= 1
    assert _read_labels(tmp_path / "cc_Labels.txt") == [*official, *LABELS]


@needs_3_0
def test_raven_export_on_3_0_scores_probabilities_at_32_khz(tmp_path):
    path = tmp_path / "cc"
    base = model.base_model("3.0")

    model.save_raven_model(_head("3.0"), str(path), LABELS, version="3.0")

    loaded = tf.saved_model.load(str(path))
    basic = loaded.signatures["basic"]
    assert basic.structured_input_signature[1]["inputs"].shape.as_list() == [
        None,
        base.segment_samples,
    ]

    scores = basic(inputs=tf.constant(_audio(base)))["scores"].numpy()
    assert scores.shape == (1, len(LABELS))
    assert scores.min() >= 0
    assert scores.max() <= 1

    with open(path / "model_config.json", encoding="utf-8") as f:
        config = json.load(f)

    assert config["signatures"][0]["modelInputs"][0]["sampleRate"] == 32000.0
    assert "BirdNET 3.0" in config["modelDescription"]
    assert _read_labels(tmp_path / "cc_Labels.txt") == LABELS
    assert _written(tmp_path) == sorted(format_files(str(path), ["raven"]))


@needs_3_0
def test_detached_export_on_3_0_takes_1280_embeddings(tmp_path):
    base = model.base_model("3.0")
    head = _head("3.0")

    model.save_detached_classifier(
        head, str(tmp_path / "cc"), labels=LABELS, version="3.0"
    )

    interpreter = _interpreter(tmp_path / "cc_detached.tflite")
    (inp,) = interpreter.get_input_details()
    assert list(inp["shape"]) == [1, base.embeddings_dim]

    embeddings = np.random.default_rng(0).normal(0, 1, (1, base.embeddings_dim))
    embeddings = embeddings.astype(np.float32)
    interpreter.set_tensor(inp["index"], embeddings)
    interpreter.invoke()
    out = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
    logits = head.predict(embeddings, verbose=0)
    np.testing.assert_allclose(out, 1 / (1 + np.exp(-logits)), atol=1e-5)
    assert (tmp_path / "cc_detached" / "saved_model.pb").is_file()
    assert _read_labels(tmp_path / "cc_detached_Labels.txt") == LABELS
    assert _written(tmp_path) == sorted(
        format_files(str(tmp_path / "cc"), ["detached"])
    )


@needs_2_4
@pytest.mark.parametrize(("mode", "n_outputs"), [("replace", 3), ("append", 6522 + 3)])
def test_tflite_export_on_2_4_keeps_its_single_logit_output(tmp_path, mode, n_outputs):
    path = tmp_path / "cc.tflite"
    base = model.base_model("2.4")

    model.save_linear_classifier(
        _head("2.4"), str(path), LABELS, mode=mode, version="2.4"
    )

    interpreter = _interpreter(path)
    (inp,) = interpreter.get_input_details()
    (out,) = interpreter.get_output_details()
    assert list(inp["shape"]) == [1, base.segment_samples]
    assert list(out["shape"]) == [1, n_outputs]
    assert len(interpreter.get_signature_list()["serving_default"]["outputs"]) == 1


@pytest.mark.parametrize(
    "version",
    [pytest.param("3.0", marks=needs_3_0), pytest.param("2.4", marks=needs_2_4)],
)
def test_exports_run_through_the_analysis(tflite_export, version):
    """Batch size 2 would be rejected by birdnet for a 3.0 classifier, so the
    analysis settles it from the file's version; the sensitivity applies on both."""
    from birdnet_analyzer import model_utils

    path = tflite_export(version)

    def scores(sensitivity):
        result = model_utils.run_inference(
            "tests/data/embeddings/embeddings-dataset/s1/file01.wav",
            classifier=str(path),
            batch_size=2,
            sigmoid_sensitivity=sensitivity,
            min_confidence=0.0,
            top_k=None,
            n_workers=1,
        )
        order = np.argsort(result.species_ids, axis=-1)

        return np.take_along_axis(result.species_probs, order, axis=-1)

    assert model_utils.classifier_version(str(path)) == version
    plain = scores(1.0)
    raised = scores(1.25)
    assert plain.shape[-1] == len(LABELS)
    assert np.isfinite(plain).all()
    assert (raised >= plain).all()
    assert (raised > plain).any()


@pytest.mark.parametrize(
    "version",
    [pytest.param("3.0", marks=needs_3_0), pytest.param("2.4", marks=needs_2_4)],
)
def test_raven_append_keeps_the_official_scores(tmp_path, version):
    from birdnet_analyzer.train import custom_models

    base = model.base_model(version)
    pb_model, official = base.load()
    audio = tf.constant(_audio(base))
    signature, input_key, output_key = custom_models.base_signature(
        pb_model, version, "predictions"
    )
    expected = signature(**{input_key: audio})[output_key].numpy()
    if not base.outputs_probabilities:
        expected = 1 / (1 + np.exp(-expected))

    path = tmp_path / "cc"
    model.save_raven_model(
        _head(version), str(path), LABELS, mode="append", version=version
    )

    basic = tf.saved_model.load(str(path)).signatures["basic"]
    scores = basic(inputs=audio)["scores"].numpy()
    assert scores.shape == (1, len(official) + len(LABELS))
    np.testing.assert_allclose(scores[:, : len(official)], expected, atol=1e-5)
    labels = [*official, *LABELS]
    assert _read_labels(tmp_path / "cc_Labels.txt") == labels

    with open(path / "labels" / "label_names.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    ids = [label_id for label_id, _ in rows]
    assert [label for _, label in rows] == labels
    assert len(set(ids)) == len(labels)
    with open(path / "classes" / "classes.csv", encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [
            [label_id, "0.25", "0", "15000", "False"] for label_id in ids
        ]
    with open(path / "model_config.json", encoding="utf-8") as f:
        assert json.load(f)["globalSemanticKeys"] == ids
