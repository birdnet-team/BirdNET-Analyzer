import csv
import os

import pytest

gr = pytest.importorskip("gradio")

import birdnet_analyzer.gui.localization as loc  # noqa: E402
from birdnet_analyzer.gui import review  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402


def _review_state(directory, files):
    return {
        "input_directory": str(directory),
        "species_list": [],
        "current_species": "",
        "files": files,
        review.POSITIVE_LABEL_DIR: [],
        review.NEGATIVE_LABEL_DIR: [],
        "skipped": [],
        "history": [],
    }


def _regression_axes(handler, monkeypatch, folder, positives, negatives):
    for label, names in (
        (review.POSITIVE_LABEL_DIR, positives),
        (review.NEGATIVE_LABEL_DIR, negatives),
    ):
        (folder / label).mkdir(parents=True)
        for name in names:
            (folder / label / name).touch()

    monkeypatch.setattr(gu, "select_folder", lambda *a, **k: str(folder))
    updates = handler(review.build_review_tab, "start_review")(_review_state("", []))

    label = loc.localize("review-tab-regression-plot-label")
    plot = next(
        update
        for component, update in updates.items()
        if isinstance(component, gr.Plot) and component.label == label
    )
    (axes,) = plot.constructor_args["value"].axes

    return axes


def test_out_of_range_confidences_are_left_out_of_the_regression(
    appdir, handler, monkeypatch, tmp_path
):
    from sklearn import linear_model

    fitted = []

    class RecordingRegression(linear_model.LogisticRegression):
        def fit(self, X, y, *args, **kwargs):
            fitted.append(sorted(zip((x for (x,) in X), y, strict=True)))
            return super().fit(X, y, *args, **kwargs)

    monkeypatch.setattr(linear_model, "LogisticRegression", RecordingRegression)
    axes = _regression_axes(
        handler,
        monkeypatch,
        tmp_path / "segments",
        ["0.900_a.wav", "1.500_b.wav"],
        ["0.200_c.wav", "0.100_d.wav"],
    )
    points = sorted(map(tuple, axes.collections[-1].get_offsets().tolist()))
    expected = [(0.1, 0), (0.2, 0), (0.9, 1)]

    assert points == [pytest.approx(point) for point in expected]
    assert fitted == [expected]


def test_no_thresholds_are_marked_when_higher_confidences_are_more_often_wrong(
    appdir, handler, monkeypatch, tmp_path
):
    from matplotlib.collections import LineCollection

    axes = _regression_axes(
        handler,
        monkeypatch,
        tmp_path / "segments",
        ["0.100_a.wav", "0.200_b.wav", "0.300_c.wav"],
        ["0.700_d.wav", "0.800_e.wav", "0.900_f.wav"],
    )

    assert axes.get_legend() is None
    assert not any(isinstance(c, LineCollection) for c in axes.collections)


def test_a_failed_move_is_logged_and_shown(
    appdir, handler, monkeypatch, tmp_path, logged
):
    clip = tmp_path / "0.900_a.wav"
    clip.touch()

    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(os, "rename", fail)

    with pytest.raises(gr.Error, match="disk"):
        handler(review.build_review_tab, "next_review")(
            _review_state(tmp_path, [str(clip)]), target_dir=review.POSITIVE_LABEL_DIR
        )

    assert len(logged) == 1


def test_running_out_of_files_is_reported_as_is(appdir, handler, tmp_path, logged):
    with pytest.raises(gr.Error) as raised:
        handler(review.build_review_tab, "next_review")(_review_state(tmp_path, []))

    assert raised.value.message == loc.localize("review-tab-no-files-error")
    assert logged == []


def test_the_download_buttons_skip_an_empty_plot(appdir, handler, monkeypatch):
    downloads = []
    monkeypatch.setattr(gu, "download_plot", lambda *args: downloads.append(args))
    download = handler(review.build_review_tab, "download_plot")

    assert download(None, "spectrogram") is None
    assert downloads == []

    download("plot", "regression")

    assert downloads == [("plot", "regression")]


@pytest.mark.parametrize("parent_directory", [False, True])
def test_review_csv_exports_saved_labels_in_the_selected_directory(
    appdir, handler, monkeypatch, tmp_path, parent_directory
):
    root = tmp_path / "segments"
    first = root / "Species A" if parent_directory else root
    positive = first / review.POSITIVE_LABEL_DIR
    negative = first / review.NEGATIVE_LABEL_DIR
    positive.mkdir(parents=True)
    negative.mkdir()
    (root / "BirdNET_CombinedTable.csv").write_text(
        "Start (s),End (s),Scientific name,Common name,Confidence,File\n"
        "0,3,Species test,Test,0.9,recording.wav\n",
        encoding="utf-8",
    )
    clip = "0.900_1_démo, 01_0s_3s.wav"
    (first / clip).touch()
    (positive / "0.600_labeled.wav").touch()
    (positive / ".hidden.wav").touch()
    (negative / "other.wav").touch()
    (negative / "notes.txt").touch()

    if parent_directory:
        second = root / "Species B" / review.NEGATIVE_LABEL_DIR
        second.mkdir(parents=True)
        (second / clip).touch()

    monkeypatch.setattr(gu, "select_folder", lambda **kwargs: str(root))
    monkeypatch.setattr(review.utils, "spectrogram_from_file", lambda *a, **k: None)
    monkeypatch.setattr(gu, "save_file_dialog", lambda **kwargs: str(output))
    output = tmp_path / "review.csv"

    def state_from(updates):
        return next(
            value
            for component, value in updates.items()
            if isinstance(component, gr.State)
        )

    state = state_from(
        handler(review.build_review_tab, "start_review")(_review_state("", []))
    )
    if parent_directory and state["current_species"] != first.name:
        state = state_from(
            handler(review.build_review_tab, "select_subdir")(first.name, state)
        )

    export = handler(review.build_review_tab, "export_review_csv")
    next_review = handler(review.build_review_tab, "next_review")
    undo_review = handler(review.build_review_tab, "undo_review")

    expected = [
        [first.name, "0.600_labeled.wav", "0.6", "Positive"],
        [first.name, "other.wav", "", "Negative"],
    ]
    if parent_directory:
        expected.append(["Species B", clip, "0.9", "Negative"])

    def export_without_changing_segments():
        def files():
            return {
                path.relative_to(root): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            }

        before = files()
        export(state)
        assert files() == before

    def rows():
        with output.open(encoding="utf-8", newline="") as f:
            header, *data = csv.reader(f)
        assert header == ["Review folder", "Segment", "Confidence", "Validation status"]
        return sorted(data)

    export_without_changing_segments()
    assert rows() == sorted(expected)

    state = state_from(next_review(state, target_dir=review.POSITIVE_LABEL_DIR))
    assert (positive / clip).is_file()
    output = tmp_path / "review-labelled.csv"
    export_without_changing_segments()
    assert rows() == sorted([*expected, [first.name, clip, "0.9", "Positive"]])

    state = state_from(undo_review(state))
    assert (first / clip).is_file()
    output = tmp_path / "review-after-undo.csv"
    export_without_changing_segments()
    assert rows() == sorted(expected)


def test_export_review_csv_without_labels_and_cancel(
    appdir, handler, monkeypatch, tmp_path
):
    directory = tmp_path / "segments"
    directory.mkdir()
    (directory / "0.900_unreviewed.wav").touch()
    output = tmp_path / "review.csv"
    state = _review_state(directory, [])
    export = handler(review.build_review_tab, "export_review_csv")

    monkeypatch.setattr(gu, "save_file_dialog", lambda **kwargs: str(output))
    export(state)
    expected = b"Review folder,Segment,Confidence,Validation status\r\n"
    assert output.read_bytes() == expected

    (directory / review.POSITIVE_LABEL_DIR).mkdir()
    (directory / review.POSITIVE_LABEL_DIR / "0.500_labelled.wav").touch()
    monkeypatch.setattr(gu, "save_file_dialog", lambda **kwargs: None)
    export(state)
    assert output.read_bytes() == expected


@pytest.mark.parametrize(
    "filename", ["BirdNET_CombinedTable.csv", "0.900_recording.wav"]
)
def test_review_csv_does_not_replace_existing_data(
    appdir, handler, monkeypatch, tmp_path, filename
):
    original = tmp_path / filename
    contents = b"original data"
    original.write_bytes(contents)

    monkeypatch.setattr(gu, "save_file_dialog", lambda **kwargs: str(original))
    export = handler(review.build_review_tab, "export_review_csv")

    with pytest.raises(gr.Error) as raised:
        export(_review_state(tmp_path, []))

    assert isinstance(raised.value.__cause__, FileExistsError)
    assert raised.value.message == loc.localize(
        "review-tab-export-file-exists-error"
    ).format(name=filename, folder=str(tmp_path))
    assert original.read_bytes() == contents
