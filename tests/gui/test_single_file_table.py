"""The single-file result table renders only the top detections.

The gradio dataframe blocks the webview for minutes once a result has a few
hundred rows, so the handler caps the table at the highest-confidence
detections and points at the download buttons for the rest. A line and a table
per species above it cover the whole result.
"""

import numpy as np
import pandas as pd
import pytest

gr = pytest.importorskip("gradio")

import birdnet_analyzer.gui.analysis as ga  # noqa: E402
import birdnet_analyzer.gui.localization as loc  # noqa: E402
import birdnet_analyzer.gui.single_file as sfa  # noqa: E402
import birdnet_analyzer.gui.utils as gu  # noqa: E402


class FakePredictions:
    hop_duration_s = 3.0
    unprocessable_inputs = ()

    def __init__(self, df):
        self._df = df

    def to_dataframe(self):
        return self._df.copy()


def make_result(n_rows, n_species=None):
    return FakePredictions(
        pd.DataFrame(
            {
                "input": ["a.wav"] * n_rows,
                "start_time": [float(3 * i) for i in range(n_rows)],
                "end_time": [float(3 * i + 3) for i in range(n_rows)],
                "species_name": [
                    f"Sci{i % (n_species or n_rows)}_Common{i % (n_species or n_rows)}"
                    for i in range(n_rows)
                ],
                # float16 like the library's half_precision output
                "confidence": np.array(
                    [(i + 1) / n_rows for i in range(n_rows)], dtype=np.float16
                ),
            }
        )
    )


def shown(monkeypatch, result, merge_consecutive=1):
    monkeypatch.setattr(ga, "run_analysis", lambda **kw: result)

    return sfa.run_single_file_analysis(
        "a.wav",
        False,
        5,
        0.25,
        1.0,
        0.0,
        merge_consecutive,
        1.0,
        0,
        15000,
        gu.ALL_SPECIES,
        None,
        -1,
        -1,
        -1,
        True,
        0.03,
        gu.USE_BIRDNET_3_0,
        None,
        "en_us",
    )


def run(monkeypatch, result, merge_consecutive=1):
    table, _, state, summary, _ = shown(monkeypatch, result, merge_consecutive)

    return table["value"], summary["value"], state


def summary_of(detections, species):
    return loc.localize("single-tab-result-summary").format(
        detections=detections, species=species
    )


def test_small_results_are_shown_in_full(monkeypatch):
    table, summary, _ = run(monkeypatch, make_result(10))

    assert table.shape[0] == 10
    assert summary == summary_of(10, 10)


@pytest.mark.parametrize(
    ("n_species", "listed", "note"),
    [
        (10, 10, "single-tab-result-truncated"),
        (200, 50, "single-tab-result-truncated-both"),
    ],
)
def test_large_results_keep_top_confidences_in_time_order(
    monkeypatch, n_species, listed, note
):
    n_rows = 4 * sfa.MAX_TABLE_ROWS
    result = make_result(n_rows, n_species)
    table, _, _, summary, species = shown(monkeypatch, result)
    table, summary = table["value"], summary["value"]

    assert table.shape[0] == sfa.MAX_TABLE_ROWS
    assert len(species["value"]) == listed
    assert species["value"][0][3] == "1.000"
    assert [row[3] for row in species["value"]] == sorted(
        (row[3] for row in species["value"]), reverse=True
    ), "the species with the highest confidence stay"

    confidences = table[sfa.HEADER_CONFIDENCE_LBL].astype(float)
    cutoff = (n_rows - sfa.MAX_TABLE_ROWS) / n_rows
    assert (confidences > cutoff).all(), "only the highest-scoring rows remain"

    starts = list(table[sfa.HEADER_START_LBL])
    assert starts == sorted(starts), "rows stay in chronological order"

    assert summary == " ".join(
        [
            summary_of(n_rows, n_species),
            loc.localize(note).format(shown=sfa.MAX_TABLE_ROWS),
        ]
    )


def test_the_species_of_a_result_are_listed_with_detections_and_highest_confidence(
    monkeypatch,
):
    names = ["Sci b_Common b", "Sci a_Common a", "Sci b_Common b", "no common name"]
    result = FakePredictions(
        pd.DataFrame(
            {
                "input": ["a.wav"] * 4,
                "start_time": [0.0, 0.0, 3.0, 6.0],
                "end_time": [3.0, 3.0, 6.0, 9.0],
                "species_name": names,
                "confidence": np.array([0.5, 0.75, 0.25, 1.0], dtype=np.float16),
            }
        )
    )

    *_, summary, species = shown(monkeypatch, result)

    assert species["value"] == [
        ["no common name", "", 1, "1.000"],
        ["Sci a", "Common a", 1, "0.750"],
        ["Sci b", "Common b", 2, "0.500"],
    ]
    assert summary["value"] == summary_of(4, 3)


@pytest.mark.parametrize(
    ("names", "key"),
    [
        (["Sci a_Common a"], "single-tab-result-summary-one-detection"),
        (["Sci a_Common a"] * 3, "single-tab-result-summary-one-species"),
    ],
)
def test_one_detection_and_one_species_are_named_in_the_singular(
    monkeypatch, names, key
):
    # English reads the same for one species as for several: compare the keys.
    monkeypatch.setattr(loc, "LANGUAGE_LOOKUP", {})
    result = FakePredictions(
        pd.DataFrame(
            {
                "input": ["a.wav"] * len(names),
                "start_time": [3.0 * i for i in range(len(names))],
                "end_time": [3.0 * i + 3 for i in range(len(names))],
                "species_name": names,
                "confidence": np.array([0.5] * len(names), dtype=np.float16),
            }
        )
    )

    *_, summary, _ = shown(monkeypatch, result)

    assert summary["value"] == key


def test_a_result_without_detections_says_so(monkeypatch):
    *_, summary, species = shown(monkeypatch, make_result(0))

    assert summary["value"] == loc.localize("single-tab-result-empty")
    assert species["value"] == []


def test_consecutive_detections_are_merged_for_table_and_downloads(monkeypatch):
    one_species = FakePredictions(
        pd.DataFrame(
            {
                "input": ["a.wav"] * 6,
                "start_time": [float(3 * i) for i in range(6)],
                "end_time": [float(3 * i + 3) for i in range(6)],
                "species_name": ["Sci_Common"] * 6,
                "confidence": np.array([0.5] * 6, dtype=np.float16),
            }
        )
    )

    table, _, state, _, species = shown(monkeypatch, one_species, 3)
    table = table["value"]

    assert table.shape[0] == 2
    assert species["value"] == [["Sci", "Common", 2, "0.500"]]
    assert list(state["table"]["start_time"]) == [0.0, 9.0]
    assert list(state["table"]["end_time"]) == [9.0, 18.0]


def test_the_player_marks_the_rows_of_the_table_and_downloads_keep_all(monkeypatch):
    n_rows = 4 * sfa.MAX_TABLE_ROWS
    table, _, state = run(monkeypatch, make_result(n_rows))

    labels = sfa.player_detections(state["shown"])

    assert len(state["table"]) == n_rows
    assert [label["start"] for label in labels] == [
        sfa.time_to_seconds(t) for t in table[sfa.HEADER_START_LBL]
    ]


def test_a_file_that_could_not_be_read_is_reported_instead_of_an_empty_table(
    monkeypatch,
):
    result = make_result(0)
    result.unprocessable_inputs = (0,)

    with pytest.raises(gr.Error) as raised:
        run(monkeypatch, result)

    assert raised.value.message == loc.LANGUAGE_LOOKUP[
        "validation-audio-file-unreadable"
    ].format(path="a.wav")
