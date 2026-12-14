import pytest

gr = pytest.importorskip("gradio")

from birdnet_analyzer.gui import embeddings, multi_file, segments, train  # noqa: E402


def _name(event) -> str:
    fn = getattr(event.fn, "func", event.fn)

    return getattr(fn, "__name__", "")


@pytest.mark.parametrize(
    ("build", "run_name", "pick_names"),
    [
        (
            multi_file.build_multi_analysis_tab,
            "run_batch_analysis",
            {"select_directory_on_empty", "select_directory_wrapper"},
        ),
        (
            segments.build_segments_tab,
            "_extract_segments",
            {"select_directory_to_state_and_tb"},
        ),
        (
            train.build_train_tab,
            "train_and_show_metrics",
            {
                "select_training_data",
                "select_test_data",
                "select_classifier_directory_and_update_tb",
                "select_cache_directory_and_update",
                "on_cache_file_selection_click",
                "extract_training_data",
            },
        ),
        (
            embeddings.build_embeddings_tab,
            "run_embeddings_with_tqdm_tracking",
            {"select_directory_to_state_and_tb", "select_directory_and_update_tb"},
        ),
    ],
    ids=["batch analysis", "segments", "training", "embeddings"],
)
def test_a_new_run_or_folder_pick_takes_the_result_line_away_but_not_a_runs_progress(
    appdir, build, run_name, pick_names
):
    with gr.Blocks() as demo:
        build()

    events = list(demo.fns.values())
    run = next(e for e in events if _name(e) == run_name)
    opener = next(e for e in events if _name(e) == "_open_run_folder")
    (folder,) = opener.inputs
    row = next(c for c in run.outputs if isinstance(c, gr.Row))
    line = next(c for c in run.outputs if isinstance(c, gr.Markdown))
    progress_shown_on = set(run.outputs) - {row, line, folder}

    def hides_the_line(event):
        updates = dict(zip(event.outputs, event.fn(), strict=True))

        return updates[row]["visible"] is False and updates[folder] is None

    picks = [e for e in events if _name(e) in pick_names]
    picked_folders = {
        c._id for e in picks for c in e.outputs if isinstance(c, gr.State)
    }
    clears = {
        target: event
        for event in events
        for target, trigger in event.targets
        if trigger == "change" and row in event.outputs
    }

    assert {_name(e) for e in picks} == pick_names
    assert folder in run.outputs
    assert not any(folder in e.outputs for e in picks)
    assert hides_the_line(demo.fns[run.trigger_after])
    assert picked_folders <= clears.keys()
    assert all(hides_the_line(clears[target]) for target in picked_folders)
    assert not any(
        progress_shown_on & set(clears[target].outputs) for target in picked_folders
    )
