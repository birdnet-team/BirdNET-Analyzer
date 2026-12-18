from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING

import gradio as gr
from birdnet.globals import MODEL_LANGUAGE_EN_US

import birdnet_analyzer.gui.localization as loc
import birdnet_analyzer.gui.utils as gu
from birdnet_analyzer.gui.presets import PresetControls, load_analysis_params
from birdnet_analyzer.gui.state import TabState

if TYPE_CHECKING:
    from birdnet_analyzer.analyze.core import WrittenResults

# Set on pause so the birdnet cancellation error can be told from a real failure.
_PAUSE_REQUESTED = threading.Event()
# The folders batch analyses write to while they run.
_RUNNING_IN: set[str] = set()
_SAVE_PARAMS = True


def _folder_key(folder: str) -> str:
    return os.path.normcase(os.path.abspath(folder))


def _output_type_map():
    return {
        loc.localize("multi-tab-output-type-raven-label"): "table",
        loc.localize("multi-tab-output-type-audacity-label"): "audacity",
        loc.localize("multi-tab-output-type-csv-label"): "csv",
        loc.localize("multi-tab-output-type-parquet-label"): "parquet",
        loc.localize("multi-tab-output-type-kaleidoscope-label"): "kaleidoscope",
    }


def _additional_columns_map():
    return {
        loc.localize("multi-tab-additional-column-latitude-label"): "lat",
        loc.localize("multi-tab-additional-column-longitude-label"): "lon",
        loc.localize("multi-tab-additional-column-week-label"): "week",
        loc.localize("multi-tab-additional-column-overlap-label"): "overlap",
        loc.localize("multi-tab-additional-column-sensitivity-label"): "sensitivity",
        loc.localize("multi-tab-additional-column-min-confidence-label"): "min_conf",
        loc.localize("multi-tab-additional-column-species-list-label"): "species_list",
        loc.localize("multi-tab-additional-column-model-file-label"): "model",
    }


@gu.gui_runtime_error_handler
def run_batch_analysis(
    output_path,
    use_top_n,
    top_n,
    confidence,
    sensitivity,
    overlap,
    merge_consecutive,
    audio_speed,
    fmin,
    fmax,
    species_list_choice,
    species_list_file,
    lat,
    lon,
    week,
    use_yearlong,
    sf_thresh,
    selected_model,
    custom_classifier_file,
    output_type,
    additional_columns,
    split_tables_checkbox,
    locale,
    batch_size,
    producers_number,
    workers_auto,
    workers_number,
    input_dir,
    use_species_min_conf=False,
    species_min_conf_file=None,
    progress=gr.Progress(),
):
    from birdnet_analyzer.gui.analysis import run_analysis, unreadable_files_collected

    gu.validate(input_dir, loc.localize("validation-no-directory-selected"))

    _PAUSE_REQUESTED.clear()
    written: list[WrittenResults] = []
    running = _folder_key(output_path or input_dir)
    _RUNNING_IN.add(running)

    try:
        with unreadable_files_collected() as skipped_files:
            run_analysis(
                input_path=None,
                output_path=output_path,
                use_top_n=use_top_n,
                top_n=top_n,
                confidence=confidence,
                sensitivity=sensitivity,
                overlap=overlap,
                merge_consecutive=merge_consecutive,
                audio_speed=audio_speed,
                fmin=fmin,
                fmax=fmax,
                species_list_choice=species_list_choice,
                species_list_file=species_list_file,
                lat=lat,
                lon=lon,
                week=week,
                use_yearlong=use_yearlong,
                sf_thresh=sf_thresh,
                selected_model=selected_model,
                custom_classifier_file=custom_classifier_file,
                output_types=output_type,
                additional_columns=additional_columns,
                locale=locale or MODEL_LANGUAGE_EN_US,
                batch_size=batch_size if batch_size and batch_size > 0 else 1,
                input_dir=input_dir,
                save_params=_SAVE_PARAMS,
                progress=progress,
                n_producers=producers_number,
                n_workers=None if workers_auto else workers_number,
                split_tables=split_tables_checkbox,
                on_finish=written.append,
                use_species_min_conf=use_species_min_conf,
                species_min_conf_file=species_min_conf_file,
            )
    except RuntimeError:
        # The birdnet session raises when cancelled. A deliberate pause is not an
        # error: the resume journal keeps progress so the next run continues it.
        if _PAUSE_REQUESTED.is_set():
            _PAUSE_REQUESTED.clear()
            return gr.update(visible=False), *gu.RunSummary.hidden()

        raise
    finally:
        _RUNNING_IN.discard(running)

    listed = gr.update(
        value=skipped_files,
        headers=[loc.localize("multi-tab-result-dataframe-column-invalid-file-header")],
        visible=bool(skipped_files),
    )

    if not written or not written[-1].files:
        return listed, *gu.RunSummary.hidden()

    folder = written[-1].folder
    gu.set_dialog_start_folders(
        {
            "segments-audio-dir": input_dir,
            "segments-result-dir": folder,
            "segments-output-dir": folder,
            "eval-predictions-dir": folder,
        }
    )

    return listed, *gu.RunSummary.shown(_written_text(written[-1]), folder)


def _written_text(written: WrittenResults) -> str:
    if not written.detections:
        key = "multi-tab-result-empty"
    elif written.detections == 1:
        key = "multi-tab-result-summary-one-detection"
    elif written.species == 1:
        key = "multi-tab-result-summary-one-species"
    else:
        key = "multi-tab-result-summary"

    return loc.localize(key).format(
        detections=written.detections,
        species=written.species,
        folder=gu.markdown_path(written.folder),
    )


def _paused_in(folder: str):
    """The progress of the analysis paused in ``folder``, if one stored a result.

    The record of a run that ended before its first result holds nothing to
    continue with.
    """
    from birdnet_analyzer.analyze.resume import ResumeJournal

    progress = ResumeJournal.inspect(folder)

    return progress if progress and progress.n_completed else None


def earlier_results_notice(input_dir, output_dir, output_types, split_tables):
    """The notice of the result files of an earlier analysis that an analysis with
    these settings would replace or write its own beside.

    None while an analysis runs or is paused there: beside its progress or status,
    the notice would read as if that analysis started over.
    """
    from birdnet_analyzer.analyze.core import earlier_results

    folder = output_dir or input_dir

    if not folder or _folder_key(folder) in _RUNNING_IN or _paused_in(folder):
        return None

    found = earlier_results(
        input_dir, output_dir, output_types or [], split_tables, _SAVE_PARAMS
    )

    if found.replaced and found.kept:
        key = "multi-tab-earlier-results-partly-replaced"
    elif found.replaced:
        key = "multi-tab-earlier-results-replaced"
    elif found.kept and found.settings:
        key = "multi-tab-earlier-results-settings-replaced"
    elif found.kept:
        key = "multi-tab-earlier-results-kept"
    else:
        return None

    file = os.path.basename(found.settings[0]) if found.settings else ""

    return (
        loc.localize(key).format(
            folder=gu.markdown_path(folder), file=gu.markdown_path(file)
        ),
        bool(found.replaced or found.settings),
    )


@gu.gui_runtime_error_handler
def pause_batch_analysis():
    """Cancel the running analysis while keeping its resume journal."""
    from birdnet_analyzer import model_utils

    _PAUSE_REQUESTED.set()

    if not model_utils.pause_active_analyses():
        # Nothing was running (yet); keep the button usable.
        _PAUSE_REQUESTED.clear()
        return gr.update()

    return gr.update(interactive=False)


@gu.gui_runtime_error_handler
def refresh_resume_status(input_dir, output_dir):
    """Show paused progress for the effective output directory, if any.

    Returns updates for the resume-status markdown and the start button, whose
    label switches to "continue" when an interrupted analysis is found.
    """
    # analyze() writes to the input directory when no output is selected.
    target_dir = output_dir or input_dir
    progress = _paused_in(target_dir) if target_dir else None

    if progress is None:
        return (
            gr.update(visible=False),
            gr.update(value=loc.localize("analyze-start-button-label")),
        )

    status = loc.localize("multi-tab-resume-status-text").format(
        completed=progress.n_completed, total=progress.n_files_total
    )
    return (
        gr.update(value=f"⏸ {status}", visible=True),
        gr.update(value=f"▶ {loc.localize('multi-tab-continue-button-label')}"),
    )


def build_multi_analysis_tab() -> None:
    state = TabState("multi")

    with gr.Tab(loc.localize("multi-tab-title")):
        input_directory_state = gr.State()
        output_directory_predict_state = gr.State()

        gu.info_box(
            description=loc.localize("multi-tab-info-text"),
            title=loc.localize("multi-tab-info-title"),
        )

        preset_controls = PresetControls(
            "multi",
            params_loader=load_analysis_params,
            params_button_label=loc.localize(
                "presets-load-analyze-params-button-label"
            ),
        )

        with gr.Group(), gr.Row(equal_height=True):
            select_directory_btn = gr.Button(
                loc.localize("multi-tab-input-selection-button-label"),
                variant="primary",
            )
            selected_input_textbox = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "multi-tab-input-selection-textbox-placeholder"
                ),
                scale=3,
                rtl=True,
                max_lines=1,
                elem_classes="path-textbox",
            )

        directory_input = gr.Matrix(
            interactive=False,
            visible=False,
            headers=[
                loc.localize("multi-tab-samples-dataframe-column-subpath-header"),
                loc.localize("multi-tab-samples-dataframe-column-duration-header"),
            ],
            buttons=[],
        )

        preview_limit = 100

        @gu.gui_runtime_error_handler
        def select_directory_on_empty():
            folder = gu.select_folder(state_key="batch-analysis-data-dir")

            if folder:
                # Load durations only for the previewed files, plus one extra to detect
                # whether more exist without walking the whole directory.
                files_and_durations = gu.get_audio_files_and_durations(
                    folder, max_files=preview_limit + 1
                )
                if len(files_and_durations) > preview_limit:
                    # Count the remaining files with a fast walk that skips durations.
                    total = gu.count_audio_files(folder)
                    return [
                        folder,
                        folder,
                        gr.update(
                            value=[
                                *files_and_durations[:preview_limit],
                                (
                                    f"{total - preview_limit} "
                                    f"{loc.localize('multi-tab-more-files-label')}",
                                    "...",
                                ),
                            ],
                            visible=True,
                        ),
                    ]
                if not files_and_durations:
                    return [
                        folder,
                        folder,
                        gr.update(
                            value=[
                                [
                                    loc.localize(
                                        "multi-tab-samples-dataframe-no-files-found"
                                    )
                                ]
                            ],
                            visible=True,
                        ),
                    ]
                return [
                    folder,
                    folder,
                    gr.update(value=files_and_durations, visible=True),
                ]

            return [
                gr.update(),
                gr.update(),
                gr.update(),
            ]

        input_select_event = select_directory_btn.click(
            select_directory_on_empty,
            outputs=[input_directory_state, selected_input_textbox, directory_input],
            show_progress="full",
        )

        with gr.Group(), gr.Row(equal_height=True):
            select_out_directory_btn = gr.Button(
                loc.localize("multi-tab-output-selection-button-label"),
                variant="primary",
            )
            selected_out_textbox = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize("multi-tab-output-textbox-placeholder"),
                scale=3,
                max_lines=1,
                rtl=True,
                elem_classes="path-textbox",
            )

        @gu.gui_runtime_error_handler
        def select_directory_wrapper():
            folder = gu.select_folder(state_key="batch-analysis-output-dir")
            return (folder, folder) if folder else (gr.update(), gr.update())

        output_select_event = select_out_directory_btn.click(
            select_directory_wrapper,
            outputs=[output_directory_predict_state, selected_out_textbox],
            show_progress="hidden",
        )

        sample_settings, species_settings, model_settings = (
            gu.sample_species_model_settings(state, opened=False)
        )

        with (
            gr.Group(),
            gr.Accordion(loc.localize("multi-tab-output-accordion-label"), open=True),
        ):
            output_type_radio = state.persist(
                "output_type_checkboxgroup",
                gr.CheckboxGroup,
                choices=list(_output_type_map().items()),
                value=["table"],
                label=loc.localize("multi-tab-output-radio-label"),
                info=loc.localize("multi-tab-output-radio-info"),
            )
            additional_columns_ = state.persist(
                "additional_columns_checkboxgroup",
                gr.CheckboxGroup,
                choices=list(_additional_columns_map().items()),
                value=[],
                visible=bool({"csv", "parquet"} & set(output_type_radio.value)),
                label=loc.localize("multi-tab-additional-columns-checkbox-label"),
                info=loc.localize("multi-tab-additional-columns-checkbox-info"),
            )
            split_tables_checkbox = state.persist(
                "split_tables_checkbox",
                gr.Checkbox,
                value=False,
                label=loc.localize("multi-tab-split-table-checkbox-label"),
                info=loc.localize("multi-tab-split-table-checkbox-info"),
            )

        bs_number, producers_number, workers_auto_checkbox, workers_number = (
            gu.computing_settings(state)
        )
        folders = [input_directory_state, output_directory_predict_state]
        named_by = {
            "output_type_checkboxgroup": output_type_radio,
            "split_tables_checkbox": split_tables_checkbox,
        }
        notice = gu.EarlierResultsNotice(
            state, earlier_results_notice, folders, named_by
        )
        resume_status_md = gr.Markdown(visible=False)

        with gr.Row(equal_height=True):
            start_batch_analysis_btn = gr.Button(
                loc.localize("analyze-start-button-label"),
                variant="primary",
                scale=3,
            )
            pause_batch_analysis_btn = gr.Button(
                f"⏸ {loc.localize('multi-tab-pause-button-label')}",
                variant="stop",
                visible=False,
                scale=1,
            )

        summary = gu.RunSummary()
        result_grid = gr.List(headers=[""], buttons=[], visible=False)
        inputs = [
            output_directory_predict_state,
            sample_settings["use_top_n_checkbox"],
            sample_settings["top_n_input"],
            sample_settings["confidence_slider"],
            sample_settings["sensitivity_slider"],
            sample_settings["overlap_slider"],
            sample_settings["merge_consecutive_slider"],
            sample_settings["audio_speed_slider"],
            sample_settings["fmin_number"],
            sample_settings["fmax_number"],
            species_settings["species_list_radio"],
            species_settings["species_file_state"],
            species_settings["lat_number"],
            species_settings["lon_number"],
            species_settings["week_number"],
            species_settings["yearlong_checkbox"],
            species_settings["sf_thresh_number"],
            model_settings["model_selection_radio"],
            model_settings["selected_classifier_state"],
            output_type_radio,
            additional_columns_,
            split_tables_checkbox,
            model_settings["locale_dropdown"],
            bs_number,
            producers_number,
            workers_auto_checkbox,
            workers_number,
            input_directory_state,
            sample_settings["species_min_conf_checkbox"],
            sample_settings["species_min_conf_textbox"],
        ]

        def show_additional_columns(values):
            return gr.update(visible=bool({"csv", "parquet"} & set(values)))

        resume_status_inputs = [input_directory_state, output_directory_predict_state]
        resume_status_outputs = [resume_status_md, start_batch_analysis_btn]

        # Surface paused progress as soon as the user picks the directories.
        for select_event in (input_select_event, output_select_event):
            select_event.then(
                refresh_resume_status,
                inputs=resume_status_inputs,
                outputs=resume_status_outputs,
                show_progress="hidden",
            )

        def prepare_run_ui():
            return (
                gr.update(interactive=False),
                gr.update(visible=True, interactive=True),
                gr.update(value=[], headers=[""], visible=True),
                *gu.RunSummary.hidden(),
            )

        def restore_run_ui():
            return gr.update(interactive=True), gr.update(visible=False)

        result_outputs = [result_grid, *summary.outputs]
        run_event = start_batch_analysis_btn.click(
            prepare_run_ui,
            outputs=[
                start_batch_analysis_btn,
                pause_batch_analysis_btn,
                *result_outputs,
            ],
            show_progress="hidden",
        ).then(run_batch_analysis, inputs=inputs, outputs=result_outputs)
        gr.on(
            [input_directory_state.change, output_directory_predict_state.change],
            gu.RunSummary.hidden,
            outputs=summary.outputs,
            show_progress="hidden",
        )

        for after_run in gu.after_either_outcome(run_event):
            after_run(
                restore_run_ui,
                outputs=[start_batch_analysis_btn, pause_batch_analysis_btn],
                show_progress="hidden",
            ).then(
                refresh_resume_status,
                inputs=resume_status_inputs,
                outputs=resume_status_outputs,
                show_progress="hidden",
            ).then(**model_settings["refresh_download_note"]).then(
                **species_settings["refresh_list_preview"]
            )
        pause_batch_analysis_btn.click(
            pause_batch_analysis,
            outputs=pause_batch_analysis_btn,
            show_progress="hidden",
        )
        output_type_radio.change(
            show_additional_columns,
            inputs=output_type_radio,
            outputs=additional_columns_,
            show_progress="hidden",
        )
        notice.wire(
            picks=[input_select_event, output_select_event],
            others=[c for c in inputs if c not in folders + list(named_by.values())],
            run_event=run_event,
            done_folder=summary.folder,
        )
        preset_controls.wire(
            state,
            species_file_input=species_settings["species_file_input"],
            species_file_state=species_settings["species_file_state"],
            classifier_state=model_settings["selected_classifier_state"],
            classifier_file_input=model_settings["classifier_file_input"],
            classifier_labels_df=model_settings["classifier_labels_df"],
        )


if __name__ == "__main__":
    gu.open_window(build_multi_analysis_tab)
