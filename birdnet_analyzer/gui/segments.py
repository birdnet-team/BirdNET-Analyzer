import os
from functools import partial
from html import escape

import gradio as gr

import birdnet_analyzer.gui.localization as loc
import birdnet_analyzer.gui.utils as gu
from birdnet_analyzer.gui.state import TabState
from birdnet_analyzer.segments.core import segments

SPECIES_MIN_CONF_FILE_KEY = "species_min_conf_file"


def _listing(names) -> str:
    return escape(", ".join(names), quote=False)


def _read_min_confs(file: str) -> dict[str, float]:
    from birdnet_analyzer.utils import (
        SpeciesFileEncodingError,
        SpeciesFileError,
        read_species_min_conf,
    )

    try:
        min_confs = read_species_min_conf(file)
    except SpeciesFileEncodingError:
        raise gr.Error(
            loc.localize("segments-tab-species-min-conf-encoding-error")
        ) from None
    except SpeciesFileError as e:
        raise gr.Error(
            loc.localize("segments-tab-species-min-conf-line-error").format(
                line=e.number, text=escape(e.line.strip(), quote=False)
            )
        ) from None

    gu.validate(min_confs, loc.localize("segments-tab-species-min-conf-empty-error"))

    return min_confs


def _species_choices(found: dict[str, set[str]]) -> list[tuple[str, str]]:
    def label(species: str) -> str:
        others = sorted(n for n in found[species] if n.casefold() != species.casefold())

        return f"{species} ({', '.join(others)})" if others else species

    return [(label(species), species) for species in sorted(found, key=str.casefold)]


def _matched(min_confs: dict[str, float], found: dict[str, set[str]] | None):
    from birdnet_analyzer.segments.utils import SpeciesSelection

    selection = SpeciesSelection(species_min_conf=min_confs)

    for species, names in (found or {}).items():
        selection.see(species, tuple(sorted(names)))

    selection.decide()

    return selection


def _conflict_text(entries: list[str], species: str) -> str:
    return loc.localize("segments-tab-species-min-conf-conflict-error").format(
        entries=_listing(entries), species=escape(species, quote=False)
    )


def _min_conf_rows(
    min_confs: dict[str, float], found: dict[str, set[str]] | None
) -> list[list[str]]:
    """The species of the file, their minimum confidence and, if the species of the
    results are known, which of them each names."""
    selection = _matched(min_confs, found)
    rows = []

    for entry, min_conf in min_confs.items():
        named = sorted(selection.found["species_min_conf"][entry])

        if found is None:
            shown = ""
        elif named:
            shown = ", ".join(named)
        else:
            shown = loc.localize("segments-tab-species-min-conf-not-found")

        rows.append([entry, f"{min_conf:g}", shown])

    return rows


@gu.gui_runtime_error_handler
def _show_min_confs(file: str | None, found: dict[str, set[str]] | None):
    """Shows the species of the file with what they name in the results, or nothing
    for a file the extraction would refuse."""
    try:
        rows = _min_conf_rows(_read_min_confs(file), found) if file else []
    except (gr.Error, OSError):
        rows = []

    return gr.update(value=rows, visible=bool(rows))


@gu.gui_runtime_error_handler
def _list_species(audio_dir, result_dir, chosen):
    """Lists the species of the results the extraction would read, keeping the
    chosen ones that are among them."""
    from birdnet_analyzer.segments.utils import species_in_results

    results = result_dir or audio_dir
    found = species_in_results(audio_dir or "", results) if results else {}

    return (
        gr.update(
            choices=_species_choices(found),
            value=[species for species in chosen or [] if species in found],
        ),
        found,
    )


def _no_species_listed():
    return gr.update(choices=[], value=[]), None


def _unfound_text(unfound: tuple[str, list[str]], stops=False) -> str:
    source, entries = unfound

    if source == "slist":
        key = "segments-tab-species-not-in-results"
    elif stops:
        key = "segments-tab-species-min-conf-none-in-results-error"
    else:
        key = "segments-tab-species-min-conf-not-in-results"

    return loc.localize(key).format(species=_listing(entries))


def _without_segments_text(max_conf: float):
    def text(without: list[tuple[str, float]]) -> str:
        return loc.localize("segments-tab-species-without-segments-warning").format(
            species=_listing(
                f"{species} ({minimum:g}-{max_conf:g})" for species, minimum in without
            )
        )

    return text


def _shown_path(path: str, audio_dir: str) -> str:
    try:
        relative = os.path.relpath(path, audio_dir)
    except ValueError:  # on another drive
        return path

    return path if relative.startswith(os.pardir) else relative


def _checked(value, message_key: str, minimum, maximum=None, whole=False):
    if (
        value is None
        or value < minimum
        or (maximum is not None and value > maximum)
        or (whole and value != int(value))
    ):
        raise gr.Error(loc.localize(message_key))

    return int(value) if whole else value


@gu.gui_runtime_error_handler
def _extract_segments(
    audio_dir,
    result_dir,
    output_dir,
    min_conf,
    max_conf,
    num_seq,
    audio_speed,
    seq_length,
    threads,
    collection_mode,
    num_bins,
    limit_mode="number",
    percent=25,
    chosen_species=None,
    per_species=False,
    min_conf_file=None,
    progress=gr.Progress(),
):
    from birdnet_analyzer.segments import utils as segments_utils

    gu.validate(audio_dir, loc.localize("validation-no-audio-directory-selected"))

    gu.validate_exists(result_dir or audio_dir)
    gu.validate(
        max_conf > min_conf,
        loc.localize("validation-max-confidence-lower-than-min-confidence"),
    )
    min_confs = None

    if per_species:
        gu.validate(
            min_conf_file, loc.localize("segments-tab-species-min-conf-no-file-error")
        )
        min_confs = _read_min_confs(min_conf_file)

        for species, species_min_conf in min_confs.items():
            gu.validate(
                species_min_conf < max_conf,
                loc.localize("segments-tab-species-min-conf-above-max-error").format(
                    species=escape(species, quote=False),
                    min_conf=f"{species_min_conf:g}",
                ),
            )

    if limit_mode == "percent":
        gu.validate(
            collection_mode != "balanced",
            loc.localize("validation-percentage-in-balanced-mode"),
        )
        percent = _checked(percent, "validation-percentage", 1, 100)
    else:
        num_seq = _checked(num_seq, "validation-max-segments", 1, whole=True)
        percent = None

    if collection_mode == "balanced":
        num_bins = _checked(num_bins, "validation-n-bins", 2, whole=True)
        gu.validate(
            num_seq >= num_bins,
            loc.localize("validation-max-segments-below-n-bins").format(
                max_segments=num_seq, n_bins=num_bins
            ),
        )

    seq_length = _checked(seq_length, "validation-segment-length", 0.1)
    threads = _checked(threads, "validation-threads", 1, whole=True)

    if progress is not None:
        progress(
            0, desc=f"{loc.localize('progress-search')} ..."
        )  # TODO: correct localization?

    def on_update(info):
        progress(
            info[0],
            total=info[1],
            desc=f"{loc.localize('progress-extracting-segments')} ...",
        )

    with (
        gu.warnings_shown(
            segments_utils.logger, segments_utils.UNFOUND_SPECIES, _unfound_text
        ),
        gu.warnings_shown(
            segments_utils.logger,
            segments_utils.SPECIES_WITHOUT_SEGMENTS,
            _without_segments_text(max_conf),
        ),
    ):
        try:
            segments_list = segments(
                audio_dir,
                output_dir,
                result_dir,
                min_conf=min_conf,
                max_conf=max_conf,
                max_segments=num_seq,
                percent=percent,
                slist=chosen_species or None,
                species_min_conf=min_confs,
                audio_speed=gu.slider_to_value(audio_speed),
                seg_length=seq_length,
                threads=threads,
                collection_mode=collection_mode,
                n_bins=num_bins,
                on_update=on_update if progress else None,
            )
        except segments_utils.SpeciesNotFound as e:
            raise gr.Error(_unfound_text((e.source, e.entries), stops=True)) from None
        except segments_utils.SpeciesConflict as e:
            raise gr.Error(_conflict_text(e.entries, e.species)) from None

    if not segments_list:
        gu.validate_exists(audio_dir)

        raise gr.Error(loc.localize("segments-tab-no-segments-error"))

    skipped_files = [_shown_path(r[0], audio_dir) for r in segments_list if not r[1]]
    listed = gr.update(
        value=skipped_files,
        headers=[loc.localize("multi-tab-result-dataframe-column-invalid-file-header")],
        visible=bool(skipped_files),
    )

    if len(skipped_files) == len(segments_list):
        return listed, *gu.RunSummary.hidden()

    folder = output_dir or audio_dir
    text = loc.localize("segments-tab-result-summary").format(
        folder=gu.markdown_path(folder)
    )

    return listed, *gu.RunSummary.shown(text, folder)


def build_segments_tab() -> None:
    import psutil

    state = TabState("segments")

    with gr.Tab(loc.localize("segments-tab-title")):
        audio_directory_state = gr.State()
        result_directory_state = gr.State()
        output_directory_state = gr.State()

        gu.info_box(
            description=loc.localize("segments-tab-info-text"),
            title=loc.localize("segments-tab-info-title"),
        )

        @gu.gui_runtime_error_handler
        def select_directory_to_state_and_tb(state_key):
            selection = gu.select_directory(state_key=state_key)
            if selection:
                return (selection, selection)

            return gr.update(), gr.update()

        with gr.Group(), gr.Row(equal_height=True):
            select_audio_directory_btn = gr.Button(
                loc.localize("segments-tab-select-audio-input-directory-button-label"),
                variant="primary",
            )
            selected_audio_directory_tb = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "segments-tab-select-audio-input-directory-textbox-placeholder"
                ),
                scale=3,
                max_lines=1,
                rtl=True,
                elem_classes="path-textbox",
            )
            audio_directory_picked = select_audio_directory_btn.click(
                partial(
                    select_directory_to_state_and_tb, state_key="segments-audio-dir"
                ),
                outputs=[selected_audio_directory_tb, audio_directory_state],
                show_progress="hidden",
            )

        with gr.Group(), gr.Row(equal_height=True):
            select_result_directory_btn = gr.Button(
                loc.localize(
                    "segments-tab-select-results-input-directory-button-label"
                ),
                variant="primary",
            )
            selected_result_directory_tb = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "segments-tab-results-input-textbox-placeholder"
                ),
                scale=3,
                max_lines=1,
                rtl=True,
                elem_classes="path-textbox",
            )
            result_directory_picked = select_result_directory_btn.click(
                partial(
                    select_directory_to_state_and_tb, state_key="segments-result-dir"
                ),
                outputs=[result_directory_state, selected_result_directory_tb],
                show_progress="hidden",
            )

        with gr.Group(), gr.Row(equal_height=True):
            select_output_directory_btn = gr.Button(
                loc.localize("segments-tab-output-selection-button-label"),
                variant="primary",
            )
            selected_output_directory_tb = gr.Textbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "segments-tab-output-selection-textbox-placeholder"
                ),
                scale=3,
                max_lines=1,
                elem_classes="path-textbox",
            )
            select_output_directory_btn.click(
                partial(
                    select_directory_to_state_and_tb, state_key="segments-output-dir"
                ),
                outputs=[selected_output_directory_tb, output_directory_state],
                show_progress="hidden",
            )

        # Not persisted: the choices belong to the results folder, which is not.
        species_dropdown = gr.Dropdown(
            choices=[],
            value=[],
            multiselect=True,
            label=loc.localize("segments-tab-species-dropdown-label"),
            info=loc.localize("segments-tab-species-dropdown-info"),
            interactive=True,
        )
        results_species_state = gr.State()

        with gr.Group():
            with gr.Row():
                min_conf_slider = state.persist(
                    "min_confidence_slider",
                    gr.Slider,
                    minimum=0.1,
                    maximum=0.99,
                    step=0.01,
                    value=0.25,
                    label=loc.localize("segments-tab-min-confidence-slider-label"),
                    info=loc.localize("segments-tab-min-confidence-slider-info"),
                )
                max_conf_slider = state.persist(
                    "max_confidence_slider",
                    gr.Slider,
                    minimum=0.1,
                    maximum=1.0,
                    step=0.01,
                    value=1.0,
                    label=loc.localize("segments-tab-max-confidence-slider-label"),
                    info=loc.localize("segments-tab-max-confidence-slider-info"),
                )

            per_species_checkbox = state.persist(
                "species_min_conf_checkbox",
                gr.Checkbox,
                value=False,
                label=loc.localize("segments-tab-species-min-conf-checkbox-label"),
                info=loc.localize("segments-tab-species-min-conf-checkbox-info"),
            )
            min_conf_file = state.get_file(SPECIES_MIN_CONF_FILE_KEY)
            min_conf_rows = _show_min_confs(min_conf_file, None)

            with gr.Column(visible=per_species_checkbox.value) as min_conf_column:
                with gr.Row(equal_height=True):
                    min_conf_file_btn = gr.Button(
                        loc.localize("segments-tab-species-min-conf-button-label")
                    )
                    min_conf_file_tb = gu.PathTextbox(
                        value=min_conf_file,
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(
                            "segments-tab-species-min-conf-textbox-placeholder"
                        ),
                        scale=3,
                        max_lines=1,
                        rtl=True,
                        elem_classes="path-textbox",
                    )
                min_conf_table = gr.List(
                    value=min_conf_rows["value"],
                    headers=[
                        loc.localize("species-list-header"),
                        loc.localize("segments-tab-min-confidence-slider-label"),
                        loc.localize("segments-tab-species-min-conf-found-header"),
                    ],
                    max_height=200,
                    show_label=False,
                    buttons=[],
                    visible=min_conf_rows["visible"],
                )

            min_conf_file_state = gr.State(min_conf_file)

            with gr.Row():
                collection_mode_radio = state.persist(
                    "collection_mode_radio",
                    gr.Radio,
                    choices=[
                        (
                            loc.localize(
                                "segments-tab-collection-mode-radio-option-random"
                            ),
                            "random",
                        ),
                        (
                            loc.localize(
                                "segments-tab-collection-mode-radio-option-confidence"
                            ),
                            "confidence",
                        ),
                        (
                            loc.localize(
                                "segments-tab-collection-mode-radio-option-balanced"
                            ),
                            "balanced",
                        ),
                    ],
                    value="random",
                    label=loc.localize("segments-tab-collection-mode-label"),
                    info=loc.localize("segments-tab-collection-mode-info"),
                    interactive=True,
                )
                # No minimum or maximum on the number boxes: gradio checks those even
                # on a hidden box, in English. _extract_segments checks them.
                num_bins = state.persist(
                    "n_bins_number",
                    gr.Number,
                    value=10,
                    label=loc.localize("segments-tab-n-bins-label"),
                    info=loc.localize("segments-tab-n-bins-info"),
                    step=1,
                    visible=collection_mode_radio.value == "balanced",
                    interactive=True,
                )

            with gr.Row():
                limit_radio = state.persist(
                    "limit_radio",
                    gr.Radio,
                    choices=[
                        (
                            loc.localize("segments-tab-limit-radio-option-number"),
                            "number",
                        ),
                        (
                            loc.localize("segments-tab-limit-radio-option-percent"),
                            "percent",
                        ),
                    ],
                    value="number",
                    label=loc.localize("segments-tab-limit-label"),
                    info=loc.localize("segments-tab-limit-info"),
                    interactive=True,
                )
                num_seq_number = state.persist(
                    "max_seq_number",
                    gr.Number,
                    value=100,
                    label=loc.localize("segments-tab-max-seq-number-label"),
                    info=loc.localize("segments-tab-max-seq-number-info"),
                    visible=limit_radio.value == "number",
                )
                percent_number = state.persist(
                    "percent_number",
                    gr.Number,
                    value=25,
                    label=loc.localize("segments-tab-percent-number-label"),
                    info=loc.localize("segments-tab-percent-number-info"),
                    visible=limit_radio.value == "percent",
                )
            audio_speed_slider = state.persist(
                "audio_speed_slider",
                gr.Slider,
                minimum=-10,
                maximum=10,
                value=1,
                step=1,
                label=loc.localize("inference-settings-audio-speed-slider-label"),
                info=loc.localize("inference-settings-audio-speed-slider-info"),
            )
            seq_length_number = state.persist(
                "seq_length_number",
                gr.Number,
                value=3.0,
                label=loc.localize("segments-tab-seq-length-number-label"),
                info=loc.localize("segments-tab-seq-length-number-info"),
            )
            threads_number = state.persist(
                "threads_number",
                gr.Number,
                value=psutil.cpu_count(logical=False) or 1,
                label=loc.localize("segments-tab-threads-number-label"),
                info=loc.localize("segments-tab-threads-number-info"),
            )

        extract_segments_btn = gr.Button(
            loc.localize("segments-tab-extract-button-label"), variant="primary"
        )
        summary = gu.RunSummary()
        result_grid = gr.List(headers=[""], buttons=[], visible=False)
        result_outputs = [result_grid, *summary.outputs]

        def prepare_run_ui():
            return gr.update(
                value=[], headers=[""], visible=True
            ), *gu.RunSummary.hidden()

        def clear_result():
            return gr.update(value=[], visible=False), *gu.RunSummary.hidden()

        extract_segments_btn.click(
            prepare_run_ui, outputs=result_outputs, show_progress="hidden"
        ).then(
            _extract_segments,
            inputs=[
                audio_directory_state,
                result_directory_state,
                output_directory_state,
                min_conf_slider,
                max_conf_slider,
                num_seq_number,
                audio_speed_slider,
                seq_length_number,
                threads_number,
                collection_mode_radio,
                num_bins,
                limit_radio,
                percent_number,
                species_dropdown,
                per_species_checkbox,
                min_conf_file_state,
            ],
            outputs=result_outputs,
        )
        gr.on(
            [
                audio_directory_state.change,
                result_directory_state.change,
                output_directory_state.change,
            ],
            clear_result,
            outputs=result_outputs,
            show_progress="hidden",
        )

        for picked in (audio_directory_picked, result_directory_picked):
            picked.then(
                _list_species,
                inputs=[
                    audio_directory_state,
                    result_directory_state,
                    species_dropdown,
                ],
                outputs=[species_dropdown, results_species_state],
                concurrency_id="segments-species",
            ).failure(
                _no_species_listed,
                outputs=[species_dropdown, results_species_state],
                show_progress="hidden",
            )

        # Inputs are read when an event is sent, so only a run sent after both the
        # file and the listing have changed shows them together.
        show_min_confs = {
            "fn": _show_min_confs,
            "inputs": [min_conf_file_state, results_species_state],
            "outputs": min_conf_table,
            "trigger_mode": "always_last",
            "concurrency_id": "segments-min-conf-table",
            "show_progress": "hidden",
        }
        results_species_state.change(**show_min_confs)

        per_species_checkbox.change(
            lambda per_species: gr.update(visible=per_species),
            inputs=per_species_checkbox,
            outputs=min_conf_column,
            show_progress="hidden",
        )

        @gu.gui_runtime_error_handler
        def on_min_conf_file_click(found):
            file = gu.select_file(
                ("Text files (*.txt;*.csv;*.tsv)",),
                state_key="segments-species-min-conf-file",
            )

            if not file:
                return gr.skip(), gr.skip()

            # Refuses a file the extraction could not use, before it is taken.
            conflicts = _matched(_read_min_confs(file), found).conflicts

            if conflicts:
                species, entries = conflicts[0]

                raise gr.Error(_conflict_text(entries, species))

            state.remember({SPECIES_MIN_CONF_FILE_KEY: file})

            return file, file

        min_conf_file_btn.click(
            on_min_conf_file_click,
            inputs=results_species_state,
            outputs=[min_conf_file_state, min_conf_file_tb],
            show_progress="hidden",
        ).success(**show_min_confs)

        def on_limit_change(limit_mode):
            return (
                gr.Number(visible=limit_mode == "number"),
                gr.Number(visible=limit_mode == "percent"),
            )

        limit_radio.change(
            on_limit_change,
            inputs=limit_radio,
            outputs=[num_seq_number, percent_number],
            show_progress="hidden",
        )

        def on_collection_mode_change(collection_mode):
            return gr.Number(visible=collection_mode == "balanced")

        collection_mode_radio.change(
            on_collection_mode_change,
            inputs=collection_mode_radio,
            outputs=num_bins,
            show_progress="hidden",
        )


if __name__ == "__main__":
    gu.open_window(build_segments_tab)
