import os
from functools import partial

import gradio as gr

import birdnet_analyzer.gui.localization as loc
import birdnet_analyzer.gui.utils as gu
from birdnet_analyzer.gui.state import TabState
from birdnet_analyzer.segments.core import segments


def _shown_path(path: str, audio_dir: str) -> str:
    try:
        relative = os.path.relpath(path, audio_dir)
    except ValueError:  # on another drive
        return path

    return path if relative.startswith(os.pardir) else relative


def _checked(value, message_key: str, minimum, maximum=None, whole=False):
    """``value`` if it is a number from ``minimum`` to ``maximum``, an int if
    ``whole``; a ``gr.Error`` with the message of ``message_key`` otherwise."""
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
    progress=gr.Progress(),
):
    gu.validate(audio_dir, loc.localize("validation-no-audio-directory-selected"))

    gu.validate_exists(result_dir or audio_dir)
    gu.validate(
        max_conf > min_conf,
        loc.localize("validation-max-confidence-lower-than-min-confidence"),
    )

    if limit_mode == "percent":
        percent = _checked(percent, "validation-percentage", 1, 100)
        gu.validate(
            collection_mode != "balanced",
            loc.localize("validation-percentage-in-balanced-mode"),
        )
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

    segments_list = segments(
        audio_dir,
        output_dir,
        result_dir,
        min_conf=min_conf,
        max_conf=max_conf,
        max_segments=num_seq,
        percent=percent,
        audio_speed=gu.slider_to_value(audio_speed),
        seg_length=seq_length,
        threads=threads,
        collection_mode=collection_mode,
        n_bins=num_bins,
        on_update=on_update if progress else None,
    )

    if not segments_list:
        gu.validate_exists(audio_dir)

        raise gr.Error(loc.localize("segments-tab-no-segments-error"))

    skipped_files = [_shown_path(r[0], audio_dir) for r in segments_list if not r[1]]
    header = (
        [loc.localize("multi-tab-result-dataframe-column-invalid-file-header")]
        if skipped_files
        else [loc.localize("segments-tab-result-dataframe-column-success-header")]
    )

    return gr.update(
        value=skipped_files,
        headers=header,
        elem_classes=None if skipped_files else "success",
    )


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
            select_audio_directory_btn.click(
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
            select_result_directory_btn.click(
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
                # No minimum or maximum on the number boxes: gradio would refuse a
                # hidden box's value, in English. _extract_segments checks them.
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
        result_grid = gr.List(headers=[""], buttons=[], visible=False)

        extract_segments_btn.click(
            lambda: gr.update(visible=True),
            outputs=result_grid,
            show_progress="hidden",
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
            ],
            outputs=result_grid,
        )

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
