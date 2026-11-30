import os

import gradio as gr

import birdnet_analyzer.gui.localization as loc
import birdnet_analyzer.gui.utils as gu
from birdnet_analyzer.gui.state import TabState
from birdnet_analyzer.search.core import open_database, read_database_settings

PAGE_SIZE = 6


@gu.gui_runtime_error_handler
def play_audio(audio_infos):
    from birdnet_analyzer import audio

    arr, sr = audio.open_audio_file(
        audio_infos[0],
        offset=audio_infos[1],
        duration=audio_infos[2],
        speed=audio_infos[5],
        fmin=audio_infos[6],
        fmax=audio_infos[7],
    )

    return sr, arr


@gu.gui_runtime_error_handler
def run_export(export_state: dict):
    from birdnet_analyzer import audio

    if len(export_state.items()) > 0:
        export_folder = gu.select_folder(state_key="embeddings-search-export-folder")

        if export_folder:
            for file in export_state.values():
                filebasename = os.path.basename(file[0])
                filebasename = os.path.splitext(filebasename)[0]
                dest = os.path.join(
                    export_folder,
                    f"{file[4]:.5f}_{filebasename}_{file[1]}_{file[1] + file[2]}.wav",
                )
                # TODO @mamau: Missing audio speed?
                sig, rate = audio.open_audio_file(
                    file[0], offset=file[1], duration=file[2], sample_rate=None
                )
                audio.save_signal(sig, dest, rate)

            finish_info = loc.localize("embeddings-search-export-finish-info")
            gr.Info(f"{finish_info} {export_folder}")
    else:
        gr.Info(loc.localize("embeddings-search-export-no-results-info"))


def update_export_state(audio_infos, checkbox_value, export_state: dict):
    if checkbox_value:
        export_state[audio_infos[3]] = audio_infos
    else:
        export_state.pop(audio_infos[3], None)

    return export_state


@gu.gui_runtime_error_handler
def run_search(
    db_path,
    audio_root,
    query_path,
    max_samples,
    score_fn,
    crop_mode,
    crop_overlap,
    progress=gr.Progress(),
):
    from birdnet_analyzer.embeddings.core import SETTINGS_KEY, database_model_version
    from birdnet_analyzer.search.utils import get_search_results

    gu.validate(db_path, loc.localize("embeddings-search-db-validation-message"))
    gu.validate(
        audio_root, loc.localize("embeddings-search-audio-root-validation-message")
    )
    gu.validate(query_path, loc.localize("embeddings-search-query-validation-message"))
    gu.validate(
        max_samples, loc.localize("embeddings-search-max-samples-validation-message")
    )

    with open_database(db_path) as db:
        settings = db.get_metadata(SETTINGS_KEY)

        with gu.download_progress(progress):
            results = get_search_results(
                query_path,
                db,
                max_samples,
                settings["AUDIO_SPEED"],
                settings["BANDPASS_FMIN"],
                settings["BANDPASS_FMAX"],
                score_fn,
                crop_mode,
                crop_overlap,
                model_version=database_model_version(settings),
            )

    chunks = [results[i : i + PAGE_SIZE] for i in range(0, len(results), PAGE_SIZE)]

    return chunks, 0, gr.Button(interactive=True), {}


def build_search_tab() -> None:
    from birdnet_analyzer.embeddings import upgrade
    from birdnet_analyzer.embeddings.core import SETTINGS_KEY, database_model_version

    state = TabState("search")

    with gr.Tab(loc.localize("embeddings-search-tab-title")):
        results_state = gr.State([])
        page_state = gr.State(0)
        export_state = gr.State({})
        hidden_audio = gr.Audio(visible="hidden", autoplay=True, type="numpy")

        gu.info_box(
            description=loc.localize("embeddings-search-tab-info-text"),
            title=loc.localize("embeddings-search-tab-info-title"),
        )

        with gr.Row():
            with gr.Column():
                with gr.Group(), gr.Row(equal_height=True):
                    db_selection_button = gr.Button(
                        loc.localize("embeddings-search-db-selection-button-label"),
                        variant="primary",
                    )
                    db_selection_tb = gu.PathTextbox(
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(
                            "embeddings-search-db-selection-textbox-placeholder"
                        ),
                        scale=3,
                        max_lines=1,
                        rtl=True,
                        elem_classes="path-textbox",
                    )
                with gr.Group(elem_classes="search-database-facts"):
                    with gr.Row():
                        db_embedding_count_number = gr.Number(
                            interactive=False,
                            visible=False,
                            label=loc.localize(
                                "embeddings-search-db-embedding-count-number-label"
                            ),
                        )
                        db_model_tb = gr.Textbox(
                            interactive=False,
                            visible=False,
                            label=loc.localize("embeddings-db-model-label"),
                        )
                    with gr.Row():
                        db_bandpass_frequencies_tb = gr.Textbox(
                            label=loc.localize(
                                "embeddings-search-db-bandpass-frequencies-label"
                            ),
                            interactive=False,
                            visible=False,
                        )
                        db_audio_speed_number = gr.Number(
                            interactive=False,
                            visible=False,
                            label=loc.localize(
                                "embeddings-search-db-audio-speed-number-label"
                            ),
                        )
                with gr.Group(), gr.Row(equal_height=True):
                    audio_root_selection_button = gr.Button(
                        loc.localize(
                            "embeddings-search-audio-root-selection-button-label"
                        ),
                        variant="primary",
                    )
                    audio_root_selection_tb = gu.PathTextbox(
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(
                            "embeddings-search-audio-root-selection-textbox-placeholder"
                        ),
                        scale=3,
                        max_lines=1,
                        elem_classes="path-textbox",
                        rtl=True,
                    )

                query_spectrogram = gr.Plot(show_label=False, visible=False)

                with gr.Group(), gr.Row(equal_height=True):
                    select_query_btn = gr.Button(
                        loc.localize("embeddings-search-select-query-button-label"),
                        variant="primary",
                    )
                    query_sample_tb = gu.PathTextbox(
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(
                            "embeddings-search-query-sample-textbox-placeholder"
                        ),
                        scale=3,
                        rtl=True,
                        max_lines=1,
                        elem_classes="path-textbox",
                    )

                crop_mode = state.persist(
                    "crop_mode_radio",
                    gr.Radio,
                    choices=[
                        (
                            loc.localize("training-tab-crop-mode-radio-option-center"),
                            "center",
                        ),
                        (
                            loc.localize("training-tab-crop-mode-radio-option-first"),
                            "first",
                        ),
                        (
                            loc.localize(
                                "training-tab-crop-mode-radio-option-segments"
                            ),
                            "segments",
                        ),
                    ],
                    value="center",
                    label=loc.localize("training-tab-crop-mode-radio-label"),
                    info=loc.localize("embeddings-search-crop-mode-radio-info"),
                )
                crops_segments = crop_mode.value == "segments"

                crop_overlap = state.persist(
                    "crop_overlap_slider",
                    gr.Slider,
                    minimum=0,
                    maximum=2.9,
                    value=0,
                    step=0.1,
                    label=loc.localize("training-tab-crop-overlap-number-label"),
                    info=loc.localize("embeddings-search-crop-overlap-number-info"),
                    visible=crops_segments,
                    interactive=crops_segments,
                )
                max_samples_number = state.persist(
                    "max_samples_number",
                    gr.Number,
                    label=loc.localize("embeddings-search-max-samples-number-label"),
                    value=10,
                    interactive=True,
                )
                score_fn_select = state.persist(
                    "score_fn_radio",
                    gr.Radio,
                    label=loc.localize("embeddings-search-score-fn-select-label"),
                    choices=["cosine", "dot", "euclidean"],
                    value="cosine",
                    interactive=True,
                )
                search_btn = gr.Button(
                    loc.localize("embeddings-search-start-button-label"),
                    variant="primary",
                )

            with gr.Column():
                with gr.Column(elem_id="embeddings-search-results"):

                    @gr.render(
                        inputs=[
                            results_state,
                            page_state,
                            db_selection_tb,
                            export_state,
                            audio_root_selection_tb,
                        ],
                        triggers=[
                            results_state.change,
                            page_state.change,
                            db_selection_tb.change,
                        ],
                    )
                    @gu.gui_runtime_error_handler
                    def render_results(results, page, db_path, exports, audio_root):
                        from birdnet_analyzer import utils

                        with gr.Row():
                            if db_path is not None and len(results) > 0:
                                with open_database(db_path) as db:
                                    settings = db.get_metadata(SETTINGS_KEY)

                                    for i, r in enumerate(results[page]):
                                        with gr.Column():
                                            index = i + page * PAGE_SIZE
                                            window = db.get_window(r.window_id)
                                            recording = db.get_recording(
                                                window.recording_id
                                            )
                                            file = os.path.join(
                                                audio_root, recording.filename
                                            )
                                            offset = window.offsets[0]
                                            duration = 3.0 * settings["AUDIO_SPEED"]
                                            spec = utils.spectrogram_from_file(
                                                file,
                                                offset=offset,
                                                duration=duration,
                                                speed=settings["AUDIO_SPEED"],
                                                fmin=settings["BANDPASS_FMIN"],
                                                fmax=settings["BANDPASS_FMAX"],
                                                fig_size=(6, 3),
                                                **gu.spectrogram_settings(),
                                            )
                                            plot_audio_state = gr.State(
                                                [
                                                    file,
                                                    offset,
                                                    duration,
                                                    index,
                                                    r.sort_score,
                                                    settings["AUDIO_SPEED"],
                                                    settings["BANDPASS_FMIN"],
                                                    settings["BANDPASS_FMAX"],
                                                ]
                                            )
                                            with gr.Row():
                                                gr.Plot(
                                                    spec,
                                                    label=(
                                                        f"{index + 1}_score: "
                                                        f"{r.sort_score:.2f}"
                                                    ),
                                                )

                                            with gr.Row():
                                                play_btn = gr.Button("▶")
                                                play_btn.click(
                                                    play_audio,
                                                    inputs=plot_audio_state,
                                                    outputs=hidden_audio,
                                                )
                                                checkbox = gr.Checkbox(
                                                    label=loc.localize(
                                                        "embeddings-search-export-checkbox-label"
                                                    ),
                                                    value=(index in exports),
                                                )
                                                checkbox.change(
                                                    update_export_state,
                                                    inputs=[
                                                        plot_audio_state,
                                                        checkbox,
                                                        export_state,
                                                    ],
                                                    outputs=export_state,
                                                )

                        with gr.Row():
                            prev_btn = gr.Button(
                                loc.localize(
                                    "embeddings-search-previous-page-button-label"
                                ),
                                interactive=page > 0,
                            )
                            next_btn = gr.Button(
                                loc.localize(
                                    "embeddings-search-next-page-button-label"
                                ),
                                interactive=page < len(results) - 1,
                            )

                        def prev_page(page):
                            return page - 1 if page > 0 else 0

                        def next_page(page):
                            return page + 1

                        prev_btn.click(
                            prev_page, inputs=[page_state], outputs=[page_state]
                        )
                        next_btn.click(
                            next_page, inputs=[page_state], outputs=[page_state]
                        )

                export_btn = gr.Button(
                    loc.localize("embeddings-search-export-button-label"),
                    variant="huggingface",
                    interactive=False,
                )

    @gu.gui_runtime_error_handler
    def on_db_selection_click():
        folder = gu.select_folder(state_key="embeddings_search_db")

        if not folder:
            return (
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
            )

        converted = upgrade.is_old_format(folder)

        try:
            with open_database(folder) as db:
                embedding_count = db.count_embeddings()
                settings = db.get_metadata(SETTINGS_KEY)
        except (FileNotFoundError, KeyError):
            raise gr.Error(
                loc.localize("embeddings-search-db-selection-error")
            ) from None

        if converted:
            gr.Info(loc.localize("embeddings-db-converted-info"))

        frequencies = f"{settings['BANDPASS_FMIN']} - {settings['BANDPASS_FMAX']} Hz"
        speed: float = settings["AUDIO_SPEED"]
        audio_root = settings["AUDIO_ROOT"]

        return (
            folder,
            audio_root,
            gr.update(value=embedding_count, visible=True),
            gr.update(
                value=gu.birdnet_label(database_model_version(settings)),
                visible=True,
            ),
            gr.update(visible=True, value=frequencies),
            gr.update(visible=True, value=speed),
            [],
            {},
            gr.update(visible=True),
            "",  # TODO @mamau: warum überhaupt hier?
        )

    @gu.gui_runtime_error_handler
    def on_audio_root_selection_click():
        folder = gu.select_folder(state_key="embeddings_search_audio_root")

        return folder or gr.update()

    @gu.gui_runtime_error_handler
    def select_query_sample():
        file = gu.select_file(state_key="query_sample")
        return file or gr.update()

    select_query_btn.click(select_query_sample, outputs=[query_sample_tb])

    def on_crop_select(new_crop_mode):
        return gr.Number(
            visible=new_crop_mode == "segments", interactive=new_crop_mode == "segments"
        )

    @gu.gui_runtime_error_handler
    def update_query_spectrogram(audiofilepath, db_selection, crop_mode, crop_overlap):
        import numpy as np

        from birdnet_analyzer import audio, utils

        audiofilepath = gu.plain_path(audiofilepath)
        db_selection = gu.plain_path(db_selection)

        if audiofilepath and db_selection:
            try:
                settings = read_database_settings(db_selection)
            except (FileNotFoundError, KeyError):
                raise gr.Error(
                    loc.localize("embeddings-search-db-selection-error")
                ) from None

            audio_speed: float = settings["AUDIO_SPEED"]
            fmin = settings["BANDPASS_FMIN"]
            fmax = settings["BANDPASS_FMAX"]

            sig, rate = audio.open_audio_file(
                audiofilepath,
                duration=3.0 * audio_speed if crop_mode == "first" else None,
                fmin=fmin,
                fmax=fmax,
                speed=audio_speed,
            )

            if crop_mode == "center":
                sig = [audio.crop_center(sig, rate, 3.0)][0]
            elif crop_mode == "first":
                sig = [audio.split_signal(sig, rate, 3.0, crop_overlap, 1.0)[0]][0]

            sig = np.array(sig, dtype="float32")
            spec = utils.spectrogram_from_audio(
                sig, rate, fig_size=(10, 4), **gu.spectrogram_settings()
            )

            return gr.update(value=spec, visible=True), [], {}

        return gr.update(value=None, visible=False), [], {}

    def on_crop_mode_change(new_crop_mode, audiofilepath, db_selection, overlap):
        return (
            on_crop_select(new_crop_mode),
            *update_query_spectrogram(
                audiofilepath, db_selection, new_crop_mode, overlap
            ),
        )

    crop_mode.change(
        on_crop_mode_change,
        inputs=[crop_mode, query_sample_tb, db_selection_tb, crop_overlap],
        outputs=[crop_overlap, query_spectrogram, results_state, export_state],
        preprocess=False,
    )

    query_sample_tb.change(
        update_query_spectrogram,
        inputs=[query_sample_tb, db_selection_tb, crop_mode, crop_overlap],
        outputs=[query_spectrogram, results_state, export_state],
        preprocess=False,
    )

    db_selection_button.click(
        on_db_selection_click,
        outputs=[
            db_selection_tb,
            audio_root_selection_tb,
            db_embedding_count_number,
            db_model_tb,
            db_bandpass_frequencies_tb,
            db_audio_speed_number,
            results_state,
            export_state,
            select_query_btn,
            query_sample_tb,
        ],
        show_progress="hidden",
    )

    audio_root_selection_button.click(
        on_audio_root_selection_click,
        outputs=[
            audio_root_selection_tb,
        ],
        show_progress="hidden",
    )

    search_btn.click(
        run_search,
        inputs=[
            db_selection_tb,
            audio_root_selection_tb,
            query_sample_tb,
            max_samples_number,
            score_fn_select,
            crop_mode,
            crop_overlap,
        ],
        outputs=[results_state, page_state, export_btn, export_state],
        show_progress_on=export_btn,
    )

    export_btn.click(
        run_export,
        inputs=[export_state],
    )
