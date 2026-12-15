import os

import gradio as gr

import birdnet_analyzer.gui.localization as loc
import birdnet_analyzer.gui.utils as gu
from birdnet_analyzer import config, settings
from birdnet_analyzer.gui.state import TabState


@gu.gui_runtime_error_handler
def run_species_list(
    out_path,
    filename,
    lat,
    lon,
    week,
    use_yearlong,
    sf_thresh,
    locale,
    progress=gr.Progress(),
):
    from birdnet_analyzer.species.core import species

    gu.validate(out_path, loc.localize("validation-no-directory-selected"))
    output = _list_output(out_path, filename)

    with gu.download_progress(progress):
        species(
            output=output,
            lat=lat,
            lon=lon,
            week=None if use_yearlong else week,
            sf_thresh=sf_thresh,
            locale=locale,
        )

    folder = output if os.path.isdir(output) else os.path.dirname(output)
    gu.set_dialog_start_folders({"species_list_file": folder})
    gr.Info(f"{loc.localize('species-tab-finish-info')} {out_path}")

    return gr.update()


def _list_output(out_path: str, filename: str | None) -> str:
    return os.path.join(out_path, filename or "species_list.txt")


def earlier_list_notice(out_path, filename):
    """The notice of an earlier species list that the list made with these settings
    would replace."""
    from birdnet_analyzer.species.core import list_file

    if not out_path:
        return None

    path = list_file(_list_output(out_path, filename))

    if not os.path.isfile(path):
        return None

    text = loc.localize("species-tab-earlier-list-replaced").format(
        name=gu.markdown_path(os.path.basename(path)),
        folder=gu.markdown_path(os.path.dirname(path)),
    )

    return text, True


def build_species_tab() -> None:
    state = TabState("species")

    with gr.Tab(loc.localize("species-tab-title")) as species_tab:
        output_directory_state = gr.State()

        gu.info_box(
            description=loc.localize("species-tab-info-text"),
            title=loc.localize("species-tab-info-title"),
        )

        with gr.Group(), gr.Row(equal_height=True):
            select_directory_btn = gr.Button(
                loc.localize("species-tab-select-output-directory-button-label"),
                variant="primary",
            )
            selected_output_textbox = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "species-tab-select-output-directory-textbox-placeholder"
                ),
                scale=3,
                rtl=True,
                max_lines=1,
                elem_classes="path-textbox",
            )

        classifier_name = state.persist(
            "filename_textbox",
            gr.Textbox,
            value="species_list.txt",
            visible=False,
            info=loc.localize("species-tab-filename-textbox-label"),
        )

        @gu.gui_runtime_error_handler
        def select_directory_and_update_tb(name_tb):
            dir_name = gu.select_folder(state_key="species-output-dir")

            if dir_name:
                settings.set_state("species-output-dir", dir_name)
                return (
                    dir_name,
                    dir_name,
                    gr.update(label=dir_name, visible=True, value=name_tb),
                )

            return gr.update(), gr.update(), name_tb

        directory_picked = select_directory_btn.click(
            select_directory_and_update_tb,
            inputs=classifier_name,
            outputs=[output_directory_state, selected_output_textbox, classifier_name],
            show_progress="hidden",
        )

        (
            lat_number,
            lon_number,
            week_number,
            sf_thresh_number,
            yearlong_checkbox,
            map_plot,
        ) = gu.species_list_coordinates(state, show_map=True)

        # The species list comes from the geo model, so offer its languages; an
        # unsupported locale is coerced to English at load time anyway.
        locale = gu.locale(state, config.GEO_MODEL_LANGUAGES)

        notice = gu.EarlierResultsNotice(
            state,
            earlier_list_notice,
            [output_directory_state],
            {"filename_textbox": classifier_name},
        )
        start_btn = gr.Button(
            loc.localize("species-tab-start-button-label"), variant="primary"
        )
        progress_placeholder = gr.Plot(
            show_label=False, visible=False, elem_id="species-progress-placeholder"
        )
        list_settings = [
            lat_number,
            lon_number,
            week_number,
            yearlong_checkbox,
            sf_thresh_number,
            locale,
        ]
        run_event = start_btn.click(
            lambda: gr.update(visible=True),
            outputs=progress_placeholder,
            show_progress="hidden",
        ).then(
            run_species_list,
            inputs=[output_directory_state, classifier_name, *list_settings],
            outputs=progress_placeholder,
        )
        run_event.then(
            lambda: gr.update(visible=False),
            outputs=progress_placeholder,
            show_progress="hidden",
        )
        notice.wire(picks=[directory_picked], others=list_settings, run_event=run_event)

    species_tab.select(
        lambda lat, lon: gu.plot_map_scatter_mapbox(lat, lon, zoom=3),
        inputs=[lat_number, lon_number],
        outputs=map_plot,
    )


if __name__ == "__main__":
    gu.open_window(build_species_tab)
