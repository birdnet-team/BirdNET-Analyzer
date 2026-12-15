import contextlib
import multiprocessing
import os
from functools import partial
from html import escape
from pathlib import Path

import gradio as gr

import birdnet_analyzer.config as cfg
import birdnet_analyzer.gui.localization as loc
import birdnet_analyzer.gui.utils as gu
from birdnet_analyzer import model_store
from birdnet_analyzer.gui.presets import PresetControls, load_train_params
from birdnet_analyzer.gui.state import TabState
from birdnet_analyzer.train import folders
from birdnet_analyzer.train.files import earlier_classifier

_GRID_MAX_HEIGHT = 240
_ROLE_NOTES = {
    "background": "training-tab-classes-note-background",
    "negative": "training-tab-classes-note-negative",
}
_PROBLEM_NOTES = {
    "empty": "training-tab-classes-note-empty",
    "single": "training-tab-classes-note-single",
    "no_class": "training-tab-classes-note-negative-without-class",
    "untested": "training-tab-classes-note-untested",
    "always_present": "training-tab-classes-note-test-only-with-class",
    "unknown_folder": "training-tab-classes-note-test-unknown-folder",
    "negative_untested": "training-tab-classes-note-test-negative",
    "same_folder": "training-tab-classes-note-test-same-folder",
}
_REPLACES_ROLE = ("no_class", "negative_untested")
_RESULT_SCORES = ("precision_default", "recall_default", "f1_default", "auprc", "auroc")


def class_rows(classes: list[folders.ClassCount]) -> list[list]:
    """The rows of a class table, those with a warning first."""
    rows = []

    for row in sorted(
        classes, key=lambda row: (row.problem is None, row.name.casefold())
    ):
        notes = []
        negated = row.name.removeprefix("-")

        if row.kind in _ROLE_NOTES and row.problem not in _REPLACES_ROLE:
            notes.append(loc.localize(_ROLE_NOTES[row.kind]).format(negated))

        if row.problem:
            warning = loc.localize(_PROBLEM_NOTES[row.problem]).format(negated)
            notes.append(f"⚠️ {warning}")

        rows.append([row.name, row.recordings, "; ".join(notes)])

    return rows


def result_rows(metrics: dict) -> list[list[str]]:
    """The result table of a training, with a note column only if a class has one."""

    def samples(name):
        distribution = metrics["class_distribution"][name]

        return f"{distribution['count']}({distribution['percentage']:.2f}%)"

    blank = [""] * len(_RESULT_SCORES)
    scored = metrics["class_metrics"]
    not_scored = metrics["not_scored"]
    averages = [f"{metrics[f'macro_{score}']:.4f}" for score in _RESULT_SCORES]
    rows = [
        [
            loc.localize("training-tab-metrics-overall-label"),
            *(averages if scored else blank),
            "",
        ]
    ]
    rows += [[name, *blank, samples(name)] for name in not_scored]
    rows += [
        [name, *(f"{scores[score]:.4f}" for score in _RESULT_SCORES), samples(name)]
        for name, scores in scored.items()
    ]

    if not not_scored:
        return rows

    notes = {
        name: f"⚠️ {loc.localize(_PROBLEM_NOTES[reason])}"
        for name, reason in not_scored.items()
    }

    return [[*row, notes.get(row[0], "")] for row in rows]


def _class_table() -> gr.Dataframe:
    return gr.Dataframe(
        headers=[
            loc.localize("training-tab-classes-dataframe-column-classes-header"),
            loc.localize("training-tab-classes-dataframe-column-recordings-header"),
            loc.localize("training-tab-classes-dataframe-column-note-header"),
        ],
        datatype=["str", "number", "str"],
        column_widths=["40%", "15%", "45%"],
        type="array",
        wrap=True,
        interactive=False,
        visible=False,
        max_height=_GRID_MAX_HEIGHT,
        buttons=[],
    )


def _shown(classes: list[folders.ClassCount]) -> dict:
    return gr.update(value=class_rows(classes), visible=True)


def _explained(error) -> str | None:
    """The text of a training error in the language of the GUI, if it has one."""
    text = loc.LANGUAGE_LOOKUP.get(error.key)

    if text is None:
        return None

    return text.format(*(escape(value, quote=False) for value in error.values))


def _refusal_note(error) -> dict:
    if error is None:
        return gr.update(value="", visible=False)

    prefix = loc.localize("training-tab-classes-refusal-prefix")
    reason = _explained(error) or escape(str(error), quote=False)

    return gr.update(value=f"**{prefix}** {reason}", visible=True)


def _training_data_shown(folder: str, test_dir: str | None) -> tuple:
    """The refusal note and class tables of a training data folder."""
    recordings = folders.recordings_per_folder(folder)
    test_table = gr.skip()

    if test_dir:
        # The test folder can be gone since it was picked.
        with contextlib.suppress(OSError):
            test_table = _shown(folders.classes_of_test_data(test_dir, folder))

    return (
        _refusal_note(folders.training_refusal(folder, recordings)),
        _shown(folders.training_classes(recordings)),
        test_table,
    )


_LISTED = 10


def _listing(names) -> str:
    names = [str(name) for name in names]
    shown = ", ".join(names[:_LISTED])

    if len(names) > _LISTED:
        shown += " " + loc.localize("eval-tab-names-more").format(
            n=len(names) - _LISTED
        )

    return escape(shown, quote=False)


def _annotation_warnings() -> dict:
    from birdnet_analyzer.segments import annotations

    def text(key, **values):
        return loc.localize(f"training-tab-annotations-{key}-warning").format(**values)

    return {
        annotations.SKIPPED_TABLES: lambda files: text(
            "skipped-tables", files=_listing(files)
        ),
        annotations.RESULTS_AS_ANNOTATIONS: lambda column: text(
            "results", column=escape(column, quote=False)
        ),
        annotations.RECORDINGS_WITHOUT_AUDIO: lambda recordings: text(
            "without-audio", recordings=_listing(recordings)
        ),
        annotations.DROPPED_ANNOTATIONS: lambda dropped: text(
            f"dropped-{dropped[0].replace('_', '-')}", count=dropped[1]
        ),
        annotations.RENAMED_CLASSES: lambda renamed: text(
            "renamed",
            classes=_listing(f"{name} -> {label}" for name, label in renamed),
        ),
        annotations.LONG_FOLDERS: lambda long: text(
            "long-folders", count=long[0], folders=_listing(long[1])
        ),
    }


def _annotation_error(error) -> str | None:
    """The text of an extraction error in the language of the GUI, if it has one."""
    from birdnet_analyzer.evaluation.errors import EvaluationInputError
    from birdnet_analyzer.segments.annotations import (
        AnnotationColumnError,
        TrainingDataExistsError,
    )

    if isinstance(error, AnnotationColumnError) or (
        isinstance(error, EvaluationInputError) and error.code == "missing-column"
    ):
        field, available = (
            (error.field, error.available)
            if isinstance(error, AnnotationColumnError)
            else (error.details["field"], error.details["available"])
        )
        key = "class-column" if field == "Class" else "time-columns"

        return loc.localize(f"training-tab-annotations-no-{key}-error").format(
            columns=_listing(available) or "-"
        )

    if isinstance(error, TrainingDataExistsError):
        return loc.localize("training-tab-annotations-output-not-empty-error").format(
            path=escape(error.output, quote=False), count=error.count
        )

    if isinstance(error, EvaluationInputError):
        if error.code == "no-tables":
            return loc.localize("eval-tab-status-no-annotation-tables")

        if error.code == "not-a-number":
            return loc.localize("eval-tab-error-not-a-number").format(
                **{
                    field: escape(str(error.details[field]), quote=False)
                    for field in ("file", "row", "column", "value")
                }
            )

    return None


@gu.gui_runtime_error_handler
def _folder_picked(state_key):
    folder = gu.select_folder(state_key=state_key)

    return (folder, folder) if folder else (gr.skip(), gr.skip())


@gu.gui_runtime_error_handler
def select_annotation_tables():
    """The chosen folder of annotation tables, with its columns to choose the class
    column from."""
    from birdnet_analyzer.evaluation.preprocessing.utils import (
        detect_columns,
        table_columns,
    )

    folder = gu.select_folder(state_key="train-annotations-dir")

    if not folder:
        return gr.skip(), gr.skip(), gr.skip()

    columns = table_columns(folder)

    return (
        folder,
        folder,
        gr.update(
            choices=columns, value=detect_columns("annotation", columns)["Class"]
        ),
    )


@gu.gui_runtime_error_handler
def extract_training_data(
    audio_dir,
    tables_dir,
    class_column,
    output_dir,
    non_event_segments,
    audio_speed,
    threads,
    test_dir,
    cache_mode,
    progress=gr.Progress(),
):
    """Cuts training data out of annotated recordings and makes it the training data.

    Returns:
        The training data folder for its state and textbox, the refusal note and the
        class tables.
    """
    from contextlib import ExitStack

    from birdnet_analyzer.segments import annotations
    from birdnet_analyzer.segments.core import training_segments

    gu.validate(audio_dir, loc.localize("validation-no-audio-directory-selected"))
    gu.validate(
        tables_dir, loc.localize("training-tab-annotations-no-tables-directory-error")
    )
    gu.validate(output_dir, loc.localize("training-tab-annotations-no-output-error"))

    for path in (audio_dir, tables_dir):
        gu.validate_exists(path)

    gu.validate(
        non_event_segments is not None
        and non_event_segments >= 0
        and non_event_segments == int(non_event_segments),
        loc.localize("training-tab-annotations-non-event-error"),
    )

    def on_update(info):
        if progress is not None:
            progress(
                info[0],
                total=info[1],
                desc=f"{loc.localize('progress-extracting-segments')} ...",
            )

    with ExitStack() as stack:
        for attribute, text in _annotation_warnings().items():
            stack.enter_context(gu.warnings_shown(annotations.logger, attribute, text))

        try:
            result = training_segments(
                audio_dir,
                tables_dir,
                output_dir,
                columns={"Class": class_column} if class_column else None,
                audio_speed=gu.slider_to_value(audio_speed),
                non_event_segments=int(non_event_segments),
                threads=max(1, int(threads or 1)),
                on_update=on_update,
            )
        except ValueError as e:
            text = _annotation_error(e)

            if text is None:
                raise

            raise gr.Error(text) from None

    if not result:
        raise gr.Error(loc.localize("training-tab-annotations-nothing-extracted-error"))

    failed = [path for path, done in result if not done]

    if failed:
        gr.Warning(
            loc.localize("training-tab-annotations-failed-warning").format(
                files=_listing(os.path.relpath(path, audio_dir) for path in failed)
            ),
            duration=None,
        )

    refusal, table, test_table = _training_data_shown(output_dir, test_dir)

    if cache_mode == "load":
        refusal, table = (gr.update(visible=False),) * 2

    return output_dir, output_dir, refusal, table, test_table


def _classifier_path(output_dir: str, classifier_name: str) -> str:
    return str(Path(output_dir) / classifier_name)


def _refused(data_dir, cache_mode) -> bool:
    if cache_mode == "load" or not data_dir:
        return False

    try:
        recordings = folders.recordings_per_folder(data_dir)
    except OSError:
        return False

    return folders.training_refusal(data_dir, recordings) is not None


def earlier_classifier_notice(
    output_dir, data_dir, classifier_name, model_formats, cache_mode
):
    """The notice of an earlier classifier that a training with these settings would
    replace in whole or in part.

    None while the refusal note says that the training would not start.
    """
    if not (output_dir and classifier_name):
        return None

    found = earlier_classifier(
        _classifier_path(output_dir, classifier_name), model_formats or []
    )

    if not (found.replaced or found.kept) or _refused(data_dir, cache_mode):
        return None

    if found.kept:
        key = "training-tab-earlier-classifier-partly-replaced"
    else:
        key = "training-tab-earlier-classifier-replaced"

    text = loc.localize(key).format(
        name=gu.markdown_path(classifier_name), folder=gu.markdown_path(output_dir)
    )

    return text, True


@gu.gui_runtime_error_handler
def start_training(
    data_dir,
    test_data_dir,
    crop_mode,
    crop_overlap,
    fmin,
    fmax,
    output_dir,
    classifier_name,
    model_save_mode,
    birdnet_version,
    cache_mode,
    cache_file,
    cache_file_name,
    model_formats,
    audio_speed,
    threads,
    progress=gr.Progress(),
):
    """Starts the training of a custom classifier.

    The hyperparameters are the defaults of
    :func:`birdnet_analyzer.train.utils.train_model`.

    Args:
        data_dir: Directory containing the training data.
        test_data_dir: Directory containing the test data.
        crop_mode: Mode for cropping audio samples.
        crop_overlap: Overlap ratio for audio segments.
        fmin: Minimum frequency for bandpass filtering.
        fmax: Maximum frequency for bandpass filtering.
        output_dir: Directory to save the trained model.
        classifier_name: Name of the custom classifier.
        model_save_mode: Save mode for the model (replace or append).
        birdnet_version: The BirdNET version to train on.
        cache_mode: Cache mode for training data (none, load or save).
        cache_file: The cache file to train from in "load" mode, or the directory to
            write the cache to in "save" mode.
        cache_file_name: Name of the cache file written in "save" mode.
        model_formats: Formats to save the trained model (tflite, raven, detached).
        audio_speed: Speed factor for audio playback.
        threads: Number of parallel CPU threads for loading and decoding the training
            audio. Ignored when training from a cache file.
    Returns:
        The figure of the validation scores by epoch, the metrics on the test data or
        None, and the updates of the tab's RunSummary.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    from birdnet_analyzer.train.errors import TrainingInputError
    from birdnet_analyzer.train.utils import train_model

    if cache_mode != "load":
        gu.validate(data_dir, loc.localize("validation-no-training-data-selected"))

    gu.validate(
        output_dir, loc.localize("validation-no-directory-for-classifier-selected")
    )
    gu.validate(classifier_name, loc.localize("validation-no-valid-classifier-name"))

    cc_output_path = _classifier_path(output_dir, classifier_name)
    epochs = cfg.TRAIN_EPOCHS

    if fmin < 0 or fmax > 15000 or fmin > fmax:
        raise gr.Error(f"{loc.localize('validation-no-valid-frequency')} [0, 15000]")

    if progress is not None:
        progress(
            (0, epochs), desc=loc.localize("progress-build-classifier"), unit="epochs"
        )

    if cache_mode == "load" and not (cache_file and os.path.isfile(cache_file)):
        raise gr.Error(loc.localize("validation-no-cache-file-selected"))

    if cache_mode == "save" and not (cache_file and os.path.isdir(cache_file)):
        raise gr.Error(loc.localize("validation-no-directory-selected"))

    cache_file_name = (cache_file_name or "").strip()

    if cache_mode == "save" and not cache_file_name:
        raise gr.Error(loc.localize("validation-no-valid-cache-file-name"))

    if model_save_mode == "append" and "detached" in model_formats:
        gr.Warning(loc.localize("training-tab-warning-detached-classifier-append"))

    def data_load_progression(num_files, num_total_files, label):
        if progress is not None:
            progress(
                (num_files, num_total_files),
                total=num_total_files,
                unit="files",
                desc=f"{loc.localize('progress-loading-data')} '{label}'",
            )

    def epoch_progression(epoch, logs=None):
        if progress is not None:
            if epoch + 1 == epochs:
                progress(
                    (epoch + 1, epochs),
                    total=epochs,
                    unit="epochs",
                    desc=f"{loc.localize('progress-saving')} {cc_output_path}",
                )
            else:
                progress(
                    (epoch + 1, epochs),
                    total=epochs,
                    unit="epochs",
                    desc=loc.localize("progress-training"),
                )

    try:
        with gu.download_progress(progress):
            history, metrics = train_model(
                audio_input=cache_file if cache_mode == "load" else data_dir,
                output=cc_output_path,
                test_data=test_data_dir,
                crop_mode=crop_mode,
                epochs=epochs,
                model_formats=model_formats,
                fmin=int(fmin),
                fmax=int(fmax),
                model_save_mode=model_save_mode,
                birdnet=birdnet_version,
                save_cache_to=os.path.join(cache_file, cache_file_name)
                if cache_mode == "save"
                else None,
                overlap=max(0.0, min(2.9, float(crop_overlap))),
                threads=int(threads)
                if threads and int(threads) > 0
                else max(1, multiprocessing.cpu_count()),
                on_epoch_end=epoch_progression,
                on_data_load_end=data_load_progression,
                audio_speed=gu.slider_to_value(audio_speed),
            )
    except TrainingInputError as e:
        text = _explained(e)

        if text is None:
            raise

        raise gr.Error(text) from None

    gu.set_dialog_start_folders(
        {"custom_classifier_file": os.path.dirname(cc_output_path)}
    )
    done = loc.localize("training-tab-result-summary").format(
        name=gu.markdown_path(classifier_name), folder=gu.markdown_path(output_dir)
    )

    if len(history.epoch) < epochs:
        done += " " + loc.localize("training-tab-result-stopped-early").format(
            epochs=len(history.epoch), max_epochs=epochs
        )

    auprc = history.history["val_AUPRC"]
    auroc = history.history["val_AUROC"]

    matplotlib.use("agg")

    fig = plt.figure()
    plt.plot(auprc, label="AUPRC")
    plt.plot(auroc, label="AUROC")
    plt.legend()
    plt.xlabel("Epoch")

    return fig, metrics, gu.RunSummary.shown(done, output_dir)


def build_train_tab() -> None:
    state = TabState("train")

    # Training on a cache file leaves the training data and the preprocessing settings
    # untouched, so the cache mode has to be known before those are built, even though
    # it is shown below them.
    cache_mode_value = state.get(
        "cache_mode_radio", "none", choices=("none", "load", "save")
    )
    uses_cache_file = cache_mode_value == "load"

    with gr.Tab(loc.localize("training-tab-title")):
        input_directory_state = gr.State()
        output_directory_state = gr.State()
        test_data_dir_state = gr.State()

        gu.info_box(
            description=loc.localize("training-tab-info-text"),
            title=loc.localize("training-tab-info-title"),
        )

        preset_controls = PresetControls(
            "train",
            params_loader=load_train_params,
            params_button_label=loc.localize("presets-load-train-params-button-label"),
        )

        with gr.Accordion(
            loc.localize("training-tab-annotations-accordion-label"), open=False
        ):
            gr.Markdown(loc.localize("training-tab-annotations-info"))
            annotated_audio_state = gr.State()
            annotation_tables_state = gr.State()
            annotation_output_state = gr.State()
            picked_folders = []

            for button_key, placeholder_key, folder_state, picker in (
                (
                    "segments-tab-select-audio-input-directory-button-label",
                    "segments-tab-select-audio-input-directory-textbox-placeholder",
                    annotated_audio_state,
                    "train-annotated-audio-dir",
                ),
                (
                    "eval-tab-annotation-selection-button-label",
                    "eval-tab-annotation-selection-textbox-placeholder",
                    annotation_tables_state,
                    None,
                ),
                (
                    "segments-tab-output-selection-button-label",
                    "training-tab-annotations-output-textbox-placeholder",
                    annotation_output_state,
                    "train-annotations-output-dir",
                ),
            ):
                with gr.Group(), gr.Row(equal_height=True):
                    button = gr.Button(loc.localize(button_key), variant="primary")
                    textbox = gu.PathTextbox(
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(placeholder_key),
                        scale=3,
                        max_lines=1,
                        rtl=True,
                        elem_classes="path-textbox",
                    )
                picked_folders.append((button, textbox, folder_state, picker))

            # Not persisted: the choices belong to the annotation folder, which is not.
            class_column_dropdown = gr.Dropdown(
                choices=[],
                value=None,
                label=loc.localize("training-tab-annotations-class-column-label"),
                info=loc.localize("training-tab-annotations-class-column-info"),
                interactive=True,
            )
            # No minimum: gradio would refuse other values in English.
            non_event_number = state.persist(
                "non_event_segments_number",
                gr.Number,
                value=0,
                label=loc.localize("training-tab-annotations-non-event-label"),
                info=loc.localize("training-tab-annotations-non-event-info"),
            )
            extract_button = gr.Button(
                loc.localize("training-tab-annotations-extract-button-label"),
                variant="primary",
            )

        for button, textbox, folder_state, picker in picked_folders:
            if picker is None:
                button.click(
                    select_annotation_tables,
                    outputs=[folder_state, textbox, class_column_dropdown],
                    show_progress="hidden",
                )
            else:
                button.click(
                    partial(_folder_picked, state_key=picker),
                    outputs=[folder_state, textbox],
                    show_progress="hidden",
                )

        with gr.Group(), gr.Row(equal_height=True):
            select_directory_btn = gr.Button(
                loc.localize("training-tab-input-selection-button-label"),
                variant="primary",
                interactive=not uses_cache_file,
            )
            selected_input_textbox = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "training-tab-input-selection-textbox-placeholder"
                ),
                scale=3,
                max_lines=1,
                rtl=True,
                elem_classes="path-textbox",
            )

        refusal_note = gr.Markdown(visible=False, elem_classes="training-refusal")
        directory_input = _class_table()

        with gr.Group(), gr.Row(equal_height=True):
            select_test_directory_btn = gr.Button(
                loc.localize("training-tab-test-data-selection-button-label"),
                variant="primary",
                interactive=not uses_cache_file,
            )
            selected_test_textbox = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "training-tab-test-data-selection-textbox-placeholder"
                ),
                scale=3,
                max_lines=1,
                elem_classes="path-textbox",
                rtl=True,
            )

        test_directory_input = _class_table()

        @gu.gui_runtime_error_handler
        def select_training_data(test_dir):
            folder = gu.select_folder(state_key="train-data-dir")

            if not folder:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

            return folder, folder, *_training_data_shown(folder, test_dir)

        @gu.gui_runtime_error_handler
        def select_test_data(data_dir):
            folder = gu.select_folder(state_key="test-data-dir")

            if not folder:
                return gr.skip(), gr.skip(), gr.skip()

            try:
                classes = folders.classes_of_test_data(folder, data_dir)
            except OSError:
                classes = folders.classes_of_test_data(folder, None)

            return folder, folder, _shown(classes)

        select_directory_btn.click(
            select_training_data,
            inputs=test_data_dir_state,
            outputs=[
                input_directory_state,
                selected_input_textbox,
                refusal_note,
                directory_input,
                test_directory_input,
            ],
            show_progress="hidden",
        )
        select_test_directory_btn.click(
            select_test_data,
            inputs=input_directory_state,
            outputs=[test_data_dir_state, selected_test_textbox, test_directory_input],
            show_progress="hidden",
        )

        with gr.Group(), gr.Row(equal_height=True):
            select_classifier_directory_btn = gr.Button(
                loc.localize("training-tab-select-output-button-label"),
                variant="primary",
            )
            selected_output_textbox = gu.PathTextbox(
                show_label=False,
                interactive=False,
                placeholder=loc.localize(
                    "training-tab-select-output-textbox-placeholder"
                ),
                scale=3,
                max_lines=1,
                elem_classes="path-textbox",
                rtl=True,
            )

        with gr.Column(visible=False) as classifier_settings_column:
            classifier_name = state.persist(
                "classifier_name_textbox",
                gr.Textbox,
                value="CustomClassifier",
                interactive=True,
                info=loc.localize("training-tab-classifier-textbox-info"),
            )
            output_formats = state.persist(
                "output_format_checkboxgroup",
                gr.CheckboxGroup,
                choices=["tflite", "raven", "detached"],
                value=["tflite"],
                label=loc.localize("training-tab-output-format-radio-label"),
                info=loc.localize("training-tab-output-format-radio-info"),
                interactive=True,
            )

        @gu.gui_runtime_error_handler
        def select_classifier_directory_and_update_tb():
            dir_name = gu.select_folder(state_key="train-output-dir")

            if dir_name:
                return (
                    dir_name,
                    dir_name,
                    gr.update(label=dir_name),
                    gr.update(visible=True),
                )

            return gr.update(), gr.update(), gr.update(), gr.update()

        classifier_directory_picked = select_classifier_directory_btn.click(
            select_classifier_directory_and_update_tb,
            outputs=[
                output_directory_state,
                selected_output_textbox,
                classifier_name,
                classifier_settings_column,
            ],
            show_progress="hidden",
        )

        with gr.Group():
            base_model_radio = state.persist(
                "birdnet_version_radio",
                gr.Radio,
                choices=gu.birdnet_model_choices(),
                value=cfg.DEFAULT_ACOUSTIC_MODEL_VERSION,
                interactive=not uses_cache_file,
                label=loc.localize("training-tab-base-model-radio-label"),
                info=loc.localize("training-tab-base-model-radio-info"),
            )
            _, refresh_download_note = gu.download_note_line(
                base_model_radio, model_store.training_keys
            )
            base_model_radio.change(**refresh_download_note)

        with gr.Row():
            cache_file_state = gr.State()
            cache_mode = state.persist(
                "cache_mode_radio",
                gr.Radio,
                choices=[
                    (loc.localize("training-tab-cache-mode-radio-option-none"), "none"),
                    (loc.localize("training-tab-cache-mode-radio-option-load"), "load"),
                    (loc.localize("training-tab-cache-mode-radio-option-save"), "save"),
                ],  # ty:ignore[invalid-argument-type]
                value="none",
                label=loc.localize("training-tab-cache-mode-radio-label"),
                info=loc.localize("training-tab-cache-mode-radio-info"),
            )
            with gr.Column(visible=cache_mode_value == "save") as new_cache_file_row:
                with gr.Group(), gr.Row(equal_height=True):
                    select_cache_file_directory_btn = gr.Button(
                        loc.localize(
                            "training-tab-cache-select-directory-button-label"
                        ),
                        variant="primary",
                    )
                    selected_cache_dir_textbox = gu.PathTextbox(
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(
                            "training-tab-cache-select-directory-textbox-placeholder"
                        ),
                        scale=3,
                        max_lines=1,
                        elem_classes="path-textbox",
                        rtl=True,
                    )

                with gr.Column():
                    cache_file_name = state.persist(
                        "cache_file_name_textbox",
                        gr.Textbox,
                        value="train_cache.npz",
                        visible=False,
                        info=loc.localize("training-tab-cache-file-name-textbox-info"),
                    )

                @gu.gui_runtime_error_handler
                def select_cache_directory_and_update():
                    dir_name = gu.select_folder(
                        state_key="train-data-cache-file-output"
                    )

                    if dir_name:
                        return (
                            dir_name,
                            dir_name,
                            gr.update(label=dir_name, visible=True),
                        )

                    return gr.update(), gr.update(), gr.update()

                select_cache_file_directory_btn.click(
                    select_cache_directory_and_update,
                    outputs=[
                        cache_file_state,
                        selected_cache_dir_textbox,
                        cache_file_name,
                    ],
                    show_progress="hidden",
                )

            with gr.Column(visible=uses_cache_file) as load_cache_file_row:
                with gr.Group(), gr.Row(equal_height=True):
                    selected_cache_file_btn = gr.Button(
                        loc.localize("training-tab-cache-select-file-button-label"),
                        variant="primary",
                    )
                    selected_cache_file_textbox = gu.PathTextbox(
                        show_label=False,
                        interactive=False,
                        placeholder=loc.localize(
                            "training-tab-cache-select-file-textbox-placeholder"
                        ),
                        scale=3,
                        max_lines=1,
                        elem_classes="path-textbox",
                        rtl=True,
                    )

                cache_file_input = gr.File(
                    file_types=[".npz"], visible=False, interactive=False
                )

                @gu.gui_runtime_error_handler
                def on_cache_file_selection_click():
                    file = gu.select_file(
                        ("NPZ file (*.npz)",), state_key="train_data_cache_file"
                    )

                    if file:
                        from birdnet_analyzer.base_models import cache_model_version

                        version = cache_model_version(file)

                        return (
                            file,
                            file,
                            gr.update(value=file, visible=True),
                            gr.update(value=version) if version else gr.update(),
                        )

                    return gr.update(), gr.update(), gr.update(), gr.update()

                selected_cache_file_btn.click(
                    on_cache_file_selection_click,
                    outputs=[
                        cache_file_state,
                        selected_cache_file_textbox,
                        cache_file_input,
                        base_model_radio,
                    ],
                    show_progress="hidden",
                )

            def cache_mode_updates(value, data_dir, test_data_dir, refusal):
                return (
                    gr.update(visible=value == "save"),
                    gr.update(visible=value == "load"),
                    gr.update(interactive=value != "load"),
                    gr.update(visible=value != "load" and bool(refusal)),
                    gr.update(visible=value != "load" and bool(data_dir)),
                    gr.update(interactive=value != "load"),
                    gr.update(visible=value != "load" and bool(test_data_dir)),
                    gr.update(interactive=value != "load"),
                    gr.update(interactive=value != "load"),
                    gr.update(interactive=value != "load"),
                    gr.update(interactive=value != "load"),
                    gr.update(interactive=value != "load"),
                    gr.update(interactive=value != "load"),
                )

            def clear_cache_location():
                return (
                    None,
                    "",
                    gr.update(visible=False),
                    "",
                    gr.update(value=None, visible=False),
                )

        with (
            gr.Group(),
            gr.Accordion(
                open=False,
                label=loc.localize("training-tab-preprocessing-accordion-label"),
            ),
        ):
            with gr.Row():
                fmin_number = state.persist(
                    "fmin_number",
                    gr.Number,
                    value=0,
                    minimum=0,
                    interactive=not uses_cache_file,
                    label=loc.localize("inference-settings-fmin-number-label"),
                    info=loc.localize("inference-settings-fmin-number-info"),
                )

                fmax_number = state.persist(
                    "fmax_number",
                    gr.Number,
                    value=15000,
                    minimum=0,
                    interactive=not uses_cache_file,
                    label=loc.localize("inference-settings-fmax-number-label"),
                    info=loc.localize("inference-settings-fmax-number-info"),
                )

            audio_speed_slider = state.persist(
                "audio_speed_slider",
                gr.Slider,
                minimum=-10,
                maximum=10,
                value=1,
                step=1,
                interactive=not uses_cache_file,
                label=loc.localize("training-tab-audio-speed-slider-label"),
                info=loc.localize("training-tab-audio-speed-slider-info"),
            )

            with gr.Row():
                state.retire_value("crop_mode_radio", "first", "center")
                crop_mode = state.persist(
                    "crop_mode_radio",
                    gr.Radio,
                    choices=[
                        (
                            loc.localize("training-tab-crop-mode-radio-option-center"),
                            "center",
                        ),
                        (
                            loc.localize(
                                "training-tab-crop-mode-radio-option-segments"
                            ),
                            "segments",
                        ),
                        (
                            loc.localize("training-tab-crop-mode-radio-option-smart"),
                            "smart",
                        ),
                    ],
                    value="center",
                    interactive=not uses_cache_file,
                    label=loc.localize("training-tab-crop-mode-radio-label"),
                    info=loc.localize("training-tab-crop-mode-radio-info"),
                )
                crops_segments = crop_mode.value in ("segments", "smart")

                crop_overlap = state.persist(
                    "crop_overlap_slider",
                    gr.Slider,
                    minimum=0,
                    maximum=2.99,
                    value=0.0,
                    step=0.01,
                    label=loc.localize("training-tab-crop-overlap-number-label"),
                    info=loc.localize("training-tab-crop-overlap-number-info"),
                    visible=crops_segments,
                    interactive=crops_segments and not uses_cache_file,
                )

                threads_number = state.persist(
                    "threads_number",
                    gr.Number,
                    value=multiprocessing.cpu_count(),
                    minimum=1,
                    step=1,
                    precision=0,
                    interactive=not uses_cache_file,
                    label=loc.localize("training-tab-threads-number-label"),
                    info=loc.localize("training-tab-threads-number-info"),
                )

            def on_crop_or_cache_mode_change(new_cache_mode, new_crop_mode):
                visible = new_crop_mode in ("segments", "smart")

                return gr.update(
                    visible=visible, interactive=visible and new_cache_mode != "load"
                )

            crop_mode.change(
                on_crop_or_cache_mode_change,
                inputs=[cache_mode, crop_mode],
                outputs=crop_overlap,
                show_progress="hidden",
            )

            def on_cache_mode_change(
                value, data_dir, test_data_dir, refusal, crop_mode_value
            ):
                return (
                    *cache_mode_updates(value, data_dir, test_data_dir, refusal),
                    *clear_cache_location(),
                    on_crop_or_cache_mode_change(value, crop_mode_value),
                )

            cache_mode.change(
                on_cache_mode_change,
                inputs=[
                    cache_mode,
                    input_directory_state,
                    test_data_dir_state,
                    refusal_note,
                    crop_mode,
                ],
                outputs=[
                    new_cache_file_row,
                    load_cache_file_row,
                    select_directory_btn,
                    refusal_note,
                    directory_input,
                    select_test_directory_btn,
                    test_directory_input,
                    fmin_number,
                    fmax_number,
                    audio_speed_slider,
                    crop_mode,
                    threads_number,
                    base_model_radio,
                    cache_file_state,
                    selected_cache_dir_textbox,
                    cache_file_name,
                    selected_cache_file_textbox,
                    cache_file_input,
                    crop_overlap,
                ],
                show_progress="hidden",
            )

        state.retire(
            "autotune_checkbox",
            "autotune_trials_number",
            "autotune_folds_number",
            "autotune_repeats_number",
            "epochs_number",
            "batch_size_number",
            "learning_rate_number",
            "hidden_units_number",
            "dropout_number",
            "use_label_smoothing_checkbox",
            "upsampling_mode_radio",
            "upsampling_ratio_slider",
            "use_mixup_checkbox",
            "use_focal_loss_checkbox",
            "focal_loss_gamma_slider",
            "focal_loss_alpha_slider",
        )

        model_save_mode = state.persist(
            "model_save_mode_radio",
            gr.Radio,
            choices=[
                (
                    loc.localize("training-tab-model-save-mode-radio-option-replace"),
                    "replace",
                ),
                (
                    loc.localize("training-tab-model-save-mode-radio-option-append"),
                    "append",
                ),
            ],
            value="replace",
            label=loc.localize("training-tab-model-save-mode-radio-label"),
            info=loc.localize("training-tab-model-save-mode-radio-info"),
        )

        named_by = {
            "classifier_name_textbox": classifier_name,
            "output_format_checkboxgroup": output_formats,
            "cache_mode_radio": cache_mode,
        }
        notice = gu.EarlierResultsNotice(
            state,
            earlier_classifier_notice,
            [output_directory_state, input_directory_state],
            named_by,
        )
        start_training_button = gr.Button(
            loc.localize("training-tab-start-training-button-label"),
            variant="primary",
        )

        summary = gu.RunSummary()
        train_history_plot = gr.Plot(show_label=False, visible=False)
        result_headers = [
            loc.localize("training-tab-metrics-class-header"),
            loc.localize("training-tab-metrics-precision-header"),
            loc.localize("training-tab-metrics-recall-header"),
            loc.localize("training-tab-metrics-f1-header"),
            loc.localize("training-tab-metrics-auprc-header"),
            loc.localize("training-tab-metrics-auroc-header"),
            loc.localize("training-tab-metrics-samples-header"),
            loc.localize("training-tab-classes-dataframe-column-note-header"),
        ]
        metrics_table = gr.Dataframe(
            headers=result_headers[:-1],
            visible=False,
            label=loc.localize("training-tab-metrics-table-label"),
        )

        def train_and_show_metrics(*args):
            history, metrics, done = start_training(*args)

            if not metrics:
                return history, gr.Dataframe(visible=False), *done

            rows = result_rows(metrics)
            shown = {"data": rows, "headers": result_headers[: len(rows[0])]}

            return history, gr.Dataframe(visible=True, value=shown), *done

        def prepare_run_ui():
            return (
                gr.update(value=None, visible=True),
                gr.update(visible=False),
                *gu.RunSummary.hidden(),
            )

        result_outputs = [train_history_plot, metrics_table, *summary.outputs]
        gr.on(
            [
                input_directory_state.change,
                test_data_dir_state.change,
                output_directory_state.change,
                cache_file_state.change,
            ],
            gu.RunSummary.hidden,
            outputs=summary.outputs,
            show_progress="hidden",
        )
        run_inputs = [
            input_directory_state,
            test_data_dir_state,
            crop_mode,
            crop_overlap,
            fmin_number,
            fmax_number,
            output_directory_state,
            classifier_name,
            model_save_mode,
            base_model_radio,
            cache_mode,
            cache_file_state,
            cache_file_name,
            output_formats,
            audio_speed_slider,
            threads_number,
        ]
        run_event = start_training_button.click(
            prepare_run_ui, outputs=result_outputs, show_progress="hidden"
        ).then(train_and_show_metrics, inputs=run_inputs, outputs=result_outputs)
        run_event.then(**refresh_download_note)
        notice.wire(
            picks=[classifier_directory_picked],
            others=[
                c
                for c in run_inputs
                if c is not output_directory_state and c not in named_by.values()
            ],
            run_event=run_event,
            done_folder=summary.folder,
        )

        extract_button.click(
            extract_training_data,
            inputs=[
                annotated_audio_state,
                annotation_tables_state,
                class_column_dropdown,
                annotation_output_state,
                non_event_number,
                audio_speed_slider,
                threads_number,
                test_data_dir_state,
                cache_mode,
            ],
            outputs=[
                input_directory_state,
                selected_input_textbox,
                refusal_note,
                directory_input,
                test_directory_input,
            ],
        )

        preset_controls.wire(state)


if __name__ == "__main__":
    gu.open_window(build_train_tab)
