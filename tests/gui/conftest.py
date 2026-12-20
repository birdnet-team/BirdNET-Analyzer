import sys
from types import SimpleNamespace

import pytest

from birdnet_analyzer import settings


@pytest.fixture
def appdir(monkeypatch):
    from birdnet_analyzer.gui import state as gs
    from birdnet_analyzer.gui import utils as gu

    monkeypatch.setattr(gs, "_PERSISTED", [])
    monkeypatch.setattr(gs, "_TAB_STATES", [])
    monkeypatch.setattr(gu, "_STARTUP_WARNINGS", [])
    # The species-list controls draw a plotly map; plotly is not in the test extra.
    monkeypatch.setattr(gu, "plot_map_scatter_mapbox", lambda *a, **k: None)

    return settings.APPDIR


@pytest.fixture
def logged(monkeypatch):
    """The errors the GUI wrote to the error log, in place of writing them."""
    from birdnet_analyzer.gui import utils as gu

    errors = []
    monkeypatch.setattr(
        gu.utils, "write_error_log", lambda error, *_, **__: errors.append(error)
    )

    return errors


@pytest.fixture
def made_up_inputs(monkeypatch):
    """Lets a handler whose analysis is stubbed take an input that is not there."""
    from birdnet_analyzer.gui import utils as gu

    monkeypatch.setattr(gu, "validate_audio_input", lambda path: None)


@pytest.fixture
def handler():
    import gradio as gr

    def find(build, name):
        with gr.Blocks() as demo:
            build()

        for event in demo.fns.values():
            # gr.render registers a Renderable's bound apply(); partials wrap the rest.
            fn = getattr(getattr(event.fn, "__self__", None), "fn", event.fn)
            fn = getattr(fn, "func", fn)
            if getattr(fn, "__name__", "") == name:
                return fn

        raise LookupError(name)

    return find


@pytest.fixture
def dialogs(monkeypatch):
    """The system's file and folder dialogs: each records the folder it starts in
    (None for the system's choice) and gives the next of ``answers``, cancelling when
    there is none."""
    from birdnet_analyzer.gui import utils as gu

    opened, answers = [], []

    def show(start):
        opened.append(start or None)

        return answers.pop(0) if answers else None

    def folder_dialog(initialdir):
        return show(initialdir) or ""

    def window_dialog(kind, directory, **kwargs):
        answer = show(directory)

        return [answer] if answer else None

    root = SimpleNamespace(withdraw=lambda: None, destroy=lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "tkinter",
        SimpleNamespace(
            Tk=lambda: root, filedialog=SimpleNamespace(askdirectory=folder_dialog)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "webview",
        SimpleNamespace(FileDialog=SimpleNamespace(FOLDER=0, OPEN=1, SAVE=2)),
    )
    monkeypatch.setattr(
        gu, "_WINDOW", SimpleNamespace(create_file_dialog=window_dialog)
    )

    return SimpleNamespace(opened=opened, answers=answers)


@pytest.fixture
def click():
    """Clicks the button of a tab that carries the text of a localization key."""
    import gradio as gr

    from birdnet_analyzer.gui import localization as loc

    def press(build, key):
        with gr.Blocks() as demo:
            build()

        (event,) = (
            event
            for event in demo.fns.values()
            for target, trigger in event.targets
            if trigger == "click"
            and getattr(demo.blocks[target], "value", None) == loc.localize(key)
        )

        return event.fn(*[None] * len(event.inputs))

    return press
