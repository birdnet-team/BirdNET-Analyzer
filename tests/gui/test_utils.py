import base64
import errno
import inspect
import io
import logging
import os
import shutil
import sys
import webbrowser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

gr = pytest.importorskip("gradio")

import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from birdnet_analyzer.gui import state as gs  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402


@pytest.fixture
def save_dialog(monkeypatch):
    def answer(path):
        webview = SimpleNamespace(FileDialog=SimpleNamespace(SAVE="save"))
        window = SimpleNamespace(create_file_dialog=lambda *a, **k: (str(path),))
        monkeypatch.setitem(sys.modules, "webview", webview)
        monkeypatch.setattr(gu, "_WINDOW", window)

    return answer


def _plot():
    """A semi-transparent image encoded the way gr.Plot hands a figure over."""
    buffer = io.BytesIO()
    Image.new("RGBA", (4, 4), (255, 0, 0, 128)).save(buffer, "WEBP")
    data = base64.b64encode(buffer.getvalue()).decode()

    return SimpleNamespace(plot=f"data:image/webp;base64,{data}")


def test_a_plot_is_saved_under_the_chosen_name_despite_dots_in_the_path(
    save_dialog, tmp_path
):
    folder = tmp_path / "j.doe"
    folder.mkdir()
    save_dialog(folder / "plot.png")

    gu.download_plot(_plot(), "plot")

    assert os.listdir(folder) == ["plot.png"]
    assert Image.open(folder / "plot.png").format == "PNG"


@pytest.mark.parametrize(
    ("name", "saved", "image_format"),
    [
        ("x.jpg", "x.jpg", "JPEG"),
        ("x.JPEG", "x.JPEG", "JPEG"),
        ("x.webp", "x.webp", "WEBP"),
        ("x.bmp", "x.bmp", "BMP"),
        ("x.gif", "x.gif", "GIF"),
        ("x.tif", "x.tif", "TIFF"),
        ("x.xyz", "x.xyz.png", "PNG"),
    ],
)
def test_a_plot_is_saved_in_the_format_its_name_asks_for(
    save_dialog, tmp_path, name, saved, image_format
):
    save_dialog(tmp_path / name)

    gu.download_plot(_plot(), "plot")

    assert os.listdir(tmp_path) == [saved]
    assert Image.open(tmp_path / saved).format == image_format


@pytest.mark.parametrize(
    ("dialog", "picked"),
    [
        (gu.select_folder, ""),
        (gu.select_file, "list.txt"),
        (gu.save_file_dialog, "table.csv"),
    ],
    ids=["folder", "file", "save"],
)
def test_a_dialog_whose_folder_is_gone_opens_in_the_nearest_folder_above_it(
    dialogs, monkeypatch, tmp_path, dialog, picked
):
    gone = tmp_path / "project" / "results"
    gone.mkdir(parents=True)
    dialogs.answers.append(str(gone / picked) if picked else str(gone))

    dialog(state_key="dialog")
    shutil.rmtree(tmp_path / "project")
    dialog(state_key="dialog")
    monkeypatch.setattr(os.path, "isdir", lambda path: False)
    dialog(state_key="dialog")

    assert dialogs.opened == [None, str(tmp_path), None]


def test_one_unreadable_network_shortcut_does_not_hide_the_others(
    monkeypatch, tmp_path, caplog, logged
):
    for name in ("readable", "unreadable"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "target.lnk").touch()

    class FakeShellLink:
        def QueryInterface(self, iid):
            return self

        def Load(self, path):
            self.path = path

        def GetPath(self, flags):
            share = os.path.basename(os.path.dirname(self.path))

            if share == "unreadable":
                raise OSError("broken shortcut")

            return rf"\\server\{share}", None

    shell = SimpleNamespace(
        SHGetFolderPath=lambda *a: str(tmp_path),
        CLSID_ShellLink=None,
        IID_IShellLink=None,
        SLGP_RAWPATH=None,
    )
    pythoncom = SimpleNamespace(
        CoCreateInstance=lambda *a: FakeShellLink(),
        CLSCTX_INPROC_SERVER=None,
        IID_IPersistFile=None,
    )
    monkeypatch.setitem(sys.modules, "pythoncom", pythoncom)
    monkeypatch.setitem(
        sys.modules,
        "win32com.shell",
        SimpleNamespace(shell=shell, shellcon=SimpleNamespace(CSIDL_NETHOOD=0)),
    )

    with caplog.at_level(logging.ERROR, logger=gu.logger.name):
        assert gu._get_network_shortcuts() == [r"\\server\readable"]

    assert logged == []
    assert [r.message for r in caplog.records if "unreadable" in r.message]


def test_a_profile_without_network_shortcuts_has_none(monkeypatch, tmp_path, logged):
    def folder_path(hwnd, csidl, token, flags):
        # The shell refuses to name a folder that does not exist unless told not
        # to verify it.
        if not csidl & 0x4000:
            raise OSError("The system cannot find the path specified.")

        return str(tmp_path / "gone")

    monkeypatch.setitem(sys.modules, "pythoncom", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "win32com.shell",
        SimpleNamespace(
            shell=SimpleNamespace(SHGetFolderPath=folder_path),
            shellcon=SimpleNamespace(CSIDL_NETHOOD=0),
        ),
    )

    assert gu._get_network_shortcuts() == []
    assert logged == []


def test_the_error_handler_keeps_the_handlers_signature():
    def handler(path: str, progress=gr.Progress()):
        return path

    decorated = gu.gui_runtime_error_handler(handler)

    assert inspect.signature(decorated) == inspect.signature(handler)
    assert decorated.__wrapped__ is handler

    with gr.Blocks() as demo:
        gr.Button().click(decorated, gr.Textbox(), gr.Textbox())

    assert [fn.tracks_progress for fn in demo.fns.values()] == [True]


def test_a_gr_error_from_the_handler_keeps_its_message_and_is_not_logged_as_an_error(
    caplog, logged
):
    error = gr.Error("x")

    def handler():
        raise error

    with (
        caplog.at_level(logging.INFO, logger=gu.logger.name),
        pytest.raises(gr.Error) as raised,
    ):
        gu.gui_runtime_error_handler(handler)()

    assert raised.value is error
    assert raised.value.message == "x"
    assert logged == []
    assert [(r.levelno, r.message) for r in caplog.records] == [(logging.INFO, "x")]


def test_a_gr_error_wrapping_a_failure_is_logged_with_it(logged):
    def handler():
        try:
            raise OSError("disk")
        except OSError as e:
            raise gr.Error("step") from e

    with pytest.raises(gr.Error) as raised:
        gu.gui_runtime_error_handler(handler)()

    assert raised.value.message == "step"
    assert logged == [raised.value]


def test_any_other_error_reaches_the_user_as_a_gr_error(logged):
    error = ValueError("y")

    def handler():
        raise error

    with pytest.raises(gr.Error) as raised:
        gu.gui_runtime_error_handler(handler)()

    assert raised.value.message == "y"
    assert raised.value.__cause__ is error
    assert logged == [error]


def _in_the_package(statement: str):
    """A function of a module of the package that runs ``statement``."""
    module = {"__name__": "birdnet_analyzer.made_up"}
    exec(f"def function():\n    {statement}", module)

    return module["function"]


def _of_a_library():
    raise RuntimeError("The worker stopped.")


def _explained_by_its_handler():
    try:
        raise PermissionError(13, "Permission denied", "R&D.csv")
    except PermissionError as e:
        raise gr.Error("Close R&amp;D.csv first.") from e


def _fault_explained_by_its_handler():
    try:
        int(None)
    except TypeError as e:
        raise gr.Error("clip.raw could not be read.") from e


def _failed_download():
    import requests

    raise requests.ConnectionError("no route")


def _download_read_twice():
    import requests

    raise requests.exceptions.StreamConsumedError


_DENIED_IN_LINE = _explained_by_its_handler.__code__.co_firstlineno + 2
_NO_ROUTE_IN_LINE = _failed_download.__code__.co_firstlineno + 3
_STACKTRACE = "Traceback (most recent call last):"
_NOT_A_NUMBER = """try:
        float('abc')
    except ValueError as e:
        raise ValueError('Not a number.') from e"""


@pytest.mark.parametrize(
    ("handler", "heading", "below"),
    [
        (
            _in_the_package("open('no-such-folder/recording.wav')"),
            "Error: gone|no-such-folder",
            "FileNotFoundError: [Errno 2] No such file or directory: "
            "'no-such-folder/recording.wav' (birdnet_analyzer.made_up, line 2)",
        ),
        (
            _in_the_package("raise ValueError('The folder holds no recordings.')"),
            "Error: The folder holds no recordings.",
            "ValueError (birdnet_analyzer.made_up, line 2)",
        ),
        (
            _explained_by_its_handler,
            "Error: Close R&D.csv first.",
            "PermissionError: [Errno 13] Permission denied: 'R&D.csv' "
            f"({__name__}, line {_DENIED_IN_LINE})",
        ),
        (
            _fault_explained_by_its_handler,
            "Error: clip.raw could not be read.",
            _STACKTRACE,
        ),
        (
            _failed_download,
            "Error: no download|ConnectionError",
            f"ConnectionError: no route ({__name__}, line {_NO_ROUTE_IN_LINE})",
        ),
        (
            _download_read_twice,
            "Error: no download|StreamConsumedError",
            _STACKTRACE,
        ),
        (
            _in_the_package(_NOT_A_NUMBER),
            "Error: Not a number.",
            "ValueError (birdnet_analyzer.made_up, line 5)\n"
            "caused by ValueError: could not convert string to float: 'abc' "
            "(birdnet_analyzer.made_up, line 3)",
        ),
        (
            _in_the_package("float('abc')"),
            "Error: could not convert string to float: 'abc'",
            _STACKTRACE,
        ),
        (_of_a_library, "Error: The worker stopped.", _STACKTRACE),
        (
            _in_the_package("raise KeyError('species')"),
            "Unexpected error, a fault in the program: KeyError: 'species'",
            _STACKTRACE,
        ),
    ],
    ids=[
        "missing path",
        "refusal of the package",
        "explained by its handler",
        "fault explained by its handler",
        "failed download",
        "failed download that is a TypeError",
        "raised by the package from another error",
        "failed call in the package",
        "error of a library",
        "fault in the program",
    ],
)
def test_the_error_log_tells_a_fault_in_the_program_from_an_explained_error(
    monkeypatch, error_log, handler, heading, below
):
    monkeypatch.delenv("BIRDNET_OFFLINE", raising=False)
    monkeypatch.setitem(gu.loc.LANGUAGE_LOOKUP, "error-path-not-found", "gone|{path}")
    monkeypatch.setitem(
        gu.loc.LANGUAGE_LOOKUP, "model-download-failed-error", "no download|{reason}"
    )

    with pytest.raises(gr.Error):
        gu.gui_runtime_error_handler(handler)()

    entry = error_log.read_text(encoding="utf-8").splitlines()
    expected = [heading, *below.splitlines()]

    assert entry[1 : 1 + len(expected)] == expected


@pytest.mark.parametrize(
    ("seconds", "dialog", "stays"),
    [
        (1, None, False),
        (60, None, True),
        (60, "select_file", False),
        (60, "select_folder", False),
    ],
)
def test_an_error_stays_only_when_the_user_last_clicked_or_picked_a_while_ago(
    monkeypatch, dialogs, logged, seconds, dialog, stays
):
    now = [0.0]
    monkeypatch.setattr(gu, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def handler(error):
        now[0] += seconds

        if dialog:
            getattr(gu, dialog)()

        raise error

    for error in (gr.Error("x"), ValueError("y")):
        with pytest.raises(gr.Error) as raised:
            gu.gui_runtime_error_handler(handler)(error)

        assert (raised.value.duration is None) == stays


def test_a_message_is_shown_for_the_time_it_takes_to_read():
    assert gu.toast_seconds("x" * 600) > gu.toast_seconds("x") >= 10
    assert gu.toast_seconds(chr(0x9E1F) * 600) > gu.toast_seconds("x" * 600)


@pytest.fixture
def download_failure(monkeypatch, tmp_path, logged):
    monkeypatch.setenv("BIRDNET_APP_DATA", str(tmp_path))
    monkeypatch.delenv("BIRDNET_OFFLINE", raising=False)
    monkeypatch.setitem(
        gu.loc.LANGUAGE_LOOKUP, "model-download-failed-error", "{reason}|{directory}"
    )

    def message_for(error):
        def handler():
            raise error

        with pytest.raises(gr.Error) as raised:
            gu.gui_runtime_error_handler(handler)()

        assert raised.value.__cause__ is error

        return raised.value.message

    return message_for


def test_a_failed_connection_names_the_host_and_the_model_directory(
    download_failure, tmp_path
):
    import requests

    request = requests.Request("GET", "https://zenodo.org/records/1/model.onnx")
    error = requests.ConnectionError("Max retries exceeded", request=request.prepare())

    assert download_failure(error) == f"ConnectionError, zenodo.org|{tmp_path}"


def test_a_refused_download_is_shown_on_one_line(download_failure, tmp_path):
    from birdnet.utils.downloads import DownloadError

    error = DownloadError(
        "Failed to download the file. Status code: 200\n"
        "Expected size: 5 bytes, downloaded size: 3 bytes.",
        status_code=200,
    )

    assert download_failure(error) == (
        "Failed to download the file. Status code: 200 "
        f"Expected size: 5 bytes, downloaded size: 3 bytes|{tmp_path}"
    )


def test_downloads_switched_off_by_the_user_are_reported_as_such(
    download_failure, monkeypatch
):
    from birdnet.utils.downloads import DownloadError

    monkeypatch.setenv("BIRDNET_OFFLINE", "1")

    assert download_failure(DownloadError("disabled by BIRDNET_OFFLINE")) == (
        "disabled by BIRDNET_OFFLINE"
    )


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            FileNotFoundError(2, "No such file or directory", "birds.wav"),
            "gone|birds.wav",
        ),
        (PermissionError(13, "Permission denied", "R&D.csv"), "locked|R&amp;D.csv"),
        (OSError(errno.EROFS, "Read-only file system", "card.csv"), "locked|card.csv"),
        (OSError(errno.ENOSPC, "No space left on device", "out.csv"), "full"),
        (FileNotFoundError("No database found in db"), "No database found in db"),
        (ValueError("Set both lat and lon."), "Set both lat and lon."),
        (ValueError("a <b> c"), "a &lt;b&gt; c"),
        (
            RuntimeError("Resume state is incomplete. Delete 'x' and run again."),
            "Resume state is incomplete. Delete 'x' and run again.",
        ),
        (EOFError(), "EOFError()"),
        (
            IndexError("tuple index out of range"),
            "bug|IndexError: tuple index out of range",
        ),
        (TypeError("'<' not supported"), "bug|TypeError: '&lt;' not supported"),
        (TypeError("word " * 100), "bug|TypeError: " + "word " * 59 + "..."),
        (AssertionError(), "bug|AssertionError"),
    ],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__,
)
def test_an_error_no_handler_explained_is_put_into_the_users_words(
    monkeypatch, error, message, logged
):
    texts = {
        "error-path-not-found": "gone|{path}",
        "error-path-no-access": "locked|{path}",
        "error-disk-full": "full",
        "error-unexpected": "bug|{error}",
    }

    for key, text in texts.items():
        assert key in gu.loc.LANGUAGE_LOOKUP
        monkeypatch.setitem(gu.loc.LANGUAGE_LOOKUP, key, text)

    def handler():
        raise error

    with pytest.raises(gr.Error) as raised:
        gu.gui_runtime_error_handler(handler)()

    assert raised.value.message == message


def test_a_missing_folder_is_named_instead_of_the_file_that_was_to_be_written(
    monkeypatch, tmp_path, logged
):
    monkeypatch.setitem(gu.loc.LANGUAGE_LOOKUP, "error-path-not-found", "gone|{path}")
    species_list = tmp_path / "unplugged" / "lists" / "species.txt"

    def handler():
        species_list.write_text("Parus major_Great Tit")

    with pytest.raises(gr.Error) as raised:
        gu.gui_runtime_error_handler(handler)()

    assert raised.value.message == f"gone|{tmp_path / 'unplugged'}"


def test_a_language_is_saved_and_announced_once_per_choice(
    appdir, handler, monkeypatch
):
    warned = []
    monkeypatch.setattr(gr, "Warning", lambda message, **_: warned.append(message))
    on_language_change = handler(gu.build_settings, "on_language_change")

    on_language_change("de")
    on_language_change("de")

    assert gu.settings.get_setting("language-id") == "de"
    assert len(warned) == 1


@pytest.mark.parametrize(
    ("name", "value"), [("on_theme_change", "dark"), ("on_language_change", "de")]
)
def test_a_failed_settings_write_is_logged_and_shown(
    appdir, handler, monkeypatch, name, value, logged
):
    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(gu.settings, "set_setting", fail)

    with pytest.raises(gr.Error, match="disk"):
        handler(gu.build_settings, name)(value)

    assert len(logged) == 1


def _species_controls():
    gu.sample_species_model_settings(gs.TabState("single"))


def _models_on_disk(monkeypatch):
    monkeypatch.setattr(
        gu.model_store,
        "model_files",
        lambda key: gu.model_store.ModelFiles(key, True, 0),
    )


def test_a_failing_species_match_is_logged_at_debug_and_swallowed(
    appdir, handler, monkeypatch, caplog, tmp_path
):
    from birdnet_analyzer import model_utils

    species_file = tmp_path / "species.txt"
    species_file.write_text("Turdus merula_Common Blackbird\n")
    _models_on_disk(monkeypatch)
    monkeypatch.setattr(
        model_utils, "acoustic_species_list", lambda version, locale: ["a"]
    )

    def fail(*args, **kwargs):
        raise RuntimeError("matcher bug")

    monkeypatch.setattr(model_utils, "match_species_to_model", fail)
    on_species_file_change = handler(_species_controls, "on_species_file_change")

    with caplog.at_level(logging.DEBUG, logger=gu.logger.name):
        _, summary, _ = on_species_file_change(str(species_file), None)

    debug = [r for r in caplog.records if r.levelno == logging.DEBUG and r.exc_info]
    assert [str(r.exc_info[1]) for r in debug] == ["matcher bug"]
    assert summary["value"] == gu.loc.localize(
        "species-list-summary-not-compared"
    ).format(total=1)


def test_a_species_named_in_english_is_not_reported_in_another_locale(
    appdir, handler, monkeypatch, tmp_path
):
    from birdnet_analyzer import model_utils
    from birdnet_analyzer.gui import localization as loc

    species_file = tmp_path / "species.txt"
    species_file.write_text(
        "Troglodytes troglodytes_Eurasian Wren\nPekania pennanti_Fisher\n"
    )
    labels = {
        "de": ["Nannus troglodytes_Zaunkönig"],
        "en_us": ["Nannus troglodytes_Eurasian Wren"],
    }
    _models_on_disk(monkeypatch)
    monkeypatch.setattr(
        model_utils, "acoustic_species_list", lambda version, locale: labels[locale]
    )
    on_locale_change = handler(_species_controls, "on_locale_change")

    notice, _, table = on_locale_change("de", str(species_file), None)

    assert [entry for entry, note in table["value"] if note] == [
        "Pekania pennanti_Fisher"
    ]
    assert notice["value"] == loc.localize("species-list-unmatched-warning").format(
        count=1, total=2
    )


def test_an_unreadable_species_list_is_logged_and_shown(
    appdir, handler, monkeypatch, logged
):
    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(gu.utils, "read_lines", fail)

    with pytest.raises(gr.Error, match="disk"):
        handler(_species_controls, "on_species_file_change")("species.txt", None)

    assert len(logged) == 1


def test_the_splash_is_closed_only_when_the_bootloader_started_one(monkeypatch):
    closed = []
    monkeypatch.setitem(
        sys.modules, "pyi_splash", SimpleNamespace(close=lambda: closed.append(True))
    )

    monkeypatch.delenv("_PYI_SPLASH_IPC", raising=False)
    gu._close_splash()
    assert closed == []

    monkeypatch.setenv("_PYI_SPLASH_IPC", "1")
    gu._close_splash()
    assert closed == [True]


class _WindowEvent(list):
    def __iadd__(self, handler):
        self.append(handler)
        return self


def _open_window_with_a_fake_webview(monkeypatch, screen=(1920, 1080)):
    """Runs open_window up to the point where the real one blocks.

    Returns the URL and the other arguments of the window.
    """
    windows = []
    events = SimpleNamespace(shown=_WindowEvent(), loaded=_WindowEvent())
    webview = SimpleNamespace(
        settings={},
        screens=[SimpleNamespace(width=screen[0], height=screen[1])],
        create_window=lambda title, url, **kwargs: (
            windows.append((url, kwargs))
            or SimpleNamespace(events=events, uid="master")
        ),
        start=lambda **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setitem(sys.modules, "webview.platforms", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "webview.platforms.winforms", SimpleNamespace(BrowserView=None)
    )
    monkeypatch.setattr(gu, "_WINDOW", None)
    monkeypatch.setattr(gu, "_URL", "")
    monkeypatch.setattr(gu, "_get_network_shortcuts", list)
    monkeypatch.setattr(gu, "_exit_within", lambda seconds: None)
    monkeypatch.setattr(gu, "shutdown_running_analyses", lambda: None)

    try:
        gu.open_window(lambda: gr.Markdown("tab"))
    finally:
        gr.close_all()

    return windows[0]


@pytest.mark.parametrize("screen", [(1366, 768), (1280, 720), (1024, 600)])
def test_the_window_opens_maximized_on_a_screen_it_does_not_fit(
    appdir, monkeypatch, screen
):
    _, size = _open_window_with_a_fake_webview(monkeypatch, screen)

    assert size["maximized"]
    assert size["width"] <= screen[0]
    assert size["height"] <= screen[1]
    assert size["min_size"][0] < screen[0]
    assert size["min_size"][1] < screen[1]


def test_the_window_keeps_its_size_on_a_screen_it_fits(appdir, monkeypatch):
    _, size = _open_window_with_a_fake_webview(monkeypatch, (1920, 1080))

    assert (size["width"], size["height"]) == (1300, 900)
    assert size["min_size"] == (1300, 900)
    assert not size.get("maximized")


def _proxy_from_the_environment(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")


def _proxy_from_the_windows_settings(monkeypatch):
    import urllib.request

    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(
        urllib.request, "getproxies_registry", lambda: {"http": "127.0.0.1:9"}
    )


@pytest.mark.parametrize(
    "configure_proxy",
    [
        _proxy_from_the_environment,
        pytest.param(
            _proxy_from_the_windows_settings,
            marks=pytest.mark.skipif(
                sys.platform != "win32", reason="the registry holds them on Windows"
            ),
        ),
    ],
)
def test_the_window_opens_although_an_unreachable_proxy_is_configured(
    appdir, monkeypatch, configure_proxy
):
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    configure_proxy(monkeypatch)

    url, _ = _open_window_with_a_fake_webview(monkeypatch)

    assert url.startswith("http://127.0.0.1:")
    assert "NO_PROXY" not in os.environ


def test_a_proxy_exclusion_of_the_user_is_kept(appdir, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "intranet.example")

    _open_window_with_a_fake_webview(monkeypatch)

    assert os.environ["NO_PROXY"] == "intranet.example"


def test_the_settings_tab_and_the_footer_are_in_the_chosen_language(
    appdir, monkeypatch
):
    import birdnet_analyzer.gui.localization as loc

    german = loc._read_language_file("de")
    monkeypatch.setattr(loc, "LANGUAGE_LOOKUP", german)

    with gr.Blocks() as demo:
        gu.build_settings()
        gu.build_footer()

    shown = " ".join(
        str(block.value)
        for block in demo.blocks.values()
        if isinstance(block, gr.Markdown)
    )

    assert german["settings-tab-error-log-report-info"] in shown
    assert german["footer-gui-version"] in shown
    assert "If you encounter a bug" not in shown
    assert "GUI version" not in shown


def test_the_report_button_opens_the_problem_form_with_version_and_system_filled_in(
    appdir, handler, monkeypatch
):
    opened = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    on_report_click = handler(gu.build_settings, "on_report_click")

    on_report_click()
    monkeypatch.setattr(gu.settings, "FROZEN", True)
    monkeypatch.setenv("GUI_VERSION", "9.9.9")
    on_report_click()

    templates = Path(__file__).parents[2] / ".github" / "ISSUE_TEMPLATE"

    for link in opened:
        url = urlsplit(link)
        filled = parse_qs(url.query)
        form = yaml.safe_load(
            (templates / filled.pop("template")[0]).read_text(encoding="utf-8")
        )
        text_fields = {
            field["id"]
            for field in form["body"]
            if field["type"] in ("input", "textarea")
        }

        assert url.netloc == "github.com"
        assert url.path == "/birdnet-team/BirdNET-Analyzer/issues/new"
        assert {"version", "system"} <= set(filled) <= text_fields

    assert filled["version"] == ["9.9.9"]
    assert "installed application" in filled["system"][0]
