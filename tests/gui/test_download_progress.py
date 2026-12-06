import contextlib

import pytest

gr = pytest.importorskip("gradio")


def test_download_progress_routes_library_updates_to_gradio(monkeypatch):
    import birdnet
    import gradio as gr

    from birdnet_analyzer.gui import utils as gu

    calls = []
    infos = []
    warnings = []
    monkeypatch.setattr(gr, "Info", lambda msg, **kw: infos.append(msg))
    monkeypatch.setattr(gr, "Warning", lambda msg, **kw: warnings.append(msg))

    def fake_progress(value, desc=None, **kwargs):
        calls.append((value, desc))

    def registered():
        return birdnet.get_download_progress_callback()

    def report(**kwargs):
        registered()(
            birdnet.DownloadProgress(
                description="Downloading acoustic model v3.0",
                url="https://example.invalid/model",
                attempt=1,
                max_attempts=3,
                **kwargs,
            )
        )

    with gu.download_progress(fake_progress):
        report(status="started", bytes_done=0, bytes_total=1000)
        report(status="progress", bytes_done=250, bytes_total=1000)
        report(status="progress", bytes_done=5_000_000, bytes_total=None)
        report(status="finished", bytes_done=1000, bytes_total=1000)

    assert calls[0][0] == 0.25
    assert "acoustic model v3.0" in calls[0][1]
    assert "Downloading Downloading" not in calls[0][1]
    assert calls[1][0] == 0.0
    assert "5 MB" in calls[1][1]
    assert calls[2][0] == 1.0, "finished shows the bar full"
    assert not infos, "no toasts while a progress bar is available"

    with gu.download_progress(None):
        report(status="started", bytes_done=0, bytes_total=1000)
        report(status="progress", bytes_done=250, bytes_total=1000)

    assert len(infos) == 1
    assert "acoustic model v3.0" in infos[0]

    assert registered() is None


def test_download_progress_survives_ui_failures(monkeypatch):
    import birdnet
    import gradio as gr

    from birdnet_analyzer.gui import utils as gu

    warnings = []
    monkeypatch.setattr(gr, "Warning", lambda msg, **kw: warnings.append(msg))

    def broken_progress(*args, **kwargs):
        raise RuntimeError("no request context")

    def registered():
        return birdnet.get_download_progress_callback()

    def update(status, **extra):
        return birdnet.DownloadProgress(
            description="Downloading acoustic model v3.0",
            url="https://example.invalid/model",
            bytes_done=0,
            bytes_total=1000,
            attempt=2,
            max_attempts=3,
            status=status,
            **extra,
        )

    with gu.download_progress(broken_progress):
        registered()(update("progress"))
        registered()(update("retrying", error="connection reset"))

    assert len(warnings) == 1
    assert "connection reset" not in warnings[0]
    assert "(2/3)" in warnings[0]


def test_the_progress_bar_says_that_a_download_is_being_retried(monkeypatch):
    import birdnet
    import gradio as gr

    import birdnet_analyzer.gui.localization as loc
    from birdnet_analyzer.gui import utils as gu

    monkeypatch.setattr(gr, "Warning", lambda msg, **kw: None)
    shown = []

    with gu.download_progress(lambda value, desc=None, **kw: shown.append(desc)):
        birdnet.get_download_progress_callback()(
            birdnet.DownloadProgress(
                description="Downloading acoustic model v3.0",
                url="https://example.invalid/model",
                bytes_done=0,
                bytes_total=1000,
                attempt=2,
                max_attempts=5,
                status="retrying",
                error="connection reset",
            )
        )

    assert shown == [
        f"{loc.localize('progress-download-retrying')}: acoustic model v3.0 (2/5)"
    ]


def test_overlapping_gui_events_keep_their_own_sink_and_unregister_cleanly():
    import threading

    import birdnet

    from birdnet_analyzer.gui import utils as gu

    def update(desc):
        return birdnet.DownloadProgress(
            description=desc,
            url="u",
            bytes_done=1,
            bytes_total=2,
            attempt=1,
            max_attempts=1,
            status="progress",
        )

    seen_a, seen_b = [], []
    a_entered, b_entered, a_left = (threading.Event() for _ in range(3))

    def event_a():
        with gu.download_progress(lambda v, desc=None, **k: seen_a.append(desc)):
            a_entered.set()
            b_entered.wait(5)
            birdnet.get_download_progress_callback()(update("Downloading alpha-model"))
        a_left.set()

    def event_b():
        a_entered.wait(5)
        with gu.download_progress(lambda v, desc=None, **k: seen_b.append(desc)):
            b_entered.set()
            a_left.wait(5)
            birdnet.get_download_progress_callback()(update("Downloading beta-model"))

    ta, tb = threading.Thread(target=event_a), threading.Thread(target=event_b)
    ta.start()
    tb.start()
    ta.join(10)
    tb.join(10)

    assert any("alpha-model" in d for d in seen_a)
    assert not any("beta-model" in d for d in seen_a)
    assert any("beta-model" in d for d in seen_b)
    assert not any("alpha-model" in d for d in seen_b)
    assert birdnet.get_download_progress_callback() is None


MODEL_NAME = "acoustic model v3.0"


def _capture_progress(monkeypatch):
    # Gradio resolves the bar from a contextvar, not from the handler's argument.
    import gradio as gr

    records: list = []
    infos: list = []
    monkeypatch.setattr(gr, "Info", lambda msg, **kw: infos.append(msg))
    monkeypatch.setattr(
        gr.Progress, "_progress_callback", staticmethod(lambda: records.append)
    )

    return records, infos


def _emit_download():
    import birdnet

    callback = birdnet.get_download_progress_callback()

    # A tab that never registered a sink fails on the missing bar update, not here.
    if callback is None:
        return

    # "started" is the update that falls back to a toast when there is no bar.
    for status, done in (("started", 0), ("progress", 250), ("finished", 1000)):
        callback(
            birdnet.DownloadProgress(
                description=f"Downloading {MODEL_NAME}",
                url="https://example.invalid/model",
                bytes_done=done,
                bytes_total=1000,
                attempt=1,
                max_attempts=3,
                status=status,
            )
        )


def _flatten(records):
    return [tracked for update in records for tracked in update]


def _assert_download_reached_the_bar(updates, infos):
    # The label is localized; the model name in it is not.
    assert any(MODEL_NAME in (update.desc or "") for update in updates), (
        "the model download never reached the progress bar"
    )
    assert not [msg for msg in infos if MODEL_NAME in msg], (
        "the download fell back to a toast although a bar was available"
    )


def _module(name):
    # The package re-exports analyze/embeddings/search/train as functions, which
    # shadow the submodules for attribute access and for monkeypatch's dotted form.
    import importlib

    return importlib.import_module(name)


class _FakeDatabase:
    def get_metadata(self, key):
        return {"AUDIO_SPEED": 1.0, "BANDPASS_FMIN": 0, "BANDPASS_FMAX": 15000}


def _run_single_file_tab(monkeypatch, report):
    import pandas as pd

    from birdnet_analyzer.gui import single_file
    from birdnet_analyzer.gui import utils as gu

    records, infos = _capture_progress(monkeypatch)

    class FakePredictions:
        hop_duration_s = 3.0
        unprocessable_inputs = ()

        def to_dataframe(self):
            return pd.DataFrame(
                columns=["species_name", "start_time", "end_time", "confidence"]
            )

    def fake_analyze(**kwargs):
        report(**kwargs)
        return FakePredictions()

    monkeypatch.setattr(_module("birdnet_analyzer.analyze"), "analyze", fake_analyze)

    single_file.run_single_file_analysis(
        input_path="recording.wav",
        use_top_n=False,
        top_n=1,
        confidence=0.25,
        sensitivity=1.0,
        overlap=0.0,
        merge_consecutive=1,
        audio_speed=1.0,
        fmin=0,
        fmax=15000,
        species_list_choice=gu.ALL_SPECIES,
        species_list_file=None,
        lat=-1,
        lon=-1,
        week=-1,
        use_yearlong=True,
        sf_thresh=0.03,
        selected_model=gu.USE_BIRDNET_2_4,
        custom_classifier_file=None,
        locale="en_us",
    )

    return _flatten(records), infos


@pytest.mark.usefixtures("made_up_inputs")
def test_single_file_tab_shows_the_download_on_its_progress_bar(monkeypatch):
    updates, infos = _run_single_file_tab(
        monkeypatch, lambda **kwargs: _emit_download()
    )

    _assert_download_reached_the_bar(updates, infos)


@pytest.mark.usefixtures("made_up_inputs")
def test_single_file_tab_shows_analysis_progress_on_its_progress_bar(monkeypatch):
    from types import SimpleNamespace

    import birdnet_analyzer.gui.localization as loc

    def report_analysis(**kwargs):
        kwargs["on_update"](
            SimpleNamespace(processed_segments=3, total_segments=10, progress_pct=30.0)
        )

    updates, _ = _run_single_file_tab(monkeypatch, report_analysis)

    analyzing = [update for update in updates if update.index == 3]
    assert analyzing, "the per-segment callback never reached the bar"
    assert analyzing[0].length == 10

    # An absent key localizes to itself, which the GUI would then show as the unit.
    unit = analyzing[0].unit
    assert unit == loc.localize("progress-unit-segments")
    assert unit != "progress-unit-segments", "the unit label is an untranslated key"


@pytest.mark.usefixtures("made_up_inputs")
def test_embeddings_tab_shows_the_download_on_its_progress_bar(monkeypatch, tmp_path):
    from birdnet_analyzer.gui import embeddings as gui_embeddings

    records, infos = _capture_progress(monkeypatch)

    monkeypatch.setattr(
        gui_embeddings,
        "read_database_settings",
        lambda directory: _FakeDatabase().get_metadata(None),
    )
    monkeypatch.setattr(
        _module("birdnet_analyzer.embeddings.core"),
        "embeddings",
        lambda *args, **kwargs: _emit_download(),
    )

    gui_embeddings.run_embeddings_with_tqdm_tracking(
        input_path="recordings",
        db_directory=str(tmp_path / "database"),
        overlap=0.0,
        batch_size=1,
        producers_number=1,
        workers_auto=False,
        workers_number=1,
        audio_speed=1.0,
        fmin=0,
        fmax=15000,
        enable_file_output=False,
        file_output="",
    )

    _assert_download_reached_the_bar(_flatten(records), infos)


def test_search_tab_shows_the_download_on_its_progress_bar(monkeypatch):
    from birdnet_analyzer.gui import search as gui_search

    records, infos = _capture_progress(monkeypatch)

    def fake_get_search_results(*args, **kwargs):
        _emit_download()
        return []

    @contextlib.contextmanager
    def fake_open_database(path):
        yield _FakeDatabase()

    monkeypatch.setattr(gui_search, "open_database", fake_open_database)
    monkeypatch.setattr(
        _module("birdnet_analyzer.search.utils"),
        "get_search_results",
        fake_get_search_results,
    )

    gui_search.run_search(
        "database", "recordings", "query.wav", 10, "cosine", "center", 0.0
    )

    _assert_download_reached_the_bar(_flatten(records), infos)


def test_train_tab_shows_the_download_on_its_progress_bar(monkeypatch):
    from types import SimpleNamespace

    from birdnet_analyzer.gui import train as gui_train

    records, infos = _capture_progress(monkeypatch)

    def fake_train_model(**kwargs):
        _emit_download()
        history = SimpleNamespace(
            epoch=[0], history={"val_AUPRC": [0.5], "val_AUROC": [0.6]}
        )

        return history, {}

    monkeypatch.setattr(
        _module("birdnet_analyzer.train.utils"), "train_model", fake_train_model
    )

    gui_train.start_training(
        data_dir="training-data",
        test_data_dir=None,
        crop_mode="center",
        crop_overlap=0.0,
        fmin=0,
        fmax=15000,
        output_dir="classifiers",
        classifier_name="classifier",
        model_save_mode="replace",
        birdnet_version="3.0",
        cache_mode="none",
        cache_file="",
        cache_file_name="",
        model_formats=["tflite"],
        audio_speed=1.0,
        threads=1,
    )

    _assert_download_reached_the_bar(_flatten(records), infos)


def test_species_tab_shows_the_download_on_its_progress_bar(monkeypatch):
    from birdnet_analyzer.gui import species as gui_species

    records, infos = _capture_progress(monkeypatch)

    monkeypatch.setattr(
        _module("birdnet_analyzer.species.core"),
        "species",
        lambda **kwargs: _emit_download(),
    )

    gui_species.run_species_list(
        out_path="species-lists",
        filename="species_list.txt",
        lat=42.5,
        lon=-76.45,
        week=-1,
        use_yearlong=True,
        sf_thresh=0.03,
        locale="en_us",
    )

    _assert_download_reached_the_bar(_flatten(records), infos)


@pytest.fixture
def slow_download_url():
    import socketserver
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Server(ThreadingHTTPServer):
        def server_bind(self):
            # HTTPServer also looks up the host's name: 35 s on the macOS runners.
            socketserver.TCPServer.server_bind(self)
            self.server_port = self.server_address[1]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(200 * 65536))
            self.end_headers()

            with contextlib.suppress(OSError):
                for _ in range(200):
                    self.wfile.write(b"\0" * 65536)
                    time.sleep(0.05)

        def log_message(self, *args):
            pass

    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    yield f"http://127.0.0.1:{server.server_port}/model"

    server.shutdown()
    server.server_close()


def test_closing_the_app_cancels_a_download_and_removes_its_partial_file(
    slow_download_url, tmp_path, monkeypatch
):
    import threading
    import time

    from birdnet.utils.downloads import download_file_tqdm

    from birdnet_analyzer import model_utils
    from birdnet_analyzer.gui import utils as gu

    monkeypatch.setattr(gr, "Info", lambda *a, **k: None)
    outcome = []

    def download():
        try:
            with gu.download_progress(None):
                download_file_tqdm(slow_download_url, tmp_path / "model.onnx")
        except Exception as e:
            outcome.append(e)
        else:
            outcome.append(None)

    thread = threading.Thread(target=download)
    thread.start()

    try:
        deadline = time.monotonic() + 10
        while not list(tmp_path.iterdir()) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert list(tmp_path.iterdir()), "the download never started"

        gu.shutdown_running_analyses(timeout=8)

        assert list(tmp_path.iterdir()) == []
        thread.join(5)
        assert isinstance(outcome[0], RuntimeError)
        assert not gu._DOWNLOADING
    finally:
        model_utils._SHUTDOWN.clear()
        thread.join(15)


def test_closing_the_app_waits_while_a_finished_download_is_still_being_checked(
    monkeypatch,
):
    import birdnet

    from birdnet_analyzer import model_utils
    from birdnet_analyzer.gui import utils as gu

    monkeypatch.setattr(gr, "Info", lambda *a, **k: None)

    def report(status):
        birdnet.get_download_progress_callback()(
            birdnet.DownloadProgress(
                description="Downloading acoustic model v3.0",
                url="https://example.invalid/model",
                bytes_done=1000,
                bytes_total=1000,
                attempt=1,
                max_attempts=3,
                status=status,
            )
        )

    try:
        with gu.download_progress(None):
            report("started")
            report("finished")
            assert gu._DOWNLOADING

            model_utils.cancel_active_analyses()
            with pytest.raises(RuntimeError):
                report("finished")

        assert not gu._DOWNLOADING
    finally:
        model_utils._SHUTDOWN.clear()
