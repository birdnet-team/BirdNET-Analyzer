import pytest

gr = pytest.importorskip("gradio")

from birdnet_analyzer import settings  # noqa: E402
from birdnet_analyzer.gui import species  # noqa: E402
from birdnet_analyzer.gui import utils as gu  # noqa: E402


def test_a_failing_folder_pick_is_logged_and_shown(
    appdir, handler, monkeypatch, tmp_path
):
    logged = []
    monkeypatch.setattr(gu.utils, "write_error_log", logged.append)
    monkeypatch.setattr(gu, "select_folder", lambda *a, **k: str(tmp_path))

    def fail(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(settings, "set_state", fail)

    with pytest.raises(gr.Error, match="disk"):
        handler(species.build_species_tab, "select_directory_and_update_tb")(
            "species_list.txt"
        )

    assert len(logged) == 1


@pytest.mark.parametrize(
    ("name", "written_into"),
    [("lists/mine.txt", "lists"), ("lists", "lists")],
    ids=["file name", "folder name"],
)
def test_the_species_list_dialog_starts_where_the_tab_wrote_the_list(
    appdir, dialogs, click, monkeypatch, tmp_path, name, written_into
):
    from birdnet_analyzer.gui import multi_file
    from birdnet_analyzer.species import core

    (tmp_path / "lists").mkdir()
    monkeypatch.setattr(core, "species", lambda **kwargs: None)
    monkeypatch.setattr(gr, "Info", lambda *a, **k: None)

    species.run_species_list(str(tmp_path), name, 50.0, 10.0, 20, False, 0.03, "en_us")
    click(
        multi_file.build_multi_analysis_tab,
        "species-list-custom-list-selection-button-label",
    )

    assert dialogs.opened == [str(tmp_path / written_into)]
