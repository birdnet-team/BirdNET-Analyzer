import logging
import os

import numpy as np
import pytest
import soundfile as sf

from birdnet_analyzer import logs, settings, utils
from birdnet_analyzer.segments import annotations, training_segments
from birdnet_analyzer.train.folders import is_class

RAVEN_HEADER = (
    "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\t"
    "High Freq (Hz)\t"
)


def _recording(path, seconds, rate=32000):
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(len(str(path))).uniform(
        -0.5, 0.5, int(seconds * rate)
    )
    sf.write(path, noise, rate, "PCM_16")


def _raven_table(path, rows, class_column="Species"):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [RAVEN_HEADER + class_column]
    lines += [
        f"{i}\tSpectrogram 1\t1\t{begin}\t{end}\t0\t8000\t{label}"
        for i, (begin, end, label) in enumerate(rows, 1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _saved(output):
    return {
        (folder, name)
        for folder in os.listdir(output)
        for name in os.listdir(os.path.join(output, folder))
    }


def _records(caplog, attribute):
    return [getattr(r, attribute) for r in caplog.records if hasattr(r, attribute)]


def test_annotated_stretches_become_3_second_segments_in_their_classes_folders(
    tmp_path,
):
    _recording(tmp_path / "audio" / "rec.wav", 26)
    _raven_table(
        tmp_path / "tables" / "rec.Table.1.selections.txt",
        [
            (4.2, 7.2, "Great Tit"),
            (2.9, 6.2, "Blue Tit"),
            (2.9, 3.3, "Wren"),
            (7.4, 7.8, "Great Tit"),
            (10.0, 19.0, "Great Tit"),
            (12.5, 13.5, "Blue Tit"),
            (6.0, 8.2, "Robin"),
            (23.0, 23.4, "Wren"),
        ],
    )
    _recording(tmp_path / "audio" / "edge.wav", 5)
    _raven_table(
        tmp_path / "tables" / "edge.Table.1.selections.txt",
        [(0.1, 0.3, "Wren"), (4.8, 5.2, "Wren")],
    )
    output = tmp_path / "train"

    result = training_segments(
        str(tmp_path / "audio"), str(tmp_path / "tables"), str(output)
    )

    assert sorted(result) == [
        (str(tmp_path / "audio" / "edge.wav"), True),
        (str(tmp_path / "audio" / "rec.wav"), True),
    ]
    assert _saved(output) == {
        ("Blue Tit,Great Tit,Wren", "rec_1.950s_4.950s.wav"),
        ("Blue Tit,Great Tit,Robin", "rec_4.950s_7.950s.wav"),
        ("Great Tit", "rec_7.950s_10.950s.wav"),
        ("Blue Tit,Great Tit", "rec_10.950s_13.950s.wav"),
        ("Great Tit", "rec_13.950s_16.950s.wav"),
        ("Great Tit", "rec_16.950s_19.950s.wav"),
        ("Wren", "rec_21.700s_24.700s.wav"),
        ("Wren", "edge_0.000s_1.700s.wav"),
        ("Wren", "edge_3.400s_5.000s.wav"),
    }

    for folder, name in _saved(output):
        recording, start, end = name.removesuffix("s.wav").split("_")
        source, rate = sf.read(tmp_path / "audio" / f"{recording}.wav", dtype="int16")
        clip = sf.read(output / folder / name, dtype="int16")[0]
        first = round(float(start.removesuffix("s")) * rate)
        np.testing.assert_array_equal(
            clip, source[first : round(float(end) * rate)], err_msg=name
        )


def test_at_an_audio_speed_a_segment_is_a_sample_long_at_the_recordings_rate(
    tmp_path,
):
    rate = 256000
    _recording(tmp_path / "audio" / "bat.wav", 2, rate=rate)
    _raven_table(
        tmp_path / "audio" / "bat.Table.1.selections.txt",
        [(1.0, 1.05, "Myotis"), (1.15, 1.6, "Nyctalus")],
    )

    training_segments(
        str(tmp_path / "audio"),
        str(tmp_path / "audio"),
        str(tmp_path / "train"),
        audio_speed=0.1,
    )

    assert _saved(tmp_path / "train") == {
        ("Myotis,Nyctalus", "bat_1.000s_1.300s.wav"),
        ("Nyctalus", "bat_1.300s_1.600s.wav"),
    }
    clip, clip_rate = sf.read(
        tmp_path / "train" / "Myotis,Nyctalus" / "bat_1.000s_1.300s.wav"
    )
    recording, _ = sf.read(tmp_path / "audio" / "bat.wav")
    assert clip_rate == rate
    np.testing.assert_array_equal(clip, recording[256000:332800])


def test_non_event_segments_come_from_where_nothing_is_annotated_up_to_the_number_asked(
    tmp_path,
):
    _recording(tmp_path / "audio" / "rec.wav", 21)
    _recording(tmp_path / "audio" / "quiet.wav", 7)
    _recording(tmp_path / "audio" / "dropped.wav", 7)
    _raven_table(
        tmp_path / "audio" / "rec.Table.1.selections.txt", [(1, 1.5, ""), (10, 11, "A")]
    )
    _raven_table(tmp_path / "audio" / "quiet.Table.1.selections.txt", [])
    _raven_table(tmp_path / "audio" / "dropped.Table.1.selections.txt", [(4, 4, "A")])

    def noise(asked):
        output = tmp_path / f"train{asked}"
        training_segments(
            str(tmp_path / "audio"),
            str(tmp_path / "audio"),
            str(output),
            non_event_segments=asked,
        )

        return {name for folder, name in _saved(output) if folder == "Noise"}

    everything = {
        "rec_1.500s_4.500s.wav",
        "rec_4.500s_7.500s.wav",
        "rec_12.000s_15.000s.wav",
        "rec_15.000s_18.000s.wav",
        "rec_18.000s_21.000s.wav",
        "quiet_0.000s_3.000s.wav",
        "quiet_3.000s_6.000s.wav",
    }
    picked = noise(3)
    assert noise(100) == everything
    assert len(picked) == 3
    assert picked <= everything
    assert noise(0) == set()


def test_what_is_not_used_is_named(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    _recording(tmp_path / "audio" / "rec.wav", 10)
    _recording(tmp_path / "audio" / "unannotated.wav", 3)
    tables = tmp_path / "tables"
    _raven_table(
        tables / "rec.Table.1.selections.txt",
        [(1, 2, "A"), (5, 5.5, ""), (5, 5.5, "B"), (7, 6, "A"), (12, 13, "A")],
    )
    _raven_table(tables / "ghost.Table.1.selections.txt", [(1, 2, "A")])
    (tables / "notes.txt").write_text("Listened on Monday\n", encoding="utf-8")

    training_segments(str(tmp_path / "audio"), str(tables), str(tmp_path / "train"))

    assert _saved(tmp_path / "train") == {
        ("A", "rec_0.000s_3.000s.wav"),
        ("B", "rec_3.750s_6.750s.wav"),
    }
    assert _records(caplog, annotations.RECORDINGS_WITHOUT_AUDIO) == [["ghost"]]
    assert _records(caplog, annotations.SKIPPED_TABLES) == [["notes.txt"]]
    assert sorted(_records(caplog, annotations.DROPPED_ANNOTATIONS)) == [
        ("class", 1),
        ("past_end", 1),
        ("times", 1),
    ]
    assert any(
        "1 audio files have no annotation table" in r.getMessage()
        for r in caplog.records
    )


def test_a_class_is_saved_under_a_folder_name_the_training_reads_as_that_one_class(
    tmp_path, caplog
):
    _recording(tmp_path / "audio" / "rec.wav", 30)
    _raven_table(
        tmp_path / "audio" / "rec.Table.1.selections.txt",
        [(1, 2, "????"), (10, 11, "Owl, Barn"), (20, 21, "-unsure")],
    )

    training_segments(
        str(tmp_path / "audio"), str(tmp_path / "audio"), str(tmp_path / "train")
    )

    folders = sorted(os.listdir(tmp_path / "train"))
    assert folders == ["Owl_ Barn", "____", "_unsure"]
    assert all(
        len(utils.parse_folder_labels(folder)) == 1
        and is_class(utils.parse_folder_labels(folder)[0])
        for folder in folders
    )
    assert _records(caplog, annotations.RENAMED_CLASSES) == [
        [("-unsure", "_unsure"), ("????", "____"), ("Owl, Barn", "Owl_ Barn")]
    ]


def test_an_output_folder_with_training_data_is_refused(tmp_path):
    _recording(tmp_path / "audio" / "rec.wav", 10)
    _raven_table(tmp_path / "audio" / "rec.Table.1.selections.txt", [(1, 2, "A")])
    (tmp_path / "train" / "B").mkdir(parents=True)
    (tmp_path / "train" / "B" / "old.wav").touch()

    with pytest.raises(annotations.TrainingDataExistsError, match="1 audio files"):
        training_segments(
            str(tmp_path / "audio"), str(tmp_path / "audio"), str(tmp_path / "train")
        )

    assert _saved(tmp_path / "train") == {("B", "old.wav")}


def test_a_segment_whose_classes_are_too_long_for_a_folder_name_is_left_out(
    tmp_path, caplog
):
    _recording(tmp_path / "audio" / "rec.wav", 20)
    _raven_table(
        tmp_path / "audio" / "rec.Table.1.selections.txt",
        [(1, 2, "A"), *((10, 11, letter * 100) for letter in "xyz"), (15, 16, "B")],
    )

    training_segments(
        str(tmp_path / "audio"), str(tmp_path / "audio"), str(tmp_path / "train")
    )

    assert _saved(tmp_path / "train") == {
        ("A", "rec_0.000s_3.000s.wav"),
        ("B", "rec_14.000s_17.000s.wav"),
    }
    assert _records(caplog, annotations.LONG_FOLDERS) == [
        (1, [",".join(letter * 100 for letter in "xyz")])
    ]


def test_a_raven_table_of_a_file_sequence_cuts_each_file_at_its_own_times(tmp_path):
    _recording(tmp_path / "audio" / "rec1.wav", 10)
    _recording(tmp_path / "audio" / "rec2.wav", 10)
    table = tmp_path / "tables" / "sequence.Table.1.selections.txt"
    table.parent.mkdir()
    table.write_text(
        RAVEN_HEADER + "Begin File\tFile Offset (s)\tSpecies\n"
        "1\tSpectrogram 1\t1\t2.0\t2.5\t0\t8000\trec1.wav\t2.0\tA\n"
        "2\tSpectrogram 1\t1\t14.0\t14.5\t0\t8000\trec2.wav\t4.0\tB\n",
        encoding="utf-8",
    )

    training_segments(
        str(tmp_path / "audio"), str(tmp_path / "tables"), str(tmp_path / "train")
    )

    assert _saved(tmp_path / "train") == {
        ("A", "rec1_0.750s_3.750s.wav"),
        ("B", "rec2_2.750s_5.750s.wav"),
    }


def test_recordings_of_one_name_in_two_folders_are_told_apart_by_their_folders(
    tmp_path, caplog
):
    for site, label in (("site1", "A"), ("site2", "B")):
        _recording(tmp_path / "audio" / site / "rec.wav", 5)
        _raven_table(
            tmp_path / "tables" / site / "rec.Table.1.selections.txt", [(1, 2, label)]
        )

    training_segments(
        str(tmp_path / "audio"), str(tmp_path / "tables"), str(tmp_path / "train")
    )
    os.remove(tmp_path / "audio" / "site2" / "rec.wav")
    training_segments(
        str(tmp_path / "audio"), str(tmp_path / "tables"), str(tmp_path / "train2")
    )

    assert _saved(tmp_path / "train") == {
        ("A", "site1_rec_0.000s_3.000s.wav"),
        ("B", "site2_rec_0.000s_3.000s.wav"),
    }
    assert _saved(tmp_path / "train2") == {("A", "rec_0.000s_3.000s.wav")}
    assert _records(caplog, annotations.RECORDINGS_WITHOUT_AUDIO) == [["site2/rec"]]


def _main(monkeypatch, tmp_path, *arguments):
    from birdnet_analyzer.segments import cli as segments_cli

    monkeypatch.setattr(settings, "ERROR_LOG_FILE", str(tmp_path / "error_log.txt"))
    monkeypatch.setattr("sys.argv", ["birdnet-segments", *arguments])

    try:
        segments_cli.main()
    finally:
        logs._remove_installed_handlers()


def test_the_cli_reads_a_table_whose_columns_it_is_told(monkeypatch, tmp_path):
    _recording(tmp_path / "audio" / "HSN_001.flac", 10)
    table = tmp_path / "annotations.csv"
    table.write_text(
        "Filename,Start Time (s),End Time (s),Species eBird Code\n"
        "HSN_001.flac,3.8,4.0,gcrfin\n",
        encoding="utf-8",
    )

    _main(
        monkeypatch,
        tmp_path,
        str(tmp_path / "audio"),
        "--annotations",
        str(table),
        "-o",
        str(tmp_path / "train"),
        "--columns_annotations",
        '{"Start Time": "Start Time (s)", "Class": "Species eBird Code"}',
        "--non_event_segments",
        "1",
        "--audio_speed",
        "0.5",
        "--threads",
        "2",
    )

    saved = _saved(tmp_path / "train")
    assert ("gcrfin", "HSN_001_3.150s_4.650s.wav") in saved
    assert [folder for folder, _ in saved].count("Noise") == 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            ["--annotations", "tables", "-o", "train", "--min_conf", "0.5"],
            "--min_conf can't be used with --annotations",
        ),
        (["--annotations", "tables"], "--annotations needs --output"),
        (["--non_event_segments", "5"], "--non_event_segments can only be used with"),
    ],
    ids=["detection option", "no output", "annotation option alone"],
)
def test_the_cli_refuses_options_of_the_other_kind_of_segments(
    monkeypatch, tmp_path, capsys, arguments, message
):
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, tmp_path, str(tmp_path), *arguments)

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
