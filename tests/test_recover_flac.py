import shutil

import numpy as np
import pytest
import soundfile as sf

from birdnet_analyzer.recover_flac import recover_flac


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
def test_recover_flac_keeps_every_sample_and_never_overwrites_a_recording(tmp_path):
    original = tmp_path / "field 01.flac"
    samples = np.random.default_rng(15).integers(
        -32768, 32768, (48000, 2), dtype=np.int16
    )
    sf.write(original, samples, 48000)
    data = original.read_bytes()

    # Some recorders count an extra trailing byte in the Vorbis comment block.
    start = 4
    while data[start] & 0x7F != 4:
        start += 4 + int.from_bytes(data[start + 1 : start + 4], "big")
    size = int.from_bytes(data[start + 1 : start + 4], "big")
    end = start + 4 + size
    damaged = (
        data[: start + 1]
        + (size + 1).to_bytes(3, "big")
        + data[start + 4 : end]
        + b"\0"
        + data[end:]
    )
    original.write_bytes(damaged)
    output = tmp_path / "recovered.flac"
    recover_flac(original, output)
    recovered, rate = sf.read(output, dtype="int16")
    assert rate == 48000
    np.testing.assert_array_equal(recovered, samples)
    assert original.read_bytes() == damaged

    with pytest.raises(FileExistsError):
        recover_flac(output, original)
    assert original.read_bytes() == damaged


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
def test_recovery_refuses_a_short_recording_even_if_the_first_frames_decode(tmp_path):
    from subprocess import CalledProcessError

    original = tmp_path / "truncated.flac"
    sf.write(original, np.zeros(48000), 48000)
    original.write_bytes(original.read_bytes()[:-32])
    output = tmp_path / "short.flac"
    with pytest.raises((CalledProcessError, ValueError)):
        recover_flac(original, output)
    assert not output.exists()
