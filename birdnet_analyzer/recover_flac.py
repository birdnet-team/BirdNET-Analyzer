"""Make a separate, verified copy of a FLAC that BirdNET cannot read."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf


def recover_flac(source: Path, destination: Path) -> None:
    """Re-encode with FFmpeg, then check every sample with BirdNET's reader."""
    if destination.exists():
        raise FileExistsError(f"Already exists: {destination}")
    if destination.suffix.lower() != ".flac":
        raise ValueError("Choose a .flac file for the recovered recording.")

    # STREAMINFO precedes the malformed comment that can prevent even sf.info().
    # RFC 9639 section 8.2: sample rate, channels, bit depth and 36-bit frame count.
    with source.open("rb") as recording:
        header = recording.read(26)
    if len(header) != 26 or header[:4] != b"fLaC" or header[4] & 0x7F:
        raise ValueError("Expected a native FLAC recording with a STREAMINFO block.")
    info = int.from_bytes(header[18:26], "big")
    frames = info & ((1 << 36) - 1)
    if not frames:
        raise ValueError("Cannot verify a recording without a declared sample count.")

    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        copy = Path(folder) / "copy.flac"
        # Both outputs come from the same decode. Compare the original PCM to
        # what SoundFile reads back, including errors late in a long recording.
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-f",
                "flac",
                "-i",
                str(source.resolve()),
                "-map",
                "0:a:0",
                "-map_metadata",
                "0",
                "-c:a",
                "flac",
                str(copy),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s32le",
                "-f",
                "hash",
                "-hash",
                "sha256",
                "-",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        digest = hashlib.sha256()
        with sf.SoundFile(copy) as audio:
            if audio.samplerate != info >> 44 or audio.channels != 1 + (
                (info >> 41) & 7
            ):
                raise ValueError("The sample rate or channel count changed.")
            count = 0
            for block in audio.blocks(blocksize=65536, dtype="int32"):
                digest.update(block.astype("<i4", copy=False))
                count += len(block)
        if count != frames or result.stdout.strip() != f"SHA256={digest.hexdigest()}":
            raise ValueError(
                "The recovered audio does not match the original recording."
            )
        os.link(copy, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "destination", type=Path, help="New .flac path outside the input folder"
    )
    args = parser.parse_args()
    try:
        recover_flac(args.source, args.destination)
    except (
        OSError,
        ValueError,
        sf.SoundFileError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Could not recover {args.source}: {error}\n")


if __name__ == "__main__":
    main()
