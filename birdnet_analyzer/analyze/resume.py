"""Crash-safe resume journal for multi-file analyses.

While an analysis runs, the journal persists every finished file's detections to
``<output>/.birdnet-resume/`` via the birdnet library's ``on_file_complete``
callback, and the result files are written from it once every file is stored.
If the run is interrupted (crash, power loss, cancel), a subsequent run with the
same parameters skips the already-completed files. A run with other parameters
moves the journal to ``<output>/.birdnet-resume-other-settings/<fingerprint>/``
and starts its own; the run that returns to those parameters gets it back. On
successful completion both directories are deleted.

Layout of the journal directory:

- ``manifest.json``: parameter fingerprint, a human-readable parameter
  snapshot, total file count and the run metadata needed to write outputs
  when no new inference happens (all files were already completed).
- ``results-<number>.pack``: the results of the completed input files, one
  appended after the other: 41 bytes (a mark, the file's key, what kind of result,
  the length and the CRC-32 of the content), then the detection dataframe as
  parquet. ``<key>`` is a hash of the input path plus its size and mtime, so a file
  edited in place gets a new key and is re-analyzed. A file the library reported as
  unprocessable is stored without content, and a result that turned out damaged is
  followed by one that takes it back. A result is stored once all of it is in the
  pack: one a crash cut off ends its pack, and the next goes to a new pack.
- ``results/<key>.parquet``: where 3.0.0 stored the results, one file each. They
  are read, never written.

The completion callback runs on the library's dispatcher thread, off the
inference hot path. It raises when a result cannot be stored, which cancels the
analysis: the journal is the only place the detections are kept.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import re
import shutil
import struct
import threading
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, NamedTuple

from birdnet_analyzer.utils import replace_file

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    import pandas as pd

logger = logging.getLogger(__name__)

JOURNAL_DIRNAME = ".birdnet-resume"
MANIFEST_FILENAME = "manifest.json"
RESULTS_DIRNAME = "results"
COMPLETED_SUFFIX = ".parquet"
INVALID_SUFFIX = ".invalid.parquet"
MANIFEST_VERSION = 1
PACK_NAME = "results-{:06d}.pack"
_PACK = re.compile(r"results-(\d{6})\.pack")
# FAT32 holds no file above 4 GiB.
_PACK_BYTES = 1 << 30
_MARK = b"BNR1"
_HEAD = struct.Struct("<4s24sBQI")
_STORED, _INVALID, _DROPPED = range(3)
# 100,000 results in the file cache are listed in 0.3 s with it and in 0.5 s with
# Python's 8 KiB.
_READ_BUFFER = 1 << 20
OTHER_SETTINGS_DIRNAME = JOURNAL_DIRNAME + "-other-settings"
# The log record attribute that holds the settings in which an analysis differs from
# the interrupted one, as name -> (then, now).
CHANGED_SETTINGS = "changed_settings"
_FINGERPRINT = re.compile("[0-9a-f]{40}")

# Parquet cannot store float16, which the library uses for time/confidence
# columns; cast on write (downstream code casts to float32 anyway).
_FLOAT16_COLUMNS = ("start_time", "end_time", "confidence")


@dataclass(frozen=True)
class RunMetadata:
    """Result metadata needed to write outputs without a fresh inference run."""

    model_path: str
    model_fmin: int
    model_fmax: int
    model_sr: int
    segment_duration_s: float
    hop_duration_s: float

    @classmethod
    def from_result(cls, result) -> RunMetadata:
        return cls(
            model_path=str(result.model_path),
            model_fmin=int(result.model_fmin),
            model_fmax=int(result.model_fmax),
            model_sr=int(result.model_sr),
            segment_duration_s=float(result.segment_duration_s),
            hop_duration_s=float(result.hop_duration_s),
        )


@dataclass(frozen=True)
class ResumeProgress:
    """Lightweight progress snapshot of an interrupted run (e.g. for the GUI)."""

    n_completed: int
    n_files_total: int
    params: dict


def compute_fingerprint(params: dict) -> str:
    """Hash the analysis parameters that affect detection results.

    Output-formatting parameters (rtype, merge_consecutive, split_tables, ...)
    must not be part of ``params``: the journal stores raw detections, so those
    may change freely between an interrupted run and its resume.
    """
    canonical = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def _as_stored(params: dict) -> dict:
    return json.loads(json.dumps(params, default=str))


def _same_settings(manifest: dict | None, fingerprint: str, params: dict) -> bool:
    if manifest is None:
        return False

    # The fingerprint tells an overlap of 0 from one of 0.0.
    return manifest.get("fingerprint") == fingerprint or manifest.get(
        "params"
    ) == _as_stored(params)


def _changed_settings(then, now: dict) -> dict[str, tuple]:
    then = then if isinstance(then, dict) else {}
    now = _as_stored(now)

    return {
        name: (then.get(name), now.get(name))
        for name in sorted({*then, *now})
        if then.get(name) != now.get(name)
    }


def _described(changed: dict[str, tuple]) -> str:
    return ", ".join(
        f"{name} differs"
        if isinstance(then, (list, dict)) or isinstance(now, (list, dict))
        else f"{name} was {then} and is {now}"
        for name, (then, now) in changed.items()
    )


def _as_dataframe(tables: list) -> pd.DataFrame:
    import pyarrow as pa

    from birdnet_analyzer.analyze.core import _no_detections

    if not tables:
        return _no_detections()

    # pandas 2 and pandas 3 store text as two different types.
    return pa.concat_tables(tables, promote_options="permissive").to_pandas()


def _parsed(content: bytes):
    """The table a stored result holds, or None if it is damaged."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        # Parsed from memory: an error is then one of the content, and no handle
        # of pyarrow keeps Windows from removing the file.
        return pq.ParquetFile(pa.BufferReader(content)).read()
    except MemoryError:
        raise
    except Exception:
        return None


class _Stored(NamedTuple):
    path: Path
    offset: int
    length: int
    # None for a file of its own, which holds nothing but the content.
    crc: int | None
    invalid: bool


def _read_pack(path: Path, stored: dict[str, _Stored]) -> int | None:
    """Adds the results of a pack to ``stored``.

    Returns the size of the pack, or None if a result cannot follow its last.
    """
    with open(path, "rb", buffering=_READ_BUFFER) as pack:
        size = os.fstat(pack.fileno()).st_size
        offset = 0

        while offset + _HEAD.size <= size:
            pack.seek(offset)
            head = pack.read(_HEAD.size)

            if len(head) < _HEAD.size:
                break

            mark, key, kind, length, crc = _HEAD.unpack(head)
            start = offset + _HEAD.size

            if mark != _MARK or start + length > size:
                break

            key = key.decode("ascii", "replace")

            if kind == _DROPPED:
                stored.pop(key, None)
            elif kind in (_STORED, _INVALID):
                stored[key] = _Stored(path, start, length, crc, kind == _INVALID)

            offset = start + length

    return size if offset == size else None


def _stored_in(directory: Path) -> tuple[dict[str, _Stored], int, int | None]:
    """The stored results of a journal directory by the key of their audio file.

    Also returns the number of the last pack and what :func:`_read_pack` returned
    for it.

    Raises:
        OSError: If a pack cannot be read, which is no reason to analyze its files
            again.
    """
    stored: dict[str, _Stored] = {}

    try:
        with os.scandir(directory / RESULTS_DIRNAME) as entries:
            for entry in entries:
                name = entry.name

                # A crash of 3.0.0 could leave an empty file.
                if name.endswith(COMPLETED_SUFFIX) and entry.stat().st_size > 0:
                    invalid = name.endswith(INVALID_SUFFIX)
                    key = name[: -len(INVALID_SUFFIX if invalid else COMPLETED_SUFFIX)]
                    stored[key] = _Stored(Path(entry.path), 0, -1, None, invalid)
    except OSError:
        pass

    try:
        names = sorted(name for name in os.listdir(directory) if _PACK.fullmatch(name))
    except OSError:
        names = []

    number, size = 0, None

    for name in names:
        number = int(_PACK.fullmatch(name)[1])
        size = _read_pack(directory / name, stored)

    return stored, number, size


class _Results:
    """The results stored in a journal directory.

    The library hands a result over on a thread of its own and, when a run stops
    early, waits for that thread only for a while, so a result can still arrive
    when the run has ended: hence the lock.
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()
        self._pack: BinaryIO | None = None
        self._path = directory
        self._closed = False
        self._stored: dict[str, _Stored] = {}
        self._number = 0
        self._size: int | None = None

    def read(self) -> None:
        self._stored, self._number, self._size = _stored_in(self._directory)

    def get(self, key: str) -> _Stored | None:
        return self._stored.get(key)

    def store(self, key: str, content: bytes, invalid: bool) -> None:
        with self._lock:
            if not self._closed:
                self._append(key, _INVALID if invalid else _STORED, content)

    def close(self) -> None:
        """Ends the storing: a result that arrives later is left out."""
        with self._lock:
            self._closed = True
            self._close_pack()

    @contextlib.contextmanager
    def reading(self) -> Iterator[Callable]:
        """Yields a function that returns the table of a key's stored result.

        It returns None for a result that is not stored, and after removing a
        damaged one. The packs it reads stay open until the context ends.
        """
        packs: dict[Path, BinaryIO] = {}

        try:
            yield lambda key: self._table(key, packs)
        finally:
            for pack in packs.values():
                pack.close()

    def _table(self, key: str, packs: dict[Path, BinaryIO]):
        stored = self._stored.get(key)

        if stored is None or stored.invalid:
            return None

        try:
            if stored.crc is None:
                content = stored.path.read_bytes()
            else:
                pack = packs.get(stored.path)

                if pack is None:
                    pack = open(stored.path, "rb", buffering=_READ_BUFFER)  # noqa: SIM115
                    packs[stored.path] = pack

                pack.seek(stored.offset)
                content = pack.read(stored.length)
        except FileNotFoundError:
            return None

        if stored.crc in (None, zlib.crc32(content)):
            table = _parsed(content)

            if table is not None:
                return table

        if stored.crc is None:
            stored.path.unlink()
            del self._stored[key]
        else:
            with self._lock:
                self._append(key, _DROPPED)
                self._close_pack()

        return None

    def _append(self, key: str, kind: int, content: bytes = b"") -> None:
        crc = zlib.crc32(content)
        result = _HEAD.pack(_MARK, key.encode(), kind, len(content), crc) + content

        if self._size is None or (
            self._size and self._size + len(result) > _PACK_BYTES
        ):
            self._close_pack()
            self._number += 1
            self._size = 0

        if self._pack is None:
            self._path = self._directory / PACK_NAME.format(self._number)
            self._pack = open(self._path, "ab")  # noqa: SIM115

        self._pack.write(result)
        self._pack.flush()
        start = self._size + _HEAD.size
        self._size += len(result)

        if kind == _DROPPED:
            self._stored.pop(key, None)
        else:
            self._stored[key] = _Stored(
                self._path, start, len(content), crc, kind == _INVALID
            )

    def _close_pack(self) -> None:
        pack, self._pack = self._pack, None

        if pack is not None:
            with contextlib.suppress(OSError):
                pack.close()


def _manifest_in(directory: Path) -> dict | None:
    try:
        with open(directory / MANIFEST_FILENAME, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _file_key(path) -> str:
    """Content-sensitive key for a file's stored result.

    The file's size and mtime are folded in, so editing or regenerating a file in
    place (same path) yields a new key: its stale partial is ignored and the file is
    re-analyzed instead of reusing old detections. A file that cannot be stat'd falls
    back to the path alone.
    """
    normalized = os.path.normcase(os.path.normpath(str(path)))
    try:
        stat = os.stat(path)
        identity = f"{normalized}\0{stat.st_size}\0{stat.st_mtime_ns}"
    except OSError:
        identity = normalized
    return hashlib.sha1(identity.encode("utf-8")).hexdigest()[:24]


class ResumeJournal:
    def __init__(self, directory: Path, fingerprint: str) -> None:
        self._directory = directory
        self._fingerprint = fingerprint
        self._others = directory.with_name(OTHER_SETTINGS_DIRNAME)
        self._results = _Results(directory)
        self._manifest_path = directory / MANIFEST_FILENAME
        self._metadata_written = False
        self._keys: dict[str, str] = {}

    @classmethod
    def open(cls, output_dir, params: dict, n_files_total: int) -> ResumeJournal:
        """Open the journal for ``output_dir``, resuming or starting fresh.

        Raises:
            OSError: If the journal of other settings cannot be moved or removed,
                or the stored results cannot be read.
        """
        directory = Path(output_dir) / JOURNAL_DIRNAME
        fingerprint = compute_fingerprint(params)
        journal = cls(directory, fingerprint)

        manifest = journal._read_manifest()

        if not _same_settings(manifest, fingerprint, params):
            journal._set_aside(manifest, params)
            journal._take_back(params)
            manifest = journal._read_manifest()

        if manifest is None:
            manifest = {
                "version": MANIFEST_VERSION,
                "fingerprint": fingerprint,
                "params": params,
                "metadata": None,
            }

        directory.mkdir(parents=True, exist_ok=True)
        journal._results.read()
        journal._metadata_written = manifest.get("metadata") is not None

        if manifest.get("n_files_total") != n_files_total:
            manifest["n_files_total"] = n_files_total
            journal._write_manifest(manifest)

        return journal

    @staticmethod
    def inspect(output_dir) -> ResumeProgress | None:
        """Return progress of an interrupted run in ``output_dir``, if any.

        Intended for the GUI to detect resumable state when the user selects
        an output directory. Returns ``None`` if there is no (readable)
        journal.
        """
        directory = Path(output_dir) / JOURNAL_DIRNAME
        try:
            with open(directory / MANIFEST_FILENAME, encoding="utf-8") as f:
                manifest = json.load(f)

            n_completed = len(_stored_in(directory)[0])
        except (OSError, ValueError):
            return None

        return ResumeProgress(
            n_completed=n_completed,
            n_files_total=int(manifest.get("n_files_total", 0)),
            params=manifest.get("params", {}),
        )

    def completed_subset(self, files: Iterable) -> set[Path]:
        """Return the subset of ``files`` that already have a stored result."""
        return {
            Path(file)
            for file in files
            if self._results.get(self._key(file)) is not None
        }

    def invalid_subset(self, files: Iterable) -> set[Path]:
        """Return the subset of ``files`` stored as unprocessable."""
        return {
            Path(file)
            for file in files
            if (stored := self._results.get(self._key(file))) and stored.invalid
        }

    def on_file_complete(self, result) -> None:
        """Persist a single-file result; passed to the library as callback."""
        file_path = str(result.inputs[0])

        try:
            # Metadata first: a stored partial must imply stored metadata, so
            # the all-files-completed resume path can always write outputs.
            self._ensure_metadata(result)

            df = result.to_dataframe()
            for col in _FLOAT16_COLUMNS:
                if col in df.columns:
                    df[col] = df[col].astype("float32")

            invalid = len(result.unprocessable_inputs) > 0
            content = io.BytesIO()

            if not invalid:
                df.to_parquet(content, index=False)

            self._results.store(self._key(file_path), content.getvalue(), invalid)
        except Exception as e:
            raise RuntimeError(
                f"The result of {file_path} could not be stored in "
                f"{self._directory}: {e}"
            ) from e

    def close(self) -> None:
        """Ends the storing of results, which leaves no file of the journal open."""
        self._results.close()

    def detections(
        self, files: Iterable, rows_per_piece: int, files_per_piece: int | None = None
    ) -> Iterator[tuple[pd.DataFrame, list]]:
        """Yield the stored detections of ``files`` in pieces, in their order.

        A piece is the detections of consecutive files and those files, which
        include the ones without detections. It ends with the file that brings it
        to ``rows_per_piece`` rows or to ``files_per_piece`` files, so a file is
        never split.

        Raises:
            RuntimeError: After the pieces that precede the first of them, if the
                results of some files are missing or damaged. Damaged results are
                removed, so the next run analyzes their files again.
        """
        files = iter(files)
        lost = []
        complete = False

        while not complete:
            tables = []
            piece = []
            n_rows = 0

            # No pack is open while the caller writes the piece.
            with self._results.reading() as table_of:
                for file in files:
                    table = table_of(self._key(file))

                    if table is None:
                        lost.append(file)

                    # After a loss the rest is only read to find every damaged
                    # result.
                    if lost:
                        continue

                    piece.append(file)

                    if table.num_rows:
                        tables.append(table)
                        n_rows += table.num_rows

                    if n_rows >= rows_per_piece or len(piece) == files_per_piece:
                        break
                else:
                    complete = True

            if lost:
                raise RuntimeError(
                    f"The stored results of {len(lost)} audio files are missing or "
                    f"damaged in {self._directory}, the first of them those of "
                    f"{lost[0]}. The result files were not finished. Run the "
                    "analysis again: it continues with the stored results and "
                    "analyzes these files again."
                )

            if piece:
                yield _as_dataframe(tables), piece

    def metadata(self) -> RunMetadata | None:
        manifest = self._read_manifest()

        if manifest is None or not manifest.get("metadata"):
            return None

        return RunMetadata(**manifest["metadata"])

    def finalize(self) -> None:
        """Delete the journal after a successful run, and those of other settings."""
        self.close()
        shutil.rmtree(self._directory, ignore_errors=True)
        shutil.rmtree(self._others, ignore_errors=True)

    def _set_aside(self, manifest: dict | None, params: dict) -> None:
        """Clears the journal directory of what an analysis with other settings left."""
        n_files = len(_stored_in(self._directory)[0])
        theirs = manifest.get("fingerprint") if manifest else None

        if n_files and isinstance(theirs, str) and _FINGERPRINT.fullmatch(theirs):
            kept = self._others / theirs

            if kept.exists():
                shutil.rmtree(kept)

            self._others.mkdir(exist_ok=True)
            replace_file(self._directory, kept)
            changed = _changed_settings(manifest.get("params"), params)
            logger.warning(
                "The settings differ from those of the interrupted analysis in %s%s%s. "
                "The analysis starts from the beginning. The results of the %d audio "
                "files analyzed with the earlier settings are kept until an analysis "
                "in this folder finishes: an analysis with the earlier settings "
                "continues with them.",
                self._directory.parent,
                ": " if changed else "",
                _described(changed),
                n_files,
                extra={CHANGED_SETTINGS: changed},
            )
        elif self._directory.exists():
            if n_files:
                logger.warning(
                    "The results of %d audio files stored in %s cannot be used, "
                    "because the settings they were analyzed with cannot be read. "
                    "They are removed and the analysis starts from the beginning.",
                    n_files,
                    self._directory,
                )

            shutil.rmtree(self._directory)

    def _take_back(self, params: dict) -> None:
        """Moves the journal an analysis with these settings left back in place."""
        try:
            kept = list(self._others.iterdir())
        except OSError:
            return

        for directory in kept:
            if _same_settings(_manifest_in(directory), self._fingerprint, params):
                replace_file(directory, self._directory)
                return

    def _key(self, file) -> str:
        # One identity per file and run: a file that changes while the run reads
        # the others is stored and found under the key it had at the start.
        path = os.fspath(file)
        key = self._keys.get(path)

        if key is None:
            key = self._keys[path] = _file_key(path)

        return key

    def _ensure_metadata(self, result) -> None:
        if self._metadata_written:
            return

        manifest = self._read_manifest() or {
            "version": MANIFEST_VERSION,
            "fingerprint": self._fingerprint,
            "params": {},
            "n_files_total": 0,
            "metadata": None,
        }
        manifest["metadata"] = asdict(RunMetadata.from_result(result))
        self._write_manifest(manifest)
        self._metadata_written = True

    def _read_manifest(self) -> dict | None:
        return _manifest_in(self._directory)

    def _write_manifest(self, manifest: dict) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        tmp_path = self._manifest_path.with_suffix(".json.tmp")

        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)

        replace_file(tmp_path, self._manifest_path)
