from __future__ import annotations

import os
import pathlib
import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
    from birdnet.globals import ACOUSTIC_MODEL_VERSIONS
    from perch_hoplite.db import sqlite_usearch_impl

DATASET_NAME: str = "birdnet_analyzer_dataset"
COMMIT_BS_SIZE = 512
SETTINGS_KEY = "birdnet_analyzer_settings"
MODEL_VERSION_KEY = "MODEL_VERSION"


def embeddings(
    audio_input: str,
    database: str,
    *,
    overlap: float = 0.0,
    audio_speed: float = 1.0,
    fmin: int = 0,
    fmax: int = 15000,
    batch_size: int = 1,
    file_output: str | None = None,
    n_workers: int | None = None,
    n_producers: int = 1,
    birdnet: ACOUSTIC_MODEL_VERSIONS | None = None,
    on_update: Callable[[AcousticProgressStats], None] | None = None,
):
    """
    Generates embeddings for audio files using the BirdNET-Analyzer.
    This function processes audio files to extract embeddings, which are
    representations of audio features. The embeddings can be used for
    further analysis or comparison.
    Args:
        audio_input (str): Path to the input audio file or directory containing audio
            files.
        database (str): Path to the database where embeddings will be stored. It is
            created if it does not exist.
        overlap (float, optional): Overlap between consecutive audio segments in
            seconds. Defaults to 0.0.
        audio_speed (float, optional): Speed factor for audio processing.
            Defaults to 1.0.
        fmin (int, optional): Minimum frequency (in Hz) for audio analysis.
            Defaults to 0.
        fmax (int, optional): Maximum frequency (in Hz) for audio analysis.
            Defaults to 15000.
        batch_size (int, optional): Number of audio segments to process in a single
            batch. Defaults to 1.
        file_output (str | None, optional): Path to save the output embeddings. If None,
            embeddings are not saved to a file. Defaults to None.
        n_workers (int | None, optional): Number of worker processes to use for
            processing. Defaults to None: a number chosen from the available memory,
            the CPU cores and the batch size, at most one per core.
        n_producers (int, optional): Number of producer processes to use for
            processing. Defaults to 1.
        birdnet (Literal["2.4", "3.0"] | None, optional): The BirdNET version to
            extract the embeddings with. Defaults to None: the version of the
            database if it exists, the newest version for a new one.
        on_update (Callable[[AcousticProgressStats], None] | None, optional): Callback
            function to report progress updates. Defaults to None.
    Returns:
        list[str]: The audio files that could not be read and were skipped.
    Raises:
        ValueError: If ``audio_input`` does not exist or holds no supported audio
            file, or if the database was created with a different ``fmin``, ``fmax``,
            ``audio_speed``, parent folder of ``audio_input`` or BirdNET version.
    Example:
        embeddings(
            "path/to/audio",
            "path/to/database",
            overlap=0.5,
            audio_speed=1.0,
            fmin=500,
            fmax=10000,
            batch_size=2,
        )
    """
    from birdnet_analyzer.model_utils import get_embeddings
    from birdnet_analyzer.utils import warn_about_unreadable_files

    version = _model_version_for(database, birdnet)
    store = _Database(
        database,
        version,
        fmin=fmin,
        fmax=fmax,
        audio_speed=audio_speed,
        audio_root=os.path.dirname(os.path.abspath(audio_input)),
    )

    try:
        if os.path.exists(database):
            # Fails here, before any audio is analysed, if its settings differ.
            store.open()

        result = get_embeddings(
            audio_input,
            version=version,
            batch_size=batch_size,
            overlap_duration_s=overlap,
            bandpass_fmin=fmin,
            bandpass_fmax=fmax,
            speed=audio_speed,
            n_workers=n_workers,
            n_producers=n_producers,
            callback=on_update,
            on_file_complete=store,
            keep_result=False,
        )
        store.open()
    finally:
        store.close()

    # A method here, a property on the result of an analysis: either is accepted.
    skipped = result.unprocessable_inputs
    skipped = skipped() if callable(skipped) else skipped
    unreadable = [str(result.inputs[i]) for i in skipped]
    warn_about_unreadable_files(unreadable, result.n_inputs)

    if file_output:
        create_csv_output(file_output, database)

    return unreadable


def create_csv_output(output_path: str, database: str):
    """Creates a CSV output for the database.

    Args:
        output_path: Path to the output file.
        database: Path to the database.

    Raises:
        FileNotFoundError: If `database` is not a folder holding a database.
    """
    from ml_collections import config_dict

    from birdnet_analyzer.search.core import open_database

    with open_database(database) as db:
        parent_dir = os.path.dirname(output_path)

        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir)

        # Sorted as a run sorts its files, which it stores in the order they finish.
        recordings = sorted(
            db.get_all_recordings(), key=lambda r: pathlib.Path(r.filename)
        )

        with open(output_path, "w") as f:
            f.write("file_path,start,end,embedding\n")

            for recording in recordings:
                windows = db.get_all_windows(
                    filter=config_dict.create(eq={"recording_id": recording.id})
                )

                for window in sorted(windows, key=lambda w: tuple(w.offsets)):
                    embedding = db.get_embedding(window.id)
                    start, end = window.offsets

                    f.write(
                        f"{recording.filename},{start},{end},"
                        f'"{",".join(map(str, embedding.tolist()))}"\n'
                    )


class _Database:
    """Stores the embeddings of each file of a run as the library hands it over.

    The library calls it on a thread of its own and, when a run stops early, waits
    for that thread only for a while, so a call can still be running when the run
    has ended: hence the lock.
    """

    def __init__(
        self,
        path: str,
        version: ACOUSTIC_MODEL_VERSIONS,
        *,
        fmin: int,
        fmax: int,
        audio_speed: float,
        audio_root: str,
    ):
        self._path = path
        self._version = version
        self._settings = {"fmin": fmin, "fmax": fmax, "audio_speed": audio_speed}
        self._audio_speed = audio_speed
        self._audio_root = audio_root
        self._lock = threading.Lock()
        self._db: sqlite_usearch_impl.SQLiteUSearchDB | None = None
        self._closed = False
        self._failed = False
        self._pending = 0
        self._committed = 0
        self._deployment_id = 0

    def open(self) -> None:
        with self._lock:
            self._open()

    def _open(self) -> sqlite_usearch_impl.SQLiteUSearchDB:
        if self._db is not None:
            return self._db

        from birdnet_analyzer.model_utils import embeddings_dim

        db = get_or_create_database(self._path, embeddings_dim(self._version))

        try:
            _check_database_settings(
                db,
                audio_root=self._audio_root,
                model_version=self._version,
                **self._settings,
            )
            _drop_windows_without_embedding(db)
            self._deployment_id = _ensure_deployment(db)
            self._committed = db.count_embeddings()
        except BaseException:
            db.db.close()
            raise

        self._db = db
        return db

    def __call__(self, result) -> None:
        with self._lock:
            if self._closed:
                return

            try:
                self._store(self._open(), result)
            except BaseException:
                self._failed = True
                raise

    def _store(self, db: sqlite_usearch_impl.SQLiteUSearchDB, result) -> None:
        # Segments are cut from the sped-up audio, offsets are times in the recording.
        step = (result.segment_duration_s - result.overlap_duration_s) * (
            self._audio_speed
        )
        seg_dur = result.segment_duration_s * self._audio_speed
        file_dur = float(result.input_durations[0])
        recording_id = _ensure_recording(
            db, os.path.relpath(result.inputs[0], self._audio_root), self._deployment_id
        )
        stored = _stored_starts(db, recording_id)
        windows = []
        vectors = []

        for j, (vector, masked) in enumerate(
            zip(result.embeddings[0], result.embeddings_masked[0], strict=True)
        ):
            s_start = j * step

            if masked[0] or s_start >= file_dur:
                continue

            # By its start alone: 3.0.0 stored the end of a recording's last segment
            # rounded to half precision.
            if np.isclose(stored, s_start, rtol=0, atol=1e-6).any():
                continue

            s_end = min(s_start + seg_dur, file_dur)
            windows.append(
                {
                    "recording_id": recording_id,
                    "offsets": [float(s_start), float(s_end)],
                }
            )
            vectors.append(vector)

        if not windows:
            return

        # "skip" compares all pairs of windows one by one: minutes for an hour of
        # slowed-down audio.
        db.insert_windows_batch(
            windows_batch=windows,
            embeddings_batch=np.asarray(vectors),
            handle_duplicates="allow",
        )
        self._pending += len(windows)

        # A commit writes the whole search index again, so the windows between two
        # commits grow with the database.
        if self._pending >= max(COMMIT_BS_SIZE, self._committed // 4):
            db.commit()
            self._committed += self._pending
            self._pending = 0

    def close(self) -> None:
        """Saves the files stored since the last save, unless storing one failed."""
        with self._lock:
            self._closed = True

            if self._db is None:
                return

            try:
                if not self._failed:
                    self._db.commit()
            finally:
                self._db.db.close()


def _ensure_deployment(
    db: sqlite_usearch_impl.SQLiteUSearchDB, dataset_name: str = DATASET_NAME
) -> int:
    """Ensure the BirdNET deployment exists and return its id."""
    from ml_collections import config_dict

    deployments = db.get_all_deployments(
        config_dict.create(eq={"name": "birdnet_default", "project": dataset_name})
    )
    if deployments:
        return deployments[0].id
    return db.insert_deployment(name="birdnet_default", project=dataset_name)


def _ensure_recording(
    db: sqlite_usearch_impl.SQLiteUSearchDB, fpath: str, deployment_id: int
) -> int:
    """Ensure the recording exists and return its id."""
    from ml_collections import config_dict

    recordings = db.get_all_recordings(
        config_dict.create(eq={"filename": fpath, "deployment_id": deployment_id})
    )
    if recordings:
        return recordings[0].id
    return db.insert_recording(filename=fpath, deployment_id=deployment_id)


def _stored_starts(
    db: sqlite_usearch_impl.SQLiteUSearchDB, recording_id: int
) -> np.ndarray:
    """The start of each window stored for the recording."""
    from ml_collections import config_dict

    windows = db.get_all_windows(
        filter=config_dict.create(eq={"recording_id": recording_id})
    )
    return np.array([w.offsets[0] for w in windows], dtype=float)


def _drop_windows_without_embedding(db: sqlite_usearch_impl.SQLiteUSearchDB) -> None:
    """Removes the windows a failed save left without an embedding.

    A save writes the windows first and the embeddings after them, and a run takes
    a window the database holds for stored.
    """
    ids = np.asarray(db.match_window_ids(), dtype=np.int64)
    missing = ids[~np.atleast_1d(np.asarray(db.ui.contains(ids), dtype=bool))]

    for window_id in missing:
        db.remove_window(int(window_id))

    if len(missing):
        db.commit()


def get_or_create_database(
    db_path: str, embedding_dim: int
) -> sqlite_usearch_impl.SQLiteUSearchDB:
    """Get the database object. Creates or opens the databse.
    Args:
        db: The path to the database.
    Returns:
        The database object.
    """
    import os

    from perch_hoplite.db import sqlite_usearch_impl

    from birdnet_analyzer.index_paths import reach_any_path

    reach_any_path()

    if not os.path.exists(db_path):
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

        return sqlite_usearch_impl.SQLiteUSearchDB.create(
            db_path=db_path,
            usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(
                embedding_dim=embedding_dim
            ),
        )

    try:
        return sqlite_usearch_impl.SQLiteUSearchDB.create(db_path=db_path)
    except ValueError:
        return sqlite_usearch_impl.SQLiteUSearchDB.create(
            db_path=db_path,
            usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(
                embedding_dim=embedding_dim
            ),
        )


def database_model_version(settings) -> ACOUSTIC_MODEL_VERSIONS:
    """The BirdNET version the embeddings of a database were extracted with.

    Databases written before the version was stored hold BirdNET 2.4 embeddings.
    """
    return settings.get(MODEL_VERSION_KEY, "2.4")


def _model_version_for(
    database: str, requested: ACOUSTIC_MODEL_VERSIONS | None
) -> ACOUSTIC_MODEL_VERSIONS:
    from birdnet_analyzer.config import DEFAULT_ACOUSTIC_MODEL_VERSION
    from birdnet_analyzer.search.core import read_database_settings

    try:
        stored = database_model_version(read_database_settings(database))
    except (FileNotFoundError, KeyError):
        return requested or DEFAULT_ACOUSTIC_MODEL_VERSION  # ty:ignore[invalid-return-type]

    if requested and requested != stored:
        raise ValueError(
            f"The database holds BirdNET {stored} embeddings and cannot take "
            f"BirdNET {requested} ones. Leave the version out to add to it, or "
            "name a new database."
        )

    return stored


def _same_folder(stored: str | None, given: str | None) -> bool:
    return os.path.normcase(stored or "") == os.path.normcase(given or "")


def _check_database_settings(
    db: sqlite_usearch_impl.SQLiteUSearchDB,
    fmin: int = 0,
    fmax: int = 15000,
    audio_speed: float = 1.0,
    audio_root: str | None = None,
    model_version: ACOUSTIC_MODEL_VERSIONS = "3.0",
):
    from ml_collections import ConfigDict

    from birdnet_analyzer.embeddings.core import SETTINGS_KEY

    try:
        settings = db.get_metadata(SETTINGS_KEY)

        if (
            settings["BANDPASS_FMIN"] != fmin
            or settings["BANDPASS_FMAX"] != fmax
            or settings["AUDIO_SPEED"] != audio_speed
            or not _same_folder(settings.get("AUDIO_ROOT"), audio_root)
        ):
            raise ValueError(
                "Database settings do not match current configuration. DB Settings are:"
                f" fmin: {settings['BANDPASS_FMIN']}, fmax: {settings['BANDPASS_FMAX']}"
                f", audio_speed: {settings['AUDIO_SPEED']}, "
                f"audio_root: {settings.get('AUDIO_ROOT')}"
            )
    except KeyError:
        settings = ConfigDict(
            {
                "BANDPASS_FMIN": fmin,
                "BANDPASS_FMAX": fmax,
                "AUDIO_SPEED": audio_speed,
                "AUDIO_ROOT": audio_root,
                MODEL_VERSION_KEY: model_version,
            }
        )

        db.insert_metadata(SETTINGS_KEY, settings)
        db.commit()
