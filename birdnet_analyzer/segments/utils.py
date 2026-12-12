"""Extract segments from audio files based on BirdNET detections.

Can be used to save the segments of the audio files for each detection.
"""

import csv
import logging
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from functools import cache

import numpy as np

import birdnet_analyzer.config as cfg
from birdnet_analyzer import audio, utils

RNG = np.random.default_rng(cfg.RANDOM_SEED)
logger = logging.getLogger(__name__)

UNFOUND_SPECIES = "unfound_species"
SPECIES_WITHOUT_SEGMENTS = "species_without_segments"

_RESULT_INFIX = re.compile(r"\.BirdNET\.", re.IGNORECASE)

# A common name may hold what a folder name cannot, like "Bontebok/Blesbok".
_UNSAFE_FOLDER_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _species_folder(species: str) -> str:
    # Windows also refuses a name that ends in a dot or a space.
    return _UNSAFE_FOLDER_CHARS.sub("-", species).rstrip(" .")


# As written by the 2.x releases.
_LEGACY_KALEIDOSCOPE_COLUMNS = (
    "INDIR",
    "FOLDER",
    "IN FILE",
    "OFFSET",
    "DURATION",
    "scientific_name",
    "confidence",
)
# The R table of the 1.x releases.
_R_TABLE_FILENAME = "BirdNET_RTable.csv"


def _detect_rtype(line: str):
    """Detects the type of result file.

    Args:
        line: First line of text.

    Returns:
        Either "table", "kaleidoscope", "csv", "r" or "audacity".
    """
    if line.lower().startswith("selection"):
        return "table"

    if line.lower().startswith(cfg.KALEIDOSCOPE_COLUMNS[0].lower()):
        return "kaleidoscope"

    if line.lower().startswith("start (s)"):
        return "csv"

    if line.lower().startswith("filepath"):
        return "r"

    return "audacity"


def _get_header_mapping(line: str) -> dict:
    """
    Parses a header line and returns a mapping of column names to their indices.

    Args:
        line (str): A string representing the header line of a file.

    Returns:
        dict: A dictionary where the keys are column names and the values are their
              respective indices.
    """
    rtype = _detect_rtype(line)

    cols = line.split("\t") if rtype in ("table", "audacity") else _split_csv_line(line)

    return {col: i for i, col in enumerate(cols)}


def _split_csv_line(line: str) -> list[str]:
    return next(csv.reader([line]))


_Line = tuple[str, float, float, str, float, tuple[str, ...]]


def _column(d: list[str], header_mapping: dict, column: str) -> tuple[str, ...]:
    return (d[header_mapping[column]],) if column in header_mapping else ()


def _parse_kaleidoscope_line(line: str, header_mapping: dict) -> _Line:
    columns = (
        cfg.KALEIDOSCOPE_COLUMNS
        if set(cfg.KALEIDOSCOPE_COLUMNS) <= header_mapping.keys()
        else _LEGACY_KALEIDOSCOPE_COLUMNS
    )
    d = _split_csv_line(line)
    in_dir, folder, in_file, offset, duration, species, confidence = (
        d[header_mapping[col]] for col in columns
    )
    afile = (
        os.path.join(in_dir or os.sep, folder, in_file)
        .replace("/", os.sep)
        .replace("\\", os.sep)
    )
    start = float(offset)

    return (
        afile,
        start,
        start + float(duration),
        species,
        float(confidence),
        _column(d, header_mapping, "common_name"),
    )


def _native_path(path: str) -> str:
    return path.replace("/", os.sep).replace("\\", os.sep)


@cache
def _labels_by_code() -> dict[str, str]:
    return {
        code: label
        for code, label in utils.load_codes().items()
        if "_" in label and "_" not in code
    }


def _raven_names(d: list[str], header_mapping: dict) -> tuple[str, ...]:
    if "Scientific Name" in header_mapping:
        return (d[header_mapping["Scientific Name"]],)

    # Tables before 3.0 name a species in one language only, and by its code.
    if "Species Code" in header_mapping:
        code = d[header_mapping["Species Code"]]

        return (_labels_by_code().get(code, code).partition("_")[0],)

    return ()


def _parse_table_line(line: str, header_mapping: dict, combined: bool) -> _Line:
    d = line.split("\t")
    start = float(d[header_mapping["Begin Time (s)"]])
    end = float(d[header_mapping["End Time (s)"]])
    afile = ""

    if combined:
        file_offset = float(d[header_mapping["File Offset (s)"]])
        start, end = file_offset, file_offset + (end - start)
        afile = _native_path(d[header_mapping["Begin Path"]])

    return (
        afile,
        start,
        end,
        d[header_mapping["Common Name"]],
        float(d[header_mapping["Confidence"]]),
        _raven_names(d, header_mapping),
    )


def _parse_csv_line(line: str, header_mapping: dict, combined: bool) -> _Line:
    d = _split_csv_line(line)
    afile = _native_path(d[header_mapping["File"]]) if combined else ""

    return (
        afile,
        float(d[header_mapping["Start (s)"]]),
        float(d[header_mapping["End (s)"]]),
        d[header_mapping["Common name"]],
        float(d[header_mapping["Confidence"]]),
        _column(d, header_mapping, "Scientific name"),
    )


def _parse_r_line(line: str, header_mapping: dict, combined: bool) -> _Line:
    d = _split_csv_line(line)
    afile = _native_path(d[header_mapping["filepath"]]) if combined else ""

    return (
        afile,
        float(d[header_mapping["start"]]),
        float(d[header_mapping["end"]]),
        d[header_mapping["common_name"]],
        float(d[header_mapping["confidence"]]),
        _column(d, header_mapping, "scientific_name"),
    )


def _parse_audacity_line(line: str, header_mapping: dict, combined: bool) -> _Line:
    d = line.split("\t")
    # "Scientific_Common" as written since 3.0, "Scientific, Common" before.
    separator = "_" if "_" in d[2] else ", "
    *scientific, common = d[2].split(separator, 1)

    return "", float(d[0]), float(d[1]), common, float(d[-1]), tuple(scientific)


_LINE_PARSERS = {
    "table": _parse_table_line,
    "csv": _parse_csv_line,
    "kaleidoscope": lambda line, header_mapping, combined: _parse_kaleidoscope_line(
        line, header_mapping
    ),
    "r": _parse_r_line,
    "audacity": _parse_audacity_line,
}


def _read_detections(rfile: str, afile: str | None = None) -> list[dict] | None:
    """Reads the detections of a result file, one dict per data row.

    Without ``afile``, ``rfile`` is a combined table whose rows name their audio
    files. Besides the species as the folder of its segments is named, a row's
    "names" hold the other names the file gives it, such as its scientific name.

    Returns:
        The detections, or None for an empty per-file result: the Audacity labels of
        an audio file without detections.

    Raises:
        ValueError: If ``rfile`` is an Audacity file but ``afile`` is not given; its
            rows name no audio file.
    """
    lines = [line for line in utils.read_lines(rfile) if line.strip()]
    combined = afile is None

    if not lines:
        if not combined:
            return None

        logger.warning(f"Skipping the empty result file {rfile}.")
        return []

    rtype = _detect_rtype(lines[0])

    if rtype != "audacity":
        header_mapping, rows = _get_header_mapping(lines[0]), lines[1:]
    elif combined:
        raise ValueError("Audacity files are not supported for combined results.")
    else:
        header_mapping, rows = {}, lines

    parse = _LINE_PARSERS[rtype]
    detections = []

    for line in rows:
        path, start, end, species, confidence, names = parse(
            line, header_mapping, combined
        )
        detections.append(
            {
                "audio": path if combined else afile,
                "start": start,
                "end": end,
                "species": species,
                "confidence": confidence,
                "names": names,
            }
        )

    return detections


def parse_folders(
    apath: str, rpath: str, allowed_result_filetypes: tuple[str, ...] = ("txt", "csv")
) -> list[dict]:
    """Read audio and result files.

    Reads all audio files and BirdNET output inside directory recursively.

    Args:
        apath (str): Path to search for audio files.
        rpath (str): Path to search for result files.
        allowed_result_filetypes (tuple[str]): List of extensions for the result files.

    Returns:
        list[dict]: A list of {"audio": path_to_audio, "result": path_to_result }.
    """
    data = {}
    apath = apath.replace("/", os.sep).replace("\\", os.sep)
    rpath = rpath.replace("/", os.sep).replace("\\", os.sep)

    if os.path.exists(os.path.join(rpath, cfg.OUTPUT_RAVEN_FILENAME)):
        rfile = os.path.join(rpath, cfg.OUTPUT_RAVEN_FILENAME)
        data["combined"] = {"isCombinedFile": True, "result": rfile}
    elif os.path.exists(os.path.join(rpath, cfg.OUTPUT_CSV_FILENAME)):
        rfile = os.path.join(rpath, cfg.OUTPUT_CSV_FILENAME)
        data["combined"] = {"isCombinedFile": True, "result": rfile}
    elif os.path.exists(os.path.join(rpath, cfg.OUTPUT_KALEIDOSCOPE_FILENAME)):
        rfile = os.path.join(rpath, cfg.OUTPUT_KALEIDOSCOPE_FILENAME)
        data["combined"] = {"isCombinedFile": True, "result": rfile}
    elif os.path.exists(os.path.join(rpath, _R_TABLE_FILENAME)):
        rfile = os.path.join(rpath, _R_TABLE_FILENAME)
        data["combined"] = {"isCombinedFile": True, "result": rfile}
    else:
        for root, _, files in os.walk(apath):
            for f in files:
                if f.rsplit(".", 1)[
                    -1
                ].lower() in cfg.ALLOWED_FILETYPES and not f.startswith("."):
                    table_key = os.path.normcase(
                        os.path.join(os.path.relpath(root, apath), f.rsplit(".", 1)[0])
                    )
                    data[table_key] = {"audio": os.path.join(root, f), "result": ""}

        result_filetypes = {t.lower() for t in allowed_result_filetypes}

        for root, _, files in os.walk(rpath):
            for f in files:
                stem, *suffix = _RESULT_INFIX.split(f, maxsplit=1)

                if f.rsplit(".", 1)[-1].lower() in result_filetypes and suffix:
                    table_key = os.path.normcase(
                        os.path.join(os.path.relpath(root, rpath), stem)
                    )
                    if table_key in data:
                        data[table_key]["result"] = os.path.join(root, f)

    flist = [f for f in data.values() if f["result"]]

    if "combined" in data:
        logger.info(f"Reading the combined result file {data['combined']['result']}.")
    else:
        logger.info(f"Found {len(flist)} audio files with a result file.")

    return flist


def _share(n: int, percent: float) -> int:
    # 375 * 8.8 / 100 is a hair above 33 in floats.
    return math.ceil(round(n * percent / 100, 9))


def _key(name: str) -> str:
    return unicodedata.normalize("NFC", name).strip().casefold()


_SOURCES = {
    "slist": "the species list",
    "species_min_conf": "the minimum confidences per species",
}


class SpeciesNotFound(ValueError):
    """No species that a species list or the minimum confidences name is in the
    results."""

    def __init__(self, source: str, entries: list[str]):
        listing = "\n  ".join(entries)
        super().__init__(
            f"None of the species in {_SOURCES[source]} are in the results:\n  "
            f"{listing}\nName a species as the result files do: by its scientific "
            "name if they hold one, or by its common name in the language of the "
            "analysis."
        )
        self.source = source
        self.entries = entries


class SpeciesConflict(ValueError):
    """Minimum confidences that name one species of the results with different
    values."""

    def __init__(self, entries: list[str], species: str):
        super().__init__(
            f"{' and '.join(entries)} name the same species, {species}, with "
            "different minimum confidences."
        )
        self.entries = entries
        self.species = species


class SpeciesSelection:
    """The species whose segments are cut, and the minimum confidence of each.

    It decides once it has seen every species of the results, under the name its
    segments are saved under and the other names the result files give it.

    An entry of a species list or of the minimum confidences names the species that
    has it as its name or as its "Scientific name_Common name" label. Failing that, it
    names the species with its scientific name, and failing that those with its
    common name. Names are compared regardless of case.

    Args:
        min_conf: The minimum confidence of a species the minimum confidences do not
            name.
        max_conf: The maximum confidence of every species.
        slist: The species to cut segments of, or None for all.
        species_min_conf: Minimum confidences that replace ``min_conf`` for the
            species they name.

    Attributes:
        floor: The lowest minimum confidence of any species.
        found: For "slist" and "species_min_conf", the species each entry named.
        named: The species that are cut and that ``slist`` or ``species_min_conf``
            named, with their minimum confidence.
        conflicts: The species that are cut and that entries of
            ``species_min_conf`` with different values named, with these entries.
    """

    def __init__(
        self,
        min_conf: float = 0.25,
        max_conf: float = 1.0,
        slist: list[str] | None = None,
        species_min_conf: dict[str, float] | None = None,
    ):
        self.min_conf = min_conf
        self.max_conf = max_conf
        self._slist = slist
        self._min_confs = species_min_conf or {}
        self.floor = min([min_conf, *self._min_confs.values()])
        self._seen: set[tuple] = set()
        self._other_names: dict[str, set[str]] = defaultdict(set)
        self._minimums: dict[str, float | None] = {}
        self.found: dict[str, dict[str, set[str]]] = {}
        self.named: dict[str, float] = {}
        self.conflicts: list[tuple[str, list[str]]] = []

    def see(self, species: str, names: tuple[str, ...] = ()) -> None:
        """Takes note of a species of the results.

        Args:
            species: The name its segments are saved under.
            names: Other names a result file gives it.
        """
        if (species, names) not in self._seen:
            self._seen.add((species, names))
            self._other_names[species].update(name for name in names if name)

    def decide(self) -> None:
        """Decides for every species seen whether it is cut, and from which
        confidence on."""
        names = {
            species: {_key(species), *map(_key, others)}
            for species, others in self._other_names.items()
        }
        labels = {
            species: {f"{a}_{b}" for a in keys for b in keys if a != b}
            for species, keys in names.items()
        }

        def named_by(entry: str) -> set[str]:
            key = _key(entry)
            exact = {s for s in names if key == _key(s) or key in labels[s]}

            if exact:
                return exact

            scientific, _, common = key.partition("_")

            for part in filter(None, (scientific.strip(), common.strip())):
                parts = {s for s, keys in names.items() if part in keys}

                if parts:
                    return parts

            return set()

        self.found = {
            source: {entry: named_by(entry) for entry in entries}
            for source, entries in (
                ("slist", self._slist or ()),
                ("species_min_conf", self._min_confs),
            )
        }
        chosen = set().union(*self.found["slist"].values())
        own: dict[str, dict[str, float]] = defaultdict(dict)

        for entry, species_named in self.found["species_min_conf"].items():
            for species in species_named:
                own[species][entry] = self._min_confs[entry]

        for species in names:
            if self._slist is not None and species not in chosen:
                self._minimums[species] = None
                continue

            values = set(own[species].values())
            self._minimums[species] = min(values, default=self.min_conf)

            if len(values) > 1:
                self.conflicts.append((species, list(own[species])))

            if species in chosen or values:
                self.named[species] = self._minimums[species]

    def minimum(self, species: str) -> float | None:
        """The minimum confidence of a species seen, or None if it is not cut."""
        return self._minimums[species]

    def check(self) -> None:
        """Logs the entries that named no species of the results.

        Raises:
            SpeciesConflict: If minimum confidences with different values name one
                species that is cut.
            SpeciesNotFound: If none of the entries of a species list or of the
                minimum confidences named a species.
        """
        if self.conflicts:
            species, entries = self.conflicts[0]

            raise SpeciesConflict(entries, species)

        for source, entries in self.found.items():
            unfound = [entry for entry, species in entries.items() if not species]

            if not unfound:
                continue

            if len(unfound) == len(entries):
                raise SpeciesNotFound(source, unfound)

            consequence = (
                "they get no segments"
                if source == "slist"
                else "their minimum confidence is not used"
            )
            listing = "\n  ".join(unfound)
            logger.warning(
                f"These species of {_SOURCES[source]} are not in the results, so "
                f"{consequence} ({len(unfound)} of {len(entries)}):\n  {listing}",
                extra={UNFOUND_SPECIES: (source, unfound)},
            )


def species_in_results(audio_dir: str, results_dir: str) -> dict[str, set[str]]:
    """The species of the results that `segments` reads, with their other names.

    Returns:
        The other names by the name the segments of a species are saved under.
    """
    found: dict[str, set[str]] = defaultdict(set)

    for entry in parse_folders(audio_dir, results_dir):
        afile = None if entry.get("isCombinedFile") else entry["audio"]

        for s in _read_detections(entry["result"], afile) or ():
            if s["audio"] and s["species"].lower() != "nocall":
                found[s["species"]].update(name for name in s["names"] if name)

    return found


def parse_files(
    flist: list[dict],
    max_segments=100,
    collection_mode="random",
    n_bins=10,
    min_conf=0.25,
    max_conf=1.0,
    percent=None,
    slist: list[str] | None = None,
    species_min_conf: dict[str, float] | None = None,
) -> list[tuple[str, list]]:
    """
    Parses a list of files to extract and organize bird call segments by species.

    Args:
        flist (list[dict]): A list of dictionaries, each containing 'audio' and 'result'
                            file paths. Optionally, a dictionary can have
                            'isCombinedFile' set to True to indicate that it is a
                            combined result file.
        max_segments (int, optional): The maximum number of segments to retain per
                                      species. Defaults to 100.
        collection_mode (str, optional): The mode to collect segments.
            Can be "random", "confidence", or "balanced". Defaults to "random".
        n_bins (int, optional): Number of bins to use when collection_mode is
            "balanced". Defaults to 10.
        min_conf (float, optional): Minimum confidence threshold for segments to be
            considered. Defaults to 0.25.
        max_conf (float, optional): Maximum confidence threshold for segments to be
            considered. Defaults to 1.0.
        percent (float | None, optional): Percentage of each species' detections
            to retain instead of max_segments, rounded up so every species keeps at
            least one. Not used in the balanced mode. Defaults to None.
        slist (list[str] | None, optional): The species to retain, see
            `SpeciesSelection`. Defaults to None, all species.
        species_min_conf (dict[str, float] | None, optional): Minimum confidences
            that replace min_conf for the species they name, see
            `SpeciesSelection`. Defaults to None.

    Raises:
        KeyError: If the dictionaries in flist do not contain the required keys
        ('audio' and 'result').
        SpeciesNotFound: If no species of slist or species_min_conf is in the
            results.
        SpeciesConflict: If entries of species_min_conf with different values name
            one species that is retained.
    Example:
        flist = [
            {"audio": "path/to/audio1.wav", "result": "path/to/result1.csv"},
            {"audio": "path/to/audio2.wav", "result": "path/to/result2.csv"}
        ]
        segments = parse_files(flist, max_segments=50)
    """
    species_segments: dict[str, list] = defaultdict(list)
    selection = SpeciesSelection(min_conf, max_conf, slist, species_min_conf)

    if len(flist) == 1 and flist[0].get("isCombinedFile", False):
        files = [(None, flist[0]["result"])]
    else:
        files = [(f["audio"], f["result"]) for f in flist]

    n_empty = 0

    for afile, rfile in files:
        found = _find_segments(afile, rfile, selection)

        if found is None:
            n_empty += 1
            continue

        for s in found:
            species_segments[s["species"]].append(s)

    selection.decide()
    selection.check()

    for species in list(species_segments):
        minimum = selection.minimum(species)
        kept = [
            s
            for s in species_segments[species]
            if minimum is not None and s["confidence"] >= minimum
        ]

        if kept:
            species_segments[species] = kept
        else:
            del species_segments[species]

    n_detections = {s: len(segs) for s, segs in species_segments.items()}

    for s in species_segments:
        limit = (
            max_segments
            if percent is None
            else _share(len(species_segments[s]), percent)
        )

        if collection_mode == "random":
            RNG.shuffle(species_segments[s])
            species_segments[s] = species_segments[s][:limit]
        elif collection_mode == "confidence":
            species_segments[s].sort(key=lambda x: x["confidence"], reverse=True)
            species_segments[s] = species_segments[s][:limit]
        elif collection_mode == "balanced":
            bin_edges = np.linspace(selection.minimum(s), max_conf, num=n_bins + 1)
            max_segments_per_bin = max_segments // n_bins
            segments_by_bin: list[list] = [[] for _ in range(n_bins)]

            confidences = np.array([seg["confidence"] for seg in species_segments[s]])
            bin_indices = np.clip(
                np.digitize(confidences, bin_edges) - 1, 0, n_bins - 1
            )

            for seg, bin_idx in zip(species_segments[s], bin_indices, strict=True):
                segments_by_bin[bin_idx].append(seg)

            species_segments[s] = []

            for bin_segments in segments_by_bin:
                if len(bin_segments) > max_segments_per_bin:
                    RNG.shuffle(bin_segments)
                    species_segments[s].extend(bin_segments[:max_segments_per_bin])
                else:
                    species_segments[s].extend(bin_segments)

    segments: dict[str, list] = {}
    seg_cnt = 0

    for s in species_segments:
        for seg in species_segments[s]:
            if seg["audio"] not in segments:
                segments[seg["audio"]] = []

            segments[seg["audio"]].append(seg)
            seg_cnt += 1

    if n_empty:
        logger.info(f"Found {n_empty} empty result files, which hold no detections.")

    _report_named(selection, n_detections, species_segments)
    logger.info(f"Found {seg_cnt} segments in {len(segments)} audio files.")

    return [tuple(e) for e in segments.items()]


def _report_named(
    selection: SpeciesSelection, n_detections: dict, species_segments: dict
) -> None:
    without = []

    for species, minimum in sorted(selection.named.items()):
        if species in n_detections:
            logger.info(
                f"{species}: detections between {minimum:g} and "
                f"{selection.max_conf:g}: {n_detections[species]}, segments: "
                f"{len(species_segments[species])}"
            )
        else:
            without.append((species, minimum))

    if without:
        listing = "\n  ".join(
            f"{species}: no detections between {minimum:g} and {selection.max_conf:g}"
            for species, minimum in without
        )
        logger.warning(
            f"These species get no segments:\n  {listing}",
            extra={SPECIES_WITHOUT_SEGMENTS: without},
        )


def _trailing_parts(path: str) -> list[str]:
    return os.path.normcase(path).split(os.sep)[::-1]


def relocate_audio(
    file_list: list[tuple[str, list]], audio_dir: str
) -> list[tuple[str, list]]:
    """Finds the recordings that are no longer where a combined table names them.

    The table holds the paths of the day of the analysis, which a drive with another
    letter or a copied folder leaves behind. A missing recording is taken from
    ``audio_dir`` if one file there shares more trailing folders and its name with
    it than any other, and no other recording of the table lands on that file.
    """
    present = {os.path.normcase(path) for path, _ in file_list if os.path.isfile(path)}

    if len(present) == len(file_list):
        return file_list

    by_name = defaultdict(list)

    for root, _, files in os.walk(audio_dir):
        for f in files:
            candidate = os.path.join(root, f)

            if os.path.normcase(candidate) not in present:
                by_name[os.path.normcase(f)].append(candidate)

    found = {}

    for path, _ in file_list:
        if os.path.normcase(path) in present:
            continue

        wanted = _trailing_parts(path)
        ranked = sorted(
            (
                (
                    len(os.path.commonprefix([wanted, _trailing_parts(candidate)])),
                    candidate,
                )
                for candidate in by_name.get(wanted[0], [])
            ),
            reverse=True,
        )

        if ranked and (len(ranked) == 1 or ranked[0][0] > ranked[1][0]):
            found[path] = ranked[0][1]

    claims = Counter(found.values())
    found = {path: target for path, target in found.items() if claims[target] == 1}
    logger.info(
        f"Found {len(found)} of {len(file_list) - len(present)} audio files, which "
        f"are not where the results name them, in {audio_dir}."
    )

    return [(found.get(path, path), segments) for path, segments in file_list]


def _find_segments(
    afile: str | None, rfile: str, selection: SpeciesSelection | None = None
) -> list[dict] | None:
    """Extracts the segments of a result file that a selection may take, the
    detections from its lowest minimum confidence on, and shows it their species.

    Args:
        afile: Path to the audio file, or None for a combined result file.
        rfile: Path to the result file.
        selection: The species and their confidence range. Defaults to all species
            from 0.25 to 1.

    Returns:
        A list of dicts in the form of
        {
            "audio": afile,
            "start": start,
            "end": end,
            "species": species,
            "confidence": confidence
        }
        or None for an empty per-file result.
    """
    detections = _read_detections(rfile, afile)

    if detections is None:
        return None

    selection = selection or SpeciesSelection()
    found = []

    for s in detections:
        names = s.pop("names")

        if s["species"].lower() == "nocall" or not s["audio"]:
            continue

        selection.see(s["species"], names)

        if selection.floor <= s["confidence"] <= selection.max_conf:
            found.append(s)

    return found


# Right after a seek an mp3 decodes wrong: 63 of 2000 parts did, for up to 65 ms
# (libsndfile 1.2.2). None did with 0.1 s decoded ahead of the part.
_LEAD_IN_S = 1.0


class _Recording:
    """Reads parts of a recording at ``sample_rate``, or at its own rate if that is
    None, sped up by ``speed``.

    The memory in use does not grow with the length of the recording.
    """

    def __init__(self, path: str, sample_rate: int | None, speed: float):
        self._speed = speed
        self._file = audio.open_recording(path)
        self.sample_rate = sample_rate or self._file.samplerate

    def read(self, start: float, end: float) -> np.ndarray:
        """The signal between two times of the recording, in seconds."""
        rate = self._file.samplerate
        first = min(round(start * rate), self._file.frames)
        lead_in = min(first, int(_LEAD_IN_S * rate))
        self._file.seek(first - lead_in)
        sig = self._file.read(
            lead_in + max(0, round((end - start) * rate)),
            dtype="float32",
            always_2d=True,
        )[lead_in:].mean(axis=1)

        return audio.resample(sig, int(rate * self._speed), self.sample_rate)

    def close(self) -> None:
        self._file.close()


def extract_segments(
    file_path: str,
    output_path: str,
    seg_length: float,
    segments: list[dict],
    sample_rate: int = 48000,
    audio_speed: float = 1.0,
) -> tuple[str, bool]:
    """
    Extracts audio segments from a given audio file based on provided segment
    information.

    Args:
        file_path (str): Path to the input audio file.
        output_path (str): Directory where the extracted segments will be saved.
        seg_length (float): Desired length of each extracted segment in seconds.
        segments (list[dict]): A list of dictionaries, each containing information
            about a segment to be extracted. Each dictionary should have the keys
            "start", "end", "species", and "confidence".
        sample_rate (int, optional): Sample rate for reading and saving audio files.
            Defaults to 48000.
        audio_speed (float, optional): Speed factor for audio processing. Defaults to
            1.0.
    Returns:
        tuple[str, bool]: A tuple containing the file path and a boolean indicating if
        segments were successfully extracted. A failure is logged as an error.
    """
    try:
        cut_segments(
            file_path, output_path, seg_length, segments, sample_rate, audio_speed
        )
    except CutError as error:
        report(error)

        return file_path, False

    return file_path, True


class CutError(Exception):
    """A recording whose segments could not be cut, with the reason as its cause."""


def report(error: CutError) -> None:
    logger.error(str(error), exc_info=error.__cause__)


def cut_segments(
    file_path: str,
    output_path: str,
    seg_length: float,
    segments: list[dict],
    sample_rate: int = 48000,
    audio_speed: float = 1.0,
) -> None:
    """`extract_segments` that raises a `CutError` instead of logging it."""
    try:
        recording = _Recording(file_path, sample_rate, audio_speed)
    except Exception as ex:
        raise CutError(f"Error: Cannot open audio file {file_path}") from ex

    with closing(recording):
        for seg_cnt, seg in enumerate(segments, 1):
            try:
                padding = max(
                    0.0, (seg_length * audio_speed - (seg["end"] - seg["start"])) / 2
                )
                start = max(0.0, seg["start"] - padding)
                seg_sig = recording.read(start, seg["end"] + padding)

                if len(seg_sig):
                    outpath = os.path.join(output_path, _species_folder(seg["species"]))
                    seg_name = "{:.3f}_{}_{}_{:.2f}s_{:.2f}s.wav".format(
                        seg["confidence"],
                        seg_cnt,
                        file_path.rsplit(os.sep, 1)[-1].rsplit(".", 1)[0],
                        seg["start"],
                        seg["end"],
                    )
                    seg_path = os.path.join(outpath, seg_name)

                    os.makedirs(outpath, exist_ok=True)
                    audio.save_signal(seg_sig, seg_path, sample_rate)

            except Exception as ex:
                raise CutError(
                    f"Error: Cannot extract segments from {file_path}."
                ) from ex
