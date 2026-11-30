import json
import re
from collections import defaultdict
from pathlib import Path
from string import Formatter

from birdnet_analyzer.settings import LANG_DIR

FALLBACK_LANGUAGE_FILE = Path(LANG_DIR) / "en.json"


def _format_fields(text: str) -> set | None:
    try:
        return {
            field for _, field, _, _ in Formatter().parse(text) if field is not None
        }
    except ValueError:
        return None


def test_language_directory_is_populated():
    language_files = sorted(Path(LANG_DIR).glob("*.json"))

    assert language_files, (
        f"No language files found in {LANG_DIR}. The tests in this module iterate "
        "that glob, so they would all pass without checking anything."
    )
    assert FALLBACK_LANGUAGE_FILE in language_files, (
        f"{FALLBACK_LANGUAGE_FILE.name} is missing from {LANG_DIR}, but it is the "
        "source every other translation is compared against."
    )


def test_language_files_are_valid_json():
    invalid = []

    for language_file in sorted(Path(LANG_DIR).glob("*.json")):
        try:
            json.loads(language_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            invalid.append(f"{language_file.name}: {e}")

    assert not invalid, "Language files are not valid JSON:\n" + "\n".join(invalid)


def test_language_keys():
    language_files = list(Path(LANG_DIR).glob("*.json"))
    key_collection = defaultdict(list)

    for language_file in language_files:
        with open(language_file, encoding="utf-8") as f:
            language_data = f.read()
            assert language_data, f"Language file {language_file} is empty."

            language_keys: dict = json.loads(language_data)

            for k, v in language_keys.items():
                assert isinstance(k, str), (
                    f"Key {k} in {language_file} is not a string."
                )
                assert isinstance(v, str), (
                    f"Value for key {k} in {language_file} is not a string."
                )
                assert k, f"Key in {language_file} is empty."
                assert v, f"Value for key {k} in {language_file} is empty."
                key_collection[k].append(language_file.stem)

    missing_keys = []
    for key, files in key_collection.items():
        if len(files) != len(language_files):
            missing_in = [f.stem for f in language_files if f.stem not in files]
            missing_keys.append((key, missing_in))
    assert not missing_keys, (
        "Not all keys are present in all language files.\n"
        + "\n".join(
            f"Key '{key}' missing in: {', '.join(missing_in)}"
            for key, missing_in in missing_keys
        )
    )


def test_language_format_fields_match_fallback():
    with open(FALLBACK_LANGUAGE_FILE, encoding="utf-8") as f:
        fallback: dict = json.load(f)

    expected_fields = {key: _format_fields(text) for key, text in fallback.items()}
    mismatches = [
        f"en: '{key}' is not a valid format string: {fallback[key]!r}"
        for key, fields in expected_fields.items()
        if fields is None
    ]

    for language_file in sorted(Path(LANG_DIR).glob("*.json")):
        if language_file == FALLBACK_LANGUAGE_FILE:
            continue

        with open(language_file, encoding="utf-8") as f:
            language_data: dict = json.load(f)

        for key, value in language_data.items():
            expected = expected_fields.get(key)

            if expected is None:
                # Key absent from en.json (reported by test_language_keys) or an
                # invalid English source already recorded above.
                continue

            actual = _format_fields(value)

            if actual is None:
                mismatches.append(
                    f"{language_file.stem}: '{key}' is not a valid format string: "
                    f"{value!r}"
                )
            elif expected != actual:
                mismatches.append(
                    f"{language_file.stem}: '{key}' has fields {sorted(actual)}, "
                    f"expected {sorted(expected)}"
                )

    assert not mismatches, "Format fields differ from en.json:\n" + "\n".join(
        mismatches
    )


def test_language_files_are_canonically_formatted():
    unformatted = []

    for language_file in sorted(Path(LANG_DIR).glob("*.json")):
        with open(language_file, encoding="utf-8") as f:
            raw = f.read()

        canonical = json.dumps(
            json.loads(raw), ensure_ascii=False, indent=4, sort_keys=True
        )

        if raw.rstrip("\n") != canonical:
            unformatted.append(language_file.stem)

    assert not unformatted, (
        "Language files are not canonically formatted: "
        + ", ".join(unformatted)
        + "\nRewrite them with json.dump(data, f, ensure_ascii=False, indent=4, "
        "sort_keys=True)."
    )


def test_info_boxes_name_controls_by_their_label():
    named = 0
    unknown = []

    for language_file in sorted(Path(LANG_DIR).glob("*.json")):
        texts: dict = json.loads(language_file.read_text(encoding="utf-8"))
        labels = set(texts.values())

        for key, text in texts.items():
            if not key.endswith("-info-text"):
                continue

            for phrase in re.findall(r"\*\*(.+?)\*\*", text):
                named += 1

                if phrase not in labels:
                    unknown.append(f"{language_file.stem}: '{key}' names '{phrase}'")

    assert named, "No info box names a control, so nothing was checked."
    assert not unknown, (
        "An info box prints the controls of its tab in bold, worded as the interface "
        "shows them. These are no labels of the same language file:\n"
        + "\n".join(unknown)
    )
