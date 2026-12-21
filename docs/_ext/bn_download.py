"""Names and links of the installers of the version the documentation is built for.

Before a page is parsed, these tokens are replaced in its source text, so they also
work in literals, code blocks, raw HTML and link targets, which rst substitutions do
not reach:

``|bn-version|``
    the version: ``release`` when it is a version number, as in the build of a
    release tag, and otherwise ``__version__`` of the tree
``|bn-file-windows|``, ``|bn-file-macos|``, ``|bn-file-appimage|``, ``|bn-file-deb|``
    the file names
``|bn-url-windows|``, ``|bn-url-macos|``, ``|bn-url-appimage|``, ``|bn-url-deb|``
    their download addresses
``|bn-url-release|``
    the page of the release on GitHub
"""

import re
from pathlib import Path

from sphinx.errors import ExtensionError
from sphinx.util import logging

logger = logging.getLogger(__name__)

_REPO = "https://github.com/birdnet-team/BirdNET-Analyzer"
_FILES = {
    "windows": "BirdNET-Analyzer-{version}-win_amd64.exe",
    "macos": "BirdNET-Analyzer-{version}-mac_arm64.dmg",
    "appimage": "BirdNET-Analyzer-{version}-linux_x86_64.AppImage",
    "deb": "birdnet-analyzer_{version}_amd64.deb",
}
# The tags the documentation workflow publishes, without their "v".
_RELEASE = re.compile(r"[0-9]+(\.[0-9]+)*(-[A-Za-z0-9.]+)?")
_DUNDER = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.MULTILINE)
_TOKEN = re.compile(r"\|bn-[a-z-]+\|")


def _tree_version(confdir):
    init = Path(confdir).parent / "birdnet_analyzer" / "__init__.py"
    match = _DUNDER.search(init.read_text(encoding="utf-8"))

    if match is None:
        raise ExtensionError(f"bn_download: no __version__ in {init}")

    return match.group(1)


def _set_version(app, config):
    release = str(config.release)
    config.bn_download_version = (
        release if _RELEASE.fullmatch(release) else _tree_version(app.confdir)
    )


def _tokens(version):
    tokens = {
        "|bn-version|": version,
        "|bn-url-release|": f"{_REPO}/releases/tag/v{version}",
    }

    for key, pattern in _FILES.items():
        name = pattern.format(version=version)
        tokens[f"|bn-file-{key}|"] = name
        tokens[f"|bn-url-{key}|"] = f"{_REPO}/releases/download/v{version}/{name}"

    return tokens


def _fill(app, docname, source):
    if "|bn-" not in source[0]:
        return

    tokens = _tokens(app.config.bn_download_version)
    text = _TOKEN.sub(lambda match: tokens.get(match[0], match[0]), source[0])
    source[0] = text

    for unknown in sorted(set(_TOKEN.findall(text))):
        logger.warning("bn_download: unknown token %s", unknown, location=docname)


def setup(app):
    # "env": a page that was read for another version is read again.
    app.add_config_value("bn_download_version", "", "env")
    app.connect("config-inited", _set_version)
    app.connect("source-read", _fill)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
