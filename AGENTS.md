# AGENTS.md

Guidance for coding agents working in this repository. It is the single source of
truth for agent instructions — `CLAUDE.md` just points here. It holds only what the
codebase does not already state: anything you can read off `pyproject.toml`, a
workflow file or a directory listing is deliberately not repeated here.

Personal or machine-specific preferences (which virtualenv to use, whether an agent
may commit) belong in an untracked `CLAUDE.local.md` / `AGENTS.local.md`, which
`.gitignore` already covers.

## Setup

`pip install -e .[dev]` gets ruff, pytest and the docs toolchain; CI additionally
installs `embeddings,train,gui-tests`.

**The test audio is a git submodule.** Without
`git submodule update --init --recursive` most tests cannot run. `CONTRIBUTING.md`
covers updating the ref.

**Models download on first use.** Inference comes from the `birdnet` dependency,
which fetches roughly 120 MB (acoustic), 115 MB (geo) and 380 MB (perch-v2) into the
directory named by `BIRDNET_APP_DATA`, skipping files that already exist. CI points
it at a cached workspace path; `Dockerfile` bakes the models into the image. Tests
have a 120 s timeout that a cold download can exceed, which is why CI pre-downloads
outside pytest. Do the same locally if a first run times out:
`python -c "import birdnet; birdnet.load('acoustic', '2.4', 'tf', lang='en_us')"`

## Before handing work back

Run `ruff check` and `python -m pytest`. **The ruff version is pinned in two
places** — the `[dev]` extra and `lint.yml` — and has to be bumped in both.

## Tests

**The `birdnet` library is the tested core; this suite covers what the Analyzer
adds.** Segmenting, resampling, inference, downloads and the times of the results
are the library's and are tested there, far more thoroughly. A test here checks what
this repository does with them: which arguments reach the library, what lands in the
result files, what the user is told. The real models run where the product's output
is the point — about one journey per user path (analyse, train then analyse, embed
and search, cut segments, evaluate) — not to check a parameter the model never sees.

**There is no coverage goal, least of all for the GUI.** A change does not need a
test by default. Add one when it would catch a regression a user would notice and no
existing test already fails for it. A bug fix gets one test for the bug, not one per
branch of the fix. Extend or parametrize an existing test before writing a new one,
and remove the tests your change makes redundant.

A test earns its place if its name states a behaviour, it fails on a plausible bug
in *our* code (not in pandas, scikit-learn, gradio or the library), and it survives
a refactor that keeps the behaviour. So no test per method, no tests of type guards,
no mocks asserting other mocks, no assertions on private names. GUI tests call a
tab's handlers directly and check the wiring; layout, visibility and CSS are checked
by eye.

**Every test is paid for on every lane of every run**, and the macOS runner needs
two to five times as long as the Linux one for anything that loads a model. Share
an expensive artefact (an export, a trained classifier, a database) through a
module-scoped fixture, and read the `--durations` list CI prints before handing back
a change that adds a real-model test.

## Architecture

`birdnet_analyzer` wraps the `birdnet` library, which does the actual inference.

Feature subpackages (`analyze/`, `embeddings/`, `search/`, `species/`, `segments/`,
`train/`) follow `core.py` (public API, re-exported in `__init__.py`) + `cli.py` +
`__main__.py`. **`evaluation/` does not**: its `main()` lives in `__init__.py` and
the logic sits under `assessment/` and `preprocessing/`.

`params.py` reads the `*-params.csv` files a run writes back into keyword arguments,
shared by the CLI (where they become argument defaults) and the GUI. `logs.py`
leaves logging configuration to the CLI/GUI entry points — the package itself only
attaches a `NullHandler`. The GUI is a Gradio app in a pywebview window, one module
per tab exposing `build_*_tab`, assembled in `gui/__init__.py:main`.

### State that lives outside the repo

`settings.APPDIR` is a per-OS user data directory (`BirdNET-Analyzer-GUI`) holding
GUI settings, tab state (`state.json`) and the logs — **not** the checkout. GUI
behaviour can therefore differ between machines because of leftover local state, and
deleting that directory is how you test a first-run experience. Except in a checkout
whose `birdnet_analyzer` folder still holds the gitignored `gui-settings.json` or
`state.json` of an earlier version: the GUI copies them into an empty `APPDIR` at
start, so delete those as well.

## Conventions that are easy to get wrong

- **The GUI test environment has no pywebview, no plotly and no pywin32** —
  `gui-tests` installs gradio only, the others are `gui`-only, and pywin32 is
  imported in one place, inside `_get_network_shortcuts`. So no GUI module may
  import `webview` or `plotly` at module import time: `gui/utils.py` imports
  `webview` inside the dialog functions and `open_window` only, and its `_WINDOW`
  annotation is a string under `TYPE_CHECKING`. The tests import `gui.utils`
  unstubbed on purpose. A test that builds species-list controls must stub
  `gu.plot_map_scatter_mapbox` (it draws a plotly map). A local venv with the `gui`
  extra hides these problems, so run GUI tests once with `webview`, `plotly`,
  `pythoncom` and `win32com` made unimportable before pushing.
- **Localization is all-or-nothing.** `lang/*.json` holds one file per language. A
  new UI string has to be added to *every* file with a real translation — not the
  English text copied over. Write them with a json load/dump round-trip
  (`ensure_ascii=False, indent=4, sort_keys=True`); `tests/gui/test_language.py`
  enforces that formatting, key parity across languages, and that each translation
  keeps the `str.format` fields of its `en.json` source.
- **A GUI setting has three ways to get its value, not one.** Every persisted
  control (`TabState.persist`) is set (1) at build time from `state.json`, (2) by the
  user, and (3) programmatically by presets and loaded `*-params.csv` files
  (`TabState.updates_for`, which sets `value` only). So when one control depends on
  another (the sensitivity slider disabled for BirdNET 3.0/Perch, the locale dropdown
  offering only the model's languages, …), cover all three: pass the dependency into
  the builder for the initial state, handle it in a `.change` handler (gradio fires
  it for programmatic updates too — `.input` does not), and have the handler *reset*
  the dependent value when the loaded one is no longer valid. Doing only (2) is the
  classic gap. **The page reports such a change with the values the other controls
  had before the batch** (seen in a real browser with a preset that changes the model
  and the overlap), so a handler that hands its other inputs back as values undoes
  the load: take them from `TabState.shown_with` instead. A test that calls the
  handler with the loaded values cannot see this; pass the values from before.
- **Code comments: only when the code cannot say it.** Default to none. A comment
  earns its place for a constraint, a non-obvious *why*, or a measured value that
  justifies a bound. No history ("used to", "previously"), no narration of the next
  line — that belongs in commit messages and the changelog. Same bar for tests: the
  test name and its assertions are the explanation.
- **Don't widen the ruff config to make a fix pass.** The `select`/`ignore` lists in
  `pyproject.toml` are deliberate.
- **Packaging is an allow-list.** `[tool.setuptools]`'s `packages` / `package-data`
  decide what ships, so a new subpackage or data file that is not listed there is
  silently missing from the install. `.dockerignore` is separate and needs its own
  update for new top-level cruft.
- **The installers ship one Python**, named in `.python-version` of the build
  repository, whose scripts refuse any other. Here the `Dockerfile`, `publish.yml`,
  `test-publish.yml` and `documentation.yml` use the same version, `ci.yml` tests it
  on every system, and the classifiers, `README.md` and `docs/installation.rst`
  include it. A change of that version changes all of them.
