"""The progress of a long command line run, shown on the console."""

from __future__ import annotations

import datetime
import logging
import math
import shutil
import sys
import time
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats

_PLAIN_LINE_STEP_PCT = 10


class ConsoleProgress:
    """A progress callback for the analysis that writes to the console, and with
    ``counted`` one for the steps of any other work.

    On a terminal one line rewrites itself with every update; otherwise a plain line
    is written each time another tenth of the run is done. Nothing is written while
    the console shows only warnings (--quiet). The inference library cancels the run
    when its callback raises, so a failing write turns the display off instead.
    """

    def __init__(self, label: str, stream: TextIO | None = None):
        self._label = label
        self._stream = stream or sys.stdout
        self._enabled = logging.getLogger("birdnet_analyzer").isEnabledFor(logging.INFO)
        self._on_terminal = _is_terminal(self._stream)
        self._line_open = False
        self._width = 0
        self._next_plain_pct = 0.0
        self._first_count: tuple[float, int] | None = None

    def __call__(self, stats: AcousticProgressStats) -> None:
        pct = 100.0 if stats.finished else min(max(stats.progress_pct, 0.0), 100.0)
        self._show(pct, stats.finished, stats.est_remaining_time_s)

    def counted(self, done: int, total: int) -> None:
        """Shows that ``done`` of ``total`` steps are done, and nothing at all if
        the first report is already the last."""
        now = time.monotonic()

        if self._first_count is None:
            if done >= total:
                return

            self._first_count = (now, done)

        since, done_then = self._first_count
        left = None

        if done > done_then:
            left = (now - since) * (total - done) / (done - done_then)

        self._show(100.0 * done / total, done >= total, left)

    def _show(self, pct: float, finished: bool, left_s: float | None) -> None:
        if not self._enabled:
            return

        line = f"{self._label}: {math.floor(pct):3d}% done"

        if pct < 100 and left_s is not None:
            left = datetime.timedelta(seconds=math.ceil(left_s))
            line += f", about {left} left"

        if self._on_terminal:
            line = line[: max(shutil.get_terminal_size().columns - 1, 1)]
            self._write("\r" + line.ljust(self._width))
            self._width = len(line)
            self._line_open = True

            if finished:
                self.close()
        elif pct >= self._next_plain_pct:
            self._write(line + "\n")
            step = _PLAIN_LINE_STEP_PCT
            self._next_plain_pct = (math.floor(pct / step) + 1) * step

    def close(self) -> None:
        """Ends the display, and on a terminal the line, so the next message starts
        on a line of its own."""
        self._enabled = False

        if self._line_open:
            self._line_open = False
            self._write("\n")

    def _write(self, text: str) -> None:
        try:
            self._stream.write(text)
            self._stream.flush()
        except (AttributeError, OSError, ValueError):
            self._enabled = False


def _is_terminal(stream: TextIO) -> bool:
    try:
        return stream.isatty()
    except (AttributeError, ValueError):
        return False
