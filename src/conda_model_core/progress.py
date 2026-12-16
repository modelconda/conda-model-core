"""One live status line on stderr: spinner, model name, phase, a ``▰▱`` bar, and dim stats.

    ⠹ tinyllama-1.1b  token 8             ▰▰▰▰▰▰▱▱▱▱  layer 14/22 · 2.2 s/tok · 15s
    ✓ tinyllama-1.1b  22 tokens in 49s · 2.2 s/tok

On a terminal the line is redrawn in place (``\\r`` + erase-line), with a daemon spinner thread that
keeps it moving through phases that report nothing (imports, a long layer). Off a terminal nothing
is drawn; only ``finish`` summaries and ``note`` messages print. Colour is used only on a terminal,
and never when ``NO_COLOR`` is set or ``TERM=dumb``.

Stdlib only. Used by the runtime's front ends (download and verify lines), by ``decide`` on
llama.cpp (``dispatch._run_llamacpp_decision``), and imported by engine adapters in the environment
(``conda_model_airllm``, ``conda_model_diffusers``), so every line looks the same.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
CHECK = "✓"
LABEL_WIDTH = 20
BAR_WIDTH = 10
TICK_SECONDS = 0.1
ERASE_LINE = "\r\x1b[2K"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_CYAN = "\x1b[36m"
_GREEN = "\x1b[32m"
_RESET = "\x1b[0m"
_MB = 1024 * 1024
_GB = 1024 * _MB


def fmt_elapsed(seconds):
    """``15s`` under a minute, ``2m05s`` from a minute up."""
    whole = max(int(seconds), 0)
    if whole < 60:
        return f"{whole}s"
    return f"{whole // 60}m{whole % 60:02d}s"


def fmt_sizes(done, total):
    """``done/total`` on the scale of ``total``: ``1.1/2.2 GB`` or ``12/300 MB``."""
    if total >= _GB:
        return f"{done / _GB:.1f}/{total / _GB:.1f} GB"
    return f"{done / _MB:.0f}/{total / _MB:.0f} MB"


def ensure_reporter(
    model: str, *, enabled: bool
) -> tuple[StatusLine, Callable[[str, int, int], None]]:
    """A status line plus its ``verifying(filename, done, total)`` callback for ``ensure_weights``.

    Shared by both front ends (``conda model fetch`` and ``cm fetch``) so the ``verifying weights``
    progress rendering cannot drift between them.
    """
    line = StatusLine(model, sys.stderr, enabled=enabled)

    def verifying(_filename: str, done: int, total: int) -> None:
        line.set(
            "verifying weights", done=done, total=total, detail=fmt_sizes(done, total)
        )

    return line, verifying


def bar(done, total, width=BAR_WIDTH):
    """A ``width``-cell ``▰▱`` bar; full only once ``done`` reaches ``total``."""
    fraction = min(max(done / total, 0.0), 1.0) if total > 0 else 0.0
    filled = int(fraction * width)
    return "▰" * filled + "▱" * (width - filled)


def _enable_replacement(stream):
    # The line uses non-ASCII glyphs; a stream that cannot encode them substitutes '?' rather than
    # raising mid-run.
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="replace")


class StatusLine:
    """The single owner of one stderr status line (see the module docstring)."""

    def __init__(self, name, stream=None, enabled=True):
        self.stream = sys.stderr if stream is None else stream
        self.name = name
        self.enabled = enabled
        isatty = getattr(self.stream, "isatty", None)
        self.live = bool(enabled and callable(isatty) and isatty())
        self.color = (
            self.live
            and not os.environ.get("NO_COLOR")
            and os.environ.get("TERM") != "dumb"
        )
        if enabled:
            _enable_replacement(self.stream)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._label = None
        self._done = None
        self._total = None
        self._detail = ""
        self._since = None
        self._drawn_at = 0.0
        self._visible = False

    # --- state ------------------------------------------------------------------------------

    def set(self, label, *, done=None, total=None, detail="", since=None, force=False):
        """Show ``label``, with a bar when ``total`` is known and ``detail`` after it.

        ``since`` (a ``time.monotonic()`` value) appends the elapsed time, re-evaluated on every
        redraw so it keeps ticking under the spinner thread. Redraws are throttled to 10 Hz unless
        ``force`` is set.
        """
        with self._lock:
            self._label = label
            self._done = done
            self._total = total
            self._detail = detail
            self._since = since
            self._draw(force)

    def start(self):
        """Start the spinner thread (terminal only)."""
        if not self.live or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._tick, name="status-line", daemon=True
        )
        self._thread.start()

    def stop(self):
        """Stop the spinner thread; the line stays on screen."""
        thread = self._thread
        if thread is None:
            return
        self._stop.set()
        if thread is not threading.current_thread():
            thread.join()
        self._thread = None

    def note(self, message):
        """Print ``message`` on its own line above the live line (always, even off a terminal)."""
        with self._lock:
            if self._visible:
                self.stream.write(ERASE_LINE)
                self._visible = False
            self.stream.write(message + "\n")
            self.stream.flush()
            self._draw(True)

    def finish(self, text):
        """Replace the live line with a persistent ``✓ <name>  <text>`` summary."""
        self.stop()
        with self._lock:
            self._label = None
            if not self.enabled:
                return
            if self._visible:
                self.stream.write(ERASE_LINE)
                self._visible = False
            if self.color:
                head = f"{_GREEN}{CHECK}{_RESET} {_BOLD}{self.name}{_RESET}"
            else:
                head = f"{CHECK} {self.name}"
            self.stream.write(f"{head}  {text}\n")
            self.stream.flush()

    def clear(self):
        """Erase the live line without a summary (before an error, or a hand-off)."""
        self.stop()
        with self._lock:
            self._label = None
            if self._visible:
                self.stream.write(ERASE_LINE)
                self.stream.flush()
                self._visible = False

    # --- rendering --------------------------------------------------------------------------

    def render(self, width, now=None):
        """The line's text (without the leading erase), truncated to ``width - 1`` columns."""
        now = time.monotonic() if now is None else now
        spinner = SPINNER[int(now / TICK_SECONDS) % len(SPINNER)]
        label = (self._label + " ").ljust(LABEL_WIDTH)
        detail = self._detail
        if self._since is not None:
            elapsed = fmt_elapsed(now - self._since)
            detail = f"{detail} · {elapsed}" if detail else elapsed
        segments = [
            (spinner, _CYAN),
            (" ", ""),
            (self.name, _BOLD),
            ("  ", ""),
            (label, ""),
        ]
        if self._total:
            segments.append((bar(self._done or 0, self._total), _CYAN))
            if detail:
                segments.append(("  ", ""))
        if detail:
            segments.append((detail, _DIM))
        room = max(width - 1, 10)
        parts = []
        for text, style in segments:
            if room <= 0:
                break
            text = text[:room]
            room -= len(text)
            parts.append(f"{style}{text}{_RESET}" if self.color and style else text)
        return "".join(parts).rstrip()

    def _width(self):
        try:
            columns = os.get_terminal_size(self.stream.fileno()).columns
        except (AttributeError, ValueError, OSError):
            columns = 0  # not a real terminal fd (or a fake stream in tests)
        if columns > 0:
            return columns
        # A pty that never had its size set reports 0 columns; use $COLUMNS or 80.
        return shutil.get_terminal_size((80, 20)).columns or 80

    def _draw(self, force):
        if not self.live or self._label is None:
            return
        now = time.monotonic()
        if not force and now - self._drawn_at < TICK_SECONDS:
            return
        self._drawn_at = now
        self.stream.write(ERASE_LINE + self.render(self._width(), now))
        self.stream.flush()
        self._visible = True

    def _tick(self):
        while not self._stop.wait(TICK_SECONDS):
            with self._lock:
                self._draw(True)
