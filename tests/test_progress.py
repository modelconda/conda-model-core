"""The shared stderr status line (``conda_model_runtime.progress``)."""

from __future__ import annotations

import io
import re
import time

import pytest
from conda_model_runtime import progress
from conda_model_runtime.progress import ERASE_LINE, StatusLine

_ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")


class _Terminal(io.StringIO):
    """A text stream that claims to be a terminal."""

    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _plain_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "120")


def _frames(text: str) -> list[str]:
    return [frame for frame in text.split(ERASE_LINE) if frame]


# --- helpers ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "0s"), (15.9, "15s"), (59, "59s"), (60, "1m00s"), (125, "2m05s"), (-3, "0s")],
)
def test_fmt_elapsed(seconds, text):
    assert progress.fmt_elapsed(seconds) == text


def test_fmt_sizes_use_the_scale_of_the_total():
    gb = 1024**3
    assert progress.fmt_sizes(int(1.1 * gb), int(2.2 * gb)) == "1.1/2.2 GB"
    assert progress.fmt_sizes(12 * 1024**2, 300 * 1024**2) == "12/300 MB"


@pytest.mark.parametrize(
    ("done", "total", "expected"),
    [
        (0, 10, "▱" * 10),
        (5, 10, "▰" * 5 + "▱" * 5),
        (9.99, 10, "▰" * 9 + "▱"),
        (10, 10, "▰" * 10),
        (12, 10, "▰" * 10),
        (3, 0, "▱" * 10),
    ],
)
def test_bar(done, total, expected):
    assert progress.bar(done, total) == expected


# --- rendering -------------------------------------------------------------------------------------


def _line(**kwargs) -> tuple[StatusLine, _Terminal]:
    stream = _Terminal()
    return StatusLine("tiny", stream, **kwargs), stream


def test_labels_are_padded_so_bars_line_up(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    line, _ = _line()
    rendered = []
    for label in ("verifying weights", "token 8"):
        line.set(label, done=5, total=10, detail="x")
        rendered.append(line.render(120, now=0.0))

    assert rendered[0] == "⠋ tiny  verifying weights   ▰▰▰▰▰▱▱▱▱▱  x"
    assert rendered[1] == "⠋ tiny  token 8             ▰▰▰▰▰▱▱▱▱▱  x"
    assert {text.index("▰") for text in rendered} == {28}


def test_detail_without_a_bar_and_elapsed_time(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    line, _ = _line()

    line.set("starting AirLLM…", since=10.0)
    assert line.render(120, now=13.5) == "⠴ tiny  starting AirLLM…    3s"
    line.set("token 2", done=1, total=4, detail="layer 1/4", since=0.0)
    assert line.render(120, now=75.0).endswith("▰▰▱▱▱▱▱▱▱▱  layer 1/4 · 1m15s")


def test_a_label_longer_than_its_column_still_gets_a_gap(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    line, _ = _line()
    line.set("waiting for another run…", detail="3s")

    assert line.render(120, now=0.0) == "⠋ tiny  waiting for another run… 3s"


def test_render_truncates_to_the_terminal_width(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    line, _ = _line()
    line.set("token 8", done=3, total=10, detail="layer 3/10 · 2.2 s/tok · 15s")
    full = line.render(1000, now=0.0)

    assert full.endswith("▰▰▰▱▱▱▱▱▱▱  layer 3/10 · 2.2 s/tok · 15s")
    assert line.render(40, now=0.0) == full[:39].rstrip()
    assert line.render(60, now=0.0) == full[:59]


def test_colour_is_used_on_a_terminal():
    line, stream = _line()
    line.set("token 1", done=1, total=2, detail="d")

    assert line.color
    assert _ANSI_STYLE.search(stream.getvalue())
    plain = _ANSI_STYLE.sub("", stream.getvalue())
    assert plain.startswith(ERASE_LINE) and " tiny  token 1 " in plain


@pytest.mark.parametrize(("name", "value"), [("NO_COLOR", "1"), ("TERM", "dumb")])
def test_no_color_and_dumb_terminals_suppress_colour(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    line, stream = _line()
    line.set("token 1", done=1, total=2, detail="d")
    line.finish("done")

    assert line.live and not line.color
    assert "\x1b[" in stream.getvalue()  # still redrawn in place ...
    assert not _ANSI_STYLE.search(stream.getvalue())  # ... but never coloured
    assert stream.getvalue().endswith("✓ tiny  done\n")


def test_redraws_are_throttled_unless_forced():
    line, stream = _line()
    line.set("a", force=True)
    line.set("b")
    line.set("c")
    line.set("d", force=True)

    labels = [
        _ANSI_STYLE.sub("", frame).split()[2] for frame in _frames(stream.getvalue())
    ]
    assert labels == ["a", "d"]


# --- lifecycle -------------------------------------------------------------------------------------


def test_off_a_terminal_only_finish_writes():
    stream = io.StringIO()
    line = StatusLine("tiny", stream)
    line.set("loading model…", since=0.0, force=True)
    line.start()
    line.clear()
    line.set("token 1", done=1, total=2)
    assert stream.getvalue() == ""

    line.finish("2 tokens in 3s")
    assert stream.getvalue() == "✓ tiny  2 tokens in 3s\n"


def test_disabled_line_never_writes_but_notes_still_print():
    line, stream = _line(enabled=False)
    line.set("token 1", force=True)
    line.start()
    line.note("cm: a notice")
    line.finish("2 tokens in 3s")

    assert not line.live
    assert stream.getvalue() == "cm: a notice\n"


def test_finish_replaces_the_live_line_with_a_summary(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    line, stream = _line()
    line.set("token 3", force=True)
    line.finish("3 tokens in 4s · 1.3 s/tok")

    assert stream.getvalue().endswith(
        ERASE_LINE + "✓ tiny  3 tokens in 4s · 1.3 s/tok\n"
    )


def test_clear_erases_without_a_summary_and_is_idempotent():
    line, stream = _line()
    line.set("loading model…", force=True)
    line.clear()
    after = stream.getvalue()
    line.clear()

    assert after.endswith(ERASE_LINE)
    assert stream.getvalue() == after
    assert "✓" not in after


def test_note_clears_prints_and_redraws(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    line, stream = _line()
    line.set("starting AirLLM…", force=True)
    line.note("cm: splitting tiny into per-layer shards")

    text = stream.getvalue()
    before, after = text.split("cm: splitting tiny into per-layer shards\n")
    assert before.endswith(ERASE_LINE)
    assert after.startswith(ERASE_LINE) and "starting AirLLM…" in after


def test_spinner_thread_ticks_and_stops_cleanly():
    line, stream = _line()
    line.set("starting AirLLM…", since=time.monotonic(), force=True)
    line.start()
    line.start()  # idempotent
    deadline = time.monotonic() + 5
    while len(_frames(stream.getvalue())) < 4 and time.monotonic() < deadline:
        time.sleep(0.02)
    thread = line._thread
    line.finish("done")
    frozen = stream.getvalue()
    time.sleep(0.3)

    assert len(_frames(frozen)) >= 4
    assert thread is not None and not thread.is_alive()
    assert stream.getvalue() == frozen  # nothing drawn after finish
    assert frozen.endswith("done\n")
