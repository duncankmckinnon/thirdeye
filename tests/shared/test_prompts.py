from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any

import click
import pytest
from click.testing import CliRunner
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from thirdeye.commands import prompts
from thirdeye.commands.prompts import Option

ENTER, DOWN, SPACE, CTRL_C = "\r", "\x1b[B", " ", "\x03"
FRUIT = [Option("a", "Apple", "red"), Option("b", "Banana"), Option("c", "Cherry")]


def _number(value: str) -> int:
    if not value.isdigit():
        raise click.BadParameter("not a number")
    return int(value)


@pytest.fixture
def press(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Queue keypresses for prompts running as they do in a terminal."""
    monkeypatch.setattr(prompts, "_has_menus", lambda: True)
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        yield lambda *sent: keys.send_text("".join(sent))


def _typed(ask: Callable[[], Any], *answers: str) -> tuple[Any, str]:
    result: list[Any] = []
    command = click.command()(lambda: result.append(ask()))
    run = CliRunner().invoke(command, input="".join(f"{answer}\n" for answer in answers))
    assert run.exit_code == 0, run.output
    return result[0], run.output


class TestMenus:
    def test_select_moves_with_arrows_and_starts_on_the_default(self, press):
        press(DOWN, ENTER)
        assert prompts.select("Pick", FRUIT) == "b"
        press(ENTER)
        assert prompts.select("Pick", FRUIT, default="c") == "c"

    def test_an_option_can_stand_for_none(self, press):
        press(DOWN, ENTER)
        assert prompts.select("Pick", [Option("a", "A"), Option(None, "New")]) is None

    def test_long_lists_filter_as_you_type(self, press):
        options = [Option(n, f"project-{n}") for n in range(30)]
        press("t-27", ENTER)
        assert prompts.select("Pick", options) == 27

    def test_checkbox_toggles_from_what_was_checked(self, press):
        press(SPACE, DOWN, DOWN, SPACE, ENTER)
        assert prompts.checkbox("Pick", FRUIT, checked=["a", "b"]) == ["b", "c"]

    def test_checkbox_can_insist_on_an_answer(self, press):
        press(ENTER, SPACE, ENTER)
        assert prompts.checkbox("Pick", FRUIT, required=True) == ["a"]
        press(ENTER)
        assert prompts.checkbox("Pick", FRUIT) == []

    def test_text_rejects_then_accepts_and_enter_takes_the_default(self, press):
        press("x", ENTER, "\x7f", "12", ENTER)
        assert prompts.text("How many?", _number) == 12
        press(ENTER)
        assert prompts.text("How many?", _number, default="7") == 7

    def test_secret_and_confirm(self, press):
        press("s3cret", ENTER)
        assert prompts.secret("Key:", prompts.required) == "s3cret"
        press("y")
        assert prompts.confirm("Sure?", default=False) is True
        press(ENTER)
        assert prompts.confirm("Sure?", default=False) is False

    def test_ctrl_c_stops_the_command(self, press):
        press(CTRL_C)
        with pytest.raises(KeyboardInterrupt):
            prompts.select("Pick", FRUIT)


class TestTyped:
    def test_select(self):
        answer, output = _typed(lambda: prompts.select("Pick.", FRUIT, default="c"), "9", "")
        assert answer == "c"
        assert "1. Apple (red)" in output and "Selected option [1/2/3] (3):" in output

    def test_checkbox(self):
        def ask() -> Any:
            return prompts.checkbox("Pick", FRUIT, checked=["b"], required=True)

        assert _typed(ask, "")[0] == ["b"]
        assert _typed(ask, "none", "4", "3,1,3")[0] == ["c", "a"]
        assert _typed(ask, "all")[0] == ["a", "b", "c"]

    def test_text_and_secret(self):
        answer, output = _typed(lambda: prompts.text("How many:", _number, default="7"), "x", "8")
        assert answer == 8
        assert "How many (7):" in output and "Invalid value: not a number" in output
        answer, output = _typed(lambda: prompts.secret("Key:", prompts.required), "", "s3cret")
        assert answer == "s3cret" and "s3cret" not in output


def test_menu_library_is_not_loaded_by_the_cli():
    """Every command, and every Codex, Cursor or Pi hook sharing it, would pay for it."""
    code = "import sys, thirdeye.cli; sys.exit('questionary' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
