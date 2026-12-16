"""Questions for interactive commands.

In a terminal these are arrow-key menus. Anywhere else (a pipe, a script, a
``dumb`` terminal) each falls back to a typed answer, so every flow can still be
driven by lines on stdin. ``questionary`` is imported only when a menu is shown:
every ``thirdeye`` command loads this module.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Collection, Sequence
from typing import Any, NamedTuple, TypeVar

import click

T = TypeVar("T")

# Long lists, such as someone's Logfire projects, can be filtered by typing.
_FILTER_ABOVE = 10
_NO_DEFAULT = object()


class Option(NamedTuple):
    value: Any
    label: str
    hint: str = ""

    @property
    def full_label(self) -> str:
        return f"{self.label} ({self.hint})" if self.hint else self.label


def _has_menus() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"


def gap() -> None:
    """A blank line between typed questions. Menus collapse, so they need none."""
    if not _has_menus():
        click.echo()


def _style() -> Any:
    import questionary

    return questionary.Style(
        [
            ("qmark", "fg:ansimagenta bold"),
            ("question", "bold"),
            ("answer", "fg:ansimagenta"),
            ("pointer", "fg:ansimagenta bold"),
            ("highlighted", "fg:ansimagenta bold"),
            ("selected", "fg:ansimagenta noreverse"),
            ("instruction", "fg:ansibrightblack"),
        ]
    )


def _choices(options: Sequence[Option], checked: Collection[Any] = ()) -> list[Any]:
    import questionary

    return [
        questionary.Choice(
            title=option.full_label,
            value=index,
            checked=option.value in checked,
        )
        for index, option in enumerate(options)
    ]


def select(question: str, options: Sequence[Option], *, default: Any = _NO_DEFAULT) -> Any:
    """One of ``options``. ``default`` is the value Enter picks."""
    preset = next((i for i, option in enumerate(options) if option.value == default), None)
    if not _has_menus():
        return _typed_select(question, options, preset)
    import questionary

    long = len(options) > _FILTER_ABOVE
    index = questionary.select(
        question,
        _choices(options),
        default=preset,
        style=_style(),
        use_search_filter=long,
        use_jk_keys=not long,
    ).unsafe_ask()
    return options[index].value


def _typed_select(question: str, options: Sequence[Option], preset: int | None) -> Any:
    click.echo(f"{question} Please select one:")
    for number, option in enumerate(options, start=1):
        click.echo(f"{number}. {option.full_label}")
    numbers = [str(number) for number in range(1, len(options) + 1)]
    default = None if preset is None else numbers[preset]
    prompt = f"Selected option [{'/'.join(numbers)}]" + (f" ({default})" if default else "")
    while True:
        raw = str(click.prompt(prompt, default=default, show_default=False)).strip()
        if raw in numbers:
            click.echo()
            return options[int(raw) - 1].value
        click.echo("Please select one of the available options")


def checkbox(
    question: str,
    options: Sequence[Option],
    *,
    checked: Collection[Any] = (),
    required: bool = False,
) -> list[Any]:
    """Any number of ``options``, in order. ``checked`` are selected to begin with."""
    if not _has_menus():
        return _typed_checkbox(question, options, checked, required)
    import questionary

    indexes = questionary.checkbox(
        question,
        _choices(options, checked),
        style=_style(),
        instruction="(space to select, a for all, enter to confirm)",
        validate=lambda chosen: bool(chosen) or not required or "Select at least one with space",
    ).unsafe_ask()
    return [options[index].value for index in indexes]


def _typed_checkbox(
    question: str, options: Sequence[Option], checked: Collection[Any], required: bool
) -> list[Any]:
    for number, option in enumerate(options, start=1):
        click.echo(f"  {number}. {option.full_label}")
    numbers = [str(i) for i, option in enumerate(options, start=1) if option.value in checked]
    default = "all" if len(numbers) == len(options) else ",".join(numbers) or "none"
    by_token = {str(number): option.value for number, option in enumerate(options, start=1)}
    while True:
        raw = click.prompt(question, default=default).strip().lower()
        if raw == "all":
            return [option.value for option in options]
        if raw in {"", "none"}:
            if not required:
                return []
            click.echo("  Select at least one.")
            continue
        tokens = [part.strip() for part in raw.split(",")]
        invalid = [token for token in tokens if token not in by_token]
        if not invalid:
            return list(dict.fromkeys(by_token[token] for token in tokens))
        click.echo(
            f"  Invalid selection: {', '.join(invalid)}. "
            "Enter comma-separated numbers, all, or none."
        )


def _error(check: Callable[[str], Any], value: str) -> str | None:
    try:
        check(value)
    except click.BadParameter as exc:
        return exc.message
    return None


def text(question: str, check: Callable[[str], T], *, default: str = "") -> T:
    """Free text that ``check`` accepts. It returns the result, or raises ``BadParameter``.

    ``default`` is shown beside the question rather than filled in, so pasting
    an answer never means clearing one first.
    """
    if _has_menus():
        import questionary

        answer = questionary.text(
            question,
            instruction=f"({default})" if default else None,
            validate=lambda value: _error(check, value or default) or True,
            validate_while_typing=False,
            style=_style(),
        ).unsafe_ask()
        return check(answer or default)
    question = question.removesuffix(":")
    shown = f"{question} ({default})" if default else question
    while True:
        answer = str(click.prompt(shown, default=default, show_default=False))
        problem = _error(check, answer)
        if problem is None:
            return check(answer)
        click.echo(f"Invalid value: {problem}")


def secret(question: str, check: Callable[[str], T]) -> T:
    """Like :func:`text`, without showing the answer."""
    if _has_menus():
        import questionary

        answer = questionary.password(
            question,
            validate=lambda value: _error(check, value) or True,
            validate_while_typing=False,
            style=_style(),
        ).unsafe_ask()
        return check(answer)
    while True:
        answer = click.prompt(
            f"{question.removesuffix(':')} (hidden)",
            default="",
            show_default=False,
            hide_input=True,
        )
        problem = _error(check, answer)
        if problem is None:
            return check(answer)
        click.echo(f"Invalid value: {problem}")


def confirm(question: str, *, default: bool) -> bool:
    if not _has_menus():
        return click.confirm(question, default=default)
    import questionary

    return bool(questionary.confirm(question, default=default, style=_style()).unsafe_ask())


def required(value: str) -> str:
    """A ``check`` for an answer that can be anything but empty."""
    if not value.strip():
        raise click.BadParameter("a value is required")
    return value.strip()
