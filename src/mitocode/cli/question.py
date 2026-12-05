"""The interactive question panel for the MitoCode command line interface.

``AskUserQuestion`` is answered inside a turn, on a terminal the model does not
own.  This module turns a batch of :class:`~mitocode.core.tool.builtin.question.Question`
values into an arrow-key panel, one question at a time, and hands the answers
back to the tool layer.

Why a real ``prompt_toolkit`` ``Application`` instead of ``ui.ask()`` with a
typed line: the answer is a *choice from a list*, and asking the user to type
an option number is both slower and ambiguous -- entering free text is
indistinguishable from choosing ``Other``.  An ``Application`` with
``full_screen=False`` draws the panel where the prompt line would be, handles
arrow keys and digits, and erases itself on exit, so the surrounding output is
untouched.  The panel text itself is produced by the pure
:func:`panel_lines`, which keeps rendering testable without a terminal.

Why cancellation is a returned value rather than an exception: three keys
(``Esc``, ``Ctrl+C``, ``Ctrl+D``) cancel the batch, and the tool layer already
has a sentence for "the user declined".  An exception would abort the turn,
which is exactly what asking a question must never do.  The dialog catches
nothing; it sets ``None`` and exits normally, and the asker maps that to
``None`` for the tool.

Why two gates before a panel opens: :attr:`CliQuestionAsker` holds one lock so
two sub-agents asking concurrently queue instead of stacking panels, and it
checks ``ui.prompt_active`` both before and after acquiring that lock.  The
flag is what stops a background question from stealing the main input line:
``CliUI.ask`` sets it before its first ``await``, so there is no yield point
between seeing the flag and opening the panel.  Re-checking inside the lock
catches the case where the user started typing while the batch was queued.

Why a third, shared flag: ``prompt_active`` only covers line prompts; the
``Application`` behind this panel never sets it, so an approval or the REPL
could open a second input surface over a live question panel.  The asker now
claims ``ui.terminal_busy`` for the whole batch, the approver refuses a request
while it is held, and ``CliUI.read_prompt`` waits for it to be released.  The
claim is released in a ``finally`` so no cancellation path can strand it.
"""

from __future__ import annotations

# Ellipsis bodies are required by typing and flagged by pylint below; keep both.
# The dialog mirrors prompt_toolkit's own ``input``/``output`` argument names.
# pylint: disable=unnecessary-ellipsis,redefined-builtin

import asyncio
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Tuple

from prompt_toolkit.application import Application
from prompt_toolkit.input import Input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import Output

from mitocode.core.tool.builtin.question import Question

CURSOR_MARK = "❯"
"""Marker drawn at the left of the row the cursor is on."""

OTHER_LABEL = "Other"
"""Label of the always-present free-text row."""

OTHER_DESCRIPTION = "type your own answer"
"""Description of the free-text row; never supplied by the model."""

_SINGLE_HINT = "  ↑/↓ move · Enter select · 1-9 pick · Esc cancel\n"
"""Key hint closing a single-select panel."""

_MULTI_HINT = "  ↑/↓ move · Space toggle · Enter confirm · 1-9 toggle · Esc cancel\n"
"""Key hint closing a multi-select panel."""

CANCELLED_NOTICE = "Question cancelled"
"""Notice printed when a batch ends without answers."""

TYPING_NOTICE = "Question cancelled · you are typing · ask again after this turn"
"""Notice printed when a batch arrives while the main prompt is active."""

TERMINAL_BUSY_NOTICE = "Question cancelled · another prompt is open · ask again later"
"""Notice printed when a batch cannot claim the terminal from another surface."""


@dataclass(frozen=True)
class Draft:
    """What the dialog collected before it closed.

    Attributes:
        labels: Labels of the chosen options, in display order.  Empty when the
            user skipped the question.  In a multi-select question this may
            hold checked options together with :attr:`other` being true.
        other: Whether the user chose the free-text row.  The text itself is
            collected afterwards by the asker, because that happens on the
            regular prompt line rather than inside the panel.  Selecting it
            does not discard :attr:`labels`; the asker joins both.
    """

    labels: Tuple[str, ...] = ()
    other: bool = False


def panel_lines(
    question: Question,
    *,
    index: int,
    total: int,
    cursor: int = 0,
    chosen: Sequence[int] = (),
) -> List[Tuple[str, str]]:
    """Render one question as styled ``(style, text)`` fragments.

    The fragments are plain style strings rather than a ``Style`` object:
    theming is a later concern, and the renderer only needs to know which row
    is focused.  Every line ends in ``\\n`` -- ``FormattedTextControl`` joins
    fragments verbatim, and a trailing newline keeps each line in its own row.

    Args:
        question: The question to render.
        index: One-based position of this question in the batch.
        total: Number of questions in the batch.
        cursor: Row the cursor is on, ``0 .. len(question.options)``; the last
            index is the free-text row.
        chosen: Indices of the rows checked in a multi-select question.  The
            free-text row may be checked too.

    Returns:
        The title, question text, option rows -- the free-text row always last
        -- and the key hint, all as ``(style, text)`` fragments joined by
        ``\\n`` at the end of each line.
    """
    fragments: List[Tuple[str, str]] = []

    title = f"Question {index}/{total}"
    if question.header:
        title = f"{title} · {question.header}"
    fragments.append(("bold", f"{title}\n"))
    fragments.append(("", f"{question.question}\n"))
    fragments.append(("", "\n"))
    fragments.extend(_option_rows(question, cursor=cursor, chosen=chosen))
    fragments.append(("", "\n"))
    hint = _MULTI_HINT if question.multi_select else _SINGLE_HINT
    fragments.append(("fg:ansibrightblack", hint))
    return fragments


def _option_rows(
    question: Question,
    *,
    cursor: int,
    chosen: Sequence[int],
) -> List[Tuple[str, str]]:
    """Render the numbered option rows, free-text row last.

    Kept apart from :func:`panel_lines` so the title, body and hint -- which
    do not vary per row -- stay readable in one place, and the per-row style
    arithmetic stays in this one.

    Args:
        question: The question whose options are rendered.
        cursor: Row the cursor is on; ``len(question.options)`` is the
            free-text row.
        chosen: Indices checked in a multi-select question.

    Returns:
        One fragment per row, each ending in ``\\n``.
    """
    other_index = len(question.options)
    rows: List[Tuple[str, str]] = []
    for number in range(other_index + 1):
        is_other = number == other_index
        label = OTHER_LABEL if is_other else question.options[number].label
        description = (
            OTHER_DESCRIPTION if is_other else question.options[number].description
        )
        is_cursor = number == cursor
        row_style = "fg:ansicyan bold" if is_cursor else ""

        prefix = f"  {CURSOR_MARK} " if is_cursor else "    "
        if question.multi_select:
            prefix += "◉ " if number in chosen else "○ "
        rows.append((row_style, prefix))
        rows.append((row_style, f"{number + 1}. {label}"))
        if description:
            rows.append(("fg:ansibrightblack", f" — {description}"))
        rows.append(("", "\n"))
    return rows


class QuestionDialog:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """One question rendered as an arrow-key panel.

    The dialog owns only the interaction: it starts with the cursor on the
    first row and no check marks, lets the key bindings move that state, and
    closes on confirm or cancel.  Turning the resulting :class:`Draft` into an
    answer string -- including the free-text follow-up -- is the asker's job,
    so this class never touches the prompt line.

    The attribute count is the dialog's whole state -- cursor, check marks,
    result, terminal and key map -- and ``run`` is its only public method by
    design: it is a one-shot command object, not a service.

    Attributes:
        question: The question being asked.
        index: One-based position in the batch, shown in the title.
        total: Number of questions in the batch, shown in the title.
    """

    def __init__(
        self,
        question: Question,
        index: int,
        total: int,
        *,
        input: Optional[Input] = None,
        output: Optional[Output] = None,
    ) -> None:
        """Initialise the dialog on its first row.

        Args:
            question: The question to ask.
            index: One-based position of this question in the batch.
            total: Number of questions in the batch.
            input: Input to drive the panel; defaults to the current
                application session, which is how tests inject a pipe.
            output: Output to draw to; defaults to the current session, which
                is how tests inject a ``DummyOutput``.
        """
        self.question = question
        self.index = index
        self.total = total
        self._cursor = 0
        self._chosen: List[int] = []
        self._draft: Optional[Draft] = None
        self._input = input
        self._output = output
        self._bindings = self._build_bindings()

    async def run(self) -> Optional[Draft]:
        """Show the panel and wait for the user to close it.

        The application erases its own drawing on exit because it is not
        full-screen, so the surrounding output is left as it was.  Cancelling
        is a normal exit with ``_draft`` left as ``None``.

        Returns:
            The chosen draft, or ``None`` when the user cancelled the batch.
        """
        app = Application(
            layout=Layout(
                Window(
                    FormattedTextControl(self._fragments, show_cursor=False),
                    wrap_lines=True,
                )
            ),
            key_bindings=self._bindings,
            input=self._input,
            output=self._output,
            full_screen=False,
            mouse_support=False,
        )
        await app.run_async()
        return self._draft

    def _fragments(self) -> List[Tuple[str, str]]:
        """Render the panel for the current cursor and check marks.

        Returns:
            The current ``(style, text)`` fragments.  Rebuilt on every draw,
            because cursor position and selection are state, not a cache.
        """
        return panel_lines(
            self.question,
            index=self.index,
            total=self.total,
            cursor=self._cursor,
            chosen=tuple(self._chosen),
        )

    def _build_bindings(self) -> KeyBindings:
        """Create the key map for the panel.

        The digit handlers take the digit as a default argument.  Registering
        them in a loop without binding the current value would leave every
        handler reading the loop's final value -- all nine keys would pick
        option nine.

        Returns:
            Bindings for arrows, Space, Enter, the digits and the three
            cancellation keys.
        """
        bindings = KeyBindings()

        @bindings.add("up")
        def _up(_event) -> None:
            """Move the cursor one row up, stopping at the first row."""
            self._move(-1)

        @bindings.add("down")
        def _down(_event) -> None:
            """Move the cursor one row down, stopping at the last row."""
            self._move(1)

        @bindings.add(" ")
        def _space(_event) -> None:
            """Toggle the cursor row in a multi-select question."""
            if self.question.multi_select:
                self._toggle(self._cursor)

        @bindings.add("enter")
        def _enter(event) -> None:
            """Confirm the cursor row, or the check marks in a multi-select."""
            if self.question.multi_select:
                self._confirm_multi(event)
            else:
                self._confirm_single(self._cursor, event)

        @bindings.add("escape")
        @bindings.add("c-c")
        @bindings.add("c-d")
        def _cancel(event) -> None:
            """Cancel the whole batch and close the panel."""
            self._draft = None
            event.app.exit()

        for digit in "123456789":

            @bindings.add(digit)
            def _pick(event, _digit=int(digit)) -> None:
                """Select a row by its number, ignoring out-of-range digits."""
                target = _digit - 1
                if target > len(self.question.options):
                    return
                self._cursor = target
                if self.question.multi_select:
                    self._toggle(target)
                else:
                    self._confirm_single(target, event)

        return bindings

    def _move(self, delta: int) -> None:
        """Move the cursor by *delta*, clamped to the rows that exist.

        Args:
            delta: ``-1`` for up, ``1`` for down.  The cursor never wraps.
        """
        last = len(self.question.options)
        self._cursor = max(0, min(last, self._cursor + delta))

    def _toggle(self, index: int) -> None:
        """Toggle the check mark on *index*.

        Args:
            index: Row to toggle; the free-text row has an index too.
        """
        if index in self._chosen:
            self._chosen.remove(index)
        else:
            self._chosen.append(index)

    def _confirm_single(self, index: int, event) -> None:
        """Record one chosen row and close the panel.

        Args:
            index: The row under the cursor when Enter or a digit was pressed.
            event: Key event whose application should exit.
        """
        if index == len(self.question.options):
            self._draft = Draft(other=True)
        else:
            self._draft = Draft(labels=(self.question.options[index].label,))
        event.app.exit()

    def _confirm_multi(self, event) -> None:
        """Record every checked row and close the panel.

        The free-text row is reported through ``other`` rather than mixed into
        ``labels``; Enter with nothing checked produces an empty draft, which
        the asker turns into a skip.

        Args:
            event: Key event whose application should exit.
        """
        other_index = len(self.question.options)
        labels = tuple(
            self.question.options[index].label
            for index in sorted(self._chosen)
            if index != other_index
        )
        self._draft = Draft(labels=labels, other=other_index in self._chosen)
        event.app.exit()


class QuestionUI(Protocol):
    """The duck-typed slice of :class:`mitocode.cli.ui.CliUI` used here.

    Structural, like :class:`mitocode.cli.approval.ApprovalUI`: any object
    with these attributes works, which is what lets tests inject a fake
    instead of a terminal. Not ``runtime_checkable`` -- nothing needs to test
    for it, and a promise of attribute presence would be weaker than the type
    checker's signature check.
    """

    prompt_active: bool
    """Whether the main REPL prompt is currently asking for input."""

    terminal_busy: bool
    """Whether another input surface currently owns the terminal."""

    def claim_terminal(self) -> bool:
        """Try to take exclusive ownership of the terminal."""
        ...

    def release_terminal(self) -> None:
        """Give up terminal ownership."""
        ...

    async def ask(self, message: str) -> str:
        """Ask the user one line of input.

        Args:
            message: Prompt shown above the input line.

        Returns:
            The submitted answer.

        Raises:
            KeyboardInterrupt: The user pressed Ctrl+C.
            EOFError: The user pressed Ctrl+D.
        """
        ...

    def pause_live(self) -> None:
        """Stop the transient spinner so the panel is not overwritten."""
        ...

    def resume_live(self) -> None:
        """Restart the spinner paused by :meth:`pause_live`."""
        ...

    def note(self, text: str) -> None:
        """Print one muted informational line.

        Args:
            text: Message shown to the user.
        """
        ...


def format_other_prompt(question: Question) -> str:
    """Render the free-text follow-up for *question*.

    The question is repeated because the panel that preceded it has already
    been erased; without it the input line would ask for an answer to nothing.

    Args:
        question: The question whose ``Other`` row was chosen.

    Returns:
        A two-line prompt ending in the input marker.
    """
    return f"{question.question}\n  Your answer (empty to skip): "


class CliQuestionAsker:  # pylint: disable=too-few-public-methods
    """Ask a batch of questions through one panel per question.

    One instance lives for the whole process and is installed in
    ``ToolContext.asker``. It is shared by the main agent and every background
    sub-agent, so every batch funnels through one lock and re-reads the
    typing flag after acquiring it.  ``ask`` is the one method the
    :class:`~mitocode.core.tool.builtin.question.QuestionAsker` protocol
    requires; everything else is internal.

    Attributes:
        ui: The prompt and notice surface, typically a
            :class:`mitocode.cli.ui.CliUI`.
        dialog_factory: Callable building one dialog per question. Defaults to
            :class:`QuestionDialog`; tests pass a scripted stand-in.
    """

    def __init__(self, ui: QuestionUI, *, dialog_factory=QuestionDialog) -> None:
        """Initialise the asker.

        Args:
            ui: Prompt and notice surface used for dialogs.
            dialog_factory: Builds a dialog from ``(question, index, total)``.
                The test seam; production never passes it.
        """
        self.ui = ui
        self.dialog_factory = dialog_factory
        self._lock = asyncio.Lock()

    async def ask(self, questions: Sequence[Question]) -> Optional[Sequence[str]]:
        """Ask *questions* one at a time and return one answer per question.

        A batch that arrives while the main prompt is active is declined with
        a note rather than stealing the input line, and the flag is checked
        again after the lock is acquired because the user may have started
        typing while this batch was queued.

        Args:
            questions: The questions to ask, in submission order.

        Returns:
            One answer string per question, in the same order, or ``None``
            when the batch was cancelled. A cancelled batch -- including an
            interrupt -- is a value, never an exception: a question must not
            be able to abort the turn.
        """
        if self.ui.prompt_active:
            self.ui.note(TYPING_NOTICE)
            return None

        async with self._lock:
            if self.ui.prompt_active:
                self.ui.note(TYPING_NOTICE)
                return None
            return await self._ask_with_lock_held(questions)

    async def _ask_with_lock_held(
        self, questions: Sequence[Question]
    ) -> Optional[Sequence[str]]:
        """Run the batch while owning the terminal.

        The terminal is claimed before the first panel and released in a
        ``finally``, so a cancel or interrupt cannot leave a later approval or
        the REPL prompt stacked on a surviving panel. The claim covers the
        whole batch, including the free-text ``Other`` follow-up, so ownership
        is released exactly once here and never by a nested surface.

        The spinner is paused around the same span and resumed in the same
        ``finally``, so neither a cancel nor an interrupt can leave the turn
        without its progress display.

        Args:
            questions: The questions to ask, in submission order.

        Returns:
            One answer per question, or ``None`` when the batch was cancelled
            or another surface already owns the terminal.
        """
        if not self.ui.claim_terminal():
            self.ui.note(TERMINAL_BUSY_NOTICE)
            return None
        self.ui.pause_live()
        try:
            try:
                return await self._ask_each(questions)
            except (KeyboardInterrupt, EOFError):
                self.ui.note(CANCELLED_NOTICE)
                return None
        finally:
            self.ui.resume_live()
            self.ui.release_terminal()

    async def _ask_each(self, questions: Sequence[Question]) -> Optional[List[str]]:
        """Show the dialogs and collect one answer per question.

        Args:
            questions: The questions to ask, in submission order.

        Returns:
            The answers collected before the batch ended, or ``None`` when a
            dialog was cancelled.
        """
        answers: List[str] = []
        total = len(questions)
        for index, question in enumerate(questions, start=1):
            dialog = self.dialog_factory(question, index, total)
            draft = await dialog.run()
            if draft is None:
                self.ui.note(CANCELLED_NOTICE)
                return None
            answers.append(await self._answer_for(question, draft))
        return answers

    async def _answer_for(self, question: Question, draft: Draft) -> str:
        """Turn one draft into the answer string the tool receives.

        Args:
            question: The question the draft belongs to.
            draft: What the user chose in the panel.

        Returns:
            The labels joined by ``", "``, with non-blank ``Other`` text
            appended, or ``""`` when the question was skipped.
        """
        parts = list(draft.labels)
        if draft.other:
            text = await self.ui.ask(format_other_prompt(question))
            if text.strip():
                parts.append(text)
        return ", ".join(parts)


__all__ = [
    "CANCELLED_NOTICE",
    "CURSOR_MARK",
    "CliQuestionAsker",
    "Draft",
    "OTHER_DESCRIPTION",
    "OTHER_LABEL",
    "QuestionDialog",
    "QuestionUI",
    "TERMINAL_BUSY_NOTICE",
    "TYPING_NOTICE",
    "format_other_prompt",
    "panel_lines",
]
