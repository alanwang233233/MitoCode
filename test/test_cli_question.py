"""Tests for the interactive CLI question panel, dialog and asker.

The panel tests assert on the joined plain text of the rendered fragments, so
they need no terminal.  The dialog tests drive a real prompt_toolkit
``Application`` through a pipe and a ``DummyOutput``, which is the only way to
prove that the key bindings are wired to the state they are supposed to move.
The asker tests inject a fake UI and a scripted dialog factory, following
``test_cli_approval.py``: no test opens a real console.

Three contracts are encoded here rather than left to the integration tests.
Cancellation is a returned ``None``, never an exception, because a question
must not be able to abort a turn.  Only one batch may own the terminal at a
time, so two sub-agents asking at once queue instead of stacking panels.  And
the live spinner is resumed on every path, including an interrupt, so a
cancelled question cannot leave the turn without its progress display.
"""

import asyncio
import os
import sys
from typing import List

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mitocode.cli.question import (  # noqa: E402
    CURSOR_MARK,
    OTHER_DESCRIPTION,
    OTHER_LABEL,
    CliQuestionAsker,
    Draft,
    QuestionDialog,
    format_other_prompt,
    panel_lines,
)
from mitocode.core.tool.builtin.question import Option, Question  # noqa: E402


def _joined(fragments):
    """Join rendered ``(style, text)`` fragments into plain text.

    Args:
        fragments: The fragments returned by :func:`panel_lines`.

    Returns:
        Every fragment's text concatenated, for substring assertions.
    """
    return "".join(text for _, text in fragments)


def _option_lines(fragments):
    """Return the option rows of a panel, excluding title and hint.

    Args:
        fragments: The fragments returned by :func:`panel_lines`.

    Returns:
        The lines between the first (question) and second blank separator.
    """
    lines = _joined(fragments).splitlines()
    blanks = [index for index, line in enumerate(lines) if line == ""]
    return lines[blanks[0] + 1 : blanks[1]]


_QUESTION = Question(
    question="迁移用哪个数据库？",
    options=(
        Option("PostgreSQL", "沿用生产引擎"),
        Option("SQLite", "只在测试里用"),
    ),
    header="数据库",
)


def test_panel_lists_numbered_options():
    """The panel numbers options from one and marks the cursor row."""
    text = _joined(panel_lines(_QUESTION, index=1, total=2))

    assert "Question 1/2 · 数据库" in text
    assert f"  {CURSOR_MARK} 1. PostgreSQL — 沿用生产引擎" in text
    assert "    2. SQLite — 只在测试里用" in text


def test_header_is_omitted_when_empty():
    """An empty header leaves the title as exactly ``Question 1/2``."""
    question = Question(question="Q?", options=(Option("A"), Option("B")))

    title = _joined(panel_lines(question, index=1, total=2)).splitlines()[0]

    assert title == "Question 1/2"


def test_other_row_is_always_last():
    """The free-text row always follows the model's options."""
    options = _option_lines(panel_lines(_QUESTION, index=1, total=2))

    assert len(options) == 3
    assert (
        options[-1]
        == f"    {len(_QUESTION.options) + 1}. {OTHER_LABEL} — {OTHER_DESCRIPTION}"
    )


def test_multi_select_marks_chosen_rows():
    """A multi-select panel marks every row and shows toggle hints."""
    question = Question(
        question="Q?", options=(Option("A"), Option("B")), multi_select=True
    )

    text = _joined(panel_lines(question, index=1, total=1, cursor=2, chosen=(1,)))

    assert "    ◉ 2. B" in text
    assert "    ○ 1. A" in text
    assert "Space toggle" in text


def test_single_select_has_no_marks():
    """A single-select panel has no check marks and says Enter selects."""
    text = _joined(panel_lines(_QUESTION, index=1, total=2))

    assert "◉" not in text
    assert "○" not in text
    assert "Enter select" in text


def test_empty_description_leaves_no_dangling_dash():
    """An option without a description omits the separator entirely."""
    question = Question(question="Q?", options=(Option("A"), Option("B")))

    lines = _joined(panel_lines(question, index=1, total=2)).splitlines()
    row = next(line for line in lines if "1. A" in line)

    assert " —" not in row


async def _run_dialog(question: Question, keys: str) -> object:
    """Drive one dialog with pre-buffered keystrokes, without a terminal.

    The pipe buffers everything sent before ``run_async`` starts, so the keys
    can all be queued at once; a five-second timeout turns a hung binding into
    a test failure instead of a stuck suite.

    Args:
        question: The question the dialog should ask.
        keys: Raw key sequences, e.g. ``"\\x1b[B\\r"`` for down then Enter.

    Returns:
        The dialog's :class:`Draft`, or ``None`` when the user cancelled.
    """
    with create_pipe_input() as pipe:
        pipe.send_text(keys)
        with create_app_session(input=pipe, output=DummyOutput()):
            dialog = QuestionDialog(question, 1, 1)
            return await asyncio.wait_for(dialog.run(), timeout=5)


_THREE = Question(
    question="Pick one?",
    options=(Option("A"), Option("B"), Option("C")),
)

_MULTI = Question(
    question="Pick some?",
    options=(Option("A"), Option("B")),
    multi_select=True,
)


@pytest.mark.asyncio
async def test_down_then_enter_picks_the_second_option():
    """The down arrow moves one row and Enter confirms it."""
    assert await _run_dialog(_THREE, "\x1b[B\r") == Draft(labels=("B",))


@pytest.mark.asyncio
async def test_number_key_picks_that_option():
    """A digit is the shortcut for move-then-confirm in a single select."""
    assert await _run_dialog(_THREE, "2") == Draft(labels=("B",))


@pytest.mark.asyncio
async def test_other_row_reports_other():
    """Three downs reach the free-text row, which reports ``other``."""
    draft = await _run_dialog(_THREE, "\x1b[B\x1b[B\x1b[B\r")

    assert draft == Draft(other=True)
    assert draft.labels == ()


@pytest.mark.asyncio
async def test_space_toggles_two_options_in_multi_select():
    """Space toggles, down moves, space toggles again; Enter confirms both."""
    draft = await _run_dialog(_MULTI, " \x1b[B \r")

    assert draft is not None
    assert draft.labels == ("A", "B")


@pytest.mark.asyncio
async def test_enter_with_nothing_chosen_skips():
    """Confirming a multi-select with no check marks means skip."""
    assert await _run_dialog(_MULTI, "\r") == Draft()


@pytest.mark.asyncio
async def test_escape_declines():
    """Esc cancels the batch and is reported as ``None``."""
    assert await _run_dialog(_THREE, "\x1b") is None


@pytest.mark.asyncio
async def test_ctrl_c_declines():
    """Ctrl+C cancels the batch and is reported as ``None``."""
    assert await _run_dialog(_THREE, "\x03") is None


@pytest.mark.asyncio
async def test_up_at_the_top_stays_put():
    """Up at the first row does not wrap to the free-text row."""
    assert await _run_dialog(_THREE, "\x1b[A\r") == Draft(labels=("A",))


class _FakeUI:
    """Scripted stand-in for :class:`mitocode.cli.ui.CliUI`.

    ``ask`` pops the next scripted answer; an answer that is a
    :class:`BaseException` is raised instead of returned.  ``live`` is a net
    spinner counter -- ``pause_live`` decrements it and ``resume_live``
    increments it, so a balanced pair leaves it at zero.

    Attributes:
        answers: Remaining scripted answers, popped from the front.
        prompt_active: Whether the main prompt is asking for input.
        terminal_busy: Whether some surface owns the terminal.
        claims: Number of successful ``claim_terminal`` calls.
        releases: Number of ``release_terminal`` calls.
        claim_result: Whether ``claim_terminal`` succeeds.
        notes: Everything passed to ``note``, in order.
        messages: Every message passed to ``ask``, in order.
        live: Net spinner state.
        asks: Number of ``ask`` calls.
    """

    def __init__(
        self,
        answers=(),
        *,
        prompt_active: bool = False,
        claim_result: bool = True,
    ) -> None:
        """Store the scripted answers.

        Args:
            answers: Values or exceptions returned/raised in order.
            prompt_active: Initial value of the main-prompt flag.
            claim_result: Whether ``claim_terminal`` succeeds.
        """
        self.answers = list(answers)
        self.prompt_active = prompt_active
        self.terminal_busy = False
        self.claims = 0
        self.releases = 0
        self.claim_result = claim_result
        self.notes: List[str] = []
        self.messages: List[str] = []
        self.live = 0
        self.asks = 0

    def claim_terminal(self) -> bool:
        """Record a claim attempt and return the scripted result."""
        self.claims += 1
        if self.claim_result:
            self.terminal_busy = True
        return self.claim_result

    def release_terminal(self) -> None:
        """Record a release and mark the terminal free."""
        self.releases += 1
        self.terminal_busy = False

    async def ask(self, message: str) -> str:
        """Record *message* and return the next scripted answer.

        Args:
            message: Prompt shown to the user.

        Returns:
            The next scripted answer.

        Raises:
            BaseException: When the scripted answer is an exception instance.
        """
        self.asks += 1
        self.messages.append(message)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def pause_live(self) -> None:
        """Stop the spinner, one step."""
        self.live -= 1

    def resume_live(self) -> None:
        """Restart the spinner, undoing one pause."""
        self.live += 1

    def note(self, text: str) -> None:
        """Record an informational line.

        Args:
            text: Message shown to the user.
        """
        self.notes.append(text)


class _FakeDialog:
    """One scripted dialog; records its constructor arguments on the script."""

    def __init__(self, script: "_DialogScript", question, index, total) -> None:
        """Store the question and its position.

        Args:
            script: The factory that owns the result queue and counters.
            question: The question this dialog would ask.
            index: One-based position in the batch.
            total: Number of questions in the batch.
        """
        self.script = script
        self.question = question
        self.index = index
        self.total = total

    async def run(self):
        """Return the next scripted result, or raise the scripted exception.

        Returns:
            A :class:`Draft` or ``None``.

        Raises:
            BaseException: When the scripted result is an exception instance.
        """
        script = self.script
        script.active += 1
        script.max_active = max(script.max_active, script.active)
        try:
            if script.hook is not None:
                await script.hook(self)
            result = script.results.pop(0)
        finally:
            script.active -= 1
        if isinstance(result, BaseException):
            raise result
        return result


class _DialogScript:
    """Callable dialog factory with a scripted result per construction.

    Attributes:
        results: Remaining results, popped once per dialog.
        hook: Optional coroutine awaited inside ``run``, used to hold a batch
            open so a concurrent one has time to arrive.
        calls: ``(question, index, total)`` for every dialog constructed.
        active: Dialogs currently inside ``run``.
        max_active: Highest ``active`` observed.
    """

    def __init__(self, results, hook=None) -> None:
        """Store the scripted results.

        Args:
            results: Values or exceptions returned/raised in order.
            hook: Optional coroutine called as ``hook(dialog)`` inside ``run``.
        """
        self.results = list(results)
        self.hook = hook
        self.calls = []
        self.active = 0
        self.max_active = 0

    def __call__(self, question, index, total) -> _FakeDialog:
        """Record the construction and hand back a dialog for it.

        Args:
            question: The question to ask.
            index: One-based position in the batch.
            total: Number of questions in the batch.

        Returns:
            A dialog that will consume the next scripted result.
        """
        self.calls.append((question, index, total))
        return _FakeDialog(self, question, index, total)


def _question(text="Pick one?", labels=("A", "B")):
    """Build a question with one option per label.

    Args:
        text: The question text.
        labels: Option labels, in display order.

    Returns:
        A :class:`Question` carrying those options.
    """
    return Question(question=text, options=tuple(Option(label) for label in labels))


@pytest.mark.asyncio
async def test_answers_are_joined_for_multi_select():
    """Multiple checked labels become one comma-separated answer."""
    ui = _FakeUI([])
    script = _DialogScript([Draft(labels=("A", "B"))])

    answers = await CliQuestionAsker(ui, dialog_factory=script).ask([_question()])

    assert answers == ["A, B"]
    assert ui.live == 0


@pytest.mark.asyncio
async def test_other_prompts_for_text():
    """The free-text row asks for one line and returns it verbatim."""
    question = _question()
    ui = _FakeUI(["随便"])
    script = _DialogScript([Draft(other=True)])

    answers = await CliQuestionAsker(ui, dialog_factory=script).ask([question])

    assert answers == ["随便"]
    assert ui.messages == [format_other_prompt(question)]
    assert ui.asks == 1


@pytest.mark.asyncio
async def test_empty_other_skips():
    """An empty free-text answer is a skip, not a cancellation."""
    ui = _FakeUI(["  "])
    script = _DialogScript([Draft(other=True)])

    assert await CliQuestionAsker(ui, dialog_factory=script).ask([_question()]) == [""]


@pytest.mark.asyncio
async def test_multi_select_keeps_checked_labels_when_other_has_text():
    """Checked labels survive when Other also supplies free text."""
    ui = _FakeUI(["我的答案"])
    script = _DialogScript([Draft(labels=("A", "B"), other=True)])

    answers = await CliQuestionAsker(ui, dialog_factory=script).ask([_question()])

    assert answers == ["A, B, 我的答案"]
    assert ui.asks == 1


@pytest.mark.asyncio
async def test_multi_select_keeps_checked_labels_when_other_is_blank():
    """Blank Other text does not discard already-checked labels."""
    ui = _FakeUI(["  "])
    script = _DialogScript([Draft(labels=("A",), other=True)])

    answers = await CliQuestionAsker(ui, dialog_factory=script).ask([_question()])

    assert answers == ["A"]


@pytest.mark.asyncio
async def test_cancelled_dialog_cancels_the_batch():
    """One cancelled dialog stops the batch; later questions are not asked."""
    ui = _FakeUI([])
    script = _DialogScript([None, Draft(labels=("A",))])

    result = await CliQuestionAsker(ui, dialog_factory=script).ask(
        [_question("one?"), _question("two?")]
    )

    assert result is None
    assert len(script.calls) == 1, "the second question must not be asked"
    assert "cancelled" in "\n".join(ui.notes).lower()


@pytest.mark.asyncio
async def test_typing_does_not_steal_the_input_line():
    """A question while the main prompt is active declines without a panel."""
    ui = _FakeUI([], prompt_active=True)
    script = _DialogScript([Draft(labels=("A",))])

    result = await CliQuestionAsker(ui, dialog_factory=script).ask([_question()])

    assert result is None
    assert script.calls == [], "no panel may open over the input line"
    assert ui.notes, "the refusal has to be explained"


@pytest.mark.asyncio
async def test_batch_claims_and_releases_the_terminal():
    """A batch owns the terminal from before the first panel until it closes."""
    ui = _FakeUI([])
    held_during_panel = []

    async def hook(_dialog):
        """Observe ownership while the panel is supposedly open."""
        held_during_panel.append(ui.terminal_busy)

    script = _DialogScript([Draft(labels=("A",))], hook=hook)

    await CliQuestionAsker(ui, dialog_factory=script).ask([_question()])

    assert held_during_panel == [True], "the panel must own the terminal"
    assert ui.claims == 1
    assert ui.releases == 1
    assert ui.terminal_busy is False


@pytest.mark.asyncio
async def test_terminal_is_released_after_a_cancel():
    """An interrupt must not leave the terminal claimed for the REPL."""
    ui = _FakeUI([])
    script = _DialogScript([KeyboardInterrupt()])
    asker = CliQuestionAsker(ui, dialog_factory=script)

    assert await asker.ask([_question()]) is None
    assert ui.releases == 1
    assert ui.terminal_busy is False


@pytest.mark.asyncio
async def test_batch_declined_when_terminal_is_claimed():
    """A batch cannot claim a terminal held by another surface."""
    ui = _FakeUI([], claim_result=False)
    script = _DialogScript([Draft(labels=("A",))])

    result = await CliQuestionAsker(ui, dialog_factory=script).ask([_question()])

    assert result is None
    assert script.calls == [], "no panel may open over another surface"
    assert ui.releases == 0, "a failed claim must not release ownership"
    assert any("prompt" in note for note in ui.notes)


@pytest.mark.asyncio
async def test_each_question_gets_its_own_panel():
    """Questions are shown one at a time, numbered in submission order."""
    script = _DialogScript([Draft(labels=("A",)), Draft(labels=("B",))])

    answers = await CliQuestionAsker(_FakeUI([]), dialog_factory=script).ask(
        [_question("one?"), _question("two?")]
    )

    assert answers == ["A", "B"]
    assert [(index, total) for _, index, total in script.calls] == [(1, 2), (2, 2)]


@pytest.mark.asyncio
async def test_spinner_is_paused_and_always_resumed():
    """The spinner is balanced after both a normal and an interrupted batch."""
    ui = _FakeUI([])
    script = _DialogScript([Draft(labels=("A",)), KeyboardInterrupt()])
    asker = CliQuestionAsker(ui, dialog_factory=script)

    assert await asker.ask([_question()]) == ["A"]
    assert ui.live == 0

    assert await asker.ask([_question()]) is None
    assert ui.live == 0, "an interrupted batch must still resume the spinner"


@pytest.mark.asyncio
async def test_keyboard_interrupt_declines():
    """An interrupt raised outside the dialog still cancels, not aborts."""
    ui = _FakeUI([])
    script = _DialogScript([KeyboardInterrupt()])

    result = await CliQuestionAsker(ui, dialog_factory=script).ask([_question()])

    assert result is None
    assert "cancelled" in "\n".join(ui.notes).lower()


@pytest.mark.asyncio
async def test_two_batches_do_not_overlap():
    """Concurrent batches are serialised by one lock."""
    results: List[str] = []

    async def hook(dialog):
        """Hold the first batch open so the second has to queue."""
        results.append("enter")
        await asyncio.sleep(0.02)
        results.append("exit")

    script = _DialogScript([Draft(labels=("A",)), Draft(labels=("B",))], hook=hook)
    asker = CliQuestionAsker(_FakeUI([]), dialog_factory=script)

    answers = await asyncio.gather(
        asker.ask([_question("one?")]), asker.ask([_question("two?")])
    )

    assert answers == [["A"], ["B"]]
    assert script.max_active == 1, "only one question panel may be open"
    assert results == ["enter", "exit", "enter", "exit"]


@pytest.mark.asyncio
async def test_lock_is_released_after_a_cancel():
    """A cancelled batch must not leave the lock held for the next one."""
    ui = _FakeUI([])
    script = _DialogScript([None, Draft(labels=("A",))])
    asker = CliQuestionAsker(ui, dialog_factory=script)

    assert await asker.ask([_question()]) is None
    assert await asker.ask([_question()]) == ["A"]
    assert len(script.calls) == 2
