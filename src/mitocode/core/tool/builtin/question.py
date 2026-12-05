"""The value objects and the asker seam behind ``AskUserQuestion``.

The tool layer needs two plain data types and one protocol, and nothing
UI-shaped.  A question is what the model asked; an :class:`Option` is one
candidate answer; a :class:`QuestionAsker` is the object that turns the batch
into answer strings.  Keeping all three here -- rather than in the tool or the
CLI -- is what lets the core stay ignorant of terminals: the CLI implements
the protocol, tests script it, and the tool only ever sees ``Question`` values.

Both dataclasses are frozen.  They cross from the tool into another event loop
(the interactive prompt) and back, and a value that cannot be rebound is one
less way for a mid-question mutation to make an answer refer to a question
that no longer exists.  ``options`` is a tuple rather than a list for the same
reason: ``frozen=True`` alone only blocks rebinding the field, and a list's
contents would stay mutable, so the tool would still be handing out something
another party could rewrite.  The tuple makes the whole question actually
immutable.

The protocol is the same shape as :class:`~mitocode.core.tool.builtin.approval.Approver`
on purpose -- both answer one question inside a turn -- but its return value
carries three states rather than a verdict:

* ``None`` means the user cancelled the *whole batch*; the tool should stop
  asking and tell the model to proceed on its own judgement.
* A sequence shorter than the questions means the missing tail was skipped;
  the tool pads the rest rather than failing, because a third-party asker must
  not be able to break a turn.
* An empty string at one position means *that* question was skipped, which is
  different from a cancellation: the user saw it and chose not to answer.

The asker is never replaced by a "fake" implementation that always declines.
A fake would make "no interactive user" indistinguishable from "the user said
no", hiding a wiring gap behind a plausible-looking answer.  Absence is a
normal state, and the tool reports it as such; see ``question_tools``.
"""

from dataclasses import dataclass
from typing import Optional, Protocol, Sequence, Tuple, runtime_checkable

#: Most questions one call may carry.  Four is the Claude Code batch size and
#: roughly what a pop-up panel can show before it becomes a form.
MAX_QUESTIONS = 4

#: Fewest options a question may offer.  One option is not a choice.
MIN_OPTIONS = 2

#: Most options a question may offer.  Beyond four, numbered keys stop being a
#: shortcut and the panel stops being readable at a glance.
MAX_OPTIONS = 4

#: Longest ``header`` kept, in characters.  The header is a panel title, so an
#: over-long one is truncated rather than rejected: it is decoration, not data.
MAX_HEADER_CHARS = 12


@dataclass(frozen=True)
class Option:
    """One candidate answer to a :class:`Question`.

    Attributes:
        label: The short text shown in the panel and returned as the answer.
        description: An optional one-line explanation of what choosing this
            option means.  Empty when the model gave none; the panel omits the
            separator rather than printing a dangling dash.
    """

    label: str
    description: str = ""


@dataclass(frozen=True)
class Question:
    """A single question with its candidate answers.

    Attributes:
        question: The question text the user reads.
        options: The candidate answers, in display order.  A tuple so the
            frozen question is immutable all the way down.
        header: A short label for the panel title, already clamped to
            :data:`MAX_HEADER_CHARS` by the tool layer.  Empty for no title.
        multi_select: When true the user may pick more than one option; the
            answers are then joined by the asker.
    """

    question: str
    options: Tuple[Option, ...]
    header: str = ""
    multi_select: bool = False


@runtime_checkable
class QuestionAsker(Protocol):  # pylint: disable=too-few-public-methods
    """Asks a batch of questions and returns one answer per question.

    Structural, not nominal: any object exposing ``ask`` qualifies, so the CLI
    dialog and a hand-written test stub are both askers without inheriting
    from this class.  ``runtime_checkable`` checks only that the attribute
    exists -- it does not inspect the signature or care whether ``ask`` is a
    coroutine function; a wrongly shaped asker is caught by the ``await`` at
    the call site.

    Only one method exists on purpose.  Rendering, key handling and locking
    all belong to the implementation; the tool only needs a single async entry
    point that takes the questions and hands back the answers.
    """

    async def ask(  # pylint: disable=unnecessary-ellipsis
        self, questions: Sequence[Question]
    ) -> Optional[Sequence[str]]:
        """Return answers for *questions*, or ``None`` to cancel the batch.

        Args:
            questions: The questions to ask, in the order the model submitted
                them.  At least one and at most :data:`MAX_QUESTIONS`.

        Returns:
            One string per question, in the same order.  ``None`` cancels the
            whole batch; a shorter sequence leaves the missing questions
            skipped; an empty string at one position skips just that question.
            Implementations return these values and do not raise for ordinary
            choices -- cancellation is a value, not an exception.
        """
        # `...` is required by pyright and flagged by pylint above; keep both.
        ...
