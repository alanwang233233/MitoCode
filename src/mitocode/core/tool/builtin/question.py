"""Value objects and the asker protocol behind ``AskUserQuestion``."""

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
    """Protocol for asking a batch of questions and returning answer strings.

    Any object with an async ``ask`` method qualifies. ``isinstance`` checks
    only for attribute presence, not signature or awaitability.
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
