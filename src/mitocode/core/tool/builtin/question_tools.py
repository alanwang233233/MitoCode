"""The built-in ``AskUserQuestion`` tool: ask the user inside the turn.

``AgentRuntime`` feeds a tool's return value straight back to the model, so
this tool never raises for a bad argument and never leaves a turn waiting: it
validates the JSON-shaped batch, hands the parsed questions to the context's
:class:`~mitocode.core.tool.builtin.question.QuestionAsker`, and renders the
answers -- or a degradation sentence -- as prose.

Two choices in this module deserve their own explanation.

**Options are required.**  A question with no candidates cannot be answered
with a keystroke; it becomes a free-text prompt wearing a panel's clothes.
Forcing two to four options makes the model enumerate the plausible answers,
which is most of the value of asking at all.  Genuinely open questions still
fit: the panel always adds a free-text row, and a "you decide" option can be
one of the candidates.  Requiring options is therefore a constraint on the
*model's thinking*, not a limitation on what the user can say.

**An absent asker is ``None``, not a plausible fake.**  ``ToolContext.asker``
is ``None`` in any session with no interactive user -- a background run, a
TUI that has not been wired, a unit test.  A fake that always declined would
make that indistinguishable from a user actually saying no, and would turn a
wiring gap into a confident-looking assumption.  Since no asker is a normal
shape rather than a bug, the tool answers with :data:`UNAVAILABLE` and lets
the model proceed; only a genuinely broken argument earns an ``Error:``.

The optional fields are corrected rather than rejected: a non-string
``header`` becomes ``""``, a non-boolean ``multi_select`` becomes ``False``,
and a non-string ``description`` becomes ``""``.  These are cosmetic and the
model has nothing to act on if told they were mistyped -- it cannot know
which type was expected from a one-line error any better than from the schema.
Structural mistakes (a missing question, too few options, duplicate labels)
are different: those the model *can* fix on the next call, so they are named
precisely and refused.

This module deliberately omits ``from __future__ import annotations``.  The
annotations here are kept as real objects so ``ToolManager``'s schema builder
recognises the ``TypedDict`` inputs directly; stringised annotations would
have to be resolved before ``is_typeddict`` could see them.
"""

from typing import Any, List, Sequence, Set, TypedDict, Union

from mitocode.core.tool.builtin.context import current
from mitocode.core.tool.builtin.errors import tool_boundary
from mitocode.core.tool.builtin.question import (
    MAX_HEADER_CHARS,
    MAX_OPTIONS,
    MAX_QUESTIONS,
    MIN_OPTIONS,
    Option,
    Question,
)

#: Returned when the session has no interactive user.  Prose rather than an
#: exception because "nobody can be asked" is a normal shape, not a bug.
UNAVAILABLE = (
    "Error: AskUserQuestion is unavailable in this session: no interactive "
    "user can be asked. Proceed with your best judgement and state the "
    "assumption you made."
)

#: Returned when the user cancelled the whole batch.
DECLINED = (
    "User declined to answer. Proceed with your best judgement and state the "
    "assumption you made."
)

#: Returned when the user skipped every question in the batch.  Distinct from
#: :data:`DECLINED`: the user saw the questions and chose not to answer them.
ALL_SKIPPED = (
    "User skipped every question. Proceed with your best judgement and state "
    "the assumption you made."
)


class _OptionInputRequired(TypedDict):
    """The required half of :class:`OptionInput`.

    Split out so the optional key can be declared with ``total=False`` on a
    subclass, which is the standard pre-PEP-655 way to express "these keys are
    required, those are not" without ``typing_extensions``.
    """

    label: str


# The docstrings below become each object's schema ``description``, so they are
# one line of model-facing text.  Notes for maintainers go in comments like
# this one, which the schema builder does not read.
class OptionInput(_OptionInputRequired, total=False):
    """One candidate answer: the label the user picks, plus an optional note."""

    description: str


class _QuestionInputRequired(TypedDict):
    """The required half of :class:`QuestionInput`."""

    question: str
    options: List[OptionInput]


class QuestionInput(_QuestionInputRequired, total=False):
    """One question for the user: the text to show, plus two to four options."""

    header: str
    multi_select: bool


def _error(message: str) -> str:
    """Return *message* behind the tool's error prefix.

    Args:
        message: The specific complaint, naming the question or option that
            caused it so the model can correct just that part.

    Returns:
        The ``"Error: AskUserQuestion: ..."`` string the model reads.
    """
    return f"Error: AskUserQuestion: {message}"


def _parse_questions(raw: Any) -> Union[List[Question], str]:
    """Validate the model's batch and convert it to value objects.

    Args:
        raw: Whatever arrived for the ``questions`` argument.  It is typed as
            ``List[QuestionInput]`` for the schema, but at runtime the model
            may have sent anything, so every shape is checked here.

    Returns:
        The parsed questions, or an ``"Error: AskUserQuestion: ..."`` string
        naming the first structural problem found.  Structural problems are
        returned rather than raised because the model can fix them on retry.
    """
    questions = raw if isinstance(raw, list) else []
    count = len(questions)
    if not 1 <= count <= MAX_QUESTIONS:
        return _error(
            f"'questions' must contain between 1 and {MAX_QUESTIONS} "
            f"questions, got {count}."
        )

    parsed: List[Question] = []
    for index, entry in enumerate(questions, start=1):
        is_object = (
            isinstance(entry, dict)
            and "question" in entry
            and "options" in entry
            and isinstance(entry["options"], list)
        )
        if not is_object:
            return _error(
                f"question {index} must be an object with 'question' and " "'options'."
            )

        text = entry["question"]
        if not isinstance(text, str) or not text.strip():
            return _error(f"question {index} is missing a non-empty 'question'.")

        raw_options = entry["options"]
        option_count = len(raw_options)
        if not MIN_OPTIONS <= option_count <= MAX_OPTIONS:
            return _error(
                f"question {index} must offer between {MIN_OPTIONS} and "
                f"{MAX_OPTIONS} options, got {option_count}."
            )

        options = _parse_options(raw_options, index)
        if isinstance(options, str):
            return options

        header = entry.get("header", "")
        if not isinstance(header, str):
            header = ""
        header = header[:MAX_HEADER_CHARS]

        multi_select = entry.get("multi_select", False)
        if not isinstance(multi_select, bool):
            multi_select = False

        parsed.append(
            Question(
                question=text,
                options=tuple(options),
                header=header,
                multi_select=multi_select,
            )
        )

    return parsed


def _parse_options(
    raw_options: List[Any], question_index: int
) -> Union[List[Option], str]:
    """Validate one question's option list and convert it to value objects.

    Split out so the per-question validation reads as a sequence of guards
    rather than a loop inside a loop; the duplicate check needs its own state
    (``seen``) and earns its own function.

    Args:
        raw_options: The ``options`` value of one question, already known to
            be a list of at most :data:`MAX_OPTIONS` entries.
        question_index: One-based position of the owning question, used to
            name the offender in an error message.

    Returns:
        The parsed options in submission order, or an
        ``"Error: AskUserQuestion: ..."`` string naming the first bad option.
    """
    options: List[Option] = []
    seen: Set[str] = set()
    for option_index, raw_option in enumerate(raw_options, start=1):
        label = raw_option.get("label") if isinstance(raw_option, dict) else None
        if not isinstance(label, str) or not label.strip():
            return _error(
                f"question {question_index} option {option_index} is missing a "
                "non-empty 'label'."
            )
        if label in seen:
            return _error(
                f"question {question_index} has duplicate option label '{label}'."
            )
        seen.add(label)

        description = raw_option.get("description", "")
        if not isinstance(description, str):
            description = ""
        options.append(Option(label=label, description=description))
    return options


def _format_answers(questions: Sequence[Question], answers: Sequence[str]) -> str:
    """Render the answered batch as one line per question.

    Args:
        questions: The questions that were asked, in submission order.
        answers: One answer per question; an empty string marks a skip.

    Returns:
        ``"User answered N of M question(s):"`` followed by one
        ``- "question" → answer`` line per question, with skipped questions
        shown as ``(skipped)`` and excluded from the count.
    """
    total = len(questions)
    answered = sum(1 for answer in answers if answer != "")
    plural = "" if total == 1 else "s"
    lines = [f"User answered {answered} of {total} question{plural}:"]
    for question, answer in zip(questions, answers):
        shown = answer if answer != "" else "(skipped)"
        lines.append(f'- "{question.question}" → {shown}')
    return "\n".join(lines)


@tool_boundary
async def ask_user_question(questions: List[QuestionInput]) -> str:
    """Ask the user up to four multiple-choice questions and return the answers.

    Args:
        questions: Between one and :data:`MAX_QUESTIONS` questions.  Each needs
            a non-empty ``question`` text and two to four ``options`` with
            unique labels; ``header`` (clamped to
            :data:`MAX_HEADER_CHARS`), ``options[].description`` and
            ``multi_select`` are optional.

    Returns:
        On success, a ``"User answered N of M question(s):"`` header and one
        ``- "question" → answer`` line per question, with skipped questions
        marked ``(skipped)``.  When the user cancels the batch, or skips every
        question, or the session has no interactive user, a sentence telling
        the model to proceed on its own judgement.  A structurally invalid
        batch returns ``"Error: AskUserQuestion: ..."`` naming the offending
        question or option.
    """
    parsed = _parse_questions(questions)
    if isinstance(parsed, str):
        return parsed

    asker = current().asker
    if asker is None:
        return UNAVAILABLE

    result = await asker.ask(parsed)
    if result is None:
        return DECLINED

    answers = list(result)
    normalized = [
        (
            answers[position]
            if position < len(answers) and isinstance(answers[position], str)
            else ""
        )
        for position in range(len(parsed))
    ]
    if all(answer == "" for answer in normalized):
        return ALL_SKIPPED
    return _format_answers(parsed, normalized)
