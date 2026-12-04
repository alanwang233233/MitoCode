"""Tests for the built-in ``AskUserQuestion`` tool (``ask_user_question``).

The tool validates the model's JSON-shaped argument, turns it into
``Question`` values, hands them to the context's ``QuestionAsker``, and renders
the answers back as prose.  Every test scripts the asker, so parsing,
validation and formatting are exercised without a terminal; the arguments are
plain dicts, which is the shape the model's function call actually arrives in.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from mitocode.core.tool.builtin.context import ToolContext, set_current
from mitocode.core.tool.builtin.question import Option, Question
from mitocode.core.tool.builtin.question_tools import ask_user_question


class _FakeAsker:
    """Records the questions it was handed and returns scripted answers."""

    def __init__(self, answers):
        self.answers = answers
        self.questions = None

    async def ask(self, questions):
        self.questions = list(questions)
        return self.answers


def _install(asker):
    """Install a context carrying *asker* for the rest of the test."""
    context = ToolContext(asker=asker)
    set_current(context)


def _two_options():
    """Return a pair of well-formed options as the model would send them."""
    return [
        {"label": "PostgreSQL", "description": "the production engine"},
        {"label": "SQLite", "description": "tests only"},
    ]


@pytest.fixture(autouse=True)
def _reset_context():
    """Clear the process-wide context so a fake asker cannot leak to other files."""
    yield
    set_current(ToolContext())


@pytest.mark.asyncio
async def test_formats_a_single_answer():
    """One answered question uses the singular header and pairs text with answer."""
    _install(_FakeAsker(["PostgreSQL"]))
    reply = await ask_user_question(
        questions=[{"question": "Which database?", "options": _two_options()}]
    )
    assert "User answered 1 of 1 question:" in reply, (
        "a one-question batch must use the singular 'question' so the line "
        "reads as English"
    )
    assert (
        '- "Which database?" → PostgreSQL' in reply
    ), "the answer line must quote the question and show the chosen label"


@pytest.mark.asyncio
async def test_formats_multiple_answers_in_submission_order():
    """Two questions render as two rows in the order the model submitted them."""
    _install(_FakeAsker(["PostgreSQL", "JWT"]))
    reply = await ask_user_question(
        questions=[
            {"question": "Database?", "options": _two_options()},
            {
                "question": "Auth?",
                "options": [{"label": "JWT"}, {"label": "OAuth"}],
            },
        ]
    )
    assert (
        "User answered 2 of 2 questions:" in reply
    ), "a two-question batch must use the plural header and count both"
    assert reply.index('- "Database?" → PostgreSQL') < reply.index(
        '- "Auth?" → JWT'
    ), "answers must stay in submission order so the model can match them up"


@pytest.mark.asyncio
async def test_skipped_question_is_marked():
    """An empty answer marks that question skipped and leaves it out of the count."""
    _install(_FakeAsker(["PostgreSQL", ""]))
    reply = await ask_user_question(
        questions=[
            {"question": "Database?", "options": _two_options()},
            {
                "question": "Auth?",
                "options": [{"label": "JWT"}, {"label": "OAuth"}],
            },
        ]
    )
    assert "User answered 1 of 2 questions:" in reply, (
        "a skipped question must not be counted as answered even when a "
        "sibling question was answered"
    )
    assert (
        '- "Auth?" → (skipped)' in reply
    ), "the skipped row must say (skipped) rather than show an empty answer"


@pytest.mark.asyncio
async def test_declined_batch_returns_the_decline_sentence():
    """An asker returning None means the whole batch was cancelled."""
    _install(_FakeAsker(None))
    reply = await ask_user_question(
        questions=[{"question": "Which database?", "options": _two_options()}]
    )
    assert "declined" in reply.lower() and "best judgement" in reply, (
        "a cancellation must tell the model to decide for itself instead of "
        "leaving it waiting"
    )


@pytest.mark.asyncio
async def test_all_skipped_returns_the_skip_sentence():
    """Every answer empty is reported as a skip, not as 'answered 0 of n'."""
    _install(_FakeAsker(["", ""]))
    reply = await ask_user_question(
        questions=[
            {"question": "Database?", "options": _two_options()},
            {
                "question": "Auth?",
                "options": [{"label": "JWT"}, {"label": "OAuth"}],
            },
        ]
    )
    assert "skipped every question" in reply, (
        "a fully skipped batch must use the dedicated sentence so the model "
        "knows the user saw the questions and declined to choose"
    )


@pytest.mark.asyncio
async def test_missing_asker_returns_an_error_sentence():
    """No interactive user is a normal state reported in prose, not an exception."""
    set_current(ToolContext())
    reply = await ask_user_question(
        questions=[{"question": "Which database?", "options": _two_options()}]
    )
    assert reply.startswith("Error: AskUserQuestion is unavailable"), (
        "a session with no asker must say it is unavailable so the model can "
        "proceed, matching the package's other missing-feature replies"
    )


@pytest.mark.asyncio
async def test_more_than_four_questions_is_refused():
    """A fifth question is rejected with the count so the model can split it."""
    _install(_FakeAsker([""] * 5))
    reply = await ask_user_question(
        questions=[
            {"question": f"Question {index}?", "options": _two_options()}
            for index in range(5)
        ]
    )
    assert "between 1 and 4" in reply and "got 5" in reply, (
        "the error must state the allowed range and the actual count so the "
        "model can correct the batch in one retry"
    )


@pytest.mark.asyncio
async def test_empty_question_text_is_refused():
    """A whitespace-only question is rejected and names its position."""
    _install(_FakeAsker([""]))
    reply = await ask_user_question(
        questions=[{"question": " ", "options": _two_options()}]
    )
    assert (
        "question 1" in reply and "non-empty 'question'" in reply
    ), "the error must point at the first question and name the empty field"


@pytest.mark.asyncio
async def test_options_must_be_between_two_and_four():
    """One option and five options are both refused with the allowed range."""
    _install(_FakeAsker([""]))
    too_few = await ask_user_question(
        questions=[{"question": "Q?", "options": [{"label": "A"}]}]
    )
    too_many = await ask_user_question(
        questions=[
            {
                "question": "Q?",
                "options": [{"label": label} for label in "ABCDE"],
            }
        ]
    )
    assert "between 2 and 4" in too_few and "between 2 and 4" in too_many, (
        "both option-count failures must state the 2-4 range so one message "
        "teaches the model both bounds"
    )


@pytest.mark.asyncio
async def test_duplicate_labels_are_refused():
    """Two options with the same label would be indistinguishable answers."""
    _install(_FakeAsker([""]))
    reply = await ask_user_question(
        questions=[{"question": "Q?", "options": [{"label": "A"}, {"label": "A"}]}]
    )
    assert "duplicate" in reply, (
        "duplicate labels must be named as duplicates rather than silently "
        "kept, because the answer would no longer identify a choice"
    )


@pytest.mark.asyncio
async def test_header_is_truncated_not_refused():
    """An over-long header is decoration, so it is clamped instead of rejected."""
    asker = _FakeAsker(["PostgreSQL"])
    _install(asker)
    await ask_user_question(
        questions=[
            {
                "question": "Which database?",
                "header": "a" * 20,
                "options": _two_options(),
            }
        ]
    )
    assert asker.questions[0].header == "a" * 12, (
        "the header must be cut to twelve characters; rejecting a cosmetic "
        "field would cost a whole retry for no benefit"
    )


@pytest.mark.asyncio
async def test_asker_receives_the_parsed_questions():
    """The asker gets typed Question/Option values with every field preserved."""
    asker = _FakeAsker(["PostgreSQL"])
    _install(asker)
    await ask_user_question(
        questions=[
            {
                "question": "Which database?",
                "header": "db",
                "multi_select": True,
                "options": _two_options(),
            }
        ]
    )
    received = asker.questions[0]
    assert isinstance(
        received, Question
    ), "the asker must receive the parsed value object, not the raw dict"
    assert (
        received.question,
        received.header,
        received.multi_select,
    ) == (
        "Which database?",
        "db",
        True,
    ), "question text, header and multi_select must survive parsing unchanged"
    assert received.options == (
        Option("PostgreSQL", "the production engine"),
        Option("SQLite", "tests only"),
    ), "each option's label and description must reach the asker in order"


@pytest.mark.asyncio
async def test_missing_description_becomes_empty():
    """An option with no description parses to an empty string, not a missing key."""
    asker = _FakeAsker(["A"])
    _install(asker)
    await ask_user_question(
        questions=[{"question": "Q?", "options": [{"label": "A"}, {"label": "B"}]}]
    )
    assert asker.questions[0].options[0].description == "", (
        "the optional description must default to an empty string so callers "
        "never branch on None"
    )
