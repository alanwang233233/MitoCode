"""Tests for the ``AskUserQuestion`` value types and the asker protocol.

``Option`` and ``Question`` are frozen value objects handed from the tool
layer to whatever interactive asker a session carries, and ``QuestionAsker``
is the single-method seam between the UI and the core.  The tests here cover
the two properties the tool relies on -- immutable questions, and a protocol
that a hand-written implementation satisfies without inheriting from it.
"""

import os
import sys
from dataclasses import FrozenInstanceError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from mitocode.core.tool.builtin.question import Option, Question, QuestionAsker


def test_option_defaults_to_an_empty_description():
    """A label alone is a valid option; the description is optional."""
    assert Option("A").description == "", (
        "an option without a description must default to an empty string, "
        "so the tool layer never has to pass one"
    )


def test_question_is_frozen():
    """Questions are values: rebinding a field must fail, not mutate a shared one."""
    question = Question("Which database?", (Option("PostgreSQL"), Option("SQLite")))
    with pytest.raises(FrozenInstanceError):
        question.header = "db"  # type: ignore[misc]


def test_asker_protocol_accepts_a_structural_implementation():
    """An asker is any object with an ``ask`` method, not a subclass."""

    class Stub:
        async def ask(self, questions):
            return ["PostgreSQL"]

    assert isinstance(Stub(), QuestionAsker), (
        "the protocol is structural, so a stub written in a test must be "
        "recognised without inheriting from QuestionAsker"
    )
