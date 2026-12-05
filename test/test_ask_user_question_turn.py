"""Turn-level integration test for the built-in ``AskUserQuestion`` tool.

The other question tests check each part in isolation: the tool's parsing and
formatting, the CLI dialog's keys, and the asker's batching.  This file proves
the parts are actually wired together -- a scripted provider asks a question
*inside* a turn, the real ``ToolManager``/``AgentSession``/``AgentRuntime``
execute the real tool, the answer becomes a ``tool`` message, and the model
continues the same turn having read it.

The chunk and provider helpers are a minimal local copy of the ones in
``test_agent_runtime.py`` rather than an import of that private test module, so
this file stands on its own.
"""

import json
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mitocode.core.agent.agent_runtime import AgentRuntime
from mitocode.core.agent.agent_session import AgentSession
from mitocode.core.chat_provider.sample_chat_provider import _SampleChatProvider
from mitocode.core.tool.builtin.context import ToolContext, set_current
from mitocode.core.tool.builtin.question import Question
from mitocode.core.tool.builtin.register import register_builtin_tools
from mitocode.core.tool.tool_manager import ToolManager

CALL_ID = "call_db_1"
TOOL_NAME = "AskUserQuestion"
QUESTION_TEXT = "DB?"
QUESTION_HEADER = "db"
ANSWER = "PostgreSQL"
FINAL_TEXT = "using postgres"

#: The exact JSON string a model would stream as the tool call's arguments.
TOOL_ARGUMENTS = json.dumps(
    {
        "questions": [
            {
                "question": QUESTION_TEXT,
                "header": QUESTION_HEADER,
                "options": [
                    {"label": "PostgreSQL"},
                    {"label": "SQLite"},
                ],
            }
        ]
    }
)


class _FunctionPayload:
    """Mimic one ``tool_call.function`` payload in an OpenAI stream chunk."""

    def __init__(self, name: Optional[str] = None, arguments: Optional[str] = None):
        self.name = name
        self.arguments = arguments


class _ToolCallChunk:
    """Mimic one streamed ``tool_call`` fragment; only ``index`` is required."""

    def __init__(
        self,
        index: int,
        call_id: Optional[str] = None,
        name: Optional[str] = None,
        arguments: Optional[str] = None,
    ):
        self.index = index
        self.id = call_id
        self.function: Optional[_FunctionPayload] = None
        if name is not None or arguments is not None:
            self.function = _FunctionPayload(name=name, arguments=arguments)


class _Chunk:
    """Mimic one streamed response chunk with a single choice."""

    def __init__(
        self,
        content: Optional[str] = None,
        finish_reason: Optional[str] = None,
        tool_calls: Optional[List[_ToolCallChunk]] = None,
        choices: Optional[List[Any]] = None,
        reasoning_content: Optional[str] = None,
    ):
        if choices is not None:
            self.choices: Any = choices
        else:
            self.choices = [
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=content,
                        reasoning_content=reasoning_content,
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish_reason,
                )
            ]


class _ScriptedProvider(_SampleChatProvider):
    """Replay scripted chunks round by round and record each ``chat`` call."""

    def __init__(self, rounds: List[List[_Chunk]]):
        self._rounds: List[List[_Chunk]] = [list(round_) for round_ in rounds]
        self.calls: List[Dict[str, Any]] = []

    async def chat(self, tools=None, messages=None, **kwargs):
        self.calls.append({"tools": tools, "messages": messages})
        chunks = self._rounds.pop(0)

        async def _stream():
            for chunk in chunks:
                yield chunk

        return _stream()

    async def get_model_list(self):
        return []

    async def init(self):
        pass

    @classmethod
    def get_settings_schema(cls):
        return {}

    @classmethod
    def check_settings_schema(cls, settings):
        return True


class _StubAsker:
    """Answer a batch with scripted labels and remember what was asked."""

    def __init__(self, answers: List[str]):
        self.answers = list(answers)
        self.questions: List[Question] = []

    async def ask(self, questions):
        self.questions = list(questions)
        return list(self.answers)


@pytest.fixture(autouse=True)
def _reset_context():
    """Restore the process-wide tool context so this test's asker cannot leak."""
    yield
    set_current(ToolContext())


def _script() -> List[List[_Chunk]]:
    """Two rounds: ask the question, then answer with text after reading it."""
    return [
        [
            _Chunk(
                tool_calls=[
                    _ToolCallChunk(
                        index=0,
                        call_id=CALL_ID,
                        name=TOOL_NAME,
                        arguments=TOOL_ARGUMENTS,
                    )
                ],
                finish_reason="tool_calls",
            )
        ],
        [_Chunk(content=FINAL_TEXT, finish_reason="stop")],
    ]


def _session(provider: _ScriptedProvider, asker: _StubAsker) -> AgentSession:
    """Build a real session whose registry carries the real built-in tools."""
    manager = ToolManager()
    register_builtin_tools(manager, ToolContext(asker=asker))
    session = AgentSession(
        provider=provider, tool_manager=manager, system_prompt="test"
    )
    session.append_user_prompt("Which database should the migration target?")
    return session


@pytest.mark.asyncio
async def test_the_tool_runs_inside_a_turn_and_the_model_continues():
    """A real turn asks the user, persists the answer, and keeps going."""
    asker = _StubAsker([ANSWER])
    provider = _ScriptedProvider(_script())
    session = _session(provider, asker)

    events = [event async for event in AgentRuntime.run(session)]

    assert len(asker.questions) == 1, (
        "the real tool must reach the wired asker exactly once; zero means the "
        "turn never asked and more than one means it asked twice"
    )
    question = asker.questions[0]
    assert (
        question.question == QUESTION_TEXT
    ), "the asker must receive the model's question text unchanged"
    assert question.header == QUESTION_HEADER, (
        "the asker must receive the model's short header unchanged so the "
        "panel title reads as intended"
    )
    assert [option.label for option in question.options] == [
        "PostgreSQL",
        "SQLite",
    ], "the asker must receive every option label, in the model's order"

    results = [event for event in events if event["event"] == "agent.tool_call.result"]
    assert len(results) == 1, (
        "one tool call must produce exactly one result event, so the UI shows "
        "the outcome once"
    )
    result_text = results[0]["result"]
    assert "User answered 1 of 1 question:" in result_text, (
        "the tool result must be the answered-batch sentence, not a decline or "
        "an unavailable notice"
    )
    assert (
        ANSWER in result_text
    ), "the tool result must carry the label the user actually picked"

    assert len(provider.calls) == 2, (
        "the model must be called again after the tool ran; one call means the "
        "turn ended instead of continuing"
    )
    second_messages = provider.calls[1]["messages"]
    tool_messages = [
        message for message in second_messages if message.get("role") == "tool"
    ]
    assert len(tool_messages) == 1, (
        "the second request must contain the tool result as a 'tool' message so "
        "the model can read the answer it just asked for"
    )
    assert "User answered 1 of 1 question:" in tool_messages[0]["content"], (
        "the tool message must carry the answered-batch sentence, not just the "
        "bare label, so the model knows how many questions were answered"
    )
    assert ANSWER in tool_messages[0]["content"], (
        "the tool message must carry the chosen label, which is the whole point "
        "of asking"
    )

    text = "".join(event["delta"] for event in events if event["event"] == "agent.text")
    assert text == FINAL_TEXT, (
        "the turn must end with the model's follow-up text, proving it continued "
        "after reading the answer"
    )
