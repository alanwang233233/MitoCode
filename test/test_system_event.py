"""System Event 缓冲区、会话注入、运行时注入时机与 Background 接线的测试。

本文件先覆盖核心缓冲区与 AgentSession 的注入契约；运行时/编排器/Background
的测试在后续段落逐步补充。
"""

import asyncio
import os
import sys
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mitocode.core.agent.agent_runtime import AgentRuntime
from mitocode.core.agent.agent_session import AgentSession, _PlainTextMessageBlock
from mitocode.core.chat_provider.sample_chat_provider import _SampleChatProvider
from mitocode.core.system_event import (
    SystemEvent,
    SystemEventBuffer,
    format_system_events,
)


class _IdleProvider(_SampleChatProvider):
    """只满足构造校验的最小 provider；本段测试不调用 chat。"""

    async def get_model_list(self) -> List[str]:
        return []

    async def init(self) -> None:
        return None

    @classmethod
    def get_settings_schema(cls) -> Dict:
        return {}

    @classmethod
    def check_settings_schema(cls, settings) -> bool:
        return True

    async def chat(self, *args, **kwargs):
        async def _empty():
            if False:
                yield None

        return _empty()


def _make_session(provider=None, **kwargs) -> AgentSession:
    return AgentSession(
        provider=provider or _IdleProvider(default_model="stub"), **kwargs
    )


# --- SystemEvent 与 SystemEventBuffer --------------------------------------


def test_post_strings_keeps_fifo_order_and_event_metadata():
    buffer = SystemEventBuffer()

    first = buffer.post("first", source="alpha")
    second = buffer.post("second", source="beta")

    assert [event.content for event in buffer.drain()] == ["first", "second"]
    assert (first.source, second.source) == ("alpha", "beta")
    assert first.active and second.active
    assert not first.delivered and not first.cancelled


def test_post_rejects_non_string_and_blank_content():
    buffer = SystemEventBuffer()

    with pytest.raises(TypeError):
        buffer.post(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        buffer.post(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        buffer.post("")
    with pytest.raises(ValueError):
        buffer.post("   \n\t ")

    assert buffer.pending_count() == 0
    assert buffer.has_pending() is False


def test_post_accepts_an_existing_event_and_returns_the_same_object():
    buffer = SystemEventBuffer()
    event = SystemEvent("payload", source="external")

    posted = buffer.post(event)

    assert posted is event
    assert buffer.drain() == [event]


def test_drain_returns_only_active_events_and_clears_the_buffer():
    buffer = SystemEventBuffer()
    cancelled = buffer.post("cancelled")
    delivered = buffer.post("delivered")
    active = buffer.post("active")

    cancelled.cancel()
    delivered.mark_delivered()

    drained = buffer.drain()

    assert drained == [active], "drain must skip cancelled and already-delivered events"
    assert buffer.drain() == [], "draining must clear the buffer"
    assert buffer.has_pending() is False
    assert buffer.pending_count() == 0


def test_mark_delivered_invokes_callback_once_and_returns_true_only_once():
    calls: List[str] = []
    event = SystemEvent("payload", on_delivered=lambda: calls.append("done"))

    first = event.mark_delivered()
    second = event.mark_delivered()

    assert first is True
    assert second is False
    assert calls == ["done"], "the delivery callback must fire exactly once"
    assert event.delivered is True
    assert event.active is False


def test_cancel_prevents_delivery_and_callback():
    calls: List[str] = []
    event = SystemEvent("payload", on_delivered=lambda: calls.append("done"))

    event.cancel()
    delivered = event.mark_delivered()

    assert delivered is False
    assert calls == []
    assert event.cancelled is True
    assert event.delivered is False
    assert event.active is False


def test_cancel_after_delivery_is_a_noop_and_keeps_delivered_state():
    event = SystemEvent("payload")
    event.mark_delivered()

    event.cancel()

    assert event.delivered is True
    assert event.cancelled is False
    assert event.active is False


def test_mark_delivered_swallows_callback_failure_and_keeps_event_delivered():
    def _boom() -> None:
        raise RuntimeError("bookkeeping failed")

    event = SystemEvent("payload", on_delivered=_boom)

    assert event.mark_delivered() is True
    assert event.delivered is True


def test_buffer_cancel_marks_only_a_buffered_event():
    buffer = SystemEventBuffer()
    buffered = buffer.post("inside")
    foreign = SystemEvent("outside")

    assert buffer.cancel(buffered) is True
    assert buffer.cancel(foreign) is False

    assert buffered.cancelled is True
    assert foreign.cancelled is False
    assert buffer.has_pending() is False
    assert buffer.drain() == []


def test_format_system_events_joins_contents_in_order():
    events = [SystemEvent("one"), SystemEvent("two\nlines"), SystemEvent("three")]

    assert format_system_events(events) == "one\n\ntwo\nlines\n\nthree"
    assert format_system_events([]) == ""


# --- AgentSession 注入契约 --------------------------------------------------


def test_session_starts_with_an_empty_isolated_buffer():
    first = _make_session()
    second = _make_session()

    first.post_system_event("only mine")

    assert first.has_pending_system_events() is True
    assert second.has_pending_system_events() is False


def test_inject_appends_one_user_message_and_marks_events_delivered():
    session = _make_session()
    delivered: List[str] = []
    session.post_system_event("first", on_delivered=lambda: delivered.append("first"))
    session.post_system_event("second", on_delivered=lambda: delivered.append("second"))

    injected = session.inject_pending_system_events()

    assert [event.content for event in injected] == ["first", "second"]
    assert delivered == ["first", "second"]
    assert session.has_pending_system_events() is False
    last = session.messages[-1]
    assert isinstance(last, _PlainTextMessageBlock)
    assert last.role == "user"
    assert last.message == "first\n\nsecond"
    context = session.build_standard_context()
    assert context[-1] == {"role": "user", "content": "first\n\nsecond"}


def test_inject_with_no_pending_events_adds_no_message():
    session = _make_session(system_prompt="sys")
    before = len(session.messages)

    injected = session.inject_pending_system_events()

    assert injected == []
    assert len(session.messages) == before


def test_inject_skips_events_cancelled_before_the_injection_point():
    session = _make_session()
    cancelled = session.post_system_event("stale")
    kept = session.post_system_event("fresh")
    cancelled.cancel()

    injected = session.inject_pending_system_events()

    assert injected == [kept]
    assert session.messages[-1].message == "fresh"


def test_inject_resume_clears_cancellation_but_plain_inject_does_not():
    session = _make_session()
    session.cancel()
    session.post_system_event("wake")

    session.inject_pending_system_events()

    assert (
        session.is_cancelled() is True
    ), "plain injection must not clear a cancel signal"

    session.post_system_event("wake again")
    session.inject_pending_system_events(resume=True)

    assert session.is_cancelled() is False


# --- Runtime 注入时机 -------------------------------------------------------


class _ToolCallChunk:
    def __init__(
        self,
        index: int,
        call_id: Optional[str] = None,
        name: Optional[str] = None,
        arguments: Optional[str] = None,
    ):
        self.index = index
        self.id = call_id
        self.function = None
        if name is not None or arguments is not None:
            self.function = SimpleNamespace(name=name, arguments=arguments)


class _Chunk:
    def __init__(
        self,
        content: Optional[str] = None,
        finish_reason: Optional[str] = None,
        tool_calls=None,
    ):
        self.choices = [
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=content,
                    reasoning_content=None,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish_reason,
            )
        ]


class _RecordingProvider(_SampleChatProvider):
    """按脚本回放 chunk，并记录每次 chat 收到的 messages 快照."""

    def __init__(
        self,
        rounds: List[List[_Chunk]],
        on_chunk=None,
        delay_before: Optional[Dict[int, float]] = None,
    ):
        self._rounds = [list(round_chunks) for round_chunks in rounds]
        self.calls: List[Dict[str, Any]] = []
        self._on_chunk = on_chunk
        self._delay_before = dict(delay_before or {})

    async def chat(self, tools=None, messages=None, **kwargs):
        self.calls.append(
            {"tools": tools, "messages": [dict(message) for message in messages or []]}
        )
        call_index = len(self.calls) - 1
        delay = self._delay_before.get(call_index, 0.0)
        if delay > 0:
            await asyncio.sleep(delay)
        chunks = self._rounds.pop(0)

        async def _stream():
            for chunk_index, chunk in enumerate(chunks):
                yield chunk
                if self._on_chunk is not None:
                    self._on_chunk(call_index, chunk_index, chunk)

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


def _user_contains(session: AgentSession, needle: str) -> bool:
    return any(
        isinstance(block, _PlainTextMessageBlock)
        and block.role == "user"
        and needle in block.message
        for block in session.messages
    )


@pytest.mark.asyncio
async def test_event_posted_while_thinking_is_injected_only_after_tool_result():
    seen: Dict[str, Any] = {}

    def _tool(text: str) -> str:
        seen["tool_saw_pending"] = session.has_pending_system_events()
        seen["tool_saw_event_in_messages"] = _user_contains(session, "EVENT-A")
        return f"tool:{text}"

    session = _make_session(
        tools_map={"probe": _tool},
        tool_schemas=[
            {
                "type": "function",
                "function": {
                    "name": "probe",
                    "description": "probe tool",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )

    def _on_chunk(call_index: int, chunk_index: int, chunk: _Chunk) -> None:
        if call_index == 0 and chunk_index == 0:
            session.post_system_event("EVENT-A")
            seen["pending_right_after_post"] = session.has_pending_system_events()
            seen["injected_mid_stream"] = _user_contains(session, "EVENT-A")

    provider = _RecordingProvider(
        [
            [
                _Chunk(content="think"),
                _Chunk(
                    tool_calls=[
                        _ToolCallChunk(
                            0, call_id="c1", name="probe", arguments='{"text":"hi"}'
                        )
                    ]
                ),
                _Chunk(finish_reason="tool_calls"),
            ],
            [_Chunk(content="done"), _Chunk(finish_reason="stop")],
        ],
        on_chunk=_on_chunk,
    )
    session.provider = provider

    events = [event async for event in AgentRuntime.run(session)]

    assert (
        seen["pending_right_after_post"] is True
    ), "posting only buffers; thinking continues"
    assert (
        seen["injected_mid_stream"] is False
    ), "an event must never be written into the conversation while the model is streaming"
    assert "EVENT-A" not in str(
        provider.calls[0]["messages"]
    ), "the request already in flight cannot and must not be edited"
    assert seen["tool_saw_pending"] is True, "event stays buffered during the tool call"
    assert (
        seen["tool_saw_event_in_messages"] is False
    ), "an event must not be injected while a tool is executing"
    assert len(provider.calls) == 2
    second_messages = provider.calls[1]["messages"]
    roles = [message["role"] for message in second_messages]
    assert roles[-2:] == [
        "tool",
        "user",
    ], f"tool result must be written first and the event injected right after it, got {roles!r}"
    assert second_messages[-2]["content"] == "tool:hi"
    assert second_messages[-1] == {"role": "user", "content": "EVENT-A"}
    assert any(event.get("event") == "agent.tool_call.result" for event in events)


@pytest.mark.asyncio
async def test_event_posted_during_first_tool_is_injected_only_after_all_tool_results():
    seen: Dict[str, Any] = {}

    async def first_tool() -> str:
        session.post_system_event("MID-BATCH")
        seen["first_saw_event"] = _user_contains(session, "MID-BATCH")
        return "first-result"

    async def second_tool() -> str:
        seen["second_saw_pending"] = session.has_pending_system_events()
        seen["second_saw_event"] = _user_contains(session, "MID-BATCH")
        return "second-result"

    session = _make_session(
        tools_map={"first_tool": first_tool, "second_tool": second_tool},
        tool_schemas=[
            {
                "type": "function",
                "function": {
                    "name": "first_tool",
                    "description": "first",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "second_tool",
                    "description": "second",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ],
    )
    provider = _RecordingProvider(
        [
            [
                _Chunk(
                    tool_calls=[
                        _ToolCallChunk(
                            0, call_id="c1", name="first_tool", arguments="{}"
                        )
                    ]
                ),
                _Chunk(
                    tool_calls=[
                        _ToolCallChunk(
                            1, call_id="c2", name="second_tool", arguments="{}"
                        )
                    ]
                ),
                _Chunk(finish_reason="tool_calls"),
            ],
            [_Chunk(content="done"), _Chunk(finish_reason="stop")],
        ]
    )
    session.provider = provider

    [event async for event in AgentRuntime.run(session)]

    assert seen["first_saw_event"] is False
    assert seen["second_saw_pending"] is True, (
        "an event posted by an earlier tool in the same batch must stay pending "
        "until every tool result is written"
    )
    assert seen["second_saw_event"] is False
    messages = provider.calls[1]["messages"]
    roles = [message["role"] for message in messages]
    assert roles[-3:] == ["tool", "tool", "user"], (
        "OpenAI ordering forbids a user message between tool results; inject after the batch: "
        f"{roles!r}"
    )
    assert [messages[-3]["content"], messages[-2]["content"]] == [
        "first-result",
        "second-result",
    ]
    assert messages[-1] == {"role": "user", "content": "MID-BATCH"}


@pytest.mark.asyncio
async def test_event_posted_while_streaming_is_injected_after_standard_turn_finishes():
    seen: Dict[str, Any] = {}

    def _on_chunk(call_index: int, chunk_index: int, chunk: _Chunk) -> None:
        if call_index == 0 and chunk_index == 0:
            session.post_system_event("LATE-EVENT")
            seen["injected_during_stream"] = _user_contains(session, "LATE-EVENT")

    provider = _RecordingProvider(
        [
            [_Chunk(content="answer-1"), _Chunk(finish_reason="stop")],
            [_Chunk(content="answer-2"), _Chunk(finish_reason="stop")],
        ],
        on_chunk=_on_chunk,
    )
    session = _make_session(provider=provider)
    session.append_user_prompt("ask")

    events = [event async for event in AgentRuntime.run(session)]

    assert seen["injected_during_stream"] is False
    assert (
        len(provider.calls) == 2
    ), "once the turn goes idle the pending event must start another model round"
    assert "LATE-EVENT" not in str(provider.calls[0]["messages"])
    second_messages = provider.calls[1]["messages"]
    assert second_messages[-1] == {
        "role": "user",
        "content": "LATE-EVENT",
    }, "the system event user prompt follows the completed assistant answer"
    assert [m["role"] for m in second_messages] == ["user", "assistant", "user"]
    finished = [
        event for event in events if event.get("event") == "system.finished.standard"
    ]
    assert [event["reason"] for event in finished] == ["stop", "stop"]


@pytest.mark.asyncio
async def test_cancelled_session_does_not_inject_a_buffered_event_after_a_tool_result():
    session = _make_session()

    def _cancel_tool() -> str:
        session.post_system_event("SHOULD-STAY-PENDING")
        session.cancel()
        return "stopped"

    session.tools_map["cancel_tool"] = _cancel_tool
    session.tool_schemas = [
        {
            "type": "function",
            "function": {
                "name": "cancel_tool",
                "description": "cancel",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    provider = _RecordingProvider(
        [
            [
                _Chunk(
                    tool_calls=[
                        _ToolCallChunk(
                            0, call_id="c1", name="cancel_tool", arguments="{}"
                        )
                    ]
                ),
                _Chunk(finish_reason="tool_calls"),
            ]
        ]
    )
    session.provider = provider

    events = [event async for event in AgentRuntime.run(session)]

    assert any(event.get("event") == "system.cancelled" for event in events)
    assert (
        _user_contains(session, "SHOULD-STAY-PENDING") is False
    ), "a cancellation that arrived during the tool call must suppress injection"
    assert (
        session.has_pending_system_events() is True
    ), "the event is not silently dropped"
    assert (
        len(provider.calls) == 1
    ), "no further chat request may be issued after cancel"


# --- AgentOrchestrator 事件投递与空闲唤醒 -----------------------------------

from mitocode.core.agent.agent_orchestrator import AgentOrchestrator
from mitocode.core.agent.agent_state import AgentState


async def _wait_until(predicate: Callable[[], bool], attempts: int = 400) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition was not met within the polling bound")


@pytest.mark.asyncio
async def test_orchestrator_post_event_to_missing_session_returns_none():
    orchestrator = AgentOrchestrator(
        default_provider=_IdleProvider(default_model="stub")
    )

    result = orchestrator.post_system_event(999, "nowhere")

    assert result is None


@pytest.mark.asyncio
async def test_post_event_to_idle_session_injects_user_prompt_and_starts_a_run():
    provider = _RecordingProvider(
        [[_Chunk(content="reacted"), _Chunk(finish_reason="stop")]]
    )
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")
    delivered: List[str] = []

    event = orchestrator.post_system_event(
        session.agent_id,
        "WAKE-UP",
        source="test",
        on_delivered=lambda: delivered.append("fired"),
    )

    assert event is not None
    assert session.state is AgentState.RUNNING, "an idle session is woken immediately"
    assert delivered == [
        "fired"
    ], "idle injection marks the event delivered synchronously"
    assert session.build_standard_context()[0] == {"role": "user", "content": "WAKE-UP"}

    await _wait_until(lambda: session.state is AgentState.FINISHED)

    assert len(provider.calls) == 1
    assert provider.calls[0]["messages"] == [{"role": "user", "content": "WAKE-UP"}]
    roles = [block.role for block in session.messages]
    assert roles == ["user", "assistant"]


@pytest.mark.asyncio
async def test_post_event_to_finished_session_starts_a_fresh_run_with_history():
    provider = _RecordingProvider(
        [
            [_Chunk(content="first answer"), _Chunk(finish_reason="stop")],
            [_Chunk(content="second answer"), _Chunk(finish_reason="stop")],
        ]
    )
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")

    first_task = await orchestrator.send_message(session.agent_id, "start")
    assert first_task is not None
    await first_task
    assert session.state is AgentState.FINISHED

    event = orchestrator.post_system_event(session.agent_id, "WHILE-IDLE")

    assert event is not None and event.delivered is True
    assert session.state is AgentState.RUNNING
    await _wait_until(lambda: session.state is AgentState.FINISHED)

    assert len(provider.calls) == 2
    second_messages = provider.calls[1]["messages"]
    assert [m["role"] for m in second_messages] == ["user", "assistant", "user"]
    assert second_messages[-1] == {"role": "user", "content": "WHILE-IDLE"}


@pytest.mark.asyncio
async def test_post_event_during_thinking_does_not_cancel_the_running_task():
    holder: Dict[str, Any] = {}
    seen: Dict[str, Any] = {}

    def _on_chunk(call_index, chunk_index, chunk):
        if call_index == 0 and chunk_index == 0:
            session = holder["session"]
            seen["state_at_post"] = session.state
            posted = orchestrator.post_system_event(session.agent_id, "THINK-EVENT")
            seen["token"] = posted
            seen["injected_mid_stream"] = _user_contains(session, "THINK-EVENT")
            seen["pending"] = session.has_pending_system_events()

    provider = _RecordingProvider(
        [
            [_Chunk(content="working"), _Chunk(finish_reason="stop")],
            [_Chunk(content="handled event"), _Chunk(finish_reason="stop")],
        ],
        on_chunk=_on_chunk,
    )
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")
    holder["session"] = session

    task = await orchestrator.send_message(session.agent_id, "start")
    assert task is not None
    await task

    assert seen["state_at_post"] is AgentState.RUNNING
    assert seen["injected_mid_stream"] is False
    assert seen["pending"] is True
    assert seen["token"] is not None
    assert len(provider.calls) == 2, (
        "the buffered event is injected by the runtime after the turn goes idle in the "
        "same run, not by cancelling and restarting the task"
    )
    assert provider.calls[1]["messages"][-1] == {
        "role": "user",
        "content": "THINK-EVENT",
    }
    assert session.state is AgentState.FINISHED


@pytest.mark.parametrize(
    "stopped_state",
    [AgentState.CANCELLED, AgentState.ERROR],
    ids=["cancelled", "error"],
)
@pytest.mark.asyncio
async def test_post_event_to_stopped_session_stays_buffered_until_user_resumes(
    stopped_state,
):
    provider = _RecordingProvider(
        [[_Chunk(content="ok"), _Chunk(finish_reason="stop")]]
    )
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")
    session.cancel()
    session.state = stopped_state

    event = orchestrator.post_system_event(session.agent_id, "RESUME")

    assert event is not None and event.delivered is False
    assert (
        session.state is stopped_state
    ), "a stopped agent must not be restarted by an external event without user input"
    assert session.has_pending_system_events() is True
    assert provider.calls == []

    task = await orchestrator.send_message(session.agent_id, "continue")
    assert task is not None
    await task

    assert session.state is AgentState.FINISHED
    assert session.is_cancelled() is False
    assert len(provider.calls) == 1
    assert provider.calls[0]["messages"] == [
        {"role": "user", "content": "continue"},
        {"role": "user", "content": "RESUME"},
    ]
    assert event.delivered is True


# --- Background 注册表接线 -------------------------------------------------

import json

import mitocode.core.tool.builtin.context as context_module
from mitocode.core.system_event import SystemEventBuffer
from mitocode.core.tool.builtin.background import (
    BackgroundRegistry,
    BackgroundTask,
    TaskState,
)
from mitocode.core.tool.builtin.background_tools import background, background_result
from mitocode.core.tool.builtin.context import ToolContext, current_agent_id
from mitocode.core.tool.builtin.register import register_builtin_tools
from mitocode.core.tool.tool_manager import ToolManager
from mitocode.core.workspace.workspace import Workspace


async def _echo_tool(text: str) -> str:
    return f"echo:{text}"


class _Returns:
    def __init__(self, value):
        self.value = value

    async def __call__(self):
        return self.value


class _Token:
    def __init__(self):
        self.cancelled = False
        self.cancel_calls = 0

    def cancel(self):
        self.cancelled = True
        self.cancel_calls += 1


@pytest.mark.asyncio
async def test_registry_notify_called_once_and_event_delivery_blocks_collect():
    registry = BackgroundRegistry()
    calls = []

    def notify(record, on_delivered):
        calls.append((record, on_delivered))
        return _Token()

    handle = registry.launch(
        _Returns("value"), caller_id=1, timeout=10_000, notify=notify
    )
    await _wait_until(lambda: len(calls) == 1)

    record, on_delivered = calls[0]
    assert record.handle == handle
    assert record.state is TaskState.DONE
    assert record.result == "value"
    assert (
        registry.pending_notifications() == []
    ), "a task announced through a System Event must not be sent again by legacy dispatch"

    await asyncio.sleep(0.02)
    assert len(calls) == 1, "notify must run exactly once per handle"

    on_delivered()
    assert registry.was_event_delivered(handle) is True
    snapshot = await registry.collect(handle)
    assert snapshot.state is TaskState.COLLECTED
    assert snapshot.result == ""
    assert registry.was_event_delivered(handle) is True


@pytest.mark.asyncio
async def test_registry_collect_before_event_injection_cancels_pending_token():
    registry = BackgroundRegistry()
    calls = []
    token = _Token()

    def notify(record, on_delivered):
        calls.append((record, on_delivered))
        return token

    handle = registry.launch(
        _Returns("fallback-value"), caller_id=1, timeout=10_000, notify=notify
    )
    await _wait_until(lambda: len(calls) == 1)

    snapshot = await registry.collect(handle)

    assert snapshot.state is TaskState.DONE
    assert (
        snapshot.result == "fallback-value"
    ), "collecting before the event is injected still returns the result as fallback"
    assert (
        token.cancelled is True and token.cancel_calls == 1
    ), "the pending event must be cancelled so the model is not told twice"
    calls[0][1]()
    assert (
        registry.was_event_delivered(handle) is False
    ), "a stale delivery callback after collection must not flip the reason"
    second = await registry.collect(handle)
    assert second.state is TaskState.COLLECTED and second.result == ""


@pytest.mark.asyncio
async def test_registry_notify_returning_none_keeps_result_collectable_and_pending():
    registry = BackgroundRegistry()
    calls = []

    def notify(record, on_delivered):
        calls.append(record.handle)
        return None

    handle = registry.launch(
        _Returns("kept"), caller_id=1, timeout=10_000, notify=notify
    )
    await _wait_until(
        lambda: any(rec.handle == handle for rec in registry.pending_notifications())
    )

    assert calls == [handle]
    snapshot = await registry.collect(handle)
    assert snapshot.state is TaskState.DONE and snapshot.result == "kept"
    assert registry.was_event_delivered(handle) is False


@pytest.mark.asyncio
async def test_registry_notify_exception_is_isolated_and_result_stays_collectable():
    registry = BackgroundRegistry()

    def notify(record, on_delivered):
        raise RuntimeError("event sink exploded")

    handle = registry.launch(
        _Returns("survives"), caller_id=1, timeout=10_000, notify=notify
    )
    await _wait_until(
        lambda: any(rec.handle == handle for rec in registry.pending_notifications())
    )

    snapshot = await registry.collect(handle)
    assert snapshot.state is TaskState.DONE
    assert (
        snapshot.result == "survives"
    ), "a failing notification sink must not destroy the task outcome"
    assert registry.was_event_delivered(handle) is False


@pytest.mark.asyncio
async def test_registry_notify_is_skipped_for_unowned_task():
    registry = BackgroundRegistry()
    calls = []
    handle = registry.launch(
        _Returns("unowned"),
        caller_id=None,
        timeout=10_000,
        notify=lambda record, cb: calls.append(record.handle) or _Token(),
    )
    await _wait_until(
        lambda: any(rec.handle == handle for rec in registry.pending_notifications())
    )

    assert (
        calls == []
    ), "there is no agent session to receive an event for caller_id=None"
    snapshot = await registry.collect(handle)
    assert snapshot.result == "unowned"


class _EventSinkOrchestrator:
    """A minimal orchestrator double that records System Event posts."""

    def __init__(self, *, deliver_immediately=False, return_none=False):
        self.deliver_immediately = deliver_immediately
        self.return_none = return_none
        self.posted = []
        self.buffer = SystemEventBuffer()

    def post_system_event(self, agent_id, content, *, source="", on_delivered=None):
        if self.return_none:
            self.posted.append((agent_id, None, content))
            return None
        event = self.buffer.post(content, source=source, on_delivered=on_delivered)
        self.posted.append((agent_id, event, content))
        if self.deliver_immediately:
            self.inject_pending()
        return event

    def inject_pending(self):
        events = self.buffer.drain()
        for event in events:
            event.mark_delivered()
        return events


@pytest.fixture
def tool_env(monkeypatch, tmp_path):
    tm = ToolManager()
    tm.register(_echo_tool, name="Echo")
    ws = Workspace(tmp_path, "t", 2)
    ctx = ToolContext(workspace=ws, tool_manager=tm)
    monkeypatch.setattr(context_module, "_CURRENT", ctx)
    return ctx, tm


async def _launch_background_as(caller_id, call, timeout=5000):
    token = current_agent_id.set(caller_id)
    try:
        return await background(call, timeout)
    finally:
        current_agent_id.reset(token)


def _handle_from_reply(reply: str) -> str:
    return reply.split(":", 1)[0]


@pytest.mark.asyncio
async def test_background_tool_posts_system_event_with_guidance(tool_env):
    ctx, _ = tool_env
    orchestrator = _EventSinkOrchestrator()
    ctx.attach_orchestrator(orchestrator)

    reply = await _launch_background_as(7, 'Echo("hi")', 5000)
    handle = _handle_from_reply(reply)

    assert (
        "System Event" in reply
    ), "the launch reply must tell the agent to wait for the event"
    lower_reply = reply.lower()
    assert (
        "backgroundresult" in lower_reply and "fallback" in lower_reply
    ), f"the launch reply must frame BackgroundResult as fallback: {reply!r}"

    await _wait_until(lambda: len(orchestrator.posted) >= 1)
    agent_id, event, content = orchestrator.posted[0]
    assert agent_id == 7
    assert event.source == "background"
    assert handle in content and "finished (done)" in content and "echo:hi" in content
    lower = content.lower()
    assert (
        "backgroundresult" in lower and "fallback" in lower
    ), f"the event prompt must tell the agent BackgroundResult is a fallback: {content!r}"
    assert "system event" in lower and "prefer" in lower
    assert "can no longer" in lower or "cannot" in lower
    assert (
        event.delivered is False
    ), "the event stays buffered until the orchestrator injects it"


@pytest.mark.asyncio
async def test_background_result_after_event_delivery_refuses_with_distinct_message(
    tool_env,
):
    ctx, _ = tool_env
    orchestrator = _EventSinkOrchestrator(deliver_immediately=True)
    ctx.attach_orchestrator(orchestrator)

    reply = await _launch_background_as(3, 'Echo("payload")', 5000)
    handle = _handle_from_reply(reply)
    await _wait_until(lambda: len(orchestrator.posted) >= 1)

    assert ctx.background.was_event_delivered(handle) is True
    out = await background_result(handle)

    assert (
        "echo:payload" not in out
    ), "once delivered via the System Event the result must not be handed out again"
    lower = out.lower()
    assert "system event" in lower and (
        "cannot" in lower or "no longer" in lower
    ), f"BackgroundResult must explain the result was delivered via System Event: {out!r}"


@pytest.mark.asyncio
async def test_background_result_before_event_injection_collects_and_cancels_pending_event(
    tool_env,
):
    ctx, _ = tool_env
    orchestrator = _EventSinkOrchestrator(deliver_immediately=False)
    ctx.attach_orchestrator(orchestrator)

    reply = await _launch_background_as(3, 'Echo("early")', 5000)
    handle = _handle_from_reply(reply)
    await _wait_until(lambda: len(orchestrator.posted) >= 1)
    event = orchestrator.posted[0][1]

    out = await background_result(handle)

    assert (
        "echo:early" in out
    ), "BackgroundResult is still a valid fallback before injection"
    assert event.cancelled is True
    assert (
        orchestrator.inject_pending() == []
    ), "the cancelled event must not be injected later and tell the model twice"
    again = await background_result(handle)
    assert "already collected" in again.lower()


@pytest.mark.asyncio
async def test_background_result_fallback_when_orchestrator_cannot_post_event(tool_env):
    ctx, _ = tool_env
    orchestrator = _EventSinkOrchestrator(return_none=True)
    ctx.attach_orchestrator(orchestrator)

    reply = await _launch_background_as(3, 'Echo("no-event")', 5000)
    handle = _handle_from_reply(reply)
    await _wait_until(lambda: len(orchestrator.posted) >= 1)

    assert ctx.background.was_event_delivered(handle) is False
    out = await background_result(handle)
    assert "echo:no-event" in out


class _LegacyOrchestrator:
    def get_session(self, agent_id):
        return None

    async def send_message(self, agent_id, message):
        return None


@pytest.mark.asyncio
async def test_background_tool_still_works_with_legacy_orchestrator(tool_env):
    ctx, _ = tool_env
    ctx.attach_orchestrator(_LegacyOrchestrator())

    reply = await _launch_background_as(3, 'Echo("legacy")', 5000)
    handle = _handle_from_reply(reply)
    await _wait_until(
        lambda: any(
            rec.handle == handle for rec in ctx.background.pending_notifications()
        )
    )
    out = await background_result(handle)
    assert "echo:legacy" in out


@pytest.mark.asyncio
async def test_registered_tool_docs_mention_system_event_fallback():
    tm = ToolManager()
    register_builtin_tools(tm)

    docs = tm.agent_docs()
    background_doc = docs["Background"].lower()
    result_doc = docs["BackgroundResult"].lower()

    assert "system event" in background_doc
    assert "fallback" in background_doc or "fall back" in background_doc
    assert "system event" in result_doc
    assert (
        "fallback" in result_doc or "cannot" in result_doc or "no longer" in result_doc
    )


# --- 黑盒补充场景 -----------------------------------------------------------


def test_failing_callback_does_not_block_later_events_in_the_same_batch():
    session = _make_session()
    delivered: List[str] = []

    def _boom() -> None:
        raise RuntimeError("callback failed")

    session.post_system_event("A", on_delivered=_boom)
    session.post_system_event("B", on_delivered=lambda: delivered.append("b"))

    injected = session.inject_pending_system_events()

    assert [event.content for event in injected] == ["A", "B"]
    assert delivered == ["b"]
    assert session.messages[-1].message == "A\n\nB"


def test_event_posted_from_an_on_delivered_callback_waits_for_next_injection():
    session = _make_session()
    session.post_system_event(
        "first", on_delivered=lambda: session.post_system_event("second")
    )

    first_batch = session.inject_pending_system_events()

    assert [event.content for event in first_batch] == ["first"], (
        "events posted re-entrantly while marking delivered must not join the "
        "batch already being injected"
    )
    assert session.has_pending_system_events() is True
    assert session.messages[-1].message == "first"

    second_batch = session.inject_pending_system_events()
    assert [event.content for event in second_batch] == ["second"]
    assert session.messages[-1].message == "second"


@pytest.mark.asyncio
async def test_post_event_to_running_but_taskless_session_only_buffers():
    provider = _RecordingProvider([[_Chunk(content="x"), _Chunk(finish_reason="stop")]])
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")
    session.state = AgentState.RUNNING

    event = orchestrator.post_system_event(session.agent_id, "HOLD")

    assert event is not None and event.delivered is False
    assert session.has_pending_system_events() is True
    assert session.state is AgentState.RUNNING
    assert session.messages == []
    assert (
        provider.calls == []
    ), "a running state without a live task is treated as busy"


@pytest.mark.asyncio
async def test_sequential_events_posted_while_waking_do_not_duplicate_first():
    provider = _RecordingProvider(
        [[_Chunk(content="ok"), _Chunk(finish_reason="stop")]]
    )
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")

    first = orchestrator.post_system_event(session.agent_id, "FIRST")
    second = orchestrator.post_system_event(session.agent_id, "SECOND")

    assert first is not None and first.delivered is True
    assert second is not None and second.delivered is False
    assert session.has_pending_system_events() is True
    assert "FIRST" in session.build_standard_context()[0]["content"]
    assert all(
        "SECOND" not in message["content"]
        for message in session.build_standard_context()
    )
    assert session.state is AgentState.RUNNING

    await _wait_until(lambda: session.state is AgentState.FINISHED)

    contents = [message["content"] for message in provider.calls[0]["messages"]]
    assert contents == ["FIRST", "SECOND"], (
        "the second event is injected by the runtime at its next safe point "
        f"without duplicating the first, got {contents!r}"
    )


@pytest.mark.asyncio
async def test_registry_notify_fires_once_for_failed_and_timed_out_but_not_cancelled():
    registry = BackgroundRegistry()
    seen = []

    def notify(record, on_delivered):
        seen.append((record.handle, record.state, record.result))
        return None

    async def _boom():
        raise ValueError("nope")

    failed = registry.launch(_boom, caller_id=1, timeout=50_000, notify=notify)
    await _wait_until(lambda: len(seen) >= 1)
    assert seen[0][0] == failed
    assert seen[0][1] is TaskState.FAILED
    assert "ValueError" in seen[0][2]

    started = asyncio.Event()

    async def _slow():
        started.set()
        await asyncio.sleep(30)
        return "late"

    cancelled = registry.launch(_slow, caller_id=1, timeout=50_000, notify=notify)
    await started.wait()
    registry.cancel_all()
    await registry.stop_all()
    await asyncio.sleep(0.02)
    assert len(seen) == 1, (
        "teardown cancellation must not wake or notify the agent; it would "
        "resurrect a run during a session switch or shutdown"
    )
    snapshot = await registry.collect(cancelled)
    assert snapshot.state is TaskState.CANCELLED
    assert registry.was_event_delivered(cancelled) is False

    async def _hang():
        await asyncio.sleep(30)

    timed_out = registry.launch(_hang, caller_id=1, timeout=10, notify=notify)
    await _wait_until(lambda: len(seen) >= 2)
    assert seen[1][0] == timed_out
    assert seen[1][1] is TaskState.TIMEOUT
    assert "timed out" in seen[1][2]
    await registry.stop_all()


@pytest.mark.asyncio
async def test_event_notified_task_is_excluded_from_legacy_dispatch(
    mixed_registry=None,
):
    registry = BackgroundRegistry()
    tokens = []

    def notify(record, on_delivered):
        token = _Token()
        tokens.append(token)
        return token

    event_task = registry.launch(
        _Returns("event-result"), caller_id=1, timeout=10_000, notify=notify
    )
    legacy_task = registry.launch(
        _Returns("legacy-result"), caller_id=1, timeout=10_000
    )
    await _wait_until(
        lambda: {rec.handle for rec in registry.pending_notifications()}
        == {legacy_task}
    )

    pending = [rec.handle for rec in registry.pending_notifications()]
    assert pending == [legacy_task], (
        "a task announced through a System Event must not also be queued for "
        f"legacy dispatch, got {pending!r}"
    )
    assert event_task not in pending


@pytest.mark.asyncio
async def test_background_result_while_running_does_not_cancel_the_future_event(
    tool_env,
):
    ctx, tm = tool_env
    orchestrator = _EventSinkOrchestrator()
    ctx.attach_orchestrator(orchestrator)

    async def _slow_tool() -> str:
        await asyncio.sleep(0.05)
        return "slow-done"

    tm.register(_slow_tool, name="Slow")
    reply = await _launch_background_as(4, "Slow()", 5000)
    handle = _handle_from_reply(reply)

    running = await background_result(handle)
    assert "still running" in running.lower()
    assert orchestrator.posted == [], "no event before the task is terminal"

    await _wait_until(lambda: len(orchestrator.posted) >= 1)
    event = orchestrator.posted[0][1]
    assert event.cancelled is False, "a still-running check must not cancel anything"
    orchestrator.inject_pending()
    assert ctx.background.was_event_delivered(handle) is True

    first = await background_result(handle)
    second = await background_result(handle)
    for output in (first, second):
        assert "slow-done" not in output
        assert "system event" in output.lower()
        assert "cannot" in output.lower() or "no longer" in output.lower()


# --- 端到端：真实 Orchestrator + Runtime + Background 工具 -------------------


def _e2e_env(monkeypatch, tmp_path, provider):
    tm = ToolManager()
    tm.register(_echo_tool, name="Echo")
    register_builtin_tools(tm)
    ctx = ToolContext(workspace=Workspace(tmp_path, "t", 2), tool_manager=tm)
    monkeypatch.setattr(context_module, "_CURRENT", ctx)
    orchestrator = AgentOrchestrator(tool_manager=tm, default_provider=provider)
    ctx.attach_orchestrator(orchestrator)
    return tm, ctx, orchestrator


@pytest.mark.asyncio
async def test_e2e_background_result_reaches_agent_through_system_event(
    monkeypatch, tmp_path
):
    background_args = json.dumps({"call": 'Echo("bg-data")', "timeout": 5000})
    provider = _RecordingProvider(
        [
            [
                _Chunk(
                    tool_calls=[
                        _ToolCallChunk(
                            0,
                            call_id="call_bg",
                            name="Background",
                            arguments=background_args,
                        )
                    ]
                ),
                _Chunk(finish_reason="tool_calls"),
            ],
            [_Chunk(content="waiting for the event"), _Chunk(finish_reason="stop")],
            [_Chunk(content="event received"), _Chunk(finish_reason="stop")],
        ],
        delay_before={1: 0.03},
    )
    _, ctx, orchestrator = _e2e_env(monkeypatch, tmp_path, provider)
    session = await orchestrator.create_session(name="main")

    task = await orchestrator.send_message(session.agent_id, "run the background echo")
    assert task is not None
    await task
    assert session.state is AgentState.FINISHED
    assert len(provider.calls) == 3, (
        "the agent should take three model rounds: launch Background, finish its "
        "turn, then handle the System Event that was injected afterwards"
    )

    first_call_text = str(provider.calls[0]["messages"])
    second_call_text = str(provider.calls[1]["messages"])
    third_messages = provider.calls[2]["messages"]

    assert "echo:bg-data" not in str(provider.calls[0]["messages"])
    assert "echo:bg-data" not in str(
        provider.calls[1]["messages"]
    ), "the System Event must not be injected while the model is thinking in round 2"
    assert third_messages[-2] == {
        "role": "assistant",
        "content": "waiting for the event",
    }
    event_message = third_messages[-1]
    assert event_message["role"] == "user"
    content = event_message["content"]
    assert "Background task bg_1 finished (done)" in content
    assert (
        "echo:bg-data" in content
    ), "the background result must reach the model via the event"
    lower = content.lower()
    assert "backgroundresult" in lower and "fallback" in lower
    assert "system event" in lower and ("can no longer" in lower or "cannot" in lower)
    assert provider.calls[2]["messages"][-3]["role"] == "tool"

    delivered = await background_result("bg_1")
    assert "echo:bg-data" not in delivered
    assert "system event" in delivered.lower()
    assert "cannot" in delivered.lower() or "no longer" in delivered.lower()
    assert ctx.background.was_event_delivered("bg_1") is True


@pytest.mark.asyncio
async def test_e2e_background_completion_wakes_an_idle_agent(monkeypatch, tmp_path):
    provider = _RecordingProvider(
        [[_Chunk(content="got idle event"), _Chunk(finish_reason="stop")]]
    )
    _, ctx, orchestrator = _e2e_env(monkeypatch, tmp_path, provider)
    session = await orchestrator.create_session(name="main")
    assert session.state is AgentState.IDLE

    token = current_agent_id.set(session.agent_id)
    try:
        reply = await background('Echo("idle-work")', 5000)
    finally:
        current_agent_id.reset(token)
    assert reply.startswith("bg_1:")

    await _wait_until(
        lambda: session.state is AgentState.FINISHED and len(provider.calls) == 1
    )

    prompt = provider.calls[0]["messages"][-1]
    assert prompt["role"] == "user"
    assert "Background task bg_1 finished (done)" in prompt["content"]
    assert "echo:idle-work" in prompt["content"]
    assert "system event" in prompt["content"].lower()
    assert ctx.background.was_event_delivered("bg_1") is True
    delivered = await background_result("bg_1")
    assert "echo:idle-work" not in delivered


# --- 审查 Round 1 回归测试：重入/取消/推理残留 -----------------------------


@pytest.mark.asyncio
async def test_idle_wake_reentrant_post_from_on_delivered_starts_only_one_run():
    provider = _RecordingProvider(
        [[_Chunk(content="answer"), _Chunk(finish_reason="stop")]]
    )
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")
    posted_in_callback: List[Any] = []

    def _on_delivered() -> None:
        posted_in_callback.append(
            orchestrator.post_system_event(session.agent_id, "SECOND")
        )

    first = orchestrator.post_system_event(
        session.agent_id, "FIRST", on_delivered=_on_delivered
    )

    assert first is not None and first.delivered is True
    assert len(posted_in_callback) == 1
    second = posted_in_callback[0]
    assert second is not None and second.delivered is False, (
        "an event posted by a delivery callback while the wake is in progress "
        "must be buffered, not injected as a second concurrent wake"
    )
    live_tasks = [
        task
        for task in orchestrator._tasks.values()  # pylint: disable=protected-access
        if task is not None and not task.done()
    ]
    assert (
        len(live_tasks) == 1
    ), f"an idle wake must track exactly one run task, got {len(live_tasks)}"

    await _wait_until(lambda: session.state is AgentState.FINISHED)

    assert len(provider.calls) == 1, (
        "re-entrant posting from on_delivered must not start a second run loop; "
        f"provider was called {len(provider.calls)} times"
    )
    assert [m["content"] for m in provider.calls[0]["messages"]] == [
        "FIRST",
        "SECOND",
    ], "the re-entrant event is injected at the runtime's top-of-loop safe point"
    assert session.state is AgentState.FINISHED


def test_inject_resume_discards_pending_reasoning_from_cancelled_round():
    session = _make_session()
    session.append_reasoning_delta("STALE-FROM-CANCELLED-ROUND")
    session.cancel()
    session.post_system_event("wake")

    session.inject_pending_system_events(resume=True)
    session.append_assistant_delta("fresh answer")

    last = session.build_standard_context()[-1]
    assert last["role"] == "assistant"
    assert last["content"] == "fresh answer"
    assert "reasoning_content" not in last, (
        "reasoning left over from an interrupted round must not be replayed on "
        "the answer produced after a wake-injection"
    )


@pytest.mark.asyncio
async def test_callback_cancelling_during_top_injection_prevents_model_call():
    provider = _RecordingProvider(
        [[_Chunk(content="must not run"), _Chunk(finish_reason="stop")]]
    )
    session = _make_session(provider=provider)

    def _cancel() -> None:
        session.cancel()

    session.post_system_event("WAKE", on_delivered=_cancel)

    events = [event async for event in AgentRuntime.run(session)]

    assert provider.calls == [], (
        "a cancellation requested by an on_delivered callback at the top "
        "injection point must stop the run before provider.chat"
    )
    assert any(event.get("event") == "system.cancelled" for event in events)
    assert session.is_cancelled() is True


@pytest.mark.asyncio
async def test_cancel_from_finished_standard_consumer_prevents_event_injection():
    provider = _RecordingProvider(
        [[_Chunk(content="hi"), _Chunk(finish_reason="stop")]]
    )
    session = _make_session(provider=provider)
    session.append_user_prompt("ask")
    events: List[Dict[str, Any]] = []

    async for event in AgentRuntime.run(session):
        events.append(event)
        if event.get("event") == "system.finished.standard":
            session.post_system_event("LATE-AFTER-CANCEL")
            session.cancel()

    assert provider.calls and len(provider.calls) == 1
    assert _user_contains(session, "LATE-AFTER-CANCEL") is False, (
        "an event posted by a consumer that cancelled on finished.standard "
        "must not be injected into the cancelled run"
    )
    assert session.has_pending_system_events() is True
    cancelled = [e for e in events if e.get("event") == "system.cancelled"]
    assert len(cancelled) == 1
    assert events[-1] == {"event": "system.cancelled"}


# --- PR #42 评论区 Review 回归测试 ------------------------------------------


@pytest.mark.asyncio
async def test_cancel_immediately_after_idle_wake_does_not_leave_session_stuck_running():
    provider = _RecordingProvider(
        [[_Chunk(content="resumed"), _Chunk(finish_reason="stop")]]
    )
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")

    orchestrator.post_system_event(session.agent_id, "FIRST")
    await orchestrator.cancel_agent(session.agent_id)
    await _wait_until(lambda: session.state is AgentState.CANCELLED)

    assert (
        orchestrator._tasks.get(session.agent_id)
        is None  # pylint: disable=protected-access
    ), "a wake task cancelled before it started must still release its task slot"
    assert (
        provider.calls == []
    ), "a task cancelled before its first step never calls chat"

    late = orchestrator.post_system_event(session.agent_id, "SECOND")
    assert late is not None and late.delivered is False
    assert session.has_pending_system_events() is True
    assert session.state is AgentState.CANCELLED
    assert provider.calls == []

    task = await orchestrator.send_message(session.agent_id, "user turn")
    assert task is not None
    await task

    assert session.state is AgentState.FINISHED
    assert provider.calls[0]["messages"][-1] == {
        "role": "user",
        "content": "SECOND",
    }


def test_callback_cancelling_a_later_event_in_same_batch_cannot_mislabel_it():
    session = _make_session()
    delivered: List[str] = []
    second_holder: Dict[str, SystemEvent] = {}

    def _cancel_later() -> None:
        second_holder["second"].cancel()

    session.post_system_event("A", on_delivered=_cancel_later)
    second_holder["second"] = session.post_system_event(
        "B", on_delivered=lambda: delivered.append("B")
    )

    injected = session.inject_pending_system_events()

    assert [event.content for event in injected] == ["A", "B"]
    second = second_holder["second"]
    assert second.delivered is True, (
        "B was already appended to the merged prompt, so it is delivered even if "
        "A's callback tries to cancel it"
    )
    assert second.cancelled is False
    assert delivered == ["B"]
    assert session.messages[-1].message == "A\n\nB"


def test_buffer_rejects_reposting_queued_delivered_or_cancelled_events():
    first_buffer = SystemEventBuffer()
    queued = first_buffer.post("queued")

    with pytest.raises(ValueError):
        first_buffer.post(queued)
    other_buffer = SystemEventBuffer()
    with pytest.raises(ValueError):
        other_buffer.post(queued)

    assert first_buffer.pending_count() == 1
    assert first_buffer.drain() == [queued]
    with pytest.raises(ValueError):
        other_buffer.post(queued)

    delivered = SystemEvent("delivered")
    delivered.mark_delivered()
    with pytest.raises(ValueError):
        first_buffer.post(delivered)

    cancelled = SystemEvent("cancelled")
    cancelled.cancel()
    with pytest.raises(ValueError):
        first_buffer.post(cancelled)

    assert first_buffer.drain() == []


class _CrashOnceProvider(_SampleChatProvider):
    """First chat posts a System Event then raises; later chats succeed."""

    def __init__(self, on_first_chat=None):
        self.on_first_chat = on_first_chat
        self.calls: List[List[Dict[str, Any]]] = []

    async def chat(self, tools=None, messages=None, **kwargs):
        self.calls.append([dict(message) for message in messages or []])
        call_index = len(self.calls) - 1
        if call_index == 0:
            if self.on_first_chat is not None:
                self.on_first_chat()
            raise RuntimeError("provider exploded")
        rounds = [_Chunk(content="recovered"), _Chunk(finish_reason="stop")]

        async def _stream():
            for chunk in rounds:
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


@pytest.mark.asyncio
async def test_event_queued_during_failed_run_is_delivered_after_error():
    holder: Dict[str, Any] = {}

    def _post_during_failure() -> None:
        holder["event"] = orchestrator.post_system_event(
            holder["session"].agent_id, "DURING-CRASH"
        )

    provider = _CrashOnceProvider(_post_during_failure)
    orchestrator = AgentOrchestrator(default_provider=provider)
    session = await orchestrator.create_session(name="main")
    holder["session"] = session

    task = await orchestrator.send_message(session.agent_id, "start")
    assert task is not None
    await task

    await _wait_until(
        lambda: session.state is AgentState.FINISHED and len(provider.calls) == 2
    )
    assert holder["event"].delivered is True
    assert provider.calls[1][-1] == {"role": "user", "content": "DURING-CRASH"}
    assert session.state is AgentState.FINISHED


@pytest.mark.asyncio
async def test_reset_sessions_settles_pending_system_events_as_delivered():
    orchestrator = AgentOrchestrator(
        default_provider=_RecordingProvider(
            [[_Chunk(content="x"), _Chunk(finish_reason="stop")]]
        )
    )
    session = await orchestrator.create_session(name="main")
    delivered: List[str] = []
    event = session.post_system_event(
        "queued before switch", on_delivered=lambda: delivered.append("done")
    )

    await orchestrator.reset_sessions()

    assert event.delivered is True
    assert delivered == ["done"]
    assert orchestrator.get_session(session.agent_id) is None


@pytest.mark.asyncio
async def test_serialize_and_restore_preserves_pending_system_events(monkeypatch):
    from mitocode.cli.sessions import (
        restore_agent_messages,
        serialize_tree,
        validate_record,
    )

    orchestrator = AgentOrchestrator(
        default_provider=_RecordingProvider(
            [[_Chunk(content="x"), _Chunk(finish_reason="stop")]]
        )
    )
    session = await orchestrator.create_session(name="main")
    session.post_system_event("queued result with secret-token", source="background")
    session.append_user_prompt("saved history")

    record = serialize_tree(
        orchestrator,
        main_agent_id=session.agent_id,
        session_id="switch-session",
        title="Title",
        created_at="2026-12-20T00:00:00Z",
        updated_at="2026-12-20T00:00:00Z",
        model="stub",
        workspace="/tmp/ws",
        secrets=("secret-token",),
    )

    assert validate_record(record) is None
    agent_record = record["agents"][0]
    assert agent_record["pending_system_events"] == [
        "queued result with ***"
    ], "pending events must be persisted and scrubbed of secrets"

    bad_record = json.loads(json.dumps(record))
    bad_record["agents"][0]["pending_system_events"] = "not-a-list"
    assert validate_record(bad_record) is not None
    bad_entries = json.loads(json.dumps(record))
    bad_entries["agents"][0]["pending_system_events"] = [123]
    assert validate_record(bad_entries) is not None

    restored = _make_session()
    restore_agent_messages(restored, agent_record)
    assert restored.has_pending_system_events() is True
    assert "queued result" not in str(
        restored.build_standard_context()
    ), "restored pending event should wait in the buffer until the next safe point"
    restored.inject_pending_system_events()
    assert restored.build_standard_context()[-1] == {
        "role": "user",
        "content": "queued result with ***",
    }


@pytest.mark.asyncio
async def test_switching_session_preserves_queued_background_result_and_blocks_old_claim():
    from mitocode.cli.sessions import restore_agent_messages, serialize_tree

    orchestrator = AgentOrchestrator(
        default_provider=_RecordingProvider(
            [[_Chunk(content="x"), _Chunk(finish_reason="stop")]]
        )
    )
    session = await orchestrator.create_session(name="main")
    session.state = AgentState.RUNNING
    registry = BackgroundRegistry()

    def _notify(record, on_delivered):
        return orchestrator.post_system_event(
            session.agent_id,
            f"finished {record.handle}: {record.result}",
            source="background",
            on_delivered=on_delivered,
        )

    handle = registry.launch(
        _Returns("saved-value"),
        caller_id=session.agent_id,
        timeout=10_000,
        notify=_notify,
    )
    await _wait_until(lambda: session.has_pending_system_events())

    record = serialize_tree(
        orchestrator,
        main_agent_id=session.agent_id,
        session_id="switch-session",
        title="Title",
        created_at="c",
        updated_at="u",
        model="m",
        workspace="/w",
    )
    assert record["agents"][0]["pending_system_events"] == [
        f"finished {handle}: saved-value"
    ]

    await orchestrator.reset_sessions()
    assert registry.was_event_delivered(handle) is True
    old_claim = await registry.collect(handle)
    assert old_claim.state is TaskState.COLLECTED and old_claim.result == ""

    new_orchestrator = AgentOrchestrator(
        default_provider=_RecordingProvider(
            [[_Chunk(content="x"), _Chunk(finish_reason="stop")]]
        )
    )
    new_session = await new_orchestrator.create_session(name="main")
    assert new_session.agent_id == session.agent_id, "agent ids are reused after reset"
    restore_agent_messages(new_session, record["agents"][0])

    assert (
        new_session.state is AgentState.IDLE
    ), "restoring a session must not auto-wake it or redirect the old completion"
    assert new_session.has_pending_system_events() is True
    assert [e.content for e in new_session.system_events.pending_events()] == [
        f"finished {handle}: saved-value"
    ]
