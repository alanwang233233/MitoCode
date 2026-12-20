"""Conversation state container for a single agent session."""

import asyncio
import json
from typing import List, Any, Dict, Callable, Optional

from loguru import logger as loguru_logger

from mitocode.core.system_event import (
    SystemEvent,
    SystemEventBuffer,
    format_system_events,
)
from mitocode.core.tool.tool_manager import ToolManager

from .agent_node import AgentNode
from .agent_state import AgentState

# noinspection PyProtectedMember
from ..chat_provider.sample_chat_provider import _SampleChatProvider

logger = loguru_logger.bind(name=__name__)

AGENT_ID_PLACEHOLDER = "{id}"
"""The literal a system prompt may use to name the agent it seeds.

Substituted with the session's own ``agent_id`` when the prompt becomes the
first message block, so every session built from the shared persona speaks
as itself.  A session that has no id (the ``-1`` default of a directly
constructed :class:`AgentSession`) keeps the placeholder visible, the same
honesty ``render_text`` applies to ``{workspace}`` without a workspace.
"""

#: Marks ``{id}`` occurrences that arrived inside inserted data -- the
#: workspace path the builder quoted -- for the duration of the substitution.
#: The sentinel carries no braces, so the blanket replace cannot see it, and
#: the restore puts the authored path back byte for byte.
_ID_PROTECT = "\x00id-placeholder\x00"


def render_agent_id(
    text: str, agent_id: Optional[int], workspace: Optional[str] = None
) -> str:
    """Substitute :data:`AGENT_ID_PLACEHOLDER` in *text* when an id exists.

    Args:
        text: Prompt text, possibly carrying ``{id}``.
        agent_id: The session's id, or ``None``/negative when it has none.
        workspace: The workspace path the prompt already quotes, when known.
            It is data, not instruction: occurrences of the placeholder inside
            it survive the substitution, so a directory named with a literal
            ``{id}`` is not silently renamed in the persona's eyes.

    Returns:
        *text* with every ``{id}`` replaced by *agent_id* when the id is a
        real one; *text* unchanged otherwise.  Braces are not escaped, so the
        only sequences this can never corrupt are ones that do not contain
        the literal -- ``{idx}`` and friends stay as written, while a doubled
        ``{{id}}`` degrades to ``{<agent_id>}``.  A prompt is prose and code,
        not a format string: only this one named placeholder is substituted,
        and only outside the protected workspace path.
    """
    if agent_id is None or agent_id < 0 or AGENT_ID_PLACEHOLDER not in text:
        return text
    protected = text
    if workspace:
        raw = str(workspace)
        if AGENT_ID_PLACEHOLDER in raw:
            protected = protected.replace(
                raw, raw.replace(AGENT_ID_PLACEHOLDER, _ID_PROTECT)
            )
    rendered = protected.replace(AGENT_ID_PLACEHOLDER, str(agent_id))
    return rendered.replace(_ID_PROTECT, AGENT_ID_PLACEHOLDER)


class _MessageBlock:
    """Base class for all message elements in the conversation history."""

    def __init__(self):
        self.finished: bool = False


class _PlainTextMessageBlock(_MessageBlock):
    """Represents standard text messages from the user or the assistant."""

    def __init__(self, role: str, message: str = ""):
        super().__init__()
        self.role: str = role
        self.message: str = message
        # Replayable reasoning captured before this block was created; only
        # assistant blocks ever carry it into the standard context.
        self.reasoning_content: str = ""
        # Text blocks are considered valid for context building immediately
        self.finished: bool = True

    def append(self, delta: str):
        """Append a streaming text delta to this block's message."""
        self.message += delta


class _SystemEventMessageBlock(_PlainTextMessageBlock):
    """A user-role prompt injected from the session's System Event buffer.

    Subclasses the plain text block so it serializes, renders and persists
    exactly like any other user prompt; the type only marks provenance for
    readers and tests.
    """

    def __init__(self, message: str, source: str = ""):
        """Store the merged event prompt as a user message.

        Args:
            message: Joined System Event contents to inject.
            source: Optional label of the triggering producer, when every
                injected event shared one.
        """
        super().__init__("user", message)
        self.source = source
        self.is_system_event = True


class _ToolCallMessageBlock(_MessageBlock):
    """Represents an assistant's request to call a tool/function."""

    def __init__(self, name: str, call_id: str):
        super().__init__()
        self.name = name
        self.id = call_id
        self.arguments_string = ""
        self.parameter: Dict[str, Any] = {}
        # Reasoning streamed before this tool call; replayed on the merged
        # tool_calls assistant message by build_standard_context.
        self.reasoning_content: str = ""

        self.parse_error: str | None = None

    def append_argument_chunk(self, delta: str):
        """Append a streaming chunk of raw JSON tool arguments."""
        self.arguments_string += delta

    def finish(self):
        """Finalizes the tool call by safely parsing the argument string."""
        self.finished = True
        if self.arguments_string:
            try:
                self.parameter = json.loads(self.arguments_string)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse tool arguments for {self.name}: {e}")
                self.parse_error = f"JSON parsing failed: {e}"
                self.parameter = {}
        else:
            self.parameter = {}

    def to_standard(self) -> Dict[str, Any]:
        """Converts the internal block to the standard OpenAI tool call format."""
        if not self.finished:
            return {}
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_string,
            },
        }


class _ToolResultMessageBlock(_MessageBlock):
    """Stores the execution results returned from local tools.

    Attributes:
        success: Whether the tool call succeeded.  The runtime decides this
            and it is carried here so the outcome survives a save and a
            reload; the content alone cannot tell a failure from a success.
    """

    def __init__(self, tool_call_id: str, result: str, success: bool = True):
        """Store the result and its outcome.

        Args:
            tool_call_id: Id of the call this result answers.
            result: The tool's output.
            success: Whether the call succeeded.  Defaults to ``True`` for
                the callers that have no failure to report.
        """
        super().__init__()
        self.role = "tool"
        self.tool_call_id = tool_call_id
        self.content = result
        self.success = success
        self.finished = True


class AgentSession:  # pylint: disable=too-many-instance-attributes
    """Stateful conversation container for one agent.

    Holds the message history as a list of internal message blocks, merges
    tools from an optional :class:`ToolManager` with user-supplied tools and
    schemas, tracks tree relationships (``parent_id`` / ``sub_agent_ids``)
    and lifecycle :class:`AgentState`, exposes cooperative cancellation, and
    converts the history into provider-compatible dicts via
    :meth:`build_standard_context`.

    A non-empty ``system_prompt`` is seeded as the first message block, so it
    precedes every user and assistant turn in the context.  Managed tools are
    snapshotted at construction time; call :meth:`refresh_tools` to pick up
    tools registered afterwards (for example by an MCP refresh).

    Attributes:
        provider: The chat provider used by the runtime.
        messages: Ordered internal message blocks forming the context.
        system_prompt: The role instructions seeded as the first message.
        tools_map: Merged name-to-callable mapping available to this agent.
        tool_schemas: OpenAI-compatible tool schemas for ``chat`` requests.
        state: Current lifecycle state (idle/running/finished/...).
    """

    @staticmethod
    def factory(**settings) -> "AgentSession":
        """
        Create and return a new :class:`AgentSession`.

        Keyword arguments override the factory-level defaults set in
        :meth:`__init__`.

        Args:
            **settings: Settings accepted by :class:`AgentSession`, e.g.
                ``provider``, ``tools_map``, ``tool_schemas``,
                ``tool_manager``, ``on_end``, ``system_prompt``.

        Returns:
            AgentSession: A freshly constructed session instance.
        """
        return AgentSession(**settings)

    def __init__(self, **settings):
        provider: Optional[_SampleChatProvider] = settings.get("provider", None)
        # The user-supplied collections are kept intact so that
        # :meth:`refresh_tools` can rebuild the merged view without losing
        # them: only the managed half of the merge is allowed to change.
        self._user_tools_map: Dict[str, Callable] = dict(
            settings.get("tools_map") or {}
        )
        self._user_tool_schemas: List[Dict[str, Any]] = list(
            settings.get("tool_schemas") or []
        )
        tool_manager = settings.get("tool_manager", None)
        self.agent_id: int = settings.get("agent_id", -1)
        self.name: str = settings.get("name", "")
        self.description: str = settings.get("description", "")
        self.parent_id: int | None = settings.get("parent_id", None)
        self.system_prompt: str = render_agent_id(
            settings.get("system_prompt", "") or "",
            self.agent_id,
            workspace=settings.get("workspace"),
        )
        # Kept for readers that want to know which root this session's prompt
        # quotes; the path tools read their root from the ToolContext instead.
        self.workspace: Optional[str] = (
            str(settings["workspace"]) if settings.get("workspace") else None
        )
        self.sub_agent_ids: List[int] = []
        self.state: AgentState = AgentState.DEFAULT

        if not provider:
            raise ValueError("Provider is required.")
        if not isinstance(provider, _SampleChatProvider):
            raise TypeError("Provider must be an instance of _SampleChatProvider.")
        if tool_manager is not None and not isinstance(tool_manager, ToolManager):
            raise TypeError("tool_manager must be an instance of ToolManager.")

        tools_map, tool_schemas = self._merge_tools(tool_manager)

        self.provider = provider
        self.messages: List[_MessageBlock] = []
        # The prompt goes first and before any user message, so every later
        # turn sees the same role instructions.
        if self.system_prompt:
            self.messages.append(_PlainTextMessageBlock("system", self.system_prompt))
        self.tools_map: Dict[str, Callable] = tools_map
        self.tool_schemas = tool_schemas
        self.tool_manager: ToolManager | None = tool_manager
        self._cancel_event = asyncio.Event()
        # Reasoning text streamed in the current round that no assistant block
        # has claimed yet; claimed first-come-first-served by the next block
        # created for this round, or sealed into a bare assistant message at
        # finish so it is never silently dropped.
        self._pending_reasoning: str = ""
        # Prompt fragments posted by other components.  They stay here until
        # an allowed injection point drains them into the conversation; see
        # mitocode.core.system_event for the contract.
        self.system_events: SystemEventBuffer = SystemEventBuffer()

    def post_system_event(
        self,
        content: str,
        *,
        source: str = "",
        on_delivered: Optional[Callable[[], None]] = None,
    ) -> SystemEvent:
        """Queue a System Event for injection at the next allowed moment.

        The buffer is the only thing touched here: no injection happens in
        this method, so a producer cannot accidentally write into a session
        that is mid-stream or mid-tool-call.  Use
        :meth:`inject_pending_system_events` at an allowed injection point.

        Args:
            content: Prompt text to inject.
            source: Optional producer label for diagnostics.
            on_delivered: Optional callback fired once if/when the event is
                injected into the conversation.

        Returns:
            The queued :class:`SystemEvent` handle, which can be cancelled
            while still buffered.
        """
        return self.system_events.post(
            content, source=source, on_delivered=on_delivered
        )

    def has_pending_system_events(self) -> bool:
        """Return whether an active System Event is waiting for injection."""
        return self.system_events.has_pending()

    def inject_pending_system_events(
        self, *, resume: bool = False
    ) -> List[SystemEvent]:
        """Drain pending System Events into one user message at a safe point.

        Callers must only call this at an allowed injection point: while the
        session is idle, or after all tool results of the current round have
        been written and before the next model request.  Never call it while
        a tool is executing or a model response is streaming.

        Args:
            resume: Clear the cancellation flag before building the next
                request.  Used when an idle session is awakened for an event;
                runtime-level injection after a tool result leaves the flag
                alone so a pending cancellation still stops the run.

        Returns:
            The events that were injected, in FIFO order.  Empty when there
            was nothing pending (no message is appended in that case).
        """
        events = self.system_events.drain()
        if not events:
            return []
        if resume:
            self._cancel_event.clear()
            # A wake-injected event starts a fresh round, like a new user
            # prompt.  Reasoning left buffered by an interrupted round belongs
            # to no assistant message and must not replay onto the next one.
            self._pending_reasoning = ""
        sources = {event.source for event in events}
        source = next(iter(sources)) if len(sources) == 1 else ""
        self.messages.append(
            _SystemEventMessageBlock(format_system_events(events), source=source)
        )
        self._commit_system_events_delivered(events)
        return events

    @staticmethod
    def _commit_system_events_delivered(events: List[SystemEvent]) -> None:
        """Mark a whole injected batch delivered before firing any callback.

        The merged user message already contains every event in *events*, so
        all of their delivered flags must be committed first.  Otherwise an
        earlier event's ``on_delivered`` callback could cancel a later event
        that is already in the prompt, leaving its state inconsistent.

        Args:
            events: Active events just appended to the conversation.
        """
        for event in events:
            event.mark_delivered(notify=False)
        for event in events:
            event.notify_delivered()

    def settle_pending_system_events(self) -> List[SystemEvent]:
        """Consume queued events when the session itself is being discarded.

        Called by orchestrator teardown after the caller has had its chance to
        save the conversation.  The prompts will not be injected into this
        session anymore, but producers are told they were delivered so a
        Background result cannot later be claimed again or redirected to a
        new session that reuses the same agent id.

        Returns:
            The consumed events in FIFO order.
        """
        events = self.system_events.drain()
        if not events:
            return []
        self._commit_system_events_delivered(events)
        return events

    def _merge_tools(
        self, tool_manager: ToolManager | None
    ) -> tuple[Dict[str, Callable], List[Dict[str, Any]]]:
        """Merge managed and user-supplied tools and schemas.

        User entries win on a name collision, for both the callable mapping and
        the schema list.  Managed schemas missing a ``function``/``name`` pair
        are skipped; user schemas without a name are kept by object identity so
        a caller that passes one does not silently lose it.  Without a manager
        the user collections are copied as-is.

        Args:
            tool_manager: The registry to snapshot, or ``None`` when the
                session only uses user-supplied tools.

        Returns:
            A ``(tools_map, tool_schemas)`` tuple suitable for assigning to the
            session attributes.
        """
        if not tool_manager:
            return dict(self._user_tools_map), list(self._user_tool_schemas)

        tools_map = {**tool_manager.tools_map(), **self._user_tools_map}

        merged = {
            s["function"]["name"]: s
            for s in tool_manager.tool_schemas("agent")
            if "function" in s and "name" in s["function"]
        }
        for schema in self._user_tool_schemas:
            name = schema.get("function", {}).get("name")
            if name:
                merged[name] = schema
            else:
                merged[id(schema)] = schema
        return tools_map, list(merged.values())

    def refresh_tools(self) -> None:
        """Re-snapshot managed tools while keeping user-supplied ones.

        Rebuilds :attr:`tools_map` and :attr:`tool_schemas` from the session's
        :class:`ToolManager`, which is what makes tools registered after the
        session was constructed (e.g. by an MCP refresh) visible to it.  The
        merged result is identical in shape to the one built at construction
        time, including user tools overriding managed ones of the same name.

        Nothing else changes: the message history, provider, cancellation
        state, lifecycle state and tree fields are left untouched, so a refresh
        is safe in the middle of an idle session.
        """
        self.tools_map, self.tool_schemas = self._merge_tools(self.tool_manager)

    def get_tool_docs_for_human(self) -> Dict[str, str]:
        """Return human-readable documentation for all managed tools."""
        if not self.tool_manager:
            return {}
        return self.tool_manager.human_docs()

    def get_tool_docs_for_agent(self) -> Dict[str, str]:
        """Return agent-facing documentation for all managed tools."""
        if not self.tool_manager:
            return {}
        return self.tool_manager.agent_docs()

    def cancel(self):
        """Signals the session to halt its current run stream."""
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        """Return True if cancellation has been requested for this session."""
        return self._cancel_event.is_set()

    def append_user_prompt(self, prompt: str):
        """Adds a user prompt to the context and clears any prior cancellation."""
        self._cancel_event.clear()  # Reset cancellation state before new run
        # A new user turn starts a fresh round: reasoning left over from an
        # interrupted round (e.g. a cancellation mid-stream) belongs to no
        # assistant message and is discarded here.
        self._pending_reasoning = ""
        self.messages.append(_PlainTextMessageBlock("user", prompt))

    def append_reasoning_delta(self, delta: str):
        """Accumulates streamed reasoning text for this round's assistant turn.

        The buffer is claimed by the first assistant block created afterwards
        (text or tool call), or sealed into a bare assistant message by
        :meth:`seal_round_reasoning` when the round produced nothing else.

        Args:
            delta: One piece of model reasoning text.
        """
        self._pending_reasoning += delta

    def _take_pending_reasoning(self) -> str:
        """Return the pending reasoning buffer and clear it.

        Returns:
            The reasoning text accumulated so far in this round, possibly
            empty.
        """
        pending, self._pending_reasoning = self._pending_reasoning, ""
        return pending

    def append_assistant_delta(self, delta: str):
        """Appends streaming text chunks to the latest assistant message."""
        if (
            not self.messages
            or not isinstance(self.messages[-1], _PlainTextMessageBlock)
            or self.messages[-1].role != "assistant"
        ):
            block = _PlainTextMessageBlock("assistant", delta)
            block.reasoning_content = self._take_pending_reasoning()
            self.messages.append(block)
        else:
            self.messages[-1].append(delta)

    def append_tool_call_block(self, name: str, call_id: str) -> _ToolCallMessageBlock:
        """Creates and appends a tool call block, claiming pending reasoning.

        Args:
            name: Tool function name streamed by the provider.
            call_id: Tool call id streamed by the provider.

        Returns:
            The newly created block, for the runtime to stream argument
            chunks into.
        """
        block = _ToolCallMessageBlock(name, call_id)
        block.reasoning_content = self._take_pending_reasoning()
        self.messages.append(block)
        return block

    def seal_round_reasoning(self):
        """Persists unclaimed reasoning as a bare assistant message.

        A round that streamed reasoning but produced neither text nor tool
        calls would otherwise lose it. Idempotent: with an empty buffer it
        appends nothing.
        """
        if not self._pending_reasoning:
            return
        block = _PlainTextMessageBlock("assistant", "")
        block.reasoning_content = self._take_pending_reasoning()
        self.messages.append(block)

    def build_standard_context(self) -> List[Dict[str, Any]]:
        """Compiles internal message blocks into a provider-compatible JSON list.

        Assistant messages replay their streamed reasoning as the OpenAI
        compatible ``reasoning_content`` field when one was captured: a plain
        text assistant message carries its own, and a merged ``tool_calls``
        assistant message takes the first non-empty reasoning among its
        blocks. The key is omitted entirely when empty, so turns without
        thinking compile to exactly the same dicts as before.
        """
        context = []
        tool_calls = []
        tool_reasoning = ""

        def _flush_tool_calls():
            """Emit the accumulated tool-call run as one assistant message."""
            nonlocal tool_calls, tool_reasoning
            if not tool_calls:
                return
            message: Dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_calls,
            }
            if tool_reasoning:
                message["reasoning_content"] = tool_reasoning
            context.append(message)
            tool_calls = []
            tool_reasoning = ""

        for block in self.messages:
            if not block.finished:
                continue

            if isinstance(block, _PlainTextMessageBlock):
                _flush_tool_calls()
                message = {"role": block.role, "content": block.message}
                if block.role == "assistant" and block.reasoning_content:
                    message["reasoning_content"] = block.reasoning_content
                context.append(message)
            elif isinstance(block, _ToolCallMessageBlock):
                if not tool_reasoning and block.reasoning_content:
                    tool_reasoning = block.reasoning_content
                tool_calls.append(block.to_standard())
            elif isinstance(block, _ToolResultMessageBlock):
                _flush_tool_calls()
                context.append(
                    {
                        "role": block.role,
                        "tool_call_id": block.tool_call_id,
                        "content": block.content,
                    }
                )

        # Catch any trailing tool calls at the end of the history
        _flush_tool_calls()

        return context

    def to_agent_node(self) -> AgentNode:
        """Builds a pure-data :class:`AgentNode` snapshot for TUI rendering."""
        return AgentNode(
            id=self.agent_id,
            name=self.name,
            description=self.description,
            parent_id=self.parent_id,
            sub_agent_ids=list(self.sub_agent_ids),
            state=self.state.value,
        )
