"""System Event: prompt fragments delivered to an agent at safe moments.

Components outside the agent loop — a finished Background task, a watcher, a
future hook — sometimes need to tell a running agent something.  Writing a
message straight into the conversation is unsafe: it can land while the agent
is streaming a model response or in the middle of a tool call.  A
:class:`SystemEventBuffer` separates *saying something* from *injecting it*:

* any component calls :meth:`SystemEventBuffer.post` (directly or through
  :meth:`~mitocode.core.agent.agent_session.AgentSession.post_system_event`);
* the event waits in the buffer until
  :meth:`~mitocode.core.agent.agent_session.AgentSession.inject_pending_system_events`
  is called at an allowed injection point — while the agent is idle, or right
  after a tool call returned and before the next model request.

Each :class:`SystemEvent` is a plain prompt fragment.  When one or more events
are injected together they are merged into a single ``user`` message joined by
a blank line, so the model sees one uninterrupted prompt rather than several
back-to-back user turns.

The optional ``on_delivered`` callback is how a producer learns that its event
actually reached the conversation.  The Background registry uses it to mark a
result as spent so ``BackgroundResult`` can no longer claim it.  A producer can
also :meth:`SystemEvent.cancel` a still-buffered event — for example when the
result was collected through a fallback path first — and a cancelled event is
never injected or reported as delivered.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Deque, List, Optional, Union

from loguru import logger as loguru_logger

logger = loguru_logger.bind(name=__name__)

#: Callback fired once when an event has been appended to the conversation.
OnDelivered = Callable[[], None]


class SystemEvent:
    """One prompt fragment waiting to be injected into an agent session.

    Attributes:
        content: The prompt text injected verbatim into the conversation.
        source: Optional producer label for diagnostics (for example
            ``"background"``).  Never included in the injected prompt unless
            the content itself carries it.
    """

    def __init__(
        self,
        content: str,
        *,
        source: str = "",
        on_delivered: Optional[OnDelivered] = None,
    ) -> None:
        """Create an active event.

        Args:
            content: Prompt text to inject.  Must be a non-blank string; a
                blank system event would add an empty user turn with nothing
                for the model to act on, which is almost always a bug at the
                producer rather than a meaningful prompt.
            source: Optional producer label for diagnostics.
            on_delivered: Optional zero-argument callback invoked exactly once
                after the event is injected into the conversation.  Exceptions
                from it are logged and swallowed so bookkeeping cannot break
                an agent turn.

        Raises:
            TypeError: If *content* is not a string.
            ValueError: If *content* is empty or whitespace only.
        """
        if not isinstance(content, str):
            raise TypeError(
                f"system event content must be a string, got {type(content).__name__}"
            )
        if not content.strip():
            raise ValueError("system event content must not be empty or blank")
        self.content: str = content
        self.source: str = source
        self._on_delivered: Optional[OnDelivered] = on_delivered
        self._delivered: bool = False
        self._cancelled: bool = False
        self._queued_ever: bool = False

    def _claim_queue_slot(self) -> None:
        """Reserve this event for one queue posting.

        A SystemEvent carries one-shot delivery state and callback.  Queueing
        the same object twice would put its text in front of the model twice
        while only one callback can fire, so the buffer rejects a second post
        instead of silently duplicating or dropping it.

        Raises:
            ValueError: If this object was already posted to a buffer.
        """
        if self._queued_ever:
            raise ValueError(
                "this SystemEvent was already queued; create a fresh SystemEvent "
                "for each post"
            )
        self._queued_ever = True

    @property
    def delivered(self) -> bool:
        """Whether this event has been injected into a conversation."""
        return self._delivered

    @property
    def cancelled(self) -> bool:
        """Whether this event was cancelled before delivery."""
        return self._cancelled

    @property
    def active(self) -> bool:
        """Whether this event is still eligible for injection."""
        return not self._delivered and not self._cancelled

    def cancel(self) -> None:
        """Cancel a still-pending event.

        Idempotent.  An event that was already delivered is left delivered:
        cancelling it afterwards cannot take back a prompt the model has
        already seen.  A cancelled event is skipped by
        :meth:`SystemEventBuffer.drain` and never fires ``on_delivered``.
        """
        if not self._delivered:
            self._cancelled = True

    def mark_delivered(self, *, notify: bool = True) -> bool:
        """Mark the event delivered and optionally fire its callback.

        Args:
            notify: When ``True`` (the default) invoke ``on_delivered`` right
                now.  A batched injector first commits delivered state for
                every event in its batch with ``notify=False`` and only then
                calls :meth:`notify_delivered` on each, so a callback cannot
                cancel a later event whose text is already in the prompt.

        Returns:
            ``True`` only for the call that actually performed the transition;
            ``False`` when the event was already delivered or was cancelled.
            A callback failure does not roll the transition back — the prompt
            is already in the conversation — so it is logged and swallowed.
        """
        if self._cancelled or self._delivered:
            return False
        self._delivered = True
        if notify:
            self.notify_delivered()
        return True

    def notify_delivered(self) -> None:
        """Fire the pending delivery callback at most once.

        Safe to call after :meth:`mark_delivered` with ``notify=False``.
        The callback is detached before invocation, so a second call is a
        no-op and an exception cannot make it retry on the next call.
        """
        callback, self._on_delivered = self._on_delivered, None
        if callback is not None:
            try:
                callback()
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception(
                    "System event delivery callback for source {!r} raised; "
                    "the event is already in the conversation.",
                    self.source,
                )


class SystemEventBuffer:
    """FIFO buffer of :class:`SystemEvent` objects for one agent session.

    Not thread-safe by design: all agent turns, tool calls and background
    tasks share one event loop thread, so appends and drains cannot interleave
    mid-operation and no lock is needed.  Each session owns its own buffer so
    one agent's events can never leak into another's conversation.
    """

    def __init__(self) -> None:
        """Create an empty buffer."""
        self._events: Deque[SystemEvent] = deque()

    def post(
        self,
        content: Union[str, SystemEvent],
        *,
        source: str = "",
        on_delivered: Optional[OnDelivered] = None,
    ) -> SystemEvent:
        """Append an event and return it.

        Args:
            content: Either prompt text (wrapped in a fresh
                :class:`SystemEvent` with *source* and *on_delivered*) or an
                already constructed :class:`SystemEvent`, which is stored as
                is and returned unchanged.  Passing an event instance lets a
                producer keep the handle it can :meth:`SystemEvent.cancel`
                later.
            source: Producer label, used only when *content* is a string.
            on_delivered: Delivery callback, used only when *content* is a
                string.

        Returns:
            The event now stored in the buffer.

        Raises:
            TypeError: If *content* is neither a string nor a SystemEvent.
            ValueError: If a string *content* is empty or whitespace only.
        """
        if isinstance(content, SystemEvent):
            event = content
            if not event.active:
                raise ValueError(
                    "cannot post a delivered or cancelled SystemEvent; create a "
                    "fresh event instead"
                )
            event._claim_queue_slot()  # pylint: disable=protected-access
        elif isinstance(content, str):
            event = SystemEvent(content, source=source, on_delivered=on_delivered)
            event._claim_queue_slot()  # pylint: disable=protected-access
        else:
            raise TypeError(
                "system event content must be a string or SystemEvent, got "
                f"{type(content).__name__}"
            )
        self._events.append(event)
        return event

    def has_pending(self) -> bool:
        """Return whether at least one active event is waiting."""
        return any(event.active for event in self._events)

    def pending_count(self) -> int:
        """Return how many active events are waiting."""
        return sum(1 for event in self._events if event.active)

    def pending_events(self) -> List[SystemEvent]:
        """Return a snapshot of the active events without removing them.

        Used by session persistence to save queued completions that have not
        reached the conversation yet.  Events are returned in FIFO order.
        """
        return [event for event in self._events if event.active]

    def drain(self) -> List[SystemEvent]:
        """Remove and return all active events in FIFO order.

        Cancelled or already-delivered events are dropped without being
        returned.  The buffer is empty afterwards, including stale entries.
        """
        events = [event for event in self._events if event.active]
        self._events.clear()
        return events

    def cancel(self, event: SystemEvent) -> bool:
        """Cancel *event* if it is still held in this buffer.

        Args:
            event: The event handle returned by :meth:`post`.

        Returns:
            ``True`` when the event was present in this buffer (and is now
            cancelled); ``False`` when this buffer does not hold it.
        """
        if event in self._events:
            event.cancel()
            return True
        return False


def format_system_events(events: List[SystemEvent]) -> str:
    """Render pending events as a single user prompt.

    Args:
        events: Active events in injection order.

    Returns:
        Their contents joined by a blank line; an empty string for no events.
    """
    return "\n\n".join(event.content for event in events)
